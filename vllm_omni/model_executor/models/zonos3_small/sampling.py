# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small audio and text sampling."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from vllm._custom_ops import apply_repetition_penalties

from vllm_omni.model_executor.models.zonos3_small.constants import (
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_VOCAB_SIZE,
    CODEBOOK_SIZE,
    LOGIT_SOFTCAP,
    NUM_CODEBOOKS,
    REPETITION_CODEBOOKS,
)


def softcap_logits(logits: torch.Tensor, cap: float = LOGIT_SOFTCAP) -> torch.Tensor:
    """Apply ``cap * tanh(logits / cap)`` in FP32."""
    return cap * torch.tanh(logits.float() / cap)


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    step_counters: torch.Tensor,
    num_filtered: int,
    num_codebooks: int = 1,
) -> torch.Tensor:
    rows = torch.arange(logits.shape[0], device=logits.device)
    req_idx = rows // num_codebooks
    temperature = temperature.clamp_min(0)
    if num_filtered or not logits.is_cuda:
        t = temperature[req_idx, None]
        logits = logits / torch.where(t > 0, t, 1.0)
    if num_filtered:
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p, apply_top_k_top_p_pytorch

        vocab = logits.shape[-1]
        k = torch.where(top_k > 0, top_k.clamp_max(vocab), vocab)
        filter_logits = apply_top_k_top_p if logits.is_cuda else apply_top_k_top_p_pytorch
        logits = filter_logits(logits, k[req_idx], top_p[req_idx])

    if logits.is_cuda:
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

        pos = step_counters[req_idx] * num_codebooks + rows % num_codebooks
        return gumbel_sample(
            logits,
            req_idx,
            temperature,
            seeds.contiguous(),
            pos,
            apply_temperature=not num_filtered,
            is_drafting=False,
        )

    for block, seed, step, temp in zip(
        logits.split(num_codebooks), seeds.tolist(), step_counters.tolist(), temperature.tolist(), strict=True
    ):
        if temp > 0:
            rng = np.random.default_rng([seed % (1 << 64), step])
            block.add_(torch.from_numpy(rng.gumbel(size=block.shape)))
    return logits.argmax(dim=-1)


def sample_audio_rows(
    hidden_states: torch.Tensor,
    audio_head_weight: torch.Tensor,
    *,
    force_codes: torch.Tensor,
    allow_eoa: torch.Tensor,
    recent_codes: torch.Tensor,
    repetition_penalty: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    step_counters: torch.Tensor,
    num_filtered: int,
    softcap: float = LOGIT_SOFTCAP,
) -> torch.Tensor:
    """Sample ``[B, 10]`` audio codes in parallel from ``hidden_states [B, D]``.

    - Always masks ``AUDIO_PAD_TOKEN_ID`` (4097).
    - Masks ``AUDIO_EOS_TOKEN_ID`` (4096) where ``allow_eoa[b, c]`` is False.
    - Overrides with ``force_codes[b, c]`` where ``force_codes[b, c] >= 0``.
    """
    bsz = hidden_states.shape[0]
    if bsz == 0:
        return torch.empty((0, NUM_CODEBOOKS), dtype=torch.long, device=hidden_states.device)

    raw_logits = F.linear(hidden_states, audio_head_weight).view(bsz * NUM_CODEBOOKS, AUDIO_VOCAB_SIZE)
    logits = softcap_logits(raw_logits, softcap)
    logits[:, AUDIO_PAD_TOKEN_ID] = float("-inf")
    logits[:, AUDIO_EOS_TOKEN_ID].masked_fill_(~allow_eoa.reshape(-1), float("-inf"))

    seen = torch.zeros_like(logits, dtype=torch.bool)
    active = seen.view(bsz, NUM_CODEBOOKS, -1)[:, :REPETITION_CODEBOOKS]
    active.scatter_(2, recent_codes[:, :, :REPETITION_CODEBOOKS].transpose(1, 2).long(), True)
    seen[:, CODEBOOK_SIZE:] = False
    apply_repetition_penalties(logits, seen, seen, repetition_penalty.repeat_interleave(NUM_CODEBOOKS))
    sampled = _sample_from_logits(logits, temperature, top_k, top_p, seeds, step_counters, num_filtered, NUM_CODEBOOKS)
    return torch.where(force_codes >= 0, force_codes, sampled.view(bsz, NUM_CODEBOOKS))


def sample_text_tokens(
    hidden_states: torch.Tensor,
    text_head_weight: torch.Tensor,
    *,
    allowed_mask: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    step_counters: torch.Tensor,
    num_filtered: int,
    softcap: float = LOGIT_SOFTCAP,
) -> torch.Tensor:
    """Sample ``[B]`` text token IDs from ``hidden_states [B, D]`` with per-row ``allowed_mask [B, V]``."""
    bsz = hidden_states.shape[0]
    if bsz == 0:
        return torch.empty((0,), dtype=torch.long, device=hidden_states.device)

    logits = softcap_logits(F.linear(hidden_states, text_head_weight), softcap)
    logits.masked_fill_(~allowed_mask, float("-inf"))
    return _sample_from_logits(logits, temperature, top_k, top_p, seeds, step_counters, num_filtered)


def build_prefix_force_table(prefix_codes: torch.Tensor) -> torch.Tensor:
    """Build the forced-code table for the staggered tail of a continuation prefix."""
    cb = torch.arange(NUM_CODEBOOKS, device=prefix_codes.device)
    n = prefix_codes.shape[0]
    frames = n + cb[:-1, None] - cb
    if n == 0:
        return torch.full_like(frames, -1)
    codes = prefix_codes[frames.clamp(0, n - 1), cb]
    return torch.where((frames >= 0) & (frames < n), codes.long(), -1)


def compute_audio_step_controls(
    cb_range: torch.Tensor,
    steps: torch.Tensor,
    cur_end: torch.Tensor,
    max_steps: torch.Tensor,
    has_prefix: torch.Tensor,
    prefix_force_slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(cb, force_codes, allow_eoa)`` for batched audio decoding with optional continuation prefix."""
    cb = cb_range[None, :]
    min_step_minus_cb = torch.where(has_prefix, 0, 1)[:, None]
    allow_eoa = (steps[:, None] - cb) >= min_step_minus_cb
    in_prefix_tail = steps < (NUM_CODEBOOKS - 1)
    tail_idx = steps.clamp(max=NUM_CODEBOOKS - 2)
    row_idx = torch.arange(steps.shape[0], device=steps.device, dtype=torch.int64)
    prefix_force = prefix_force_slots[row_idx, tail_idx]
    force_codes = torch.where(in_prefix_tail[:, None], prefix_force, -1)
    force_eoa_c0 = (cur_end < 0) & (steps == max_steps)
    force_codes[:, 0] = torch.where(force_eoa_c0, AUDIO_EOS_TOKEN_ID, force_codes[:, 0])
    return cb, force_codes, allow_eoa
