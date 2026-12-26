# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803 - Triton constexpr parameters use kernel-style capitals.
"""Zonos3-Small attention, sampling, and small-batch projection kernels."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.haru.pdl import is_pdl_supported
from vllm_omni.model_executor.models.zonos3_small.constants import (
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_VOCAB_SIZE,
    LOGIT_SOFTCAP,
    NUM_CODEBOOKS,
)
from vllm_omni.model_executor.models.zonos3_small.reference_encoder import apply_interleaved_rope

logger = init_logger(__name__)

_USE_PDL: bool = bool(is_pdl_supported())


@triton.jit
def _attnres_mix_rms_norm_kernel(
    x_ptr,
    bank_ptr,
    bank_logits_ptr,
    query_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    stride_x_row,
    stride_bank_row,
    stride_bank_blk,
    stride_bl_row,
    stride_bl_blk,
    stride_out_row,
    query_idx,
    hidden_size,
    EPS: tl.constexpr,
    USE_PDL: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_COMPLETED: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < hidden_size
    inv_hidden = (1.0 / hidden_size).to(tl.float32)

    q = tl.load(query_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    x_val = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
    if NUM_COMPLETED == 0:
        mixed = x_val
    else:
        x_inv_rms = tl.rsqrt((tl.sum(x_val * x_val, axis=0) * inv_hidden + EPS).to(tl.float32))
        x_logit = tl.sum(x_val * x_inv_rms * q, axis=0).to(tl.float32)

        logits = bank_logits_ptr + row * stride_bl_row + query_idx
        max_logit = x_logit
        for b in tl.static_range(0, NUM_COMPLETED):
            logit = tl.load(logits + b * stride_bl_blk).to(tl.float32)
            max_logit = tl.maximum(max_logit, logit)

        x_w = tl.exp(x_logit - max_logit).to(tl.float32)
        acc = x_val * x_w
        denom = x_w
        for b in tl.static_range(0, NUM_COMPLETED):
            v = tl.load(bank_ptr + row * stride_bank_row + b * stride_bank_blk + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            logit = tl.load(logits + b * stride_bl_blk).to(tl.float32)
            w = tl.exp(logit - max_logit).to(tl.float32)
            acc += v * w
            denom += w

        mixed = acc / denom

    mix_rstd = tl.rsqrt((tl.sum(mixed * mixed, axis=0) * inv_hidden + EPS).to(tl.float32))
    norm_w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out_f32 = mixed * mix_rstd * norm_w
    out = out_f32.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out_row + offs, out, mask=mask)
    if rstd_ptr is not None:
        out_bf16_f32 = out.to(tl.float32)
        out_rstd = tl.rsqrt((tl.sum(out_bf16_f32 * out_bf16_f32, axis=0) * inv_hidden + EPS).to(tl.float32))
        tl.store(rstd_ptr + row, out_rstd)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def attnres_bank_store(
    x: torch.Tensor,
    bank: torch.Tensor,
    bank_logits: torch.Tensor,
    queries: torch.Tensor,
    block_idx: int,
    eps: float = 1e-5,
) -> None:
    """Store completed block ``x [N, D]`` into ``bank[:, block_idx]`` and precompute its query logits."""
    n_rows = x.shape[0]
    if n_rows == 0:
        return
    bank[:n_rows, block_idx, :].copy_(x)
    x_norm = F.rms_norm(x.float(), (x.shape[-1],), eps=eps)
    bank_logits[:n_rows, block_idx, :].copy_(F.linear(x_norm, queries.float()))


def attnres_mix_reference(
    bank: torch.Tensor,
    num_completed: int,
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact PyTorch reference for Block AttnRes mixing.

    ``bank``: ``[N, max_blocks, D]``, ``partial``: ``[N, D]``, ``query``: ``[D]``.
    """
    if num_completed == 0:
        return partial
    completed = bank[:, :num_completed, :].to(partial.dtype)
    src = torch.cat((completed, partial.unsqueeze(1)), dim=1)
    normed = F.rms_norm(src.float(), (src.shape[-1],), eps=eps)
    logits = torch.sum(normed * query.float().view(1, 1, -1), dim=-1)
    weights = torch.softmax(logits, dim=1).to(src.dtype)
    return torch.sum(src * weights.unsqueeze(-1), dim=1)


@torch.library.custom_op(
    "vllm_omni::zonos3_attnres_mix_rms_norm",
    mutates_args=("out", "rstd_out"),
)
def _attnres_mix_rms_norm_op(
    x: torch.Tensor,
    bank: torch.Tensor,
    bank_logits: torch.Tensor,
    query: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    rstd_out: torch.Tensor | None,
    num_completed: int,
    query_idx: int,
    eps: float,
) -> None:
    n_rows, hidden = x.shape
    block_d = triton.next_power_of_2(hidden)
    num_warps = 16 if block_d >= 2048 else 8
    launch_kw: dict[str, object] = {"num_warps": num_warps}
    if _USE_PDL:
        launch_kw["launch_pdl"] = True
    _attnres_mix_rms_norm_kernel[(n_rows,)](
        x,
        bank,
        bank_logits,
        query,
        norm_weight,
        out,
        rstd_out,
        x.stride(0),
        bank.stride(0),
        bank.stride(1),
        bank_logits.stride(0),
        bank_logits.stride(1),
        out.stride(0),
        query_idx,
        hidden,
        EPS=float(eps),
        USE_PDL=_USE_PDL,
        BLOCK_D=block_d,
        NUM_COMPLETED=num_completed,
        **launch_kw,
    )


def attnres_mix_rms_norm(
    x: torch.Tensor,
    bank: torch.Tensor,
    num_completed: int,
    query: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor | None = None,
    rstd_out: torch.Tensor | None = None,
    eps: float = 1e-5,
    bank_logits: torch.Tensor | None = None,
    query_idx: int = 0,
) -> torch.Tensor:
    """Mix block residuals and apply affine RMSNorm, fused on CUDA with cached logits.

    When ``rstd_out`` is provided, writes ``rsqrt(mean(out^2) + eps)`` per row (used by the
    fused Latent MoE router to avoid a separate ``gate_norm`` kernel).
    """
    n_rows, hidden = x.shape
    if out is None:
        out = torch.empty_like(x)
    if n_rows == 0:
        return out
    if x.is_cuda and bank_logits is not None and hidden <= 8192 and num_completed <= 16:
        _attnres_mix_rms_norm_op(x, bank, bank_logits, query, norm_weight, out, rstd_out, num_completed, query_idx, eps)
        return out

    mixed = attnres_mix_reference(bank, num_completed, x, query, eps=eps)
    normed = F.rms_norm(mixed.float(), (hidden,), norm_weight.float(), eps=eps).to(out.dtype)
    out.copy_(normed)
    if rstd_out is not None:
        rstd_out[:n_rows].copy_(torch.rsqrt(out.float().pow(2).mean(dim=-1) + eps))
    return out


@triton.jit
def _qk_norm_rope_kernel(
    q_ptr,
    k_ptr,
    temp_ptr,
    rope_ptr,
    pos_ptr,
    q_out_ptr,
    k_out_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_row,
    stride_k_head,
    stride_qo_row,
    stride_qo_head,
    stride_ko_row,
    stride_ko_head,
    stride_rope_pos,
    num_q_heads,
    EPS: tl.constexpr,
    HALF_D: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    pair = tl.arange(0, HALF_D)
    even_off = pair * 2
    odd_off = even_off + 1
    inv_d = 1.0 / (2 * HALF_D)

    is_q = head < num_q_heads
    if is_q:
        base_in = q_ptr + row * stride_q_row + head * stride_q_head
        base_out = q_out_ptr + row * stride_qo_row + head * stride_qo_head
    else:
        kh = head - num_q_heads
        base_in = k_ptr + row * stride_k_row + kh * stride_k_head
        base_out = k_out_ptr + row * stride_ko_row + kh * stride_ko_head

    e = tl.load(base_in + even_off).to(tl.float32)
    o = tl.load(base_in + odd_off).to(tl.float32)
    inv_rms = tl.rsqrt((tl.sum(e * e + o * o, axis=0) * inv_d + EPS).to(tl.float32))
    if is_q:
        scale = inv_rms * tl.abs(tl.load(temp_ptr + head).to(tl.float32))
    else:
        scale = inv_rms
    e = e * scale
    o = o * scale

    pos = tl.load(pos_ptr + row).to(tl.int64)
    rope_base = rope_ptr + pos * stride_rope_pos
    c = tl.load(rope_base + even_off).to(tl.float32)
    s = tl.load(rope_base + odd_off).to(tl.float32)

    out_e = (e * c - o * s).to(q_out_ptr.dtype.element_ty)
    out_o = (e * s + o * c).to(q_out_ptr.dtype.element_ty)
    tl.store(base_out + even_off, out_e)
    tl.store(base_out + odd_off, out_o)


@torch.library.custom_op(
    "vllm_omni::zonos3_qk_norm_rope",
    mutates_args=("q_out", "k_out"),
)
def _qk_norm_rope_op(
    q: torch.Tensor,
    k: torch.Tensor,
    temperature: torch.Tensor,
    rope_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    eps: float,
) -> None:
    n_rows, num_q_heads, head_dim = q.shape
    num_k_heads = k.shape[1]
    half_d = head_dim // 2
    _qk_norm_rope_kernel[(n_rows, num_q_heads + num_k_heads)](
        q,
        k,
        temperature,
        rope_cache,
        positions,
        q_out,
        k_out,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        rope_cache.stride(0),
        num_q_heads,
        EPS=float(eps),
        HALF_D=half_d,
        num_warps=2,
    )


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    temperature: torch.Tensor,
    rope_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QK RMSNorm + per-head temperature scale + interleaved RoPE (Triton custom op on CUDA)."""
    n_rows, num_q_heads, head_dim = q.shape
    if n_rows == 0 or (q.is_cuda and (head_dim & (head_dim - 1)) == 0 and head_dim >= 16):
        q_out = q.new_empty(q.shape)
        k_out = k.new_empty(k.shape)
        if n_rows:
            _qk_norm_rope_op(q, k, temperature, rope_cache, positions, q_out, k_out, eps)
        return q_out, k_out

    temp_scale = temperature.abs().to(q.dtype).view(1, num_q_heads, 1)
    q_n = F.rms_norm(q, (head_dim,), eps=eps) * temp_scale
    k_n = F.rms_norm(k, (head_dim,), eps=eps)
    cs = rope_cache[positions.long()].unsqueeze(1)
    cos, sin = cs[..., 0], cs[..., 1]
    return apply_interleaved_rope(q_n, cos, sin), apply_interleaved_rope(k_n, cos, sin)


@triton.jit
def _fused_softcap_gumbel_max_kernel(
    logits_ptr,
    mask_ptr,
    temp_ptr,
    seed_ptr,
    step_ptr,
    out_ptr,
    stride_logits_row,
    vocab_size,
    cap,
    AUDIO_PAD_ID: tl.constexpr,
    AUDIO_EOS_ID: tl.constexpr,
    NUM_CB: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    req_idx = row // NUM_CB
    cb_idx = row - req_idx * NUM_CB
    if NUM_CB > 1:
        allow_eoa = tl.load(mask_ptr + row) != 0

    temp = tl.load(temp_ptr + req_idx).to(tl.float32)
    greedy = temp <= 0.0
    inv_temp = 1.0 / tl.where(greedy, 1.0, temp)
    seed = (tl.load(seed_ptr + req_idx) & 0x7FFFFFFF).to(tl.int32)
    step = (tl.load(step_ptr + req_idx) & 0x7FFFFFFF).to(tl.int32)
    base_hash = seed ^ (step * 668265261) ^ (cb_idx * 374761393)

    best_val = -1e30
    best_idx = 0
    offs_base = tl.arange(0, BLOCK_V)
    inv_cap = 1.0 / cap
    for start in tl.range(0, vocab_size, BLOCK_V):
        offs = start + offs_base
        in_bounds = offs < vocab_size
        raw = tl.load(logits_ptr + row * stride_logits_row + offs, mask=in_bounds, other=0.0).to(tl.float32)
        z = tl.minimum(tl.maximum(raw * inv_cap, -10.0), 10.0)
        e2z = tl.exp(2.0 * z)
        val = cap * (e2z - 1.0) / (e2z + 1.0)

        if NUM_CB > 1:
            valid = in_bounds & (offs != AUDIO_PAD_ID) & ((offs != AUDIO_EOS_ID) | allow_eoa)
        else:
            allowed = tl.load(mask_ptr + row * vocab_size + offs, mask=in_bounds, other=0) != 0
            valid = in_bounds & allowed

        if not greedy:
            h = base_hash ^ (offs.to(tl.int32) * 224682251)
            h = h ^ ((h >> 16) & 0xFFFF)
            h = h * 73244475
            h = h ^ ((h >> 16) & 0xFFFF)
            h = h * 73244475
            h = h ^ ((h >> 16) & 0xFFFF)
            u = ((h & 0xFFFFFF).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
            gumbel = -tl.log(-tl.log(u))
            score = val * inv_temp + gumbel
        else:
            score = val

        score = tl.where(valid, score, -1e30)
        chunk_max = tl.max(score, axis=0)
        chunk_idx = tl.argmax(score, axis=0) + start
        better = chunk_max > best_val
        best_val = tl.where(better, chunk_max, best_val)
        best_idx = tl.where(better, chunk_idx, best_idx)

    tl.store(out_ptr + row, best_idx)


def _gumbel_max(
    logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    steps: torch.Tensor,
    softcap: float,
    num_codebooks: int = 1,
) -> torch.Tensor:
    rows, vocab = logits.shape
    out = logits.new_empty(rows, dtype=torch.long)
    _fused_softcap_gumbel_max_kernel[(rows,)](
        logits,
        mask.contiguous(),
        temperature.contiguous(),
        seeds.contiguous(),
        steps.contiguous(),
        out,
        logits.stride(0),
        vocab,
        float(softcap),
        AUDIO_PAD_ID=AUDIO_PAD_TOKEN_ID,
        AUDIO_EOS_ID=AUDIO_EOS_TOKEN_ID,
        NUM_CB=num_codebooks,
        BLOCK_V=2048,
        num_warps=8,
    )
    return out


def softcap_logits(logits: torch.Tensor, cap: float = LOGIT_SOFTCAP) -> torch.Tensor:
    """Apply ``cap * tanh(logits / cap)`` in FP32."""
    return cap * torch.tanh(logits.float() / cap)


def _splitmix64_uniform(seeds: torch.Tensor, step_counters: torch.Tensor, width: int) -> torch.Tensor:
    """Deterministic uniform ``(0, 1)`` floats of shape ``[B, width]`` on device without host sync."""
    col = torch.arange(width, device=seeds.device, dtype=torch.int32)[None, :]
    s = (seeds & 0x7FFFFFFF).to(torch.int32)[:, None]
    t = (step_counters & 0x7FFFFFFF).to(torch.int32)[:, None]
    x = s ^ (t * 668265261) ^ (col * 374761393)
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * 73244475
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * 73244475
    x = x ^ ((x >> 16) & 0xFFFF)
    mantissa = (x & ((1 << 24) - 1)).to(torch.float32)
    return (mantissa + 0.5) / float(1 << 24)


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    uniform: torch.Tensor,
) -> torch.Tensor:
    """CUDA-graph-safe sampling from ``logits [M, V]`` (zero host sync / data-dependent branches)."""
    vocab = logits.shape[-1]
    greedy = temperature <= 0.0
    safe_temp = torch.where(greedy, 1.0, temperature)
    scaled = logits / safe_temp[:, None]

    sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
    ranks = torch.arange(vocab, device=logits.device)
    effective_k = torch.where(top_k > 0, top_k, vocab)
    sorted_logits.masked_fill_(ranks >= effective_k[:, None], float("-inf"))

    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    effective_p = torch.where((top_p > 0.0) & (top_p < 1.0), top_p, 1.0)
    sorted_logits.masked_fill_(cum_probs - sorted_probs > effective_p[:, None], float("-inf"))

    probs = torch.softmax(sorted_logits, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    picked_pos = torch.searchsorted(cdf, uniform[:, None].clamp(max=1.0 - 1e-7)).clamp(max=vocab - 1)
    sampled = sorted_indices.gather(1, picked_pos).squeeze(-1)
    return torch.where(greedy, sorted_indices[:, 0], sampled)


def sample_audio_rows(
    hidden_states: torch.Tensor,
    audio_head_weight: torch.Tensor,
    *,
    force_codes: torch.Tensor,
    allow_eoa: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    step_counters: torch.Tensor,
    softcap: float = LOGIT_SOFTCAP,
    use_gumbel: bool = False,
) -> torch.Tensor:
    """Sample ``[B, 10]`` audio codes in parallel from ``hidden_states [B, D]``.

    - Always masks ``AUDIO_PAD_TOKEN_ID`` (4097).
    - Masks ``AUDIO_EOS_TOKEN_ID`` (4096) where ``allow_eoa[b, c]`` is False.
    - Overrides with ``force_codes[b, c]`` where ``force_codes[b, c] >= 0``.
    - When ``use_gumbel=True`` (unfiltered ``top_k <= 0, top_p >= 1.0``) on CUDA, runs a single
      fused softcap + mask + Gumbel-max Triton kernel instead of ``torch.sort``.
    """
    bsz = hidden_states.shape[0]
    if bsz == 0:
        return torch.empty((0, NUM_CODEBOOKS), dtype=torch.long, device=hidden_states.device)

    raw_logits = F.linear(hidden_states, audio_head_weight).view(bsz * NUM_CODEBOOKS, AUDIO_VOCAB_SIZE)
    if use_gumbel and raw_logits.is_cuda:
        sampled = _gumbel_max(raw_logits, allow_eoa, temperature, seeds, step_counters, softcap, NUM_CODEBOOKS)
    else:
        logits = softcap_logits(raw_logits, softcap)
        logits[:, AUDIO_PAD_TOKEN_ID] = float("-inf")
        logits[:, AUDIO_EOS_TOKEN_ID].masked_fill_(~allow_eoa.reshape(-1), float("-inf"))
        sampled = _sample_from_logits(
            logits,
            temperature.repeat_interleave(NUM_CODEBOOKS),
            top_k.repeat_interleave(NUM_CODEBOOKS),
            top_p.repeat_interleave(NUM_CODEBOOKS),
            _splitmix64_uniform(seeds, step_counters, NUM_CODEBOOKS).reshape(-1),
        )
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
    softcap: float = LOGIT_SOFTCAP,
    use_gumbel: bool = False,
) -> torch.Tensor:
    """Sample ``[B]`` text token IDs from ``hidden_states [B, D]`` with per-row ``allowed_mask [B, V]``."""
    bsz = hidden_states.shape[0]
    if bsz == 0:
        return torch.empty((0,), dtype=torch.long, device=hidden_states.device)

    raw_logits = F.linear(hidden_states, text_head_weight)
    if use_gumbel and raw_logits.is_cuda:
        return _gumbel_max(raw_logits, allowed_mask, temperature, seeds, step_counters, softcap)

    logits = softcap_logits(raw_logits, softcap)
    logits = logits.masked_fill(~allowed_mask, float("-inf"))
    uniform = _splitmix64_uniform(seeds, step_counters, 1).squeeze(-1)
    return _sample_from_logits(logits, temperature, top_k, top_p, uniform)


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


def register_zonos3_sm90_skinny_gemm_plans() -> bool:
    """Register Zonos3-Small SM90 plans in vLLM's CuTe-DSL skinny-GEMM table if available."""
    try:
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
            SkinnyGemmConfig,
            shape_dynamic_skinny_gemm,
        )
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
            SKINNY_GEMM_PLANS_BY_CAPABILITY,
        )
    except Exception:
        return False

    if not shape_dynamic_skinny_gemm.is_available():
        return False

    out_proj = [(128, 4, 2)] + [(128, 4, 1)] * 3
    plans = {
        (9216, 2560): [(64, 4, 2), (64, 2, 2), (32, 2, 2), (32, 4, 1), (64, 2, 1), (64, 4, 2), (32, 2, 1), (64, 4, 1)],
        (2560, 3072): out_proj + [(64, 2, 1)] * 3 + [(64, 4, 1)],
        (2560, 4096): out_proj,
        (10240, 2560): [(64, 4, 2), (32, 2, 2), (32, 4, 1), (32, 4, 1)],
        (2560, 5120): [(128, 4, 1)] * 4,
    }
    sm90_plans = SKINNY_GEMM_PLANS_BY_CAPABILITY.setdefault((9, 0), {})
    added = 0
    for (n, k), configs in plans.items():
        if (n, k) in sm90_plans:
            continue
        sm90_plans[(n, k)] = {
            m: SkinnyGemmConfig(m, blk, out_per_blk, k_unroll=ku, vector_width=8, static_k=k)
            for m, (blk, out_per_blk, ku) in enumerate(configs, start=1)
        }
        added += 1
    if added:
        logger.info("Registered %d Zonos3-Small SM90 CuTe-DSL skinny-GEMM plans.", added)
    return True
