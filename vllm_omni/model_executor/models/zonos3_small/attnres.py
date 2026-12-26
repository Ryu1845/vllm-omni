# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803 - Triton constexpr parameters use kernel-style capitals.
"""Block AttnRes (Attention over Residuals) fused Triton kernels and PyTorch fallback."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.haru.pdl import is_pdl_supported
from vllm_omni.model_executor.models.zonos3_small.refcomp import apply_interleaved_rope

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
