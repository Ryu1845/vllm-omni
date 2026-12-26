# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reference audio compressor (RefcompDequantizer + 16-layer RefcompEncoder) for Zonos3-Small."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate, pairwise
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.nn.attention import sdpa_kernel

from vllm_omni.model_executor.models.zonos3_small.codec_decoder import DECODER_FILE, SemanticResidualQuantizer
from vllm_omni.model_executor.models.zonos3_small.codec_layers import CODEC_ATTENTION_BACKENDS
from vllm_omni.transformers_utils.configs.zonos3_small import Zonos3SmallConfig


def compressed_rows(frames: int, x: int) -> int:
    """Number of model rows that ``frames`` codec frames occupy at compression factor ``x``."""
    frames_i, x_i = int(frames), int(x)
    if frames_i < 0 or x_i < 1:
        raise ValueError(f"frames must be >= 0 and x >= 1, got {frames_i}, {x_i}")
    return -(-frames_i // x_i)


def frame_index_mixed(lengths: Sequence[int], xs: Sequence[int], width: int) -> torch.Tensor:
    """Build ``[G, width]`` int64 frame gather indices; padded slots are ``-1``."""
    width_i = int(width)
    rows: list[torch.Tensor] = []
    offset = 0
    slots = torch.arange(width_i)
    for n, x in zip(lengths, xs, strict=True):
        n_i, x_i = int(n), int(x)
        if not 1 <= x_i <= width_i:
            raise ValueError(f"segment x must be in [1, {width_i}], got {x_i}")
        g = compressed_rows(n_i, x_i)
        local = torch.arange(g)[:, None] * x_i + slots
        valid = (slots < x_i) & (local < n_i)
        rows.append(torch.where(valid, local + offset, -1))
        offset += n_i
    return torch.cat(rows) if rows else torch.zeros((0, width_i), dtype=torch.long)


def segment_positions(cu_frames: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Per-frame position ``[F]`` inside its own segment."""
    cu = cu_frames.to(torch.long)
    positions = torch.arange(n_frames, device=cu.device)
    seq_idx = torch.bucketize(positions, cu, right=True) - 1
    return positions - cu[seq_idx]


def group_frames(frames: torch.Tensor, frame_index: torch.Tensor, x: int) -> torch.Tensor:
    """Gather ``[F, D]`` frames by ``[G, x]`` indices -> ``[G, x * D]`` (zero where index is -1)."""
    n_frames = frames.shape[0]
    padded = torch.cat((frames, frames.new_zeros((1, frames.shape[1]))), dim=0)
    index = torch.where(frame_index < 0, n_frames, frame_index)
    return padded[index.long()].reshape(index.shape[0], int(x) * frames.shape[1])


def rope_table(
    head_dim: int, max_seqlen: int, theta: float = 10000.0, device: torch.device | None = None
) -> torch.Tensor:
    """Return fp32 ``[max_seqlen, head_dim // 2, 2]`` (cos, sin) table."""
    inv = (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)) ** -1
    t = torch.arange(max_seqlen, device=device, dtype=torch.float32)
    phases = torch.outer(t, inv)
    return torch.view_as_real(torch.polar(torch.ones_like(phases), phases))


def apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE to ``x [..., H, D]`` with fp32 ``cos``/``sin`` broadcastable to ``[..., H, D/2]``."""
    xf = x.float().unflatten(-1, (-1, 2))
    x0, x1 = xf[..., 0], xf[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2).type_as(x)


class RefcompDequantizer(SemanticResidualQuantizer):
    """Frozen FP32 dequantizer mapping ``codes [F, 10]`` -> ``z [F, 1024]`` per segment."""

    @classmethod
    def from_artifact(cls, codec_dir: str | Path, device: torch.device | str) -> RefcompDequantizer:
        with safe_open(Path(codec_dir) / DECODER_FILE, framework="pt", device="cpu") as checkpoint:
            weights = {
                name.removeprefix("quantizer."): checkpoint.get_tensor(name)
                for name in checkpoint.keys()
                if name.startswith("quantizer.")
            }
        with torch.device("cpu"):
            dequantizer = cls()
        dequantizer.load_state_dict(weights)
        return dequantizer.to(device=device, dtype=torch.float32).eval().requires_grad_(False)

    @torch.no_grad()
    def latents(self, codes: torch.Tensor, cu_frames: torch.Tensor) -> torch.Tensor:
        blocks, projection = self.semantic_head[:-1], self.semantic_head[-1]
        device = projection.weight.device
        codes = codes.to(device=device, dtype=torch.long)
        cu = cu_frames.to(device=device, dtype=torch.long)
        n_frames = codes.shape[0]
        if n_frames == 0:
            return torch.zeros((0, projection.out_channels), device=device, dtype=torch.float32)
        gap = blocks[0].dwconv.left_padding if blocks else 0
        positions = torch.arange(n_frames, device=device)
        segment = torch.searchsorted(cu[1:].contiguous(), positions, right=True)
        gidx = positions + gap * (segment + 1)
        n_flat = n_frames + gap * (cu.numel() - 1)
        q = torch.zeros((n_flat, projection.in_channels), device=device, dtype=torch.float32)
        keep = torch.zeros((n_flat, 1), device=device, dtype=torch.float32)
        q[gidx] = self.semantic_quantizer.decode(codes[:, 0])
        keep.index_fill_(0, gidx, 1.0)
        for block in blocks:
            q = block((q * keep).t().unsqueeze(0))[0].t()
        z = F.linear(q[gidx], projection.weight.squeeze(-1), projection.bias)
        for i, quantizer in enumerate(self.residual_quantizers, start=1):
            z = z + quantizer.decode(codes[:, i])
        return z


class RefcompTransformerLayer(nn.Module):
    """Single bidirectional transformer layer inside ``refcomp_transformer``."""

    def __init__(self, dim: int, head_dim: int, ffn_hidden: int, eps: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.attention_norm = nn.RMSNorm(dim, eps=eps)
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.temp = nn.Parameter(torch.ones(1, self.num_heads, 1))
        self.wo = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim, eps=eps)
        self.w13 = nn.Linear(dim, 2 * ffn_hidden, bias=False)
        self.w2 = nn.Linear(ffn_hidden, dim, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu: list[int],
    ) -> torch.Tensor:
        a = self.attention_norm(h)
        qkv = self.wqkv(a).unflatten(-1, (-1, self.head_dim))
        q, k, v = qkv.split(self.num_heads, dim=-2)
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6) * self.temp.abs().view(1, self.num_heads, 1).to(q.dtype)
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        q = apply_interleaved_rope(q, cos, sin)
        k = apply_interleaved_rope(k, cos, sin)

        out = torch.empty_like(q)
        with sdpa_kernel(CODEC_ATTENTION_BACKENDS):
            for lo, hi in pairwise(cu):
                if hi > lo:
                    qs = q[lo:hi].transpose(0, 1).unsqueeze(0)
                    ks = k[lo:hi].transpose(0, 1).unsqueeze(0)
                    vs = v[lo:hi].transpose(0, 1).unsqueeze(0)
                    out[lo:hi] = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)[0].transpose(0, 1)

        h = h + self.wo(out.flatten(-2))
        ag, g = self.w13(self.ffn_norm(h)).chunk(2, dim=-1)
        return h + self.w2(ag * F.silu(g))


class RefcompTransformer(nn.Module):
    """16-layer reference audio encoder matching HF ``model.refcomp_transformer.*`` weights."""

    def __init__(self, config: Zonos3SmallConfig) -> None:
        super().__init__()
        dim = config.refcomp_enc_dim
        latent_dim = config.refcomp_latent_dim
        ffn_hidden = config.refcomp_enc_hidden
        eps = config.rms_norm_eps
        self.x = config.refcomp_x
        self.in_norm = nn.RMSNorm(latent_dim, eps=eps)
        self.w_in = nn.Linear(latent_dim, dim, bias=False)
        self.layers = nn.ModuleList(
            RefcompTransformerLayer(dim, config.refcomp_enc_head_dim, ffn_hidden, eps)
            for _ in range(config.refcomp_enc_layers)
        )
        self.out_norm = nn.RMSNorm(dim, eps=eps)
        self.proj1 = nn.Linear(dim * self.x, config.hidden_size, bias=False)
        self.proj2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        z: torch.Tensor,
        cu_frames: torch.Tensor,
        frame_index: torch.Tensor,
        rope: torch.Tensor,
    ) -> torch.Tensor:
        cs = rope[segment_positions(cu_frames, z.shape[0])]
        cos, sin = cs[..., 0].unsqueeze(1), cs[..., 1].unsqueeze(1)
        h = self.w_in(self.in_norm(z))
        cu = cu_frames.tolist()
        for layer in self.layers:
            h = layer(h, cos, sin, cu)
        h = self.out_norm(h)
        rows = group_frames(h, frame_index, self.x)
        return self.proj2(F.gelu(self.proj1(rows)))


class RefcompModule(nn.Module):
    """Complete reference-audio compressor: ``refcomp_projection + refcomp_transformer``."""

    def __init__(self, config: Zonos3SmallConfig) -> None:
        super().__init__()
        self.x = config.refcomp_x
        self.hidden_size = config.hidden_size
        self.head_dim = config.refcomp_enc_head_dim
        self.max_seqlen = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.refcomp_projection = nn.Linear(config.refcomp_latent_dim * config.refcomp_x, config.hidden_size, bias=True)
        self.refcomp_transformer = RefcompTransformer(config)
        self.dequantizer: RefcompDequantizer | None = None
        self._rope_cache: torch.Tensor | None = None

    def _get_rope(self, device: torch.device) -> torch.Tensor:
        if self._rope_cache is None or self._rope_cache.device != device:
            self._rope_cache = rope_table(self.head_dim, self.max_seqlen, self.rope_theta, device=device)
        return self._rope_cache

    @torch.no_grad()
    def encode_segments(self, segments: Sequence[tuple[torch.Tensor, int]]) -> torch.Tensor:
        """Compress ``[(codes_or_latents, x), ...]`` -> ``[G, hidden_size]`` reference rows.

        Integer segments ``[F, 10]`` are ZAC-1 codec codes passed through the frozen dequantizer;
        floating-point segments ``[F, latent_dim]`` are wave-encoder latents and bypass the dequantizer.
        """
        device = self.refcomp_projection.weight.device
        dtype = self.refcomp_projection.weight.dtype
        if not segments:
            return torch.zeros((0, self.hidden_size), device=device, dtype=dtype)
        lengths = [int(c.shape[0]) for c, _ in segments]
        cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.long, device=device)
        fi = frame_index_mixed(lengths, [x for _, x in segments], self.x).to(device)
        inputs = [c for c, _ in segments]
        if len(inputs) > 1 and not any(c.is_floating_point() for c in inputs):
            inputs = [torch.cat([c.to(device=device, dtype=torch.long) for c in inputs])]
        parts = []
        for c in inputs:
            if not c.is_floating_point():
                if self.dequantizer is None:
                    raise RuntimeError(
                        "RefcompDequantizer is not loaded; call attach_codec_components() with ZAC-1 codec weights."
                    )
                offsets = cu if len(inputs) == 1 else cu.new_tensor([0, c.shape[0]])
                c = self.dequantizer.latents(c, offsets)
            parts.append(c.to(device=device, dtype=torch.bfloat16))
        z = (parts[0] if len(parts) == 1 else torch.cat(parts)).to(dtype)
        proj = self.refcomp_projection(group_frames(z, fi, self.x))
        enc = self.refcomp_transformer(z, cu, fi, self._get_rope(device))
        return proj + enc
