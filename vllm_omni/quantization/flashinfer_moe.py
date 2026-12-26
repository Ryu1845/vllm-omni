# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Routed SwiGLU experts with a FlashInfer weight-only path for Hopper."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    FLOAT4_E2M1_MAX,
    cast_to_fp4,
    kE2M1ToFloat_handle,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from flashinfer.fused_moe import MoELayer


def build_fused_moe(
    vllm_config: VllmConfig, router: BaseRouter, hidden_size: int, intermediate_size: int, prefix: str
) -> nn.Module:
    """Select vLLM experts or cuTile W4A16 for online NVFP4 on SM90."""
    enable_eplb = vllm_config.parallel_config.enable_eplb
    if vllm_config.model_config.quantization == "nvfp4_per_token" and current_platform.is_device_capability(90):
        if get_tensor_model_parallel_world_size() != 1 or get_ep_group().world_size != 1 or enable_eplb:
            raise ValueError("cuTile NVFP4 on Hopper requires TP=EP=1 and EPLB disabled.")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("cuTile NVFP4 on Hopper requires BF16 activations.")
        return FlashInferNvfp4Experts(
            router, hidden_size, intermediate_size, vllm_config.scheduler_config.max_num_batched_tokens
        )
    return FusedMoEFactory(
        num_experts=router.global_num_experts,
        top_k=router.top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        router=router,
        router_logits_dtype=torch.float32,
        quant_config=vllm_config.quant_config,
        prefix=prefix,
        enable_eplb=enable_eplb,
    )


def quantize_nvfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Choose the minimum-error E4M3 scale for each 16-value block using vLLM E2M1 rounding."""
    blocks = weight.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(-1)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    global_scale = amax.amax((1, 2)).clamp_min(1e-12) / (fp8_max * FLOAT4_E2M1_MAX)
    base = amax / FLOAT4_E2M1_MAX / global_scale[:, None, None]

    def candidate(multiplier: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale = (base * multiplier).clamp_max(fp8_max).to(torch.float8_e4m3fn)
        effective = (scale.float() * global_scale[:, None, None]).unsqueeze(-1)
        rounded = cast_to_fp4(blocks / effective.masked_fill(effective == 0, 1))
        error = (rounded * effective - blocks).square().sum(-1)
        return scale.view(torch.uint8), rounded, error

    best_scale, values, best_error = candidate(1.0)
    for factor in (0.9375, 0.875, 0.8125, 0.75, 1.0625, 1.25, 1.5):
        scale, rounded, error = candidate(factor)
        better = error < best_error
        best_scale = torch.where(better, scale, best_scale)
        values = torch.where(better[..., None], rounded, values)
        best_error = torch.minimum(best_error, error)
    values = values.flatten(-2)
    codes = torch.bucketize(values.abs(), kE2M1ToFloat_handle.val.to(weight.device), out_int32=True).byte()
    codes |= (values < 0).byte() << 3
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    return packed, best_scale.view(torch.float8_e4m3fn), global_scale


@cache
def _moe_layer(
    device: torch.device, stream_id: int, num_experts: int, top_k: int, intermediate: int, max_tokens: int
) -> MoELayer:
    """Share FlashInfer's per-bucket scratch across layers on the same stream."""
    from flashinfer import fused_moe as fi

    return fi.MoELayer(
        fi.MoEConfig(
            routing=fi.RoutingConfig(num_experts=num_experts, top_k=top_k),
            quant=fi.QuantConfig(fi.QuantFormat.NVFP4, fi.QuantFormat.BF16),
            experts=fi.ExpertConfig(intermediate_size=intermediate),
            backend=fi.BackendOptions((fi.CuTileNvfp4Bf16Config(),)),
            execution=fi.ExecutionConfig(enable_pdl=False, tune_max_num_tokens=max_tokens),
        ),
        device=device,
    )


@torch.library.custom_op("vllm_omni::flashinfer_cutile_moe", mutates_args=())
def _nvfp4_moe(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w1_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    max_tokens: int,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty_like(x)

    from flashinfer import fused_moe as fi

    stream = torch.accelerator.current_stream(x.device)
    layer = _moe_layer(x.device, stream.stream_id, w1.shape[0], ids.shape[1], w1.shape[1] // 2, max_tokens)
    view = dict(
        w1=w1,
        w1_scale=w1_scale,
        w1_global_scale=w1_global_scale,
        w2=w2,
        w2_scale=w2_scale,
        w2_global_scale=w2_global_scale,
    )
    return layer(fi.MoEActivationPack(x, None, ids, weights), fi.MoEWeightPack({"cutile_nvfp4": view}))


@_nvfp4_moe.register_fake
def _nvfp4_moe_fake(x: torch.Tensor, *args: object) -> torch.Tensor:
    return torch.empty_like(x)


class FlashInferNvfp4Experts(nn.Module):
    """Load fused [gate, up] weights directly in cuTile order with linear block scales."""

    def __init__(self, router: BaseRouter, hidden: int, intermediate: int, max_tokens: int) -> None:
        super().__init__()
        self.router = router
        self.max_tokens = max_tokens
        experts = router.global_num_experts
        if hidden % 64 or intermediate % 64:
            raise ValueError("FlashInfer cuTile NVFP4 requires latent and intermediate sizes divisible by 64.")
        for name, rows, cols in (("w1", 2 * intermediate, hidden), ("w2", hidden, intermediate)):
            for suffix, shape, dtype in (
                ("", (rows, cols // 2), torch.uint8),
                ("_scale", (rows, cols // 16), torch.float8_e4m3fn),
                ("_global_scale", (), torch.float32),
            ):
                self.register_parameter(
                    name + suffix, nn.Parameter(torch.empty(experts, *shape, dtype=dtype), requires_grad=False)
                )

        if self.w1.is_cuda:
            stream = torch.accelerator.current_stream(self.w1.device)
            _moe_layer(self.w1.device, stream.stream_id, experts, router.top_k, intermediate, max_tokens)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[str]:
        for projection, weight in weights:
            name = {"gate_up_proj": "w1", "down_proj": "w2"}[projection]
            names = (name, f"{name}_scale", f"{name}_global_scale")
            buffers = [self.get_parameter(key) for key in names]
            experts, rows, packed_cols = buffers[0].shape
            if weight.shape != (experts, rows, 2 * packed_cols):
                raise ValueError(f"Unexpected {projection} shape {weight.shape}")
            for start in range(0, experts, 32):
                chunk = slice(start, start + 32)
                quantized = quantize_nvfp4(weight[chunk].to(buffers[0].device))
                for dst, src in zip(buffers, quantized):
                    dst[chunk].copy_(src)
            yield from names

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        weights, ids = self.router.select_experts(hidden_states, router_logits, topk_indices_dtype=torch.int32)
        return _nvfp4_moe(
            hidden_states,
            ids,
            weights,
            self.w1,
            self.w1_scale,
            self.w1_global_scale,
            self.w2,
            self.w2_scale,
            self.w2_global_scale,
            self.max_tokens,
        )
