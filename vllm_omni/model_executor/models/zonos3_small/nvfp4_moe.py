# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FlashInfer cuTile NVFP4 weight-only experts for Zonos3 on Hopper."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm_omni.model_executor.models.haru.router import BiasedLogitsTopKRouter
from vllm_omni.model_executor.models.zonos3_small.nvfp4 import GROUP_SIZE, quantize_nvfp4
from vllm_omni.transformers_utils.configs.zonos3_small import Zonos3SmallConfig

if TYPE_CHECKING:
    from flashinfer.fused_moe import MoELayer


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


@torch.library.custom_op("vllm_omni::zonos3_nvfp4_moe", mutates_args=())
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
    # SM90 cuTile consumes linear scales and [gate, up] rows, exactly the
    # checkpoint order. prepare_weights would swap these already ordered halves.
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
    """Match the vLLM MoE runner's fused-checkpoint loader and forward interface."""

    def __init__(self, config: Zonos3SmallConfig, router: BiasedLogitsTopKRouter, max_tokens: int) -> None:
        super().__init__()
        self.router = router
        self.max_tokens = max_tokens
        experts, hidden, intermediate = config.num_experts, config.moe_latent_size, config.moe_intermediate_size
        if hidden % 64 or intermediate % 64:
            raise ValueError("FlashInfer cuTile NVFP4 requires latent and intermediate sizes divisible by 64.")
        for name, rows, cols in (("w1", 2 * intermediate, hidden), ("w2", hidden, intermediate)):
            self.register_parameter(
                name, nn.Parameter(torch.empty(experts, rows, cols // 2, dtype=torch.uint8), requires_grad=False)
            )
            self.register_parameter(
                f"{name}_scale",
                nn.Parameter(
                    torch.empty(experts, rows, cols // GROUP_SIZE, dtype=torch.float8_e4m3fn), requires_grad=False
                ),
            )
            self.register_parameter(
                f"{name}_global_scale", nn.Parameter(torch.empty(experts, dtype=torch.float32), requires_grad=False)
            )

        # Validate the cuTile toolchain before quantizing the whole checkpoint.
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
                raise ValueError(f"Unexpected Zonos3 {projection} shape {weight.shape}")
            # Bound the FP32 scale search scratch to a fraction of a layer.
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
