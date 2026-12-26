# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check Hopper Zonos3 expert routing, weight layout and graph replay."""

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import dequantize_to_dtype
from vllm.platforms import current_platform

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.haru.router import BiasedLogitsTopKRouter
from vllm_omni.quantization.flashinfer_moe import FlashInferNvfp4Experts
from vllm_omni.transformers_utils.configs.zonos3_small import Zonos3SmallConfig

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "H100"}, num_cards=1)]


@pytest.mark.skipif(not current_platform.is_device_capability(90), reason="Hopper cuTile W4A16")
@torch.inference_mode()
def test_nvfp4_experts_graph_replay() -> None:
    from flashinfer.cutile import is_cuda_tile_available

    if not is_cuda_tile_available():
        pytest.skip("requires an SM90-capable tileiras")
    # Keep the real projection widths but use fewer experts for the dense reference.
    config = Zonos3SmallConfig(num_experts=8, num_experts_per_tok=2)
    e, h, i = config.num_experts, config.moe_latent_size, config.moe_intermediate_size
    owner = torch.nn.Module()
    owner.register_buffer("expert_bias", torch.linspace(-1, 1, e, device="cuda"))
    router = BiasedLogitsTopKRouter(config.num_experts_per_tok, e, owner)
    experts = FlashInferNvfp4Experts(router, h, i, max_tokens=128).to("cuda")
    generator = torch.Generator(device="cuda").manual_seed(17)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, device="cuda", dtype=torch.bfloat16)

    loaded = set(
        experts.load_weights([("down_proj", randn(e, h, i) / i**0.5), ("gate_up_proj", randn(e, 2 * i, h) / h**0.5)])
    )
    assert loaded == set(dict(experts.named_parameters()))
    w1 = dequantize_to_dtype(experts.w1, experts.w1_scale, experts.w1_global_scale, torch.bfloat16, swizzle=False)
    w2 = dequantize_to_dtype(experts.w2, experts.w2_scale, experts.w2_global_scale, torch.bfloat16, swizzle=False)
    compiled = torch.compile(experts, backend="eager", fullgraph=True, dynamic=True)
    for n in (1, 16, 128):
        x = randn(n, h)
        logits = randn(n, e).float()
        torch.testing.assert_close(compiled(x, logits), experts(x, logits), rtol=0, atol=0)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            experts(x, logits)
            with torch.cuda.graph(graph, stream=stream):
                out = experts(x, logits)
        torch.cuda.current_stream().wait_stream(stream)
        x.copy_(randn(n, h))
        logits.copy_(torch.randn(n, e, generator=generator, device="cuda"))
        valid = max(n - 1, 1)
        x[valid:] = logits[valid:] = float("nan")
        graph.replay()

        ids = (logits[:valid] + owner.expert_bias).topk(config.num_experts_per_tok).indices
        weights = logits[:valid].gather(1, ids).softmax(-1)
        gate, up = (x[:valid] @ w1.mT).chunk(2, dim=-1)
        all_outputs = (F.silu(gate.float()) * up.float()).bfloat16() @ w2.mT
        selected = all_outputs[ids, torch.arange(valid, device="cuda")[:, None]]
        expected = (selected.float() * weights[..., None]).sum(1)
        torch.testing.assert_close(out[:valid].float(), expected, atol=0.02, rtol=0.03)
