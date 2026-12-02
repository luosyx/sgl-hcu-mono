"""Check the two BF16 rounding boundaries in the fused mHC post and next norm."""

import pytest
import torch

from sgl_hcu_mono.common.device import is_gfx938
from sgl_hcu_mono.deepseek_v41.glue import dispatch


def test_post_moe_uses_registry_decode_scope(monkeypatch):
    monkeypatch.setattr(dispatch, "post_fusion", lambda *_: "fused")
    original = lambda *_: "stock"
    inputs = (original, None, None, None, None, None)
    monkeypatch.delenv("SGLANG_HCU_MONO_DSV41", raising=False)
    assert dispatch.layer_boundary(*inputs) == "stock"
    assert dispatch.run_with_stage_hooks(dispatch.layer_boundary, True, *inputs) == "fused"

    monkeypatch.setenv("SGLANG_HCU_MONO_DSV41", "1")
    assert dispatch.run_with_stage_hooks(dispatch.layer_boundary, True, *inputs) == "stock"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("rows", [1, 4, 13, 48])
def test_dsv41_mhc_post_norm_graph(rows):
    from lightop import op

    if not is_gfx938(torch.device("cuda", 0)) or not hasattr(op, "dsv41_mhc_post_norm"):
        pytest.skip("requires the gfx938 mHC candidate")
    generator = torch.Generator(device="cuda").manual_seed(91)

    def randn(*shape, dtype=torch.float32):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    x = randn(rows, 5120, dtype=torch.bfloat16)
    residual = randn(rows, 4, 5120, dtype=torch.bfloat16)
    post, comb, pre = randn(rows, 4), randn(rows, 4, 4), randn(rows, 4)
    weight = randn(5120, dtype=torch.bfloat16)
    eps = 1e-6

    def fused():
        return op.dsv41_mhc_post_norm(x, residual, post, comb, pre, weight, eps)

    fused()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        updated, normalized = fused()

    for _ in range(3):
        x.normal_(generator=generator)
        graph.replay()
        updated_ref = (
            torch.einsum("bji,bjh->bih", comb, residual.float())
            + post.unsqueeze(-1) * x[:, None].float()
        ).bfloat16()
        combined = (pre[:, :, None] * updated_ref.float()).sum(dim=1).bfloat16().float()
        expected = (combined * torch.rsqrt(combined.square().mean(-1, keepdim=True) + eps) * weight.float()).bfloat16()
        torch.testing.assert_close(updated, updated_ref, rtol=0.008, atol=2e-5)
        torch.testing.assert_close(normalized, expected, rtol=0.016, atol=2e-5)
