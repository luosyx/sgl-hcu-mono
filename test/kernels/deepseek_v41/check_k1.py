"""K1 V4 KV cache write, adapted from the upstream K1 byte comparison."""

import pytest
import torch

from sgl_hcu_mono.common.device import is_gfx938
from sgl_hcu_mono.deepseek_v41.gfx938.attention.front import k1_store
from deepseek_v41.widths import WIDTHS

requires_gfx938 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx938(torch.device("cuda", 0)),
    reason="needs gfx938",
)


@requires_gfx938
@pytest.mark.parametrize("rows", WIDTHS)
def test_compressed_kv_bytes(rows):
    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
        fake_quant_compressed_kv,
        rope_tail,
    )

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(11)
    kv = torch.randn(rows, 512, generator=generator, device=device).bfloat16()
    phases = torch.rand(rows, 32, generator=generator, device=device) * 6
    freqs = torch.polar(torch.ones_like(phases), phases)
    slots = torch.randperm(192, generator=generator, device=device)[:rows].int()
    page_size = 64
    cache = torch.full(
        (3, KVLayout.V4.page_bytes(page_size)), 255, dtype=torch.uint8, device=device
    )
    if rows > 1:
        slots[0] = -1
    assert k1_store(kv, cache, slots, page_size, freqs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert k1_store(kv, cache, slots, page_size, freqs)

    for _ in range(2):
        kv.normal_(generator=generator)
        cache.fill_(255)
        expected = cache.clone()
        rotated = fake_quant_compressed_kv(rope_tail(kv, freqs, 64))
        # The independent JIT writer takes valid positions only. Padding in
        # the fused compressed store must leave all other cache bytes intact.
        live = slots >= 0
        fused_store_cache(
            rotated[live], expected, slots[live], page_size=page_size, type="flashmla"
        )
        graph.replay()
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)


@requires_gfx938
@pytest.mark.parametrize("rows", WIDTHS)
def test_mhc_mix(rows):
    from types import SimpleNamespace

    from lightop import split_tf32_hc_weight
    from sglang.kernels.ops.layernorm.mhc import hc_split_sinkhorn

    from sgl_hcu_mono.deepseek_v41.gfx938.stages.hc import k1_mix_stats

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(11)
    hidden = torch.randn(rows, 4, 5120, generator=generator, device=device).bfloat16()
    weight = torch.randn(24, 20480, generator=generator, device=device) * 0.0005
    scale = torch.tensor([0.7, 1.1, 0.5], device=device)
    base = torch.randn(24, generator=generator, device=device)
    cfg = SimpleNamespace(mult=4, hidden=5120, sinkhorn_iters=20, rms_eps=1e-20, eps=1e-6)
    hc = SimpleNamespace(cfg=cfg, scale=scale, base=base, tf32_parts=split_tf32_hc_weight(weight))
    actual = k1_mix_stats(hc, hidden)
    assert actual is not None
    x = hidden.flatten(1).float()
    mix = torch.nn.functional.linear(x, weight) * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.rms_eps)
    expected = hc_split_sinkhorn(mix.unsqueeze(1), scale, base, 4, 20, cfg.eps)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want.squeeze(1), atol=1e-6, rtol=0)
