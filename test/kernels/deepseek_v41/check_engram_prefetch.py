"""The prefetched Engram gather sees fresh hashes in each decode graph replay."""

from types import SimpleNamespace

import pytest
import torch

from sgl_hcu_mono.common.device import is_gfx938
from sgl_hcu_mono.deepseek_v41.gfx938.stages import engram


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_replay_prefetches_each_layers_current_indices(monkeypatch):
    device = torch.device("cuda", 0)
    if not is_gfx938(device):
        pytest.skip("requires gfx938")
    from sglang.srt import runtime_context

    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(attn_cp_size=1, attn_dp_size=1),
    )

    class Embedding:
        tp_size = 2
        host_table = SimpleNamespace(layout="per_rank")

        def _owned_rows(self, indices):
            return (indices + 2).to(torch.bfloat16)

        def _reduce_owned_rows(self, values):
            return values + 3

    def lookup(embed, indices):
        return embed._reduce_owned_rows(embed._owned_rows(indices))

    hasher = SimpleNamespace(primes=torch.empty(1, device=device))
    layers = [SimpleNamespace(engram=SimpleNamespace(layer_hash_index=i, embed=Embedding())) for i in range(2)]
    model = SimpleNamespace(
        engram_hasher=hasher, layers=layers, start_layer=0, end_layer=2,
        pp_group=SimpleNamespace(world_size=1),
    )
    engram.prepare(SimpleNamespace(model=model))
    assert getattr(model, "_hcu_engram_prefetch", None) is not None
    ids = torch.arange(4, dtype=torch.int64, device=device)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True), contains_mm_inputs=lambda: False,
    )

    def hash_fn(_, tokens, __):
        return torch.stack((tokens[:, None], tokens[:, None] + 7), dim=1)

    def model_fn(model, tokens, positions, batch, embeddings, proxies):
        hashes = engram.hash_forward(hash_fn, model.engram_hasher, tokens, batch)
        return tuple(engram.lookup(lookup, layer.engram.embed, hashes[:, i]) for i, layer in enumerate(layers))

    def forward():
        return engram.model_forward(model_fn, model, ids, None, batch, None)

    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        values = forward()

    for _ in range(4):
        ids.add_(9)
        graph.replay()
        for i, value in enumerate(values):
            torch.testing.assert_close(value, (ids[:, None] + 5 + 7 * i).bfloat16(), rtol=0, atol=0)
