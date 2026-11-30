"""Greedy subset of the AMD DSpark Markov stage against BF16 SGLang arithmetic."""

import pytest
import torch

from sgl_hcu_mono.common.device import is_gfx938

requires_gfx938 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx938(torch.device("cuda", 0)),
    reason="needs gfx938",
)


@requires_gfx938
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_markov_greedy(rows):
    from lightop.sampling import markov_gemv_add_argmax

    generator = torch.Generator(device="cuda").manual_seed(7)
    # Whole-vocabulary local arithmetic. Cross-rank sampling remains in SGLang.
    weight = torch.randint(-2, 3, (129280, 256), generator=generator, device="cuda").bfloat16()
    latent = torch.randint(-4, 5, (rows, 256), generator=generator, device="cuda").bfloat16()
    base = torch.randn(rows, 5, 129280, generator=generator, device="cuda")[:, 2]
    markov_gemv_add_argmax(latent, weight, base)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits, tokens = markov_gemv_add_argmax(latent, weight, base)

    for _ in range(20):
        base.normal_(generator=generator)
        graph.replay()
        expected = torch.nn.functional.linear(latent, weight) + base
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        torch.testing.assert_close(tokens, expected.argmax(-1), rtol=0, atol=0)
