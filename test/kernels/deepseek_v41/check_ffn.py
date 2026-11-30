"""FFN routing arithmetic and graph replay at community K2/FFN widths."""

import pytest
import torch

from sgl_hcu_mono.common.device import is_gfx938
from sgl_hcu_mono.deepseek_v41.gfx938.stages.router import k2_route
from deepseek_v41.widths import WIDTHS

requires_gfx938 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx938(torch.device("cuda", 0)),
    reason="needs gfx938",
)


def _reference(logits, bias):
    scores = torch.nn.functional.softplus(logits).sqrt()
    ids = (scores + bias).topk(6, dim=-1).indices
    weights = scores.gather(-1, ids)
    return weights / weights.sum(-1, keepdim=True) * 1.5, ids.int()


@requires_gfx938
@pytest.mark.parametrize("rows", WIDTHS)
def test_router(rows):
    generator = torch.Generator(device="cuda").manual_seed(11)
    logits = torch.randn(rows, 384, generator=generator, device="cuda")
    bias = torch.randn(384, generator=generator, device="cuda")

    def run():
        return k2_route(logits, bias, 6, True, 1.5, True)

    assert run() is not None
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = run()

    for _ in range(3):
        logits.normal_(generator=generator)
        graph.replay()
        expected_weights, expected_ids = _reference(logits, bias)
        torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=1e-5, atol=2e-6)
