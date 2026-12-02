"""Greedy DSpark prefix, cutoff and bonus against DAS's own reference."""

import pytest
import torch

from sgl_hcu_mono.common.device import is_gfx938


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("width", [1, 5, 16])
@pytest.mark.parametrize("cap_dtype", [None, torch.int32, torch.int64])
def test_greedy_verify_graph(width, cap_dtype):
    from lightop import op

    if not is_gfx938(torch.device("cuda", 0)) or not hasattr(op, "dsv41_greedy_verify"):
        pytest.skip("requires the gfx938 DSpark verify candidate")
    from sglang.kernels.ops.speculative.dspark.dspark_accept import accept_greedy_triton

    rows, vocab = 4, 37
    prediction = torch.arange(rows * width, device="cuda").reshape(rows, width) % vocab
    candidates = torch.zeros_like(prediction)
    candidates[:, 1:].copy_(prediction[:, :-1])
    cutoff = None if cap_dtype is None else torch.full((rows,), width, device="cuda", dtype=cap_dtype)
    graph = torch.cuda.CUDAGraph()
    op.dsv41_greedy_verify(candidates, prediction, cutoff)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        result = op.dsv41_greedy_verify(candidates, prediction, cutoff)

    logits = torch.full((rows * width, vocab), -1.0, device="cuda")
    logits.scatter_(1, prediction.view(-1, 1), 1.0)
    for offset in (0, 1, width - 1) if width > 1 else (0,):
        candidates[:, 1:].copy_(prediction[:, :-1])
        if offset > 0:
            candidates[1, offset] = (candidates[1, offset] + 1) % vocab
        if cutoff is not None:
            cutoff[2] = max(1, width - offset)
        graph.replay()
        expected = accept_greedy_triton(
            candidates=candidates, target_logits=logits, verify_num_draft_tokens=width,
            cutoff_verify_lens=cutoff,
        )
        for actual, reference in zip(result, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
