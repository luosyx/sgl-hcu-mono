#!/usr/bin/env python3
"""Compare DSpark greedy verify on a gfx938 using the same DAS argmax."""

import csv
import sys

import torch

from sgl_hcu_mono.deepseek_v41.gfx938.stages.dspark import accept_greedy
from sglang.kernels.ops.speculative.dspark.dspark_accept import accept_greedy_triton


def capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(30):
            fn()
    graph.replay()
    return graph


def measurements(rows, capped):
    width, vocab = 5, 129280
    generator = torch.Generator(device="cuda").manual_seed(17)
    logits = torch.randn(rows * width, vocab, device="cuda", generator=generator)
    candidates = torch.randint(vocab, (rows, width), device="cuda", generator=generator)
    caps = torch.full((rows,), 4, dtype=torch.int32, device="cuda") if capped else None
    args = dict(
        candidates=candidates, target_logits=logits, verify_num_draft_tokens=width,
        cutoff_verify_lens=caps, fused_argmax=True,
    )

    def original():
        return accept_greedy_triton(**args)

    def fused():
        return accept_greedy(accept_greedy_triton, **args)

    for expected, actual in zip(original(), fused()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    graphs = capture(original), capture(fused)
    for repeat in range(1, 6):
        raw = [None, None]
        for index in ((0, 1) if repeat % 2 else (1, 0)):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[index].replay()
            end.record()
            end.synchronize()
            raw[index] = start.elapsed_time(end) * 1000 / 30
        yield rows, width, int(capped), repeat, *raw


def main():
    from lightop import op
    from sgl_hcu_mono.common.device import is_gfx938

    if torch.cuda.device_count() != 1 or not is_gfx938(torch.device("cuda", 0)):
        raise SystemExit("select one gfx938 with HIP_VISIBLE_DEVICES")
    if not hasattr(op, "dsv41_greedy_verify"):
        raise SystemExit("the LightOP greedy verify operator is required")
    writer = csv.writer(sys.stdout)
    writer.writerow(("rows", "block_width", "cutoff", "repeat", "original_us", "candidate_us"))
    for rows in (1, 4, 16):
        for capped in (False, True):
            writer.writerows(measurements(rows, capped))


if __name__ == "__main__":
    main()
