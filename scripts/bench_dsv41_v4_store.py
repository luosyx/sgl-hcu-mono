#!/usr/bin/env python3
"""Compare the stock and fused V4 compressed KV writers on one gfx938."""

import argparse
import csv
from pathlib import Path
from statistics import median


def measure(rows, iterations, repeats):
    import torch

    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4

    from sgl_hcu_mono.deepseek_v41.gfx938.attention.front import k1_store

    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(11)
    latent = torch.randn(rows, 512, device=device, dtype=torch.bfloat16, generator=gen)
    phases = torch.rand(rows, 32, device=device, generator=gen) * 6
    freqs = torch.polar(torch.ones_like(phases), phases)
    slots = torch.randperm(192, device=device, generator=gen)[:rows].int()
    page_size = 64
    shape = (3, KVLayout.V4.page_bytes(page_size))
    stock = torch.full(shape, 255, dtype=torch.uint8, device=device)
    candidate = torch.full_like(stock, 255)
    updates_per_graph = min(32, iterations)
    replays = (iterations + updates_per_graph - 1) // updates_per_graph

    def reference():
        rotated = _rope_fq4(latent, freqs, 64, compressed_kv=True)
        fused_store_cache(rotated, stock, slots, page_size=page_size, type="flashmla")

    def fused():
        if not k1_store(latent, candidate, slots, page_size, freqs):
            raise RuntimeError("LightOP V4 store did not accept benchmark inputs")

    def capture(step):
        step()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(updates_per_graph):
                step()
        return graph

    def time_replay(graph):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / (replays * updates_per_graph)

    stock_graph, fused_graph = capture(reference), capture(fused)
    stock_samples, fused_samples = [], []
    for repeat in range(repeats):
        latent.normal_(generator=gen)
        stock.fill_(255)
        candidate.fill_(255)
        stock_graph.replay()
        fused_graph.replay()
        torch.testing.assert_close(stock, candidate, rtol=0, atol=0)
        pair = ((stock_graph, stock_samples), (fused_graph, fused_samples))
        for graph, samples in (reversed(pair) if repeat % 2 else pair):
            samples.append(time_replay(graph))
    return stock_samples, fused_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 48])
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.iterations, args.repeats, *args.rows) < 1 or max(args.rows) > 48:
        parser.error("positive iterations and repeats and rows from 1 to 48 are required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rows", "repeat", "stock_us", "fused_us", "gain_pct", "byte_exact"))
        for rows in args.rows:
            stock, fused = measure(rows, args.iterations, args.repeats)
            for repeat, (before, after) in enumerate(zip(stock, fused), 1):
                writer.writerow((rows, repeat, before, after, (1 - after / before) * 100, True))
            stream.flush()
            print(f"rows={rows} stock={median(stock):.2f} us fused={median(fused):.2f} us byte_exact=True", flush=True)


if __name__ == "__main__":
    main()
