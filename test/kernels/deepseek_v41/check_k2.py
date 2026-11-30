"""K2 routing on TP2/TP4 ranks with graph-safe production RCCL collectives."""

import os

import torch
import torch.distributed as dist

from sgl_hcu_mono.common.device import is_gfx938
from sgl_hcu_mono.deepseek_v41.gfx938.stages.router import k2_route
from deepseek_v41.widths import WIDTHS

from deepseek_v41.check_ffn import _reference


def main():
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    assert is_gfx938(device)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        assert dist.get_world_size() in (2, 4)
        generator = torch.Generator(device=device).manual_seed(91)
        bias = torch.randn(384, generator=generator, device=device)
        for rows in WIDTHS:
            partial = torch.empty(rows, 384, device=device)
            logits = torch.empty_like(partial)

            def step():
                logits.copy_(partial)
                dist.all_reduce(logits)
                return k2_route(logits, bias, 6, True, 1.5, True)

            partial.normal_(generator=generator)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                assert step() is not None
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                weights, ids = step()

            for _ in range(4):
                partial.normal_(generator=generator)
                graph.replay()
                expected_weights, expected_ids = _reference(
                    partial * dist.get_world_size(), bias
                )
                torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
                torch.testing.assert_close(weights, expected_weights, rtol=1e-5, atol=2e-6)
            del weights, ids
            graph.reset()
        if rank == 0:
            print(f"K2 TP{dist.get_world_size()}: all {len(WIDTHS)} widths passed")
    finally:
        torch.cuda.synchronize()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
