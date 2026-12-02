import sys
from types import SimpleNamespace

import pytest
import torch

from sgl_hcu_mono.deepseek_v41 import ep_quant


def test_ep8_down_projection_keeps_tp8_scale_groups(monkeypatch):
    runtime = pytest.importorskip("sglang.srt.runtime_context")
    parallel = SimpleNamespace(tp_size=8, moe_ep_size=8, moe_tp_size=1)
    monkeypatch.setattr(runtime, "get_parallel", lambda: parallel)
    monkeypatch.setattr(ep_quant, "is_gfx938", lambda device: True)

    def quantize(activation, *, use_per_token_if_dynamic):
        assert activation.shape == (16, 288)
        assert use_per_token_if_dynamic
        return activation.to(torch.float8_e4m3fn), activation.new_empty((16, 1), dtype=torch.float32)

    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.quantization.fp8_kernel",
        SimpleNamespace(scaled_fp8_quant=quantize),
    )

    def gemm(A, B, bias, A_scale, B_scale, B_zp, top_k, config,
             use_fp8_w8a8, per_channel_quant, block_shape=None):
        return A, A_scale, B_scale, config, per_channel_quant, block_shape

    activation = torch.empty((2, 2304), dtype=torch.bfloat16, device="meta")
    weights = torch.empty((48, 5120, 2304), dtype=torch.float8_e4m3fn, device="meta")
    scales = torch.empty((48, 5120), dtype=torch.float32, device="meta")
    config = {"BLOCK_SIZE_K": 128}

    def invoke():
        return ep_quant._down_projection(
            gemm, activation, weights, None, None, scales, None, 1, config, True, True
        )

    quantized, a_scale, b_scale, new_config, per_channel, block_shape = invoke()
    assert quantized.shape == activation.shape and quantized.dtype == torch.float8_e4m3fn
    assert a_scale.shape == (2, 8)
    assert b_scale.shape == (48, 5120, 8) and b_scale.stride(-1) == 0
    assert new_config == {"BLOCK_SIZE_K": 32} and config == {"BLOCK_SIZE_K": 128}
    assert not per_channel and block_shape == [1, 288]

    parallel.moe_ep_size = 1
    original, a_scale, b_scale, original_config, per_channel, block_shape = invoke()
    assert original is activation and b_scale is scales and original_config is config
    assert per_channel and a_scale is None and block_shape is None
