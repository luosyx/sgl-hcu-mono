"""Keep the TP8 FP8 activation scale groups in the EP8 down projection."""

from functools import cache
from inspect import signature
import logging

import torch

from ..common.device import is_gfx938


logger = logging.getLogger(__name__)
TP8_GROUPS = 8
TP8_GROUP_WIDTH = 288
EP8_WIDTH = TP8_GROUPS * TP8_GROUP_WIDTH
HIDDEN_WIDTH = 5120
LOCAL_EXPERTS = 48


@cache
def _log_dispatch(device):
    logger.info("sgl_hcu_mono EP8 GEMM2 uses 8 x 288 FP8 activation scales on %s", device)


@cache
def _kernel_signature(original):
    return signature(original)


def _down_projection(original, *args, **kwargs):
    from sglang.srt.runtime_context import get_parallel

    call = _kernel_signature(original).bind(*args, **kwargs)
    v = call.arguments
    activation, weights, scales = v["A"], v["B"], v["B_scale"]
    if not (
        v["use_fp8_w8a8"]
        and v["per_channel_quant"]
        and v.get("filter_expert", True)
        and v["top_k"] == 1
        and v["A_scale"] is None
        and v["bias"] is None
        and v["B_zp"] is None
        and v.get("block_shape") is None
        and not any(v.get(flag) for flag in ("a_use_tma", "b_use_tma", "c_sorted"))
        and activation.ndim == 2
        and activation.shape[0] > 0
        and activation.shape[-1] == EP8_WIDTH
        and activation.dtype == torch.bfloat16
        and activation.is_contiguous()
        and weights.shape == (LOCAL_EXPERTS, HIDDEN_WIDTH, EP8_WIDTH)
        and weights.dtype == torch.float8_e4m3fn
        and scales is not None
        and scales.shape in ((LOCAL_EXPERTS, HIDDEN_WIDTH), (LOCAL_EXPERTS, HIDDEN_WIDTH, 1))
        and scales.dtype == torch.float32
        and weights.device == scales.device == activation.device
        and is_gfx938(activation.device)
    ):
        return original(*args, **kwargs)

    parallel = get_parallel()
    if parallel.tp_size != 8 or parallel.moe_ep_size != 8 or parallel.moe_tp_size != 1:
        return original(*args, **kwargs)

    from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

    # Quantize the same contiguous 288-column chunks as the eight TP ranks.
    # In grouped GEMM, block K=32 keeps every tile inside one scale group.
    quantized, group_scales = scaled_fp8_quant(
        activation.view(-1, TP8_GROUP_WIDTH), use_per_token_if_dynamic=True
    )
    v["A"] = quantized.view_as(activation)
    v["A_scale"] = group_scales.view(-1, TP8_GROUPS)
    v["B_scale"] = scales.reshape(LOCAL_EXPERTS, HIDDEN_WIDTH, 1).expand(-1, -1, TP8_GROUPS)
    v["block_shape"] = [1, TP8_GROUP_WIDTH]
    v["per_channel_quant"] = False
    v["config"] = {**v["config"], "BLOCK_SIZE_K": 32}
    _log_dispatch(activation.device)
    return original(*call.args, **call.kwargs)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.kernels.ops.moe.fused_moe_triton_kernels.invoke_fused_moe_kernel",
        _down_projection,
        HookType.AROUND,
    )
