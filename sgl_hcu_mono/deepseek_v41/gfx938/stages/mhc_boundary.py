"""Fuse the post-collective mHC reconstruction and next RMSNorm."""

import torch

from ....common.device import is_gfx938
from ....common.lightop import aligned_tensor, log_dispatch, native


def post_fusion(original, hc, y, residual, coefficients, next, mode=None):
    if (
        (mode is not None and not mode.is_decode()) or next is None or next.hc is None
        or not hc.cfg.pre_from_prev or hc.cfg.mult != 4
        or next.accepts_mxfp8 or not next.norm_fusable
        or next.hc.fn_packed is not None
    ):
        return original(hc, y, residual, coefficients, next, mode)

    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    pre, post, comb = coefficients
    norm = next.norm
    device = y.device
    op, _ = native()
    if not (
        is_gfx938(device) and not is_batch_invariant_mode_enabled()
        and hasattr(op, "dsv41_mhc_post_norm")
        and not norm.cast_x_before_out_mul and norm.variance_size_override is None
        and aligned_tensor(y, torch.bfloat16, 2, device)
        and 0 < y.shape[0] <= 48 and y.shape[1] == 5120
        and aligned_tensor(residual, torch.bfloat16, 3, device)
        and residual.shape == (y.shape[0], 4, 5120)
        and aligned_tensor(norm.weight, torch.bfloat16, 1, device)
        and norm.weight.shape == (5120,)
        and isinstance(pre, torch.Tensor) and aligned_tensor(pre, torch.float32, 2, device)
        and aligned_tensor(post, torch.float32, 2, device)
        and pre.shape == post.shape == (y.shape[0], 4)
        and aligned_tensor(comb, torch.float32, 3, device)
        and comb.shape == (y.shape[0], 4, 4)
    ):
        return original(hc, y, residual, coefficients, next, mode)

    from sglang.srt.models.deepseek_v4_mhc import HcNormed, HcState

    updated, normalized = op.dsv41_mhc_post_norm(
        y, residual, post, comb, pre, norm.weight, norm.variance_epsilon,
    )
    log_dispatch("K2", "dsv41_mhc_post_norm", device.index)
    return HcState(updated, pre, HcNormed(normalized))
