"""K2 routed-expert scoring."""

from math import isfinite

import torch

from ....common.device import is_gfx938
from ....common.lightop import aligned_tensor, log_dispatch, native


def k2_route(logits, bias, topk, renormalize, factor, apply_scale):
    """Use the V4.1 sqrt(softplus) router for ordinary routed experts."""
    device = logits.device
    if not (
        is_gfx938(device)
        and aligned_tensor(logits, torch.float32, 2, device)
        and logits.shape[0] > 0
        and logits.shape[1] == 384
        and bias is not None
        and aligned_tensor(bias, torch.float32, 1, device)
        and bias.shape == (384,)
        and topk == 6
        and factor is not None
        and factor > 0
        and isfinite(factor)
    ):
        return None
    op, _ = native()
    if not hasattr(op, "moe_fused_gate_sqrtsoftplus_v41_hcu"):
        return None
    weights, ids = op.moe_fused_gate_sqrtsoftplus_v41_hcu(
        logits, bias, topk, 0, renormalize, factor, bool(apply_scale)
    )
    log_dispatch("K2", "moe_fused_gate_sqrtsoftplus_v41_hcu", device.index)
    return weights, ids
