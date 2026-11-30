"""K1 and K2 mHC input mixing."""

from math import isfinite

import torch

from ....common.device import is_gfx938
from ....common.lightop import aligned_tensor, log_dispatch, native


def k1_mix_stats(hc, hidden):
    """Use the prepared HCU split-weight mHC projection and Sinkhorn."""
    cfg = hc.cfg
    device = hidden.device
    parts = hc.tf32_parts
    if not (
        is_gfx938(device)
        and cfg.mult == 4
        and cfg.hidden == 5120
        and aligned_tensor(hidden, torch.bfloat16, 3, device)
        and hidden.shape[1:] == (4, 5120)
        and 0 < hidden.shape[0] <= 48
        and parts is not None
        and len(parts) == 2
        and all(
            aligned_tensor(part, torch.float32, 2, device) and part.shape == (24, 20480)
            for part in parts
        )
        and aligned_tensor(hc.scale, torch.float32, 1, device)
        and hc.scale.shape == (3,)
        and aligned_tensor(hc.base, torch.float32, 1, device)
        and hc.base.shape == (24,)
        and cfg.sinkhorn_iters > 0
        and all(eps > 0 and isfinite(eps) for eps in (cfg.rms_eps, cfg.eps))
    ):
        return None
    op, _ = native()
    if not hasattr(op, "hc_mix_stats_sinkhorn_deepgemm"):
        return None
    result = op.hc_mix_stats_sinkhorn_deepgemm(
        hidden.flatten(1), parts, hc.scale, hc.base,
        cfg.sinkhorn_iters, cfg.rms_eps, cfg.eps, cfg.mult,
    )
    log_dispatch("K1", "hc_mix_stats_sinkhorn_deepgemm", device.index)
    return tuple(result)
