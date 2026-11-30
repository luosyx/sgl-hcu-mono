"""LightOP capability and dispatch logging shared by the HCU stages."""

import logging
from functools import cache


logger = logging.getLogger(__name__)


@cache
def native():
    try:
        from lightop import attention, op
    except (ImportError, OSError) as exc:
        logger.warning("DeepSeek V4.1 LightOP unavailable: %s", exc)
        return None, 0
    return op, getattr(attention, "PAGED_MQA_LOGITS_FP4_ABI", 0)


@cache
def log_dispatch(stage, op, device_index):
    logger.info("sgl_hcu_mono deepseek_v41 gfx938 %s %s device=%s", stage, op, device_index)


def aligned_tensor(tensor, dtype, ndim, device):
    return (
        tensor.device == device
        and tensor.dtype == dtype
        and tensor.ndim == ndim
        and tensor.is_contiguous()
    )
