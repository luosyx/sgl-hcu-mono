"""K1 compressed RoPE and paged KV storage."""

import torch

from ....common.device import is_gfx938
from ....common.lightop import aligned_tensor, log_dispatch, native


def k1_store(kv, cache, slots, page_size, freqs):
    """Write compressed V4.1 KV to the paged V4 layout."""
    device = kv.device
    if not (
        is_gfx938(device)
        and aligned_tensor(kv, torch.bfloat16, 2, device)
        and kv.shape[1] == 512
        and 0 < kv.shape[0]
        and aligned_tensor(cache, torch.uint8, 2, device)
        and page_size > 0
        and page_size & (page_size - 1) == 0
        and cache.shape[1] == ((page_size * 584 + 575) // 576) * 576
        and slots.dtype in (torch.int32, torch.int64)
        and aligned_tensor(slots, slots.dtype, 1, device)
        and slots.numel() == kv.shape[0]
        and aligned_tensor(freqs, freqs.dtype, 2, device)
        and freqs.shape
        == (kv.shape[0], {torch.complex64: 32, torch.float32: 64}.get(freqs.dtype))
    ):
        return False
    op, _ = native()
    if not hasattr(op, "dsv41_rope_fake_quant_store"):
        return False
    if freqs.is_complex():
        freqs = torch.view_as_real(freqs).flatten(-2)
    op.dsv41_rope_fake_quant_store(kv, freqs, cache, slots, page_size)
    log_dispatch("K1", "dsv41_rope_fake_quant_store", device.index)
    return True
