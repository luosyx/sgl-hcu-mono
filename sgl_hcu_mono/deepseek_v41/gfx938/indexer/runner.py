"""K2i dense and compact FP4 scoring."""

import torch

from ....common.device import is_gfx938
from ....common.lightop import aligned_tensor, log_dispatch, native


def k2i_score(q, cache, weights, lens, table, schedule, width, block_size, rows_per_request):
    """Score the dense 64-slot or sparse 8-slot FP4 index-K page table."""
    payload, scales = q
    if payload.ndim == 3:
        payload = payload.unsqueeze(1)
    if scales.ndim == 2:
        scales = scales.unsqueeze(1)
    device = payload.device
    if not (
        is_gfx938(device)
        and block_size in (8, 64)
        and rows_per_request > 0
        and (rows_per_request == 1 or block_size == 64)
        and payload.dtype in (torch.uint8, torch.int8)
        and aligned_tensor(payload, payload.dtype, 4, device)
        and payload.shape[1:] == (1, 32, 64)
        and 0 < payload.shape[0] <= 65535
        and aligned_tensor(scales, torch.int32, 3, device)
        and scales.shape == payload.shape[:-1]
        and cache.device == device
        and cache.dtype == torch.uint8
        and cache.ndim == 4
        and cache.shape[1:] == (64, 1, 68)
        and cache.stride(1) == 68
        and cache.stride(3) == 1
        and cache.stride(0) % 16 == 0
        and aligned_tensor(weights, torch.float32, 2, device)
        and weights.shape == (payload.shape[0], 32)
        and aligned_tensor(table, torch.int32, 2, device)
        and payload.shape[0] == lens.numel() == table.shape[0]
        and lens.device == device
        and lens.dtype in (torch.int32, torch.int64)
        and payload.shape[0] % rows_per_request == 0
        and 0 < width <= table.shape[1] * block_size
        and (
            schedule is None
            or (aligned_tensor(schedule, torch.int32, 2, device) and schedule.shape[1] == 2)
        )
    ):
        return None
    op, abi = native()
    if abi < (3 if rows_per_request > 1 else 2) or not hasattr(op, "paged_mqa_logits_fp4"):
        return None
    args = (rows_per_request,) if rows_per_request > 1 else ()
    logits = op.paged_mqa_logits_fp4(
        payload, scales, cache, weights, lens.reshape(-1).to(torch.int32).contiguous(),
        table, schedule, width, block_size, None, *args
    )
    log_dispatch("K2i", "paged_mqa_logits_fp4", device.index)
    return logits


def k2i_candidates(logits, lens, page_table, topk, page_size=64):
    """Return logical and physical candidate blocks and the compact row lengths."""
    from lightop import attention

    rows = logits.shape[0]
    physical = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    valid = torch.empty(rows, dtype=torch.int32, device=logits.device)
    op, _ = native()
    if hasattr(op, "dsv41_candidate_block_table_with_ids"):
        logical = torch.empty_like(physical)
        attention.dsv41_candidate_block_table(
            logits, lens, page_table, page_size, 8, physical, valid,
            out_logical_blocks=logical,
        )
    else:
        attention.dsv41_candidate_block_table(
            logits, lens, page_table, page_size, 8, physical, valid
        )
        _, logical = attention.dsv41_select_candidate_blocks(logits, lens, topk)
    return logical, physical, valid


def compact_topk(original, indexer, candidate_metadata, inputs, page_indices, raw_indices=None):
    """Select directly from the published eight-slot candidate blocks."""
    payload = inputs.q_fp4
    device = payload.device
    width = indexer.topk_blocks * indexer.block_size
    op, _ = native()
    if (
        candidate_metadata is not None
        and raw_indices is None
        and is_gfx938(device)
        and hasattr(op, "paged_mqa_topk_fp4")
        and indexer.block_size == 8 and 2048 <= width <= 65536
        and payload.dtype in (torch.int8, torch.uint8)
        and aligned_tensor(payload, payload.dtype, 4, device)
        and payload.shape[1:] == (1, 32, 64)
        and aligned_tensor(inputs.q_sf, torch.int32, 3, device)
        and inputs.q_sf.shape == payload.shape[:-1]
        and inputs.k_cache.dtype == torch.uint8 and inputs.k_cache.device == device
        and inputs.k_cache.ndim == 4 and inputs.k_cache.shape[1:] == (64, 1, 68)
        and inputs.k_cache.stride(1) == 68 and inputs.k_cache.stride(3) == 1
        and inputs.k_cache.stride(0) % 16 == 0
        and aligned_tensor(inputs.weights, torch.float32, 2, device)
        and inputs.weights.shape == (payload.shape[0], 32)
        and aligned_tensor(page_indices, torch.int32, 2, device)
        and page_indices.shape == (payload.shape[0], 512)
        and aligned_tensor(candidate_metadata.valid_lens, torch.int32, 1, device)
        and candidate_metadata.valid_lens.shape == (payload.shape[0],)
        and aligned_tensor(candidate_metadata.phys_blocks, torch.int32, 2, device)
        and candidate_metadata.phys_blocks.shape == (payload.shape[0], indexer.topk_blocks)
    ):
        op.paged_mqa_topk_fp4(
            payload, inputs.q_sf, inputs.k_cache, inputs.weights,
            candidate_metadata.valid_lens, candidate_metadata.phys_blocks,
            width, indexer.block_size, page_indices,
        )
        log_dispatch("K2i", "paged_mqa_topk_fp4", device.index)
        return None
    return original(indexer, candidate_metadata, inputs, page_indices, raw_indices)
