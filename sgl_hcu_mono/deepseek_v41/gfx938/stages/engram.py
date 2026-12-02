"""Overlap rank-local Engram host gathers with earlier decode layers."""

from contextvars import ContextVar
from typing import NamedTuple

import torch

from ....common.device import is_gfx938
from ....common.lightop import log_dispatch


class Lookup(NamedTuple):
    indices: torch.Tensor
    values: torch.Tensor
    ready: torch.cuda.Event


class Prefetch(NamedTuple):
    hasher: object
    layers: tuple
    stream: torch.cuda.Stream
    pending: dict


_active = ContextVar("sgl_hcu_mono_engram_prefetch", default=None)


def prepare(model):
    backbone = getattr(model, "model", None)
    hasher = getattr(backbone, "engram_hasher", None)
    if hasher is None or not is_gfx938(hasher.primes.device):
        return
    layers = []
    for i in range(backbone.start_layer, backbone.end_layer):
        engram = backbone.layers[i].engram
        if engram is not None and getattr(engram.embed.host_table, "layout", None) == "per_rank":
            layers.append((engram.layer_hash_index, engram.embed))
    if layers:
        stream = torch.cuda.Stream(device=hasher.primes.device)
        backbone._hcu_engram_prefetch = (hasher, tuple(layers), stream)


def model_forward(original, model, input_ids, positions, forward_batch, input_embeds,
                  pp_proxy_tensors=None):
    plan = getattr(model, "_hcu_engram_prefetch", None)
    args = (model, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors)
    if (
        plan is None or not forward_batch.forward_mode.is_decode()
        or not 0 < input_ids.numel() <= 4 or forward_batch.contains_mm_inputs()
    ):
        return original(*args)

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_cp_size != 1 or parallel.attn_dp_size != 1 or model.pp_group.world_size != 1:
        return original(*args)
    scope = Prefetch(*plan, {})
    token = _active.set(scope)
    try:
        return original(*args)
    finally:
        _active.reset(token)
        if scope.pending:
            # A bypassed Engram must still close the side-stream fork in a graph.
            torch.cuda.current_stream(input_ids.device).wait_stream(scope.stream)


def hash_forward(original, hasher, input_ids, forward_batch):
    hashes = original(hasher, input_ids, forward_batch)
    scope = _active.get()
    if scope is None or scope.hasher is not hasher or scope.pending or hashes.ndim != 3:
        return hashes
    scope.stream.wait_stream(torch.cuda.current_stream(hashes.device))
    hashes.record_stream(scope.stream)
    with torch.cuda.stream(scope.stream):
        for column, embed in scope.layers:
            indices = hashes[:, column]
            values = embed._owned_rows(indices)
            ready = torch.cuda.Event()
            ready.record(scope.stream)
            scope.pending[embed] = Lookup(indices, values, ready)
    return hashes


def lookup(original, embed, indices):
    scope = _active.get()
    pending = scope.pending.get(embed) if scope is not None else None
    if pending is None or (
        indices.data_ptr() != pending.indices.data_ptr()
        or indices.shape != pending.indices.shape
        or indices.stride() != pending.indices.stride()
    ):
        return original(embed, indices)

    stream = torch.cuda.current_stream(indices.device)
    stream.wait_event(pending.ready)
    values = pending.values
    values.record_stream(stream)
    del scope.pending[embed]
    log_dispatch("K1", "engram_prefetch", indices.device.index)
    # Keep TP collective ordering on DAS's original stream.
    return embed._reduce_owned_rows(values) if embed.tp_size > 1 else values
