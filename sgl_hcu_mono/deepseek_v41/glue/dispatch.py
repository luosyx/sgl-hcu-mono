from contextvars import ContextVar

from ... import legacy_enabled
from ..gfx938.attention.front import k1_store
from ..gfx938.indexer.runner import compact_topk, k2i_score
from ..gfx938.stages.hc import k1_mix_stats
from ..gfx938.stages.mhc_boundary import post_fusion
from ..gfx938.stages.router import k2_route


_model_active = ContextVar("sgl_hcu_mono_dsv41_model", default=False)


def run_with_stage_hooks(forward, active, *args, **kwargs):
    token = _model_active.set(active)
    try:
        return forward(*args, **kwargs)
    finally:
        _model_active.reset(token)


def target_forward(original, model, *args, **kwargs):
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    forward_batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
    mode = getattr(forward_batch, "forward_mode", None)
    active = (
        model_type == "deepseek_v41"
        and mode is not None
        and (mode.is_decode() or mode.is_target_verify())
        and not getattr(model, "encoder_only", False)
    )
    return run_with_stage_hooks(original, active, model, *args, **kwargs)


def store_cache(original, input, cache, indices, *, page_size, type, layout="v4", freqs_cis=None):
    if (
        _model_active.get()
        and getattr(layout, "value", layout) == "v4"
        and type == "flashmla"
        and freqs_cis is not None
        and k1_store(input, cache, indices, page_size, freqs_cis)
    ):
        return None
    return original(
        input, cache, indices, page_size=page_size, type=type, layout=layout,
        freqs_cis=freqs_cis,
    )


def paged_score(original, q, k_cache, weights, context_lens, block_table, schedule,
                max_context_len, table_block_size, rows_per_request=1):
    args = (
        q, k_cache, weights, context_lens, block_table, schedule, max_context_len,
        table_block_size, rows_per_request,
    )
    if _model_active.get():
        result = k2i_score(*args)
        if result is not None:
            return result
    return original(*args)


def paged_selection(original, indexer, candidate_metadata, inputs, page_indices, raw_indices=None):
    args = (indexer, candidate_metadata, inputs, page_indices, raw_indices)
    if _model_active.get():
        return compact_topk(original, *args)
    return original(*args)


def layer_boundary(original, hc, y, residual, coefficients, next, mode=None):
    # DAS omits mode after MoE. The registry still guarantees ordinary decode.
    # The legacy hook also covers verify, so require its explicit mode.
    if _model_active.get() and (mode is not None or not legacy_enabled()):
        return post_fusion(original, hc, y, residual, coefficients, next, mode)
    return original(hc, y, residual, coefficients, next, mode)


def biased_topk(original, hidden_states, gating_output, correction_bias, topk,
                renormalize, scoring_func="sqrtsoftplus", num_fused_shared_experts=0,
                routed_scaling_factor=None, num_token_non_padded=None,
                expert_location_dispatch_info=None,
                apply_routed_scaling_factor_on_output=False, sqrtsoftplus_log1p=False):
    if (
        _model_active.get()
        and sqrtsoftplus_log1p
        and scoring_func == "sqrtsoftplus"
        and num_fused_shared_experts == 0
        and hidden_states.shape[0] == gating_output.shape[0]
        and expert_location_dispatch_info is None
    ):
        result = k2_route(
            gating_output, correction_bias, topk, renormalize, routed_scaling_factor,
            apply_routed_scaling_factor_on_output,
        )
        if result is not None:
            return result
    return original(
        hidden_states, gating_output, correction_bias, topk, renormalize,
        scoring_func, num_fused_shared_experts, routed_scaling_factor,
        num_token_non_padded, expert_location_dispatch_info,
        apply_routed_scaling_factor_on_output, sqrtsoftplus_log1p,
    )


def mix_stats(original, hc, x):
    if _model_active.get():
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        if not is_batch_invariant_mode_enabled():
            result = k1_mix_stats(hc, x)
            if result is not None:
                return result
    return original(hc, x)
