"""Dispatch into the HCU SGLang runtime's comparable stage boundaries."""

import logging
import os
from functools import cache
from importlib import import_module
from inspect import signature

from .gfx938.stages import dspark, engram
from .glue import dispatch


logger = logging.getLogger(__name__)
# Community test limits at 48 rows, from sgl-amd-mono 48b650ef.
MAX_TEST_ROWS = 48
QUICK_WIDTHS = (1, 2, 5, 6, 7, 11, 12, 13, 24, 47, 48)
K2I_LOGITS_REL = 1e-5

_TARGET = (
    "sglang.srt.models.deepseek_v4",
    "DeepseekV4ForCausalLM.forward",
    dispatch.target_forward,
    ("self", "input_ids", "positions", "forward_batch", "input_embeds", "pp_proxy_tensors"),
)
_STAGES = (
    (
        "sglang.srt.models.deepseek_v4_mhc",
        "_mix_stats_impl",
        dispatch.mix_stats,
        ("hc", "x"),
    ),
    (
        "sglang.kernels.ops.attention.dsv4.attn",
        "fused_store_cache",
        dispatch.store_cache,
        ("input", "cache", "indices", "page_size", "type", "layout", "freqs_cis"),
    ),
    (
        "sglang.kernels.ops.attention.dsv4.lightop_indexer",
        "paged_mqa_logits_fp4",
        dispatch.paged_score,
        ("q", "k_cache", "weights", "context_lens", "block_table", "schedule",
         "max_context_len", "table_block_size", "rows_per_request"),
    ),
    (
        "sglang.srt.layers.moe.topk",
        "biased_topk_lightop_impl",
        dispatch.biased_topk,
        ("hidden_states", "gating_output", "correction_bias", "topk", "renormalize",
         "scoring_func", "num_fused_shared_experts", "routed_scaling_factor",
         "num_token_non_padded", "expert_location_dispatch_info",
         "apply_routed_scaling_factor_on_output", "sqrtsoftplus_log1p"),
    ),
)

_COMPACT_TOPK = (
    "sglang.srt.layers.attention.dsv4.candidate_indexer_lightop",
    "LightopCandidateIndexer.select_decode",
    dispatch.paged_selection,
    ("self", "candidate_metadata", "inputs", "page_indices", "raw_indices"),
)

_MHC_POST_NORM = (
    "sglang.srt.models.deepseek_v4_mhc", "_post_fusion", dispatch.layer_boundary,
    ("hc", "y", "residual", "coefficients", "next", "mode"),
)

_DSPARK_GREEDY_VERIFY = (
    "sglang.kernels.ops.speculative.dspark.dspark_accept", "accept_greedy_triton",
    dspark.accept_greedy,
    ("candidates", "target_logits", "verify_num_draft_tokens", "cutoff_verify_lens", "fused_argmax"),
)

_DSPARK_GREEDY_MARKOV = (
    "sglang.srt.speculative.dspark_components.dspark_draft", "_draft_step", dspark.draft_step,
    ("markov_head", "prev_tokens", "base_logits", "hidden_states", "state", "temperatures",
     "noise", "step", "logits_out"),
)

_ENGRAM_PREFETCH = (
    (
        "sglang.srt.models.deepseek_v4", "DeepseekV4Model.forward", engram.model_forward,
        ("self", "input_ids", "positions", "forward_batch", "input_embeds", "pp_proxy_tensors"),
    ),
    (
        "sglang.srt.layers.engram", "EngramHasher.forward", engram.hash_forward,
        ("self", "input_ids", "forward_batch"),
    ),
    ("sglang.srt.layers.engram", "EngramEmbedding._lookup", engram.lookup, ("self", "indices")),
)


def _compatible(module, path, expected):
    try:
        target = import_module(module)
        for attr in path.split("."):
            target = getattr(target, attr)
        return tuple(signature(target).parameters) == expected
    except (ImportError, AttributeError, OSError, ValueError, TypeError) as exc:
        logger.info("DeepSeek V4.1 hook unavailable for %s.%s: %s", module, path, exc)
        return False


def _available_stage_hooks():
    available = []
    skip_mix_stats = os.environ.get("SGLANG_HCU_DSV41_SKIP_MIX_STATS") == "1"
    stages = _STAGES
    if os.environ.get("SGLANG_HCU_DSV41_COMPACT_TOPK") == "1":
        stages = (*stages, _COMPACT_TOPK)
    if os.environ.get("SGLANG_HCU_DSV41_MHC_POST_NORM") == "1":
        stages = (*stages, _MHC_POST_NORM)
    if os.environ.get("SGLANG_HCU_DSV41_DSPARK_GREEDY_VERIFY") == "1":
        stages = (*stages, _DSPARK_GREEDY_VERIFY)
    if os.environ.get("SGLANG_HCU_DSV41_DSPARK_GREEDY_MARKOV") == "1":
        stages = (*stages, _DSPARK_GREEDY_MARKOV)
    if os.environ.get("SGLANG_HCU_DSV41_ENGRAM_PREFETCH") == "1" and all(
        _compatible(module, path, params) for module, path, _, params in _ENGRAM_PREFETCH
    ):
        stages = (*stages, *_ENGRAM_PREFETCH)
    for stage_module, stage_path, stage_hook, stage_params in stages:
        if skip_mix_stats and stage_hook is dispatch.mix_stats:
            logger.info("DeepSeek V4.1 uses the DAS mHC path for this experiment")
            continue
        if _compatible(stage_module, stage_path, stage_params):
            available.append((f"{stage_module}.{stage_path}", stage_hook))
        else:
            logger.info("DeepSeek V4.1 uses the original path for %s", stage_path)
    return available


def _register_hooks(hooks):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target, hook in hooks:
        HookRegistry.register(target, hook, HookType.AROUND)


@cache
def install_registry_stage_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry

    hooks = _available_stage_hooks()
    if not hooks:
        raise RuntimeError("No compatible DeepSeek V4.1 LightOP stage hooks")
    _register_hooks(hooks)
    HookRegistry.apply_hooks()
    if missing := [target for target, _ in hooks if target not in HookRegistry._patched]:
        raise RuntimeError(f"Could not apply DeepSeek V4.1 stage hooks: {missing}")


def register():
    module, path, hook, parameters = _TARGET
    if not _compatible(module, path, parameters):
        logger.warning("DeepSeek V4.1 model hook signature is unsupported")
        return
    if stages := _available_stage_hooks():
        _register_hooks([(f"{module}.{path}", hook), *stages])
