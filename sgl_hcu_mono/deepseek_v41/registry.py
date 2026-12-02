"""DeepSeek V4.1 TP8 backend for the DAS monokernel API."""

import os

from sglang.srt.monokernels.spec import (
    MONOKERNEL_API_VERSION,
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

from .. import legacy_enabled
from ..common.lightop import native
from .gfx938.stages import engram
from .glue.dispatch import run_with_stage_hooks
from .spec import K2I_LOGITS_REL, MAX_TEST_ROWS, install_registry_stage_hooks


def _decode_widths():
    if os.environ.get("SGLANG_HCU_DSV41_WIDE_DECODE") == "1":
        return tuple(range(1, MAX_TEST_ROWS + 1))
    return (1, 2, 3, 4)


def _check_config(cfg, hf_config):
    if legacy_enabled():
        return ["unset SGLANG_HCU_MONO_DSV41 when selecting --monokernel-backend hcu"]
    ep_size = getattr(cfg, "ep_size", None) or 1
    pd_mode = getattr(cfg, "disaggregation_mode", None)
    if pd_mode not in (None, "null") and (
        ep_size != 8 or pd_mode != "decode" or cfg.disaggregation_transfer_backend != "fake"
    ):
        return ["DeepSeek V4.1 hcu PD supports only EP8 decode with the fake transfer backend"]
    if ep_size == 1:
        return []
    if ep_size != 8:
        return ["DeepSeek V4.1 hcu supports EP1 or EP8"]
    if cfg.moe_a2a_backend not in (None, "none") or cfg.moe_runner_backend != "triton":
        return ["DeepSeek V4.1 hcu EP8 requires --moe-a2a-backend none and --moe-runner-backend triton"]
    return []


def _check_model(model, hf_config, copies):
    op, abi = native()
    if abi < 2 or not hasattr(op, "paged_mqa_logits_fp4"):
        return ["hcu needs the LightOP paged FP4 scorer with ABI >= 2"]
    return []


class DecodeStages:
    def __init__(self, original_forward):
        self.original_forward = original_forward

    def forward(self, plan, *args, **kwargs):
        # DAS has already matched the decode graph key. Call the bound method
        # saved before DAS installed its dispatcher on the model instance.
        return run_with_stage_hooks(self.original_forward, True, *args, **kwargs)


def _build(model, hf_config, context):
    install_registry_stage_hooks()
    if os.environ.get("SGLANG_HCU_DSV41_ENGRAM_PREFETCH") == "1":
        engram.prepare(model)
    return DecodeStages(model.forward)


SPEC = MonoSpec(
    name="deepseek_v41_hcu_tp8",
    devices={"gfx938": DeviceLimits(widths=_decode_widths(), tp_sizes=(8,), resident_blocks=1)},
    features=frozenset({Feature.EXPERT_PARALLEL, Feature.PD_DISAGGREGATION}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        hf_config={"model_type": "deepseek_v41"},
    ),
    numerics=Numerics(
        NumericsKind.TOLERANCE,
        {
            "k1.kv.max_abs": 0.0,
            "k1.mix.max_abs": 1e-6,
            "k2i.logits.rel": K2I_LOGITS_REL,
        },
    ),
    config_disable_reasons=_check_config,
    model_disable_reasons=_check_model,
    build=_build,
    api_version=MONOKERNEL_API_VERSION,
)
