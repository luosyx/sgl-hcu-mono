"""SGLang general plugin entry point."""

import os


def legacy_enabled():
    return os.environ.get("SGLANG_HCU_MONO_DSV41") == "1"


def register_specs():
    try:
        from sglang.srt.monokernels.spec import register as register_backend
    except ModuleNotFoundError as exc:
        if exc.name not in {"sglang.srt.monokernels", "sglang.srt.monokernels.spec"}:
            raise
    else:
        register_backend(
            backend="hcu",
            architecture="DeepseekV4ForCausalLM",
            path="sgl_hcu_mono.deepseek_v41.registry:SPEC",
        )

    if legacy_enabled():
        from .deepseek_v41.spec import register

        register()

    if os.environ.get("SGLANG_HCU_EP8_MATCH_TP_QUANT") == "1":
        from .deepseek_v41.ep_quant import register

        register()
