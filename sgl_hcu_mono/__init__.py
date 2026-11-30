"""SGLang general plugin entry point."""

import os


def register_specs():
    if os.environ.get("SGLANG_HCU_MONO_DSV41") == "1":
        from .deepseek_v41.spec import register

        register()
