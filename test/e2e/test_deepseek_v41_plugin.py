"""Load the package via SGLang's actual plugin registry in a clean process."""

from importlib.metadata import entry_points
import os
import subprocess
import sys

import pytest

from sgl_hcu_mono.deepseek_v41.spec import _STAGES, _TARGET


@pytest.mark.parametrize("enabled", ["0", "1", "registry"])
def test_plugin_hooks(enabled):
    pytest.importorskip("sglang")
    if enabled == "registry":
        pytest.importorskip("sglang.srt.monokernels.spec")
    if not any(
        ep.name == "sgl_hcu_mono" for ep in entry_points(group="sglang.srt.plugins")
    ):
        pytest.skip("install sgl-hcu-mono to exercise entry-point discovery")

    targets = [f"{module}.{target}" for module, target, _, _ in (_TARGET, *_STAGES)]
    script = """
import logging
import sys
from types import SimpleNamespace

import torch
from sglang.srt.plugins import load_plugins
from sglang.srt.plugins.hook_registry import HookRegistry
logging.basicConfig(level=logging.INFO)
load_plugins()
targets = set(sys.argv[2:])
actual = targets.intersection(HookRegistry._patched)
assert actual == (targets if sys.argv[1] == "1" else set()), actual

from sgl_hcu_mono.common.device import is_gfx938
if sys.argv[1] != "0" and torch.cuda.is_available() and is_gfx938(torch.device("cuda", 0)):
    model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"))
    if sys.argv[1] == "registry":
        from sglang.srt.monokernels.spec import find_spec
        spec, reason = find_spec(
            backend="hcu", architectures=["DeepseekV4ForCausalLM"], isa="gfx938"
        )
        assert spec is not None, reason
        model.forward = lambda *args: synthetic_forward(model, *args)
        built = spec.build(model, model.config, None)
        assert targets.intersection(HookRegistry._patched) == set(sys.argv[3:])

    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.lightop_indexer import paged_mqa_logits_fp4
    from sglang.srt.layers.moe.topk import biased_topk_lightop_impl
    from sgl_hcu_mono.deepseek_v41.glue.dispatch import target_forward

    gpu = {"device": "cuda"}
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True, is_target_verify=lambda: False)
    )

    def synthetic_forward(_model, _ids, _positions, _batch):
        zeros = torch.zeros
        cache = zeros((1, KVLayout.V4.page_bytes(64)), dtype=torch.uint8, **gpu)
        fused_store_cache(
            zeros((1, 512), dtype=torch.bfloat16, **gpu), cache,
            zeros(1, dtype=torch.int32, **gpu), page_size=64, type="flashmla",
            freqs_cis=torch.ones((1, 32), dtype=torch.complex64, **gpu),
        )
        q = (
            zeros((1, 1, 32, 64), dtype=torch.int8, **gpu),
            torch.full((1, 1, 32), 0x7F7F7F7F, dtype=torch.int32, **gpu),
        )
        index_cache = zeros((1, 64, 1, 68), dtype=torch.uint8, **gpu)
        score = paged_mqa_logits_fp4(
            q, index_cache, torch.ones((1, 32), **gpu),
            torch.full((1,), 64, dtype=torch.int32, **gpu),
            zeros((1, 1), dtype=torch.int32, **gpu), None, 64, 64,
        )
        torch.testing.assert_close(score, zeros((1, 64), **gpu))
        weights, ids = biased_topk_lightop_impl(
            zeros((1, 5120), dtype=torch.bfloat16, **gpu),
            torch.arange(384, **gpu).float().unsqueeze(0),
            zeros(384, **gpu), 6, True, routed_scaling_factor=1.5,
            sqrtsoftplus_log1p=True,
        )
        torch.testing.assert_close(ids[0], torch.arange(383, 377, -1, dtype=torch.int32, **gpu))
        torch.testing.assert_close(weights.sum(), torch.ones((), **gpu))

    if sys.argv[1] == "registry":
        built.forward(None, None, None, batch)
    else:
        target_forward(synthetic_forward, model, None, None, batch)
    print("SYNTHETIC_DSV41_DISPATCH")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, enabled, *targets],
        env={
            **os.environ, "SGLANG_PLUGINS": "sgl_hcu_mono",
            "SGLANG_HCU_MONO_DSV41": "1" if enabled == "1" else "0",
            "SGLANG_USE_LIGHTOP": "1",
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if "SYNTHETIC_DSV41_DISPATCH" in result.stdout:
        for stage in ("K1", "K2i", "K2"):
            assert f"sgl_hcu_mono deepseek_v41 gfx938 {stage} " in result.stderr
