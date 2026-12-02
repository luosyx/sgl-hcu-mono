from types import SimpleNamespace

import pytest

import sgl_hcu_mono
from sgl_hcu_mono.deepseek_v41.glue import dispatch

das_spec = pytest.importorskip("sglang.srt.monokernels.spec")
das_runtime = pytest.importorskip("sglang.srt.monokernels.runtime")

from sgl_hcu_mono.deepseek_v41 import registry
from sgl_hcu_mono.deepseek_v41 import spec as hook_spec


def test_registers_tp8_without_legacy_flag(monkeypatch):
    monkeypatch.delenv("SGLANG_HCU_MONO_DSV41", raising=False)
    sgl_hcu_mono.register_specs()
    architectures = ["DeepseekV4ForCausalLM"]
    spec, reason = das_spec.find_spec(backend="hcu", architectures=architectures, isa="gfx938")
    assert reason == ""
    assert spec.devices["gfx938"].tp_sizes == (8,)
    assert spec.requires.hf_config["model_type"] == "deepseek_v41"
    assert das_spec.find_spec(backend="hcu", architectures=architectures, isa="gfx950")[0] is None
    assert spec.config_disable_reasons(None, None) == []
    monkeypatch.setenv("SGLANG_HCU_MONO_DSV41", "1")
    assert "unset SGLANG_HCU_MONO_DSV41" in spec.config_disable_reasons(None, None)[0]


def test_registry_accepts_only_standard_triton_ep8(monkeypatch):
    monkeypatch.delenv("SGLANG_HCU_MONO_DSV41", raising=False)
    spec = registry.SPEC
    cfg = SimpleNamespace(ep_size=8, moe_a2a_backend="none", moe_runner_backend="triton")
    assert das_spec.Feature.EXPERT_PARALLEL in spec.features
    assert spec.config_disable_reasons(cfg, None) == []
    cfg.ep_size = 4
    assert "EP1 or EP8" in spec.config_disable_reasons(cfg, None)[0]
    cfg.ep_size = 8
    cfg.moe_a2a_backend = "deepep"
    assert "--moe-a2a-backend none" in spec.config_disable_reasons(cfg, None)[0]
    cfg.moe_a2a_backend = "none"
    cfg.moe_runner_backend = "deep_gemm"
    assert "--moe-runner-backend triton" in spec.config_disable_reasons(cfg, None)[0]


def test_wide_decode_is_opt_in(monkeypatch):
    monkeypatch.delenv("SGLANG_HCU_DSV41_WIDE_DECODE", raising=False)
    assert registry._decode_widths() == (1, 2, 3, 4)
    monkeypatch.setenv("SGLANG_HCU_DSV41_WIDE_DECODE", "1")
    assert registry._decode_widths() == tuple(range(1, 49))


def test_ablate_only_mix_stats_hook(monkeypatch):
    monkeypatch.setattr(hook_spec, "_compatible", lambda *_: True)
    monkeypatch.delenv("SGLANG_HCU_DSV41_SKIP_MIX_STATS", raising=False)
    full = hook_spec._available_stage_hooks()
    assert any(hook is dispatch.mix_stats for _, hook in full)
    monkeypatch.setenv("SGLANG_HCU_DSV41_SKIP_MIX_STATS", "1")
    assert hook_spec._available_stage_hooks() == [item for item in full if item[1] is not dispatch.mix_stats]


@pytest.mark.parametrize(
    ("mode", "transfer", "ep_size", "accepted"),
    [
        ("decode", "fake", 8, True),
        ("decode", "fake", 1, False),
        ("decode", "mooncake", 8, False),
        ("prefill", "fake", 8, False),
        ("null", "mooncake", 1, True),
    ],
)
def test_registry_admits_pd_fake_decode_only(monkeypatch, mode, transfer, ep_size, accepted):
    monkeypatch.delenv("SGLANG_HCU_MONO_DSV41", raising=False)
    cfg = SimpleNamespace(
        ep_size=ep_size,
        moe_a2a_backend="none",
        moe_runner_backend="triton",
        disaggregation_mode=mode,
        disaggregation_transfer_backend=transfer,
    )
    assert das_spec.Feature.PD_DISAGGREGATION in registry.SPEC.features
    reasons = registry.SPEC.config_disable_reasons(cfg, None)
    assert (not reasons) == accepted
    if reasons:
        assert "fake transfer" in reasons[0]


def test_das_routes_decode_and_preserves_original_forward(monkeypatch):
    monkeypatch.setattr(registry, "install_registry_stage_hooks", lambda: None)

    class Model:
        def forward(self, input_ids, positions, forward_batch):
            return dispatch._model_active.get()

    model = Model()
    built = registry.SPEC.build(model, None, None)
    das_runtime._install_forward(
        model=model,
        built=built,
        served=frozenset(das_spec.ShapeKey("decode", n, 1) for n in (1, 2, 3, 4)),
        spec=registry.SPEC,
        backend="hcu",
    )

    def batch(size, mode):
        return SimpleNamespace(
            batch_size=size,
            input_ids=SimpleNamespace(shape=(size,)),
            forward_mode=SimpleNamespace(
                is_decode=lambda: mode == "decode",
                is_target_verify=lambda: mode == "verify",
            ),
        )

    assert model.forward(None, None, batch(1, "decode"))
    assert model.forward(None, None, forward_batch=batch(4, "decode"))
    assert not model.forward(None, None, batch(5, "decode"))
    assert not model.forward(None, None, batch(4, "prefill"))
    assert not model.forward(None, None, batch(4, "verify"))
    assert not dispatch._model_active.get()
