from types import SimpleNamespace

import pytest

from sgl_hcu_mono.deepseek_v41.glue import dispatch


@pytest.mark.parametrize(
    ("model_type", "decode", "verify", "active"),
    [
        ("deepseek_v41", True, False, True),
        ("deepseek_v41", False, True, True),
        ("deepseek_v41", False, False, False),
        ("deepseek_v4", True, False, False),
    ],
)
def test_scope_is_model_and_phase_specific(model_type, decode, verify, active):
    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    mode = SimpleNamespace(is_decode=lambda: decode, is_target_verify=lambda: verify)
    batch = SimpleNamespace(forward_mode=mode)

    def original(*args):
        assert dispatch._model_active.get() == active
        raise RuntimeError("original error")

    with pytest.raises(RuntimeError, match="original error"):
        dispatch.target_forward(original, model, None, None, batch)
    assert not dispatch._model_active.get()


def test_fallback_does_not_call_native_when_model_is_inactive(monkeypatch):
    def unexpected(*args):
        pytest.fail("native scorer called outside a DeepSeek V4.1 target forward")

    monkeypatch.setattr(dispatch, "k2i_score", unexpected)
    args = (None, None, None, None, None, None, 64, 64, 1)
    assert dispatch.paged_score(tuple_args, *args) == args


def tuple_args(*args):
    return args
