import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import bench_fp8_tp8 as bench


def test_comparison_pairs_matching_repeats(tmp_path):
    def measurement(mode, repeat, rate, latency):
        return {
            "mode": mode,
            "input_length": 65536,
            "concurrency": 4,
            "repeat": repeat,
            "output_throughput": rate,
            "mean_tpot_ms": latency,
            "p99_tpot_ms": latency * 2,
            "mean_ttft_ms": 30,
        }

    records = [
        measurement("control", 1, 100, 50),
        measurement("control", 2, 110, 50),
        measurement("candidate", 1, 102, 49),
    ]
    comparison = tmp_path / "comparison.csv"
    curve = tmp_path / "curve.csv"
    bench.write_comparison(records, comparison, ["control", "candidate"])
    bench.write_curve(records, curve)
    with comparison.open() as stream:
        pair, = csv.DictReader(stream)
    assert pair["repeat"] == "1"
    assert float(pair["output_throughput_gain_pct"]) == pytest.approx(2)
    assert float(pair["mean_tpot_gain_pct"]) == pytest.approx(2)
    with curve.open() as stream:
        control, candidate = csv.DictReader(stream)
    assert control["repeats"] == "2"
    assert float(control["output_throughput"]) == 105


def test_fake_prefill_fails_partial_result(tmp_path, monkeypatch):
    args = SimpleNamespace(experiment=None, output_length=7168, port=10016, fake_prefill=True, warmup_requests=0)
    env = {"DEEPSEEK_V41_FLASH_MODEL_PATH": "/model/local"}

    def run(command, **kwargs):
        assert "--fake-prefill" in command
        assert "--tokenize-prompt" in command
        assert command[command.index("--random-input-len") + 1] == "65536"
        output = Path(command[command.index("--output-file") + 1])
        output.write_text(json.dumps({
            "completed": 56, "total_input_tokens": 56 * 65536, "total_output_tokens": 56 * 7168 - 1,
        }))

    monkeypatch.setattr(bench.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="generated .* of .* tokens"):
        bench.benchmark_case("control", args, env, tmp_path, 65536, 56, 1)


def test_precision_capture_keeps_dspark_request_acceptance(monkeypatch):
    monkeypatch.setattr(bench, "tokenize_prompts", lambda *_args, **_kwargs: [[3, 4]])
    monkeypatch.setattr(bench, "generate", lambda *_args, **_kwargs: [[5]])

    def request(_base, endpoint, body, timeout):
        if endpoint == "/v1/chat/completions":
            return {}
        assert endpoint == "/generate" and body["input_ids"] == [3, 4]
        assert body["sampling_params"]["ignore_eos"] is True
        return {"output_ids": list(range(32)), "meta_info": {"spec_accept_length": 2.5, "id": "ignored"}}

    monkeypatch.setattr(bench, "request", request)
    result = bench.capture_accuracy("test", 2048, 90, with_acceptance=True)
    assert result["speculative"] == {"output_tokens": 32, "spec_accept_length": 2.5}
