#!/usr/bin/env python3
"""Collect paired DAS/HCU graph measurements for DeepSeek V4.1 FP8 TP8+EP8."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys

from check_fp8_tp8 import (
    CHAT,
    compare_outputs,
    generate,
    request,
    stop_server,
    tokenize_prompts,
    wait_for_health,
)


MODES = ("baseline-graph", "hcu-graph")
METRICS = ("output_throughput", "mean_tpot_ms", "p99_tpot_ms", "mean_ttft_ms")
EXPERIMENTS = {
    "wide-decode": "SGLANG_HCU_DSV41_WIDE_DECODE",
    "k2i-compact-topk": "SGLANG_HCU_DSV41_COMPACT_TOPK",
    "k2i-topk": "SGLANG_LIGHTOP_TOPK",
    "k2-fp8-experts": "SGLANG_USE_FP8_W8A8_MOE",
    "k2-mla-gather": "SGLANG_DSV4_HCU_USE_LIGHTOP_BF16_GATHER",
    "k2-mhc-boundary": "SGLANG_HCU_FUSED_MHC_BOUNDARY",
    "k2-mhc-post-norm": "SGLANG_HCU_DSV41_MHC_POST_NORM",
    "k1-small-ops": "SGLANG_OPT_DSV41_SMALL_OP_FUSION",
    "k1-engram-gate": "SGLANG_HCU_OPT_ENGRAM_GATE",
    "k1-engram-prefetch": "SGLANG_HCU_DSV41_ENGRAM_PREFETCH",
    "k1-mhc-ablation": "SGLANG_HCU_DSV41_SKIP_MIX_STATS",
    "dspark-greedy-verify": "SGLANG_HCU_DSV41_DSPARK_GREEDY_VERIFY",
}
DSPARK = "dspark-target-verify"
DSPARK_EXPERIMENTS = (DSPARK, "dspark-greedy-verify")


def benchmark_mode(label, mode, args, repo, env):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))

    context_limit = max(args.input_lengths) + args.output_length + 64
    batch_limit = max(args.concurrency)
    widths = sorted(set(args.concurrency) | set(range(1, min(batch_limit, 4) + 1)))
    server_command = [
        "bash", str(repo / "scripts/serve_fp8_tp8.sh"), mode,
        "--context-length", str(context_limit), "--max-running-requests", str(batch_limit),
        "--cuda-graph-max-bs-decode", str(batch_limit), "--cuda-graph-bs-decode", *map(str, widths),
    ]
    if args.precision_only:
        server_command.extend(["--decode-log-interval", "1"])
    if args.fake_prefill:
        server_command.extend(["--disaggregation-mode", "decode", "--disaggregation-transfer-backend", "fake"])
    if args.experiment in DSPARK_EXPERIMENTS:
        server_command.extend(["--speculative-algorithm", "DSPARK", "--speculative-dspark-block-size", "5"])
    run = args.output / label
    run.mkdir()
    (run / "server-command.json").write_text(json.dumps(server_command, indent=2) + "\n")
    with (run / "server.log").open("w") as stream:
        server = subprocess.Popen(
            server_command, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            base = f"http://127.0.0.1:{args.port}"
            wait_for_health(server, base, args.startup_timeout, run / "vram.log")
            if not args.precision_only:
                for input_len in args.input_lengths:
                    for concurrency in args.concurrency:
                        for repeat in range(1, args.repeats + 1):
                            yield benchmark_case(label, args, env, run, input_len, concurrency, repeat)
            if args.verify_generations:
                print(f"{label}: capturing generation snapshots", flush=True)
                accuracy = capture_accuracy(
                    base, max(args.input_lengths), args.request_timeout,
                    with_long_logprobs=args.precision_only and args.experiment not in DSPARK_EXPERIMENTS,
                    with_acceptance=args.experiment in DSPARK_EXPERIMENTS,
                )
                (run / "accuracy.json").write_text(json.dumps(accuracy, ensure_ascii=False, indent=2) + "\n")
        finally:
            stop_server(server)


def benchmark_case(mode, args, env, run, input_len, concurrency, repeat):
    case = run / f"input{input_len}-c{concurrency}-r{repeat}"
    output = case.with_suffix(".jsonl")
    model = env["DEEPSEEK_V41_FLASH_MODEL_PATH"]
    command = [
        sys.executable, "-m", "sglang.bench_serving", "--dataset-name", "random-ids",
        "--model", model, "--served-model-name", "default", "--tokenizer", model, "--tokenize-prompt",
        "--num-prompts", str(concurrency), "--max-concurrency", str(concurrency),
        "--random-input-len", str(input_len), "--random-output-len", str(args.output_length),
        "--request-rate", "inf", "--random-range-ratio", "1.0", "--warmup-requests", str(args.warmup_requests),
        "--seed", str(repeat), "--host", "127.0.0.1", "--port", str(args.port),
        "--output-file", str(output),
    ]
    if args.fake_prefill:
        command.append("--fake-prefill")
    with case.with_suffix(".log").open("w") as stream:
        print(f"{mode} input={input_len} concurrency={concurrency} repeat={repeat}", flush=True)
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    record = json.loads(output.read_text().splitlines()[-1])
    if record.get("completed") != concurrency:
        raise RuntimeError(f"{case}: completed {record.get('completed')} of {concurrency} requests")
    expected_input_tokens = concurrency * input_len
    if record.get("total_input_tokens") != expected_input_tokens:
        raise RuntimeError(f"{case}: received {record.get('total_input_tokens')} of {expected_input_tokens} input tokens")
    expected_tokens = concurrency * args.output_length
    if record.get("total_output_tokens") != expected_tokens:
        raise RuntimeError(f"{case}: generated {record.get('total_output_tokens')} of {expected_tokens} tokens")
    if not all(math.isfinite(record[metric]) and record[metric] > 0 for metric in METRICS):
        raise RuntimeError(f"{case}: nonpositive or nonfinite benchmark metrics")
    metrics = {metric: record[metric] for metric in METRICS}
    if args.experiment in DSPARK_EXPERIMENTS:
        metrics["accept_length"] = record.get("accept_length")
    return {
        "mode": mode,
        "experiment": args.experiment,
        "input_length": input_len,
        "output_length": args.output_length,
        "concurrency": concurrency,
        "repeat": repeat,
        "fake_prefill": args.fake_prefill,
        **metrics,
    }


def write_curve(records, path):
    groups = {}
    for record in records:
        key = (record["mode"], record["input_length"], record["concurrency"])
        groups.setdefault(key, []).append(record)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mode", "input_length", "concurrency", "repeats", *METRICS))
        for key, group in groups.items():
            writer.writerow((*key, len(group), *(median(row[metric] for row in group) for metric in METRICS)))


def write_comparison(records, path, labels):
    pairs = {}
    for record in records:
        key = (record["input_length"], record["concurrency"], record["repeat"])
        pairs.setdefault(key, {})[record["mode"]] = record
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("input_length", "concurrency", "repeat", "output_throughput_gain_pct", "mean_tpot_gain_pct"))
        for key, pair in sorted(pairs.items()):
            if len(pair) != 2:
                continue
            baseline, hcu = (pair[label] for label in labels)
            throughput_gain = (hcu["output_throughput"] / baseline["output_throughput"] - 1) * 100
            tpot_gain = (1 - hcu["mean_tpot_ms"] / baseline["mean_tpot_ms"]) * 100
            writer.writerow((*key, throughput_gain, tpot_gain))


def capture_accuracy(base, input_length, timeout, *, with_long_logprobs=False, with_acceptance=False):
    input_ids = tokenize_prompts(base, chat_prompts=True)
    tokens = input_ids[0]
    long_input = (tokens * ((input_length + len(tokens) - 1) // len(tokens)))[:input_length]
    snapshot = {
        "input_ids": input_ids,
        "single": generate(base, tokens, timeout, stop_at_eos=True),
        "batch": generate(base, input_ids, timeout, stop_at_eos=True),
        "long": generate(base, long_input, timeout, stop_at_eos=True),
    }
    if with_long_logprobs:
        request(base, "/flush_cache?timeout=30", timeout=40)
        long_result = request(
            base, "/generate", {
                "input_ids": long_input,
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                "return_logprob": True, "top_logprobs_num": 5, "return_text_in_logprobs": False,
            }, timeout=timeout,
        )
        snapshot["long_probed"] = [long_result["output_ids"]]
        snapshot["long_output_logprobs"] = long_result["meta_info"]["output_token_logprobs"]
        snapshot["long_output_top_logprobs"] = long_result["meta_info"]["output_top_logprobs"]
    snapshot["chat"] = request(base, "/v1/chat/completions", {**CHAT, "return_token_ids": True}, timeout=timeout)
    if with_acceptance:
        generated = request(base, "/generate", {
            "input_ids": tokens,
            "sampling_params": {"temperature": 0, "max_new_tokens": 32, "ignore_eos": True},
        }, timeout=timeout)
        snapshot["speculative"] = {
            "output_tokens": len(generated["output_ids"]),
            **{key: value for key, value in generated["meta_info"].items() if key.startswith("spec_")},
        }
    return snapshot


def verify_accuracy(path, labels):
    baseline, candidate = (
        json.loads((path / label / "accuracy.json").read_text()) for label in labels
    )
    report = {"passed": False}
    try:
        compare_outputs(candidate, baseline, labels[1])
        if candidate["long"] != baseline["long"]:
            raise RuntimeError("long-context output token IDs differ")
        report["passed"] = True
    except RuntimeError as exc:
        report["reason"] = str(exc)
        raise
    finally:
        (path / "accuracy-status.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, DSPARK))
    parser.add_argument("--input-lengths", nargs="+", type=int, default=[4096])
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--output-length", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument("--port", type=int, default=10016)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--request-timeout", type=int, default=600, help="Timeout for real generation checks")
    parser.add_argument("--fake-prefill", action="store_true")
    parser.add_argument("--precision-only", action="store_true", help="Skip timing and save decode logprobs for the long prompt")
    parser.add_argument(
        "--verify-generations", action="store_true",
        help="Save real generation snapshots and compare them when two modes are run",
    )
    args = parser.parse_args()
    if args.modes and args.experiment:
        parser.error("--modes and --experiment are mutually exclusive")
    if args.fake_prefill and args.experiment in DSPARK_EXPERIMENTS:
        parser.error("DSpark target verification requires ordinary serving for this comparison")
    if args.precision_only and not args.verify_generations:
        parser.error("--precision-only requires --verify-generations")
    if args.verify_generations and (args.fake_prefill or max(args.concurrency) < 4):
        parser.error("generation checks require ordinary serving with capacity for four requests")
    if min(*args.input_lengths, *args.concurrency, args.repeats) < 1 or args.output_length < 2:
        parser.error("input lengths, concurrency and repeats must be positive and output length must be at least 2")
    if args.warmup_requests < 0:
        parser.error("warmup requests must be nonnegative")
    if any(len(value) != len(set(value)) for value in (args.modes or [], args.input_lengths, args.concurrency)):
        parser.error("modes, input lengths and concurrency values must be unique")

    repo = Path(__file__).resolve().parent.parent
    das = Path(os.environ.get("DAS_ROOT") or repo.parent / "sglang-das").resolve()
    runtime = Path(os.environ.get("SGL_HCU_RUNTIME", "/tmp/sgl-hcu-mono-runtime"))
    checkpoint = os.environ.get("DEEPSEEK_V41_FLASH_MODEL_PATH") or (
        "/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head"
    )
    if not (das / "python/sglang/srt/monokernels/spec.py").is_file():
        parser.error(f"DAS_ROOT must refer to the DAS checkout: {das}")
    env = {
        "RCCL_MODEL_MATCHING_DISABLE": "1",
        "SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
        "SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE": "0",
        "SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D": "1",
        "MEM_FRACTION_STATIC": "0.85",
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (das / "python", repo, runtime))),
        "DAS_ROOT": str(das),
        "DEEPSEEK_V41_FLASH_MODEL_PATH": checkpoint,
        "MOE_EP_SIZE": "8",
        "PORT": str(args.port),
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
        "SGLANG_HCU_EP8_MATCH_TP_QUANT": "0",
    }
    if args.experiment == DSPARK:
        runs = (("control", "baseline-graph", env), ("candidate", "hcu-legacy-graph", env))
    elif args.experiment:
        key = EXPERIMENTS[args.experiment]
        mode = "hcu-legacy-graph" if args.experiment in DSPARK_EXPERIMENTS else "hcu-graph"
        runs = (
            ("control", mode, {**env, key: "0"}),
            ("candidate", mode, {**env, key: "1"}),
        )
    else:
        runs = tuple((mode, mode, env) for mode in args.modes or MODES)
    args.output.mkdir(parents=True, exist_ok=False)
    profile = {
        **vars(args),
        "output": str(args.output),
        "checkpoint": checkpoint,
        "das_root": str(das),
        "launcher_sha256": hashlib.sha256((repo / "scripts/serve_fp8_tp8.sh").read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime": str(runtime),
        "mem_fraction_static": env["MEM_FRACTION_STATIC"],
        "modes": [
            {"label": label, "server_mode": mode, "switches": {key: config.get(key) for key in EXPERIMENTS.values()}}
            for label, mode, config in runs
        ],
    }
    (args.output / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    records = []
    with (args.output / "measurements.jsonl").open("w", buffering=1) as stream:
        for label, mode, config in runs:
            for record in benchmark_mode(label, mode, args, repo, config):
                records.append(record)
                stream.write(json.dumps(record) + "\n")
                write_curve(records, args.output / "curve.csv")
                write_comparison(records, args.output / "comparison.csv", [run[0] for run in runs])
    if args.verify_generations and len(runs) == 2:
        verify_accuracy(args.output, [run[0] for run in runs])


if __name__ == "__main__":
    main()
