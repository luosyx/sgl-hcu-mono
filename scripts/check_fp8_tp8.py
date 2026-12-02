#!/usr/bin/env python3
"""Run the TP8 service variants and compare completion outputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODES = ("baseline-eager", "hcu-eager", "hcu-graph")
SCORE_OWN_OUTPUT = object()
PROMPTS = (
    "What integer is two plus two?",
    "Name one planet in the solar system.",
    "Write a short sentence about a river.",
    "用中文介绍一下都江堰。",
)
CHAT = {
    "model": "default",
    "messages": [{"role": "user", "content": "成都有哪些景点？给我用中文简单介绍一下"}],
    "max_tokens": 100,
    "temperature": 0,
    "stream": False,
}


class StartupExit(RuntimeError):
    pass


def request(base, path, body=None, timeout=180):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(base + path, data, {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            payload = response.read()
            return json.loads(payload) if payload and body is not None else None
    except HTTPError as exc:
        if body is None:
            raise
        detail = exc.read(2048).decode(errors="replace")
        raise RuntimeError(f"{path}: HTTP {exc.code}: {detail}") from exc


def sample_memory(path):
    with path.open("a") as stream:
        print(time.strftime("%Y-%m-%d %H:%M:%S %z"), file=stream, flush=True)
        try:
            subprocess.run(
                ["/opt/hyhal/bin/hy-smi", "--showmeminfo", "vram"],
                stdout=stream, stderr=subprocess.STDOUT, timeout=8,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(exc, file=stream)


def wait_for_health(process, base, timeout, memory):
    end = time.monotonic() + timeout
    next_sample = 0
    while time.monotonic() < end:
        if process.poll() is not None:
            raise StartupExit(f"server exited with code {process.returncode}")
        try:
            request(base, "/health", timeout=3)
            sample_memory(memory)
            return
        except (URLError, TimeoutError):
            if time.monotonic() >= next_sample:
                sample_memory(memory)
                next_sample = time.monotonic() + 30
            time.sleep(3)
    raise TimeoutError(f"server did not become healthy within {timeout}s")


def stop_server(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def generate(base, input_ids, request_timeout, *, stop_at_eos=False):
    result = request(
        base,
        "/generate",
        {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 16,
                "ignore_eos": not stop_at_eos,
            },
        },
        timeout=request_timeout,
    )
    rows = result if isinstance(result, list) else [result]
    ids = [row["output_ids"] for row in rows]
    expected_rows = len(input_ids) if isinstance(input_ids[0], list) else 1
    if len(ids) != expected_rows:
        raise RuntimeError("generation returned the wrong batch size")
    min_tokens = 1 if stop_at_eos else 16
    if any(not min_tokens <= len(tokens) <= 16 for tokens in ids):
        expected = "1–16" if stop_at_eos else "16"
        raise RuntimeError(f"generation did not return {expected} tokens per request")
    return ids


def check_eager_stage_hits(base, log, tokens, request_timeout=180):
    marker = "sgl_hcu_mono deepseek_v41 gfx938 "
    if marker + "K2i " not in log.read_text(errors="replace"):
        # Short prompts can fit entirely inside TopK. Use a longer valid token
        # sequence to exercise the scorer on an ordinary decode request.
        result = request(
            base,
            "/generate",
            {
                "input_ids": tokens * 192,
                "sampling_params": {"temperature": 0, "max_new_tokens": 8},
            },
            timeout=request_timeout,
        )
        if not result["output_ids"]:
            raise RuntimeError("indexer probe did not generate tokens")
    emitted = log.read_text(errors="replace")
    missing = [stage for stage in ("K1", "K2i", "K2") if f"{marker}{stage} " not in emitted]
    if missing:
        raise RuntimeError(f"real eager requests did not hit LightOP stages {missing}")


def score_sequences(base, field, prompts, completion_ids, request_timeout):
    request(base, "/flush_cache?timeout=30", timeout=40)
    sequences = [prompt + tokens for prompt, tokens in zip(prompts, completion_ids)]
    reply = request(
        base,
        "/generate",
        {
            "input_ids": sequences if field == "batch" else sequences[0],
            "sampling_params": {"temperature": 0, "max_new_tokens": 0},
            "return_logprob": True,
            "logprob_start_len": 0,
            "return_text_in_logprobs": False,
        },
        timeout=request_timeout,
    )
    rows = reply if isinstance(reply, list) else [reply]
    if len(rows) != len(completion_ids):
        raise RuntimeError(f"{field}: scoring returned the wrong number of rows")
    scores = []
    for row, tokens in zip(rows, completion_ids):
        records = row["meta_info"]["input_token_logprobs"][-len(tokens):]
        if [record[1] for record in records] != tokens:
            raise RuntimeError(f"{field}: scoring did not align with the reference tokens")
        scores.append([record[0] for record in records])
    return scores


def score_reference(base, reference, request_timeout):
    scores = {
        field: score_sequences(
            base, field, reference["input_ids"][:len(reference[field])], reference[field], request_timeout
        )
        for field in ("single", "batch")
    }
    chat = reference["chat"]["choices"][0]
    if chat.get("prompt_token_ids") and chat.get("response_token_ids"):
        scores["chat"] = score_sequences(
            base, "chat", [chat["prompt_token_ids"]], [chat["response_token_ids"]], request_timeout
        )
    return scores


def tokenize_prompts(base, chat_prompts):
    if not chat_prompts:
        return request(base, "/tokenize", {"model": "default", "prompt": PROMPTS})["tokens"]
    return [
        request(
            base, "/tokenize", {"model": "default", "messages": [{"role": "user", "content": prompt}]}
        )["tokens"]
        for prompt in PROMPTS
    ]


def check_mode(mode, out, port, timeout, request_timeout, score_target, chat_prompts):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    base = f"http://127.0.0.1:{port}"
    log = out / f"{mode}.log"
    script = Path(__file__).with_name("serve_fp8_tp8.sh")
    with log.open("w") as stream:
        print(f"Starting {mode}, log {log}", flush=True)
        process = subprocess.Popen(
            ["bash", str(script), mode],
            env={
                **os.environ,
                "PORT": str(port),
                "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
            },
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            wait_for_health(process, base, timeout, out / f"{mode}.vram.log")
            print(f"{mode} is ready, checking generation and chat", flush=True)
            # DAS sends pre-tokenized lists to the scheduler as one batch.
            # A list of text prompts can be admitted in multiple batches.
            input_ids = tokenize_prompts(base, chat_prompts)
            single = generate(base, input_ids[0], request_timeout, stop_at_eos=chat_prompts)
            batch = generate(base, input_ids, request_timeout, stop_at_eos=chat_prompts)
            if mode == "hcu-graph" and generate(base, input_ids, request_timeout, stop_at_eos=chat_prompts) != batch:
                raise RuntimeError("repeated graph request changed token IDs")
            if mode == "hcu-eager":
                check_eager_stage_hits(base, log, single[0], request_timeout)
            chat_request = {**CHAT, "return_token_ids": True} if score_target is not None else CHAT
            chat = request(base, "/v1/chat/completions", chat_request, timeout=request_timeout)
            message = chat["choices"][0]["message"]
            if not (message.get("content") or message.get("reasoning_content")):
                raise RuntimeError("chat completion has no content")
            profile = {
                "launcher": hashlib.sha256(script.read_bytes()).hexdigest(),
                "moe_ep_size": int(os.environ.get("MOE_EP_SIZE") or "1"),
                "ep8_match_tp_quant": os.environ.get("SGLANG_HCU_EP8_MATCH_TP_QUANT") == "1",
                "chat_prompts": chat_prompts,
                "overrides": {
                    name: os.environ.get(name)
                    for name in (
                        "DAS_ROOT",
                        "SGL_HCU_RUNTIME",
                        "DEEPSEEK_V41_FLASH_MODEL_PATH",
                        "HIP_VISIBLE_DEVICES",
                        "MEM_FRACTION_STATIC",
                        "SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D",
                        "SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE",
                        "SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE",
                    )
                },
            }
            result = {
                "input_ids": input_ids,
                "single": single,
                "batch": batch,
                "chat": chat,
                "profile": profile,
            }
            (out / f"{mode}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            if score_target is SCORE_OWN_OUTPUT:
                score_target = result
            if score_target is not None:
                if input_ids != score_target["input_ids"]:
                    raise RuntimeError("tokenizer differs from the scoring reference")
                ref_chat = score_target["chat"]["choices"][0]
                actual_chat = chat["choices"][0]
                if not actual_chat.get("prompt_token_ids") or not actual_chat.get("response_token_ids"):
                    raise RuntimeError("DAS did not return the requested chat token IDs")
                if ref_chat.get("prompt_token_ids"):
                    if actual_chat.get("prompt_token_ids") != ref_chat["prompt_token_ids"]:
                        raise RuntimeError("chat prompt IDs differ from the scoring reference")
                elif profile["moe_ep_size"] == 1:
                    score_target = {**score_target, "chat": chat}
                scores = score_reference(base, score_target, request_timeout)
                (out / f"{mode}.scores.json").write_text(json.dumps(scores, indent=2))

            emitted = log.read_text(errors="replace")
            if profile["moe_ep_size"] == 8:
                pairs = {(int(tp), int(ep)) for tp, ep in re.findall(r"\bTP(\d+) EP(\d+)\]", emitted)}
                if pairs != {(i, i) for i in range(8)}:
                    raise RuntimeError(f"DAS did not report eight TP/EP rank pairs: {sorted(pairs)}")
            if profile["ep8_match_tp_quant"]:
                ranks = set(re.findall(r"\bEP(\d+)\] sgl_hcu_mono EP8 GEMM2 uses", emitted))
                if ranks != {str(i) for i in range(8)}:
                    raise RuntimeError(f"EP8 grouped down projection did not run on all ranks: {sorted(ranks)}")
            if mode.startswith("hcu") and "monokernel deepseek_v41_hcu_tp8 on gfx938 runs" not in emitted:
                raise RuntimeError("DAS registry did not report routed decode steps")
            if mode == "hcu-graph":
                if "captured decode graphs" not in emitted:
                    raise RuntimeError("DAS did not report captured decode graph coverage")
                if not any("Decode batch," in line and "cuda graph: True" in line for line in emitted.splitlines()):
                    raise RuntimeError("DAS did not report graph replay during decode")
            print(f"{mode} passed batch 1, batch 4 and chat", flush=True)
        finally:
            stop_server(process)


def check_mode_with_startup_retry(mode, out, port, timeout, request_timeout, score_target, chat_prompts):
    log = out / f"{mode}.log"
    for attempt in range(1, 4):
        try:
            check_mode(mode, out, port, timeout, request_timeout, score_target, chat_prompts)
            return
        except StartupExit:
            if attempt == 3 or "The memory capacity is unbalanced." not in log.read_text(errors="replace"):
                raise
            log.rename(out / f"{mode}.startup-{attempt}.log")
            memory = out / f"{mode}.vram.log"
            if memory.exists():
                memory.rename(out / f"{mode}.startup-{attempt}.vram.log")
            print(f"{mode}: DAS reported imbalanced GPU memory at startup, retrying", flush=True)
            time.sleep(5)


def compare_outputs(current, baseline, label):
    if current["input_ids"] != baseline["input_ids"]:
        raise RuntimeError(f"{label}: tokenize returned different prompt IDs")
    for field in ("single", "batch"):
        if current[field] != baseline[field]:
            raise RuntimeError(f"{label}: {field} token IDs differ from baseline")
    actual = current["chat"]["choices"][0]
    expected = baseline["chat"]["choices"][0]
    for field in ("prompt_token_ids", "response_token_ids"):
        if expected.get(field) is not None and actual.get(field) != expected[field]:
            raise RuntimeError(f"{label}: chat {field} differs from baseline")
    for field in ("content", "reasoning_content"):
        if actual["message"].get(field) != expected["message"].get(field):
            raise RuntimeError(f"{label}: chat {field} differs from baseline")
    print(f"{label}: token IDs and chat match baseline", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--port", type=int, default=10128)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--request-timeout", type=int, default=180)
    parser.add_argument("--chat-prompts", action="store_true", help="Encode batch prompts as chat and stop at EOS")
    parser.add_argument("--tp8-reference", type=Path, help="EP1 eager result to compare with the EP8 eager baseline")
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--score-reference", type=Path, help="Score the same saved completion tokens under each mode")
    scoring.add_argument("--score-own-output", action="store_true", help="Score tokens generated by this run")
    args = parser.parse_args()
    score_target = SCORE_OWN_OUTPUT if args.score_own_output else None
    if args.score_reference:
        score_target = json.loads(args.score_reference.read_text())
    reference = None
    if args.tp8_reference:
        if os.environ.get("MOE_EP_SIZE") != "8" or "baseline-eager" not in args.modes:
            parser.error("--tp8-reference requires MOE_EP_SIZE=8 and baseline-eager")
        reference = json.loads(args.tp8_reference.read_text())
        if reference["profile"].get("moe_ep_size", 1) != 1:
            parser.error("--tp8-reference must be an EP1 result")
    args.output.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        check_mode_with_startup_retry(
            mode, args.output, args.port, args.timeout, args.request_timeout, score_target, args.chat_prompts
        )
        if mode == "baseline-eager" and reference is not None:
            current = json.loads((args.output / f"{mode}.json").read_text())
            if current["profile"]["overrides"] != reference["profile"]["overrides"]:
                raise RuntimeError("EP8 baseline and TP8 reference have different runtime overrides")
            compare_outputs(current, reference, "EP8 eager versus EP1 eager")

    baseline_path = args.output / "baseline-eager.json"
    if not baseline_path.is_file():
        return
    baseline = json.loads(baseline_path.read_text())
    for mode in args.modes:
        if mode == "baseline-eager":
            continue
        current = json.loads((args.output / f"{mode}.json").read_text())
        if current["profile"] != baseline["profile"]:
            raise RuntimeError(f"{mode}: launch configuration differs from baseline")
        compare_outputs(current, baseline, mode)


if __name__ == "__main__":
    main()
