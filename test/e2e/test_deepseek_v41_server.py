# SPDX-License-Identifier: Apache-2.0
"""Optional TP8 service parity, using sgl-amd-mono 48b650ef's V4.1 recipe."""

from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest
import requests

MODEL = os.environ.get(
    "DEEPSEEK_V41_FLASH_MODEL_PATH",
    "/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8",
)
URL = os.environ.get("SGL_HCU_MONO_TEST_URL", "http://127.0.0.1:29641")
LONG_PROMPT_TOKENS = (18000, 21000, 24000, 27000)
PASSKEY = "4861372950"

pytestmark = pytest.mark.skipif(
    os.environ.get("SGL_HCU_MONO_RUN_MODEL_TESTS") != "1",
    reason="requires exclusive use of the eight gfx938 devices and model weights",
)


@pytest.fixture(scope="module", params=[(False, False), (True, False), (False, True), (True, True)])
def server(request):
    from sglang.test.test_utils import popen_launch_server, terminate_and_kill_process_tree

    enabled, dspark = request.param
    assert Path(MODEL, "config.json").is_file()
    args = [
        "--trust-remote-code", "--language-only", "--tp-size", "8",
        "--context-length", "32768",
        "--mem-fraction-static", os.environ.get("SGL_HCU_MONO_MEM_FRACTION", "0.85"),
        "--cuda-graph-max-bs-decode", "16" if dspark else "64",
        "--max-running-requests", "16" if dspark else "56",
    ]
    if dspark:
        args.extend(("--speculative-algorithm", "DSPARK", "--speculative-dspark-block-size", "5"))
    env = {
        **os.environ,
        "SGLANG_USE_FP8_W8A8_MOE": "1",
        "SGLANG_USE_LIGHTOP": "1",
        "SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER": "1",
        "SGLANG_HCU_MONO_DSV41": str(int(enabled)),
        "SGLANG_PLUGINS": "sgl_hcu_mono",
    }
    with ExitStack() as stack:
        logs = tuple(
            stack.enter_context(tempfile.NamedTemporaryFile("w+"))
            for _ in range(2)
        )
        process = popen_launch_server(
            MODEL, URL, timeout=3600, other_args=args, env=env,
            return_stdout_stderr=logs,
        )
        stack.callback(terminate_and_kill_process_tree, process)
        yield enabled, dspark, logs


def _generate(input_ids, count, start=-1):
    requests.post(URL + "/flush_cache", params={"timeout": 30}, timeout=40).raise_for_status()
    result = requests.post(
        URL + "/generate",
        json={
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0, "max_new_tokens": count, "ignore_eos": True,
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": start,
        },
        timeout=3600,
    )
    result.raise_for_status()
    return result.json()


def test_gsm8k_past_community_width(server):
    from sglang.test.few_shot_gsm8k import run_eval

    _, dspark, _ = server
    args = SimpleNamespace(
        num_shots=8, data_path=None, num_questions=200, parallel=12 if dspark else 56,
        max_new_tokens=512, host="127.0.0.1", port=int(URL.rsplit(":", 1)[-1]),
    )
    assert run_eval(args)["accuracy"] > 0.85


def test_covered_steps_match_prefill(server):
    from sglang.test.kl_test_utils import test_input_output_logprobs_match_helper

    test_input_output_logprobs_match_helper(
        URL, {MODEL: {"kl_div": 0.03}}, MODEL, max_samples=8,
        max_new_tokens=256, trust_remote_code=True,
    )
    enabled, _, logs = server
    emitted = "".join(Path(log.name).read_text() for log in logs)
    marker = "sgl_hcu_mono deepseek_v41 gfx938"
    assert (marker in emitted) is enabled


def _long_prompts():
    from sglang.test.kl_test_utils import get_input_ids

    corpus = get_input_ids(tokenizer_path=MODEL, num_samples=48, trust_remote_code=True)
    tokens = [token for prompt in corpus for token in prompt]
    prompts, offset = [], 0
    for length in LONG_PROMPT_TOKENS:
        prompts.append(tokens[offset:offset + length])
        offset += length // 2
    assert tuple(map(len, prompts)) == LONG_PROMPT_TOKENS
    return prompts


def test_long_prompts_match_prefill_and_find_passkey(server):
    from sglang.test.kl_test_utils import compare_kl_divergence
    from sglang.srt.hf_transformers.tokenizer import get_tokenizer

    _, dspark, _ = server
    if not dspark:
        pytest.skip("community long-context recipe uses DSpark")
    prompts = _long_prompts()
    decoded = _generate(prompts, 128)
    outputs = [
        [record[0] for record in reply["meta_info"]["output_token_logprobs"]]
        for reply in decoded
    ]
    prefill = _generate(
        [prompt + reply["output_ids"] for prompt, reply in zip(prompts, decoded)],
        0, start=0,
    )
    inputs = [
        [record[0] for record in reply["meta_info"]["input_token_logprobs"]][-len(output):]
        for reply, output in zip(prefill, outputs)
    ]
    compare_kl_divergence(
        input_logprobs=inputs, output_logprobs=outputs,
        ACC_THRESHOLDS={MODEL: {"kl_div": 0.06}}, model_name=MODEL, test_name="long prompts",
    )
    tokenizer = get_tokenizer(MODEL, trust_remote_code=True)
    needle = tokenizer.encode(
        f" The passkey is {PASSKEY}. Remember it: {PASSKEY}. ", add_special_tokens=False
    )
    question = tokenizer.encode(" What is the passkey? The passkey is", add_special_tokens=False)
    prompt = prompts[1]
    cut = len(prompt) // 5
    reply = _generate(prompt[:cut] + needle + prompt[cut:] + question, 16)
    assert PASSKEY in reply["text"]
