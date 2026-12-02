#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
das_root=${DAS_ROOT:-"$repo/../sglang-das"}
if [[ -z ${DAS_ROOT:-} && ! -d "$das_root/python" ]]; then
    das_root="$repo/../sglang-repo-main/sglang-das"
    if [[ ! -d "$das_root/python" ]]; then
        das_root="$repo/../../sglang-repo-main/sglang-das"
    fi
fi
runtime=${SGL_HCU_RUNTIME:-/tmp/sgl-hcu-mono-runtime}
checkpoint=${DEEPSEEK_V41_FLASH_MODEL_PATH:-/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head}

ep_size=${MOE_EP_SIZE:-1}
case "$ep_size" in
    1|8) ;;
    *) echo "MOE_EP_SIZE must be 1 or 8" >&2; exit 2 ;;
esac

server_mode=${1:-baseline-eager}
case "$server_mode" in
    baseline-eager) mode=(--disable-cuda-graph) ;;
    baseline-graph) mode=() ;;
    hcu-eager) mode=(--monokernel-backend hcu --disable-cuda-graph) ;;
    hcu-graph) mode=(--monokernel-backend hcu) ;;
    hcu-legacy-graph) mode=() ;;
    *) echo "Expected baseline-eager, baseline-graph, hcu-eager, hcu-graph or hcu-legacy-graph" >&2; exit 2 ;;
esac
if (($#)); then
    shift
fi
test -f "$das_root/python/sglang/srt/monokernels/spec.py"
test -f "$checkpoint/config.json"
test -d "$runtime/lightop"

export PYTHONPATH="$das_root/python:$repo:$runtime"
export SGLANG_PLUGINS=sgl_hcu_mono
if [[ $server_mode == hcu-legacy-graph ]]; then
    export SGLANG_HCU_MONO_DSV41=1
else
    unset SGLANG_HCU_MONO_DSV41
fi
export SGLANG_DSV41_CHANNELWISE_FP8_RUNTIME=auto
export SGLANG_USE_LIGHTOP=1 SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER=1
# The checkpoint's TP8 down-projection has 288 columns. The HCU Marlin
# packer needs a multiple of 64, so use DAS Triton with canonical weights.
export SGLANG_USE_FP8_W8A8_MOE=${SGLANG_USE_FP8_W8A8_MOE:-0} SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE=${SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE:-0}
export SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

exec python3 -m sglang.launch_server \
    --model-path "$checkpoint" --served-model-name default \
    --tp-size 8 --language-only --trust-remote-code \
    --host 127.0.0.1 --port "${PORT:-10128}" \
    --context-length 4096 --max-running-requests 4 \
    --cuda-graph-max-bs-decode 4 --mem-fraction-static "${MEM_FRACTION_STATIC:-0.80}" \
    --moe-runner-backend triton \
    --disable-custom-all-reduce --skip-server-warmup \
    --ep-size "$ep_size" --moe-a2a-backend none \
    ${mode[@]+"${mode[@]}"} "$@"
