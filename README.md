# SGLang-HCU-Mono

## Introduction

SGLang-HCU-Mono is an opt-in SGLang plugin for DeepSeek V4.1 Flash text
inference on Hygon gfx938 GPUs. It follows the K1, K2i and K2 stage boundaries
and test conventions of sgl-amd-mono. DAS loads the plugin through
`sglang.srt.plugins` and selects it with `--monokernel-backend hcu`.
[AMD reference implementation](https://github.com/sgl-project/sgl-amd-mono/tree/587b24fb5421fc6abd5bad47aa337ac56977a610)

## Features

### Supported models

| Model | GPU | Attention TP | Routed MoE | Verified service coverage |
| --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, channel-wise FP8 | 8 × gfx938, single node | 8 | TP8 with EP1, or EP8 | Ordinary decode, eager and graph, 1–4 decode rows |

On nmz26, DAS eager, HCU eager and HCU graph produced identical token IDs for
fixed batches of 1 and 4 and a greedy Chinese chat completion within each
topology. The tests confirmed LightOP dispatch on all eight ranks and decode
graph replay. [EP8 validation record](docs/deepseek_v41_ep8.md)

### Design

| Stage | LightOP HIP path exercised by the FP8 service | DAS path |
| --- | --- | --- |
| K1 | mHC input mixing and Sinkhorn | Projections and C1/C2 compressed KV writes |
| K2i | Paged FP4 index scoring | TopK dispatch |
| K2 | sqrtsoftplus expert routing and TopK | Sparse MLA, output projection, FP8 expert GEMMs and RCCL collectives |

DAS uses its graph key to select the stage hooks consistently across ranks.
Prefill and out-of-range decode use the DAS path. Individual operators also
fall back when the input layout or LightOP ABI is outside their coverage.

Fused K2i selection, the K2 mHC/RMSNorm boundary, Engram prefetch and DSpark
optimizations are opt-in experiments. The coverage report tracks service hits,
operator-only results, fallback reasons and fix priorities. The performance
report records the paired graph runs and the outstanding long-context
precision checks. [Operator coverage](docs/deepseek_v41_operator_coverage.md) ·
[Performance and precision](docs/deepseek_v41_performance.md)

## Quick Start

### Requirements

- One node with eight gfx938 GPUs. The nmz26 validation used the
  `20261120-1024-dpskv4` image with DTK 2604.1, Python 3.10 and Torch 2.11.
- The `sglang-das` checkout at `f0de515` and a gfx938 wheel from the
  companion LightOP branch `feat/sgl-hcu-mono-dsv41-gfx938`.
  [DAS baseline](https://github.com/HYGON-AI/sglang-das/tree/f0de51511084fe84109de22af71b87e2be958dd6)
- The full checkpoint at
  `/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head`.
  Set `DEEPSEEK_V41_FLASH_MODEL_PATH` if it is mounted elsewhere.

Inside the cluster container, the three checkouts sit under
`/home/projects/lightop-repo/sglang-mono-repo` as `sgl-hcu-mono`,
`sglang-das` and `lightop-mono-dsv41-gfx938`.

### Installation

Run the commands from the `sgl-hcu-mono` checkout. If a compatible wheel
already exists, set `LIGHTOP_WHEEL_DIR` to the directory containing that wheel
and skip the build step.

```sh
cd /home/projects/lightop-repo/sglang-mono-repo/sgl-hcu-mono
LIGHTOP_WHEEL_DIR=$(mktemp -d /tmp/lightop-dsv41-gfx938.XXXXXX)
mkdir "$LIGHTOP_WHEEL_DIR/source"
cp -r ../lightop-mono-dsv41-gfx938/. "$LIGHTOP_WHEEL_DIR/source/"
PYTORCH_ROCM_ARCH=gfx938 MAX_JOBS=12 python3 -m pip wheel \
    --no-deps --no-build-isolation -w "$LIGHTOP_WHEEL_DIR" "$LIGHTOP_WHEEL_DIR/source"
```

Install the wheel and plugin entry-point metadata in the isolated runtime.

```sh
export SGL_HCU_RUNTIME=/tmp/sgl-hcu-mono-runtime
plugin_source=$(mktemp -d /tmp/sgl-hcu-mono-package.XXXXXX)
cp -r pyproject.toml LICENSE NOTICE sgl_hcu_mono "$plugin_source/"
python3 -m pip install --no-deps --no-build-isolation \
    --target "$SGL_HCU_RUNTIME" "$LIGHTOP_WHEEL_DIR"/lightop-*.whl "$plugin_source"
```

### FP8 TP8 with the DAS registry

The launcher resolves the sibling `sglang-das` checkout by default.
Set `DAS_ROOT` if it is elsewhere. On nmz26, use per-rank Engram host tables
and the validated memory settings.

```sh
export RCCL_MODEL_MATCHING_DISABLE=1
export SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE=0
export MEM_FRACTION_STATIC=0.85
export MOE_EP_SIZE=8
bash scripts/serve_fp8_tp8.sh hcu-graph
```

The launcher listens on `127.0.0.1:10128` by default and uses DAS Triton
with the checkpoint's channel-wise FP8 weights. Set `MOE_EP_SIZE=1` for
TP-sharded experts. Use `baseline-eager` or `baseline-graph` for DAS
comparisons and `hcu-eager` to inspect stage dispatch without graph capture.

```sh
curl -fsS http://127.0.0.1:10128/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "default",
        "messages": [{"role": "user", "content": "成都有哪些景点？给我用中文简单介绍一下"}],
        "temperature": 0,
        "max_tokens": 100,
        "stream": false
    }'
```

### Legacy plugin

For the earlier nmz22 image, install the plugin into the container environment
and enable it with `SGLANG_HCU_MONO_DSV41=1`. Use this entry point separately
from `--monokernel-backend hcu`. The relevant LightOP switches depend on the
SGLang call sites exercised by the deployment.

```sh
python3 -m pip install --no-deps --no-build-isolation -e .
export SGLANG_PLUGINS=sgl_hcu_mono
export SGLANG_HCU_MONO_DSV41=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER=1
```

## Testing

### Operator checks

Run the unit, kernel and plugin tests inside the validation container from the
repository root. The K1 and K2 checks cover widths 1–48 by default. Set
`MONO_CI_QUICK_KERNELS=1` for the community PR widths. The K2 distributed
check covers RCCL and graph replay and also supports TP2 and TP4.

```sh
export PYTHONPATH="${DAS_ROOT:-$PWD/../sglang-das}/python:$PWD:$PWD/test/kernels:${SGL_HCU_RUNTIME:-/tmp/sgl-hcu-mono-runtime}"
HIP_VISIBLE_DEVICES=0 python3 -m pytest -q test/unit test/kernels test/e2e/test_deepseek_v41_plugin.py
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m torch.distributed.run \
    --standalone --nproc-per-node 8 test/kernels/deepseek_v41/check_k2.py
```

### Service parity

Stop the interactive server before running the parity check. In the Quick
Start environment, the script runs DAS eager, HCU eager and HCU graph
sequentially. It compares token IDs for batch 1, a single scheduler batch of
four pretokenized prompts, and the greedy Chinese chat completion.

```sh
python3 scripts/check_fp8_tp8.py --chat-prompts --request-timeout 600 \
    --output .runtime/fp8-ep8/local-acceptance
```

The legacy service suite contains the community GSM8K, KL and passkey recipes.
Run it in the earlier nmz22 environment with all eight GPUs reserved.
[Legacy service tests](test/e2e/test_deepseek_v41_server.py) ·
[Validation status by configuration](docs/deepseek_v41_operator_coverage.md)

```sh
export DEEPSEEK_V41_FLASH_MODEL_PATH=/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8
SGL_HCU_MONO_RUN_MODEL_TESTS=1 python3 -m pytest -q test/e2e/test_deepseek_v41_server.py
```

### Performance

Compare DAS graph and HCU graph with the same checkpoint, topology and
workload. The harness saves dispatch logs, generation checks and timing
curves. The results document also includes the 64K fake-prefill command.
[Benchmark commands and results](docs/deepseek_v41_performance.md)

```sh
python3 scripts/bench_fp8_tp8.py --modes baseline-graph hcu-graph \
    --input-lengths 4096 --concurrency 1 4 --output-length 32 --repeats 3 \
    --verify-generations --output .runtime/performance/graph-baseline
```

## Repository Structure

```text
sgl_hcu_mono/
├── common/                  Device detection and LightOP ABI
└── deepseek_v41/
    ├── spec.py              Stage hooks and input requirements
    ├── registry.py          DAS monokernel registration
    ├── gfx938/              Attention, indexer and stage implementations
    └── glue/                Dispatch integration
scripts/                     Launch, accuracy and benchmark tools
test/
├── unit/                    Plugin and dispatch behavior
├── kernels/                 Numerical comparisons and graph replay
└── e2e/                     Plugin and service checks
docs/                        Operator coverage, validation and performance
```

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for upstream attributions.
