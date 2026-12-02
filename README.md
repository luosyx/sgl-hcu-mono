# SGLang DeepSeek V4.1 stages for gfx938

This package is an opt-in SGLang general plugin for DeepSeek V4.1 Flash text
inference. Its K1, K2i and K2 entry points use LightOP HIP kernels on gfx938.
See [operator coverage](docs/deepseek_v41_operator_coverage.md) for the exact
dispatch conditions and test results.

## FP8 TP8 with the DAS registry

The TP8 launcher uses the DAS checkout at
`/home/projects/lightop-repo/sglang-mono-repo/sglang-das`. It selects the
channel-wise FP8 checkpoint with FP8 `wo_a`, LM head and Markov head, and
accepts `baseline-eager`, `hcu-eager` or `hcu-graph`. The HCU modes select
`--monokernel-backend hcu` for ordinary decode rows 1–4.

In the DTK 2604 container, install the gfx938 LightOP wheel and plugin
metadata in the isolated runtime. Pass the LightOP wheel built using the
recipe below, or use the existing copy under `.runtime/lightop-wheels`.

```sh
cd /home/projects/lightop-repo/sglang-mono-repo/sgl-hcu-mono
plugin_source=$(mktemp -d /tmp/sgl-hcu-mono-package.XXXXXX)
cp -r pyproject.toml LICENSE NOTICE sgl_hcu_mono "$plugin_source/"
python3 -m pip install --no-deps --no-build-isolation \
    --target /tmp/sgl-hcu-mono-runtime .runtime/lightop-wheels/*.whl "$plugin_source"
```

On nmz26 (96 GiB per GPU), use per-rank Engram host tables. The check runs the
three modes sequentially and compares batch 1, batch 4 and the greedy Chinese
chat completion. It submits the four pre-tokenized requests as one scheduler
batch. The server defaults to `127.0.0.1:10128`. The launcher uses
the DAS Triton MoE runner with canonical channel-wise FP8 weights. The HCU
Marlin packer requires 64-column alignment, while this checkpoint's TP8 MoE
down-projection has 288 columns per rank.

```sh
export RCCL_MODEL_MATCHING_DISABLE=1
export SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE=0
export MEM_FRACTION_STATIC=0.85
python3 scripts/check_fp8_tp8.py --output .runtime/fp8-tp8-nmz26/token-batch
```

To run one server interactively in the same environment, use
`bash scripts/serve_fp8_tp8.sh hcu-graph`.

The [EP8 delivery record](docs/deepseek_v41_ep8.md) tracks validation with
TP8 attention and expert-sharded MoE.
The [FP8 performance comparisons](docs/deepseek_v41_performance.md) define
the paired graph runs and the candidate checks.

## Install on nmz22

Use the `luoyao_sglang_img1030_sgl-hcu-mono` container. The checkout is mounted
at `/home/projects/lightop-repo/sglang-mono-repo/sgl-hcu-mono`. The companion
LightOP branch is `feat/sgl-hcu-mono-dsv41-gfx938` in
`/home/projects/lightop-repo/sglang-mono-repo/lightop-mono-dsv41-gfx938`, based on
`183d217235e539ee255ef220424fb06d73501680`.

```sh
cd /home/projects/lightop-repo/sglang-mono-repo/sgl-hcu-mono
python3 -m pip install --no-deps --no-build-isolation -e .
export SGLANG_HCU_MONO_DSV41=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER=1
```

SGLang discovers the entry point through `sglang.srt.plugins`. If the deployment
uses the `SGLANG_PLUGINS` allowlist, add `sgl_hcu_mono` to it. The HCU runtime
still chooses the model backend, weight loading, attention path and collectives.
Its switches for the LightOP paged indexer and LightOP MoE routing need to be
enabled to reach those SGLang call sites. Set `SGLANG_HCU_MONO_DSV41=0` to compare
against the same SGLang deployment with the plugin disabled.

## Verify

```sh
python3 -m pytest -q test/unit test/kernels test/e2e/test_deepseek_v41_plugin.py

PYTHONPATH=.:test/kernels torchrun --standalone --nproc-per-node 2 test/kernels/deepseek_v41/check_k2.py
PYTHONPATH=.:test/kernels torchrun --standalone --nproc-per-node 4 test/kernels/deepseek_v41/check_k2.py
```

Set `MONO_CI_QUICK_KERNELS=1` to use the community PR widths. By default the
K1 and K2 synthetic checks use all 48 widths.

For model service tests, reserve the eight devices on nmz22 and use the full
local checkpoint. The test starts and shuts down the baseline and plugin
servers separately, using the community GSM8K, KL and passkey recipe.

```sh
export DEEPSEEK_V41_FLASH_MODEL_PATH=/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8
SGL_HCU_MONO_RUN_MODEL_TESTS=1 python3 -m pytest -q test/e2e/test_deepseek_v41_server.py
```

## Build the companion LightOP wheel

Inside the container, build the dedicated branch for gfx938 in a temporary
directory owned by the build user. This also avoids producing HIP build files
in the shared source checkout.

```sh
lightop_build_dir=$(mktemp -d /tmp/lightop-dsv41-gfx938.XXXXXX)
mkdir "$lightop_build_dir/source"
cp -r /home/projects/lightop-repo/sglang-mono-repo/lightop-mono-dsv41-gfx938/. "$lightop_build_dir/source/"
cd "$lightop_build_dir/source"
PYTORCH_ROCM_ARCH=gfx938 MAX_JOBS=12 python3 -m pip wheel --no-deps --no-build-isolation -w "$lightop_build_dir" .
python3 -m pip install --no-deps --target "$lightop_build_dir/runtime" "$lightop_build_dir"/*.whl
export PYTHONPATH="$lightop_build_dir/runtime:${PYTHONPATH:-}"
```
