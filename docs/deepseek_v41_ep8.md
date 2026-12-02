# DeepSeek V4.1 Flash FP8 · EP8 交付记录

目标是单节点 8 张 gfx938，保留 attention TP8，routed MoE 使用 EP8。沿用 `DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head`、DAS `f0de515` 和 DTK 2604.1 容器。[EP8 参考链接](https://chatgpt.com/s/cx_6b0f756ab778819181a663a5e2ec1637)

| 阶段 | 验收项 | 当前结果 |
| --- | --- | --- |
| attention TP8 + MoE TP8 | 固定 batch 1/4 和中文对话。HCU eager 检查算子命中，HCU graph 检查图重放 | **已验收**。`219f49f` 对应的 nmz26 日志和响应在 `.runtime/fp8-tp8-nmz26/token-batch`。三组服务的生成 token ID 和 100-token 回答一致。 |
| attention TP8 + MoE EP8，DAS eager | 验证标准文本生成、专家切分、完整权重加载和同序列数值对照 | **常规文本验收通过**。八个 rank 均使用 `E=48,N=2304`。对话模板 batch 1/4 的平均 KL 估计值 `0.00663`，成都对话 `0.01187`。忽略 EOS 的跨拓扑压力用例仍有差异。 |
| attention TP8 + MoE EP8，HCU eager | 在同一 EP8 baseline 下验证 token 和对话，记录各 rank 的 LightOP 命中和路由回退 | **已验收**。batch 1/4 和成都对话逐 token 一致，八个 rank 都实际命中 K1、K2i 和 K2。 |
| attention TP8 + MoE EP8，HCU graph | 对照 EP8 eager 的输出，确认实际 graph replay，记录显存与 decode 用时 | **已验收**。八个 rank 均捕获 1–4 行。实际 decode 记录图重放，两次 batch 4 及成都对话的生成 token ID 均与 DAS EP8 eager 一致。 |

## DAS EP8 eager

EP8 预期每 rank 有 48 个完整的 routed experts，专家中间宽度为 2304。标记通过时需要逐 rank 的权重和分组证据。该配置使用 DAS 的本地专家映射、Triton 计算和 TP 归约。

下面是忽略 EOS 的跨拓扑压力用例。在 `luoyao_sglang_img1120_dev` 容器内从仓库根目录执行。四个固定 prompt 预先分词，DAS 将四条请求作为同一个批次提交。

```sh
export RCCL_MODEL_MATCHING_DISABLE=1
export SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE=0
export MEM_FRACTION_STATIC=0.85
export MOE_EP_SIZE=8
python3 scripts/check_fp8_tp8.py \
    --modes baseline-eager \
    --tp8-reference .runtime/fp8-tp8-nmz26/token-batch/baseline-eager.json \
    --output .runtime/fp8-ep8/das-eager
```

脚本保存启动日志、显存采样和 JSON 响应，并与已验收的 EP1 基线比较。若出现 token 差异，需要定位首个分叉及其 logits，再判定跨拓扑的数值结果。

2026-12-02 首次实卡运行在 `.runtime/fp8-ep8/das-eager`。日志显示 `TP0 EP0` 至 `TP7 EP7` 均完成权重加载，权重显存约 73.04 GiB/卡。`/health` 和 `/tokenize` 返回 200，首次 `/generate` 等待 180 秒后由对照脚本关闭服务。

相同配置用 `--request-timeout 600` 复测，输出位于 `.runtime/fp8-ep8/das-eager-retry`。首请求堆栈观察到 EP8 的 Triton MoE 对齐 kernel 正在编译，该请求随后返回 200。batch 1 从第 4 个生成 token 起分叉。batch 4 的前三行从第 2、6、4 个 token 起分叉，第四行的 16 个 token ID 完全一致。两组中文回答都介绍了宽窄巷子、锦里和武侯祠，措辞存在差异。`--score-reference` 让两种拓扑对同一批参考序列打分，原有逐 token 的严格对照仍保留。

同序列打分结果在 `.runtime/fp8-ep8/reference-scores` 下的 `ep1` 和 `ep8` 目录。两组都完成了参考序列的 prefill logprob 请求。以 EP1 为参考，按项目沿用的社区估计式 `expm1(EP1_logp - EP8_logp) - (EP1_logp - EP8_logp)` 计算。batch 1 的估计值为 `1.87514`，batch 4 的逐行估计值为 `5.05554`、`0.02290`、`3.69947`、`0.01384`。五行平均为 **`2.13338`**，高于 `0.03` 判据。最大单 token logprob 差值为 `4.22600`。

单卡探针使用 checkpoint 第 0 层的六个真实 FP8 专家及 channel-wise scale。batch 1/4 的全屏蔽输出为零，局部专家掩码与把相应 router weight 清零的结果逐元素一致。常规整宽 `2304` 的 EP 与 `8 × 288` TP 算术相对 L2 差异为 `3.04%` / `2.91%`。DAS Triton 对 down projection 的输入动态按 token 择取 FP8 scale。保持 EP 专家映射，在单卡上按 TP 的 8 个 `288` 通道分片分别计算并累加后，相对差异降到 `0.236%` / `0.231%`。结果在 `.runtime/fp8-ep8/triton-ffn-checkpoint-partition-quant.log`。该探针支持继续验证 down projection 的分组量化，模型全链路仍需复测。

将 8 组 scale 交给一次 grouped Triton down GEMM 的原型，把 batch 1/4 相对差异分别降到 `0.332%` 和 `0.327%`。实现通过 `SGLANG_HCU_EP8_MATCH_TP_QUANT=1` 显式开启，并检查 gfx938、TP8/EP8、48 个本地专家与 FP8 权重布局。单测验证了 scale 布局、原 kernel 配置和 EP1 回退，接入后的函数在相同六专家实卡探针中复现上述结果，日志在 `.runtime/fp8-ep8/triton-ffn-integrated-hook.log`。

单卡补测由 DAS 的 `HookRegistry.apply_hooks()` 安装 hook，核对 fused MoE 已使用更新后的函数。使用 48 个专家槽位、rank 0 的 6 个真实专家权重和模拟 EP8 拓扑，batch 1–4 的 graph replay 与 eager 逐元素相等。选中项全部屏蔽时输出为零。探针与日志分别为 `.runtime/fp8-ep8/verify-grouped-hook.py` 和 `verify-grouped-hook.log`。

```sh
export SGLANG_HCU_EP8_MATCH_TP_QUANT=1
ref=.runtime/fp8-tp8-nmz26/token-batch/baseline-eager.json
python3 scripts/check_fp8_tp8.py \
    --modes baseline-eager --request-timeout 600 \
    --tp8-reference "$ref" --score-reference "$ref" \
    --output .runtime/fp8-ep8/grouped-down-eager
```

整模型分组量化复测中八个 rank 均实际命中。batch 1/4 和中文对话均返回，但 batch 1 从第 3 个 token 开始分叉，batch 4 仅第 2、4 行逐 token 一致。原评分流程下五行平均 KL 估计值为 `11.87454`，其中 batch 4 第 1 行为 `50.16765`。两者均高于 `0.03` 判据，单层误差下降没有在整模型评分中复现。结果保存在 `.runtime/fp8-ep8/grouped-down-eager`。

冷 cache 对照在每次打分前执行 `/flush_cache`，同时测量同一份 EP1 对话输出 token 的 logprob。三组均使用同一 checkpoint，输出位于 `.runtime/fp8-ep8/cold-scores`。原始输入评分逐元素复现了清 cache 之前的结果。

| 实际路径 | 原始 batch 1/4 平均 KL 估计值 | 成都对话 100 token 平均 KL 估计值 |
| --- | ---: | ---: |
| DAS EP8 | `2.13338` | `0.01187` |
| DAS EP8 与分组量化 | `11.87454` | `0.01772` |

原始用例设置了 `ignore_eos=True`。两组对话评分都低于 `0.03`，普通 EP8 在两组比较里更接近 EP1。正常文本服务补测使用 `--chat-prompts` 编码相同四个问题，并在生成时遇到 EOS 即停止。EP1 使用 `--score-own-output` 保存参考，EP8 使用 `--score-reference` 对相同 token 评分。输出位于 `.runtime/fp8-ep8/formatted-prompts`。

标准对话模板的 batch 1/4 数值验收通过。EP1 batch 4 生成长度为 8、11、12、16。普通 EP8 的 batch 1 及 batch 4 第 1、3、4 行与 EP1 逐 token 一致，第 2 行生成措辞有差别。五行的 KL 估计值为 `0.00038`、`0.00055`、`0.02986`、`0.00050` 和 `0.00188`，均低于 `0.03`。成都对话的措辞有差异，同序列 KL 估计值为 `0.01187`。后续 HCU eager 和 graph 使用普通 EP8 Triton 作为同拓扑基线，比较生成 token 与对话。

## HCU EP8 eager

`--monokernel-backend hcu` 在 gfx938 接受 TP8、EP8、普通 MoE 通信和 Triton 专家计算。DAS 继续持有专家分片、映射和归约，HCU 用 K1、K2i 和 K2 hooks 处理符合条件的 decode 调用。EP 接入与分组量化实验相互独立，验收使用 DAS 原量化。

八卡日志与请求响应位于 `.runtime/fp8-ep8/hcu-eager`。batch 1/4 和成都对话的输出 token ID 与 DAS EP8 eager 基线逐个相同。八个 rank 均命中 LightOP mHC、FP4 分页评分和路由 TopK。EP8 配置及量化接入的四个单元测试通过。

## HCU EP8 graph

2026-12-02 在 nmz26 使用相同的权重、显存比例、参考请求与贪心设置。八个 rank 分别捕获 1、2、3、4 行的图，捕获日志均记录 K1、K2i、K2 的 LightOP 命中。两次预分词的 batch 4 请求均在服务端作为完整 4 行进入 prefill，生成 token ID 在两次请求间完全一致。调度器采样到 `#running-req: 1` 的 `cuda graph: True`。Graph 模式的 batch 1/4 和成都对话的 100 个生成 token ID 均与普通 EP8 eager 一致。HCU eager 和 graph 对同一组参考 token 做 prefill 评分，logprob 逐个相同。

| EP8 模式 | 启动期单卡显存采样峰值 | 成都对话从 prefill 日志到 HTTP 返回 |
| --- | ---: | ---: |
| DAS eager | 80489 MiB | 110 秒 |
| HCU eager | 80489 MiB | 113 秒 |
| HCU graph | 80884 MiB | 21 秒 |

用时取同一条 100-token 对话的服务日志时间差，包含解码和响应处理。验收日志、JSON、显存采样和核对摘要位于 `.runtime/fp8-ep8/hcu-graph`。

在同一容器复跑社区对齐的算子用例、单元测试与插件入口检查，共 **171 个用例通过**，包含 K1、K2i 和 K2 的数值验证。TP8 RCCL 合成用例验证了 **1–48 行**的路由索引、权重与 graph replay。日志位于 `.runtime/fp8-ep8/kernel-regression`。

## 复现 EP8 常规文本验收

沿用上文的 DAS EP8 环境变量和仓库根目录。依次启动三组服务，沿用同一份 EP8 eager 参考。脚本保存权重与分派日志、显存采样、生成 token、中文对话和参考序列的 logprob。

```sh
export MOE_EP_SIZE=8 SGLANG_HCU_EP8_MATCH_TP_QUANT=0
out=.runtime/fp8-ep8/local-acceptance
python3 scripts/check_fp8_tp8.py \
    --modes baseline-eager --chat-prompts --request-timeout 600 \
    --score-own-output --output "$out"
for mode in hcu-eager hcu-graph; do
    python3 scripts/check_fp8_tp8.py \
        --modes "$mode" --chat-prompts --request-timeout 600 \
        --score-reference "$out/baseline-eager.json" --output "$out" || exit
done
```

跨拓扑文本精度对照使用同样的环境和对话输入。EP1 先生成并打分，EP8 再给同一组 token 打分。

```sh
out=.runtime/fp8-ep8/cross-topology
MOE_EP_SIZE=1 python3 scripts/check_fp8_tp8.py \
    --modes baseline-eager --chat-prompts --request-timeout 600 \
    --score-own-output --output "$out/ep1"
MOE_EP_SIZE=8 python3 scripts/check_fp8_tp8.py \
    --modes baseline-eager --chat-prompts --request-timeout 600 \
    --score-reference "$out/ep1/baseline-eager.json" --output "$out/ep8"
```

在相同容器和仓库目录内复跑算子用例与 TP8 RCCL。

```sh
export PYTHONPATH="/home/projects/lightop-repo/sglang-repo-main/sglang-das/python:$PWD:$PWD/test/kernels:/tmp/sgl-hcu-mono-runtime"
HIP_VISIBLE_DEVICES=0 python3 -m pytest -q test/unit test/kernels test/e2e/test_deepseek_v41_plugin.py
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m torch.distributed.run \
    --standalone --nproc-per-node 8 test/kernels/deepseek_v41/check_k2.py
```
