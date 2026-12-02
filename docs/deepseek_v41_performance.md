# DeepSeek V4.1 Flash FP8 性能对照

基线固定为 gfx938 单节点 Attention TP8 + MoE EP8、同一权重、DAS `f0de515` 和同一组 decode graph 宽度。每个候选独立切换，先记录完成请求数和输出 token 数，再比较逐轮和中位数。NVIDIA `sgl-nvidia-mega` 的 V4.1 路径主要覆盖 DSpark verify 和 draft。参考其融合边界和逐项消融。 [NVIDIA V4.1 模型文档](https://github.com/sgl-project/sgl-nvidia-mega/blob/main/docs/models/deepseek_v41.md)

DAS graph 与 HCU graph 使用同一图引擎。DAS 原 forward 已调用 LightOP 的分页 FP4 scorer，HCU K2i 挂钩目前也调用该 kernel。K2i 的新增收益要用独立候选对照验证。

| 方向 | 当前可测的独立候选 | 后续需要验证的工作 |
| --- | --- | --- |
| K2i 分页 FP4 indexer | `k2i-topk` 对照 DAS 的 LightOP TopK 选择。`wide-decode` 将 HCU 的实验 graph 范围扩到已有算子用例覆盖的 48 行 | 完成 FP4 评分到物理页索引的一体化 HIP 路径。确保 64K 下选页、ties 和 padding 等价。DAS 的 compact 路径本来就调用同一个 LightOP TopK，因此要确认对照两组实际进入的实现。 |
| K2 专家计算 | `k2-fp8-experts` 对照普通 Triton。EP8 每 rank 持有 48 个完整专家，`w2` 输入宽度为 2304 | gfx938 64 CU 的 GEMM1/2 Marlin 配置缺失。补齐配置后，用实际路由重放核对权重打包、激活量化和 GEMM1/2。 |
| K2 稀疏 MLA 和边界 | `k2-mla-gather` 单独对照 LightOP BF16 gather。`k2-mhc-boundary` 单独对照 DAS 的融合 mHC post/norm | 用 profile 检查 gather、MLA 和 RCCL 的关键路径。保留既有 KV 布局，按结果决定是否融合逆 RoPE、`wo_a` 或进一步做归约重叠。 |
| K1 KV 写入和 Engram | V4 写入保留单算子对照。整模型可独立测试 `k1-small-ops` 和 `k1-engram-gate` | gfx938 的 C1/C2 decode 走 DAS 自带压缩融合。后续写入优化应比较完整 C1/C2 链路。Engram 旁路 stream 预取需要验证输出、读写依赖和收益。 |
| DSpark | `dspark-target-verify` 两组都启用 DSpark block 5。候选组用现有通用插件的 target verify hook 路径 | 继续验证 draft、accept、KV commit 和 Markov，以及最终 token 和平均接受长度。 |

候选为独立对照入口。服务验收仍以 1–4 行为默认。

## K1 V4 压缩写入内核曲线

2026-12-02 在 nmz22 的 gfx938 上对比 DAS 的 HIP RoPE、fake quant 和分页写入，与 LightOP 融合写入。每个行宽测五轮，缓存整页逐字节一致。以下取各路径的 GPU event 时间中位数，降幅按这两个中位数计算。

| 行数 | DAS 分离写入（µs） | LightOP 融合写入（µs） | 耗时下降 |
| ---: | ---: | ---: | ---: |
| 1 | 4.90 | 3.64 | 25.62% |
| 2 | 4.96 | 3.67 | 25.93% |
| 4 | 4.99 | 3.68 | 26.23% |
| 8 | 5.00 | 3.68 | 26.36% |
| 16 | 4.98 | 3.68 | 26.11% |
| 32 | 5.15 | 3.76 | 26.90% |
| 48 | 5.27 | 3.83 | 27.18% |

这些是写入内核的用时，整模型精度和 TPOT 另外验收。 [性能曲线](../.runtime/performance/nmz22-graph-4096-direct-ids-20261202/v4-store-kernel.png) · [逐轮数据](../.runtime/performance/nmz22-graph-4096-direct-ids-20261202/v4-store-kernel.csv)

## nmz26 同图整模型曲线

2026-12-02 在 nmz26 用两组相同的 Attention TP8 + MoE EP8、4096 输入 token 和 32 输出 token 测试。客户端直接发送 token IDs，每种并发三轮。十二轮全部通过输入、输出数量检查，两个服务均记录了 decode graph replay。表中为三轮中位数。

| 客户端并发 | DAS / HCU 输出吞吐（tok/s） | DAS / HCU TPOT（ms） | TPOT 下降 |
| ---: | ---: | ---: | ---: |
| 1 | 1.97 / 4.02 | 241.1 / 184.2 | 23.6% |
| 4 | 6.96 / 8.70 | 364.5 / 271.7 | 25.4% |

短提示 batch 1/4 和成都对话逐 token 一致。4K 重复提示的前七个输出 token 一致，第八个分别为 DAS `2069` 和 HCU `372`，因此整模型精度门槛未通过。性能结果保留，候选仍需显式开启。 [整模型曲线](../.runtime/performance/nmz26-graph-4096-direct-ids-20261202/das-vs-hcu-graph.png) · [配对数据](../.runtime/performance/nmz26-graph-4096-direct-ids-20261202/bench/comparison.csv) · [精度状态](../.runtime/performance/nmz26-graph-4096-direct-ids-20261202/bench/accuracy-status.json)

关闭 mHC 替换的独立 HCU graph 探针保留了其他挂钩。第八步仍选 `372`，其 logprob 为 `-2.2151`，`2069` 为 `-2.4026`。单独关闭 mHC 没有恢复初次 DAS 的输出。 [mHC 消融快照](../.runtime/performance/nmz26-mhc-ablation-precision-20261202/probe/hcu-graph/accuracy.json)

独立复跑 DAS graph 时，普通生成和清缓存后的 logprob 探针在第八步均选 `372`，与初次 DAS 的 `2069` 不同。复测的 top-5 中，`372` 和 `2581` 的 logprob 同为 `-1.9253`。同一后端的输出也会变化，现有证据不足以将该处差异归因于 HCU。严格精度验收状态保留。 [DAS 复测快照](../.runtime/performance/nmz26-das-graph-precision-repeat-20261202/probe/baseline-graph/accuracy.json)

## nmz26 K1 V4 压缩写入独立对照

首轮服务完成图捕获，未记录压缩 KV 挂钩。将候选挂钩移到 monokernel 构建期后，八个 rank 均安装挂钩，LightOP V4 写入仍未命中。DAS `f0de515` 在 HCU 上启用 `DeepseekV41Compressor.use_fused_compress`，真实 C1/C2 decode 经 `_low_ratio_compress_fused` 使用 DAS 的归一化、RoPE、量化和写入融合。候选挂钩针对的 `_low_ratio_compress_torch` 路径未参与该次 decode。两轮均提前结束，未计入服务曲线。撤销这条实验挂钩，保留单算子测量。 [首轮日志](../.runtime/performance/nmz26-k1-v4-store-4096-20261202/bench/hcu-graph/server.log) · [重跑日志](../.runtime/performance/nmz26-k1-v4-store-4096-retry-20261202/bench/hcu-graph/server.log)

## nmz26 K2 FP8 专家计算独立对照

在同一 HCU graph 配置下开启 `SGLANG_USE_FP8_W8A8_MOE=1`。48 个分片加载完成后，宽度 4 的 decode graph 捕获进入 `fused_moe_fp8_w8a8`，在检查 GEMM1 的 `BLOCK_SIZE_M` 时退出。按实际 checkpoint 形状和 64 CU 设备复测，图宽 1–4 的 GEMM1/2 查询均返回空配置。GEMM1 权重的逻辑尺寸为 `(4608, 5120)`，GEMM2 为 `(5120, 2304)`，每 rank 48 个专家，TopK 为 6。候选没有生成性能样本，默认使用 DAS Triton。 [服务调用栈](../.runtime/performance/nmz26-k2-fp8-experts-4096-20261202/bench/hcu-graph/server.log) · [LightOP 配置探针](../.runtime/performance/nmz26-k2-fp8-experts-4096-20261202/marlin-config-probe.log)

## K2i 分块选择与物理页索引

`SGLANG_HCU_DSV41_COMPACT_TOPK=1` 允许 HCU decode 的紧凑候选表消费者运行 LightOP 分块评分和精确 Top512。核内暂存每 2048 个位置的分数，只写出每块 512 个键。并行合并后按逻辑 ID 升序写入物理槽位，并列分数优先保留较小 ID。短行直接映射并填 `-1`。候选源层沿用 DAS 发布逻辑。

nmz26 的 64K dense 与 8-slot 表测试覆盖混合长度、空行、并列和 graph replay，两项均通过。下表为五轮 GPU event 中位数，基线为已有 LightOP 分页评分和 Top512。所有已测点的候选耗时均较高，实验开关默认关闭。 [逐轮数据](../.runtime/performance/nmz26-dsv41-opt-20261202/k2i-compact-topk.csv)

| 行数 | 4K 基线 / 融合（µs） | 8K 基线 / 融合（µs） | 16K 基线 / 融合（µs） | 64K 基线 / 融合（µs） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 33.74 / 111.31 | 39.66 / 121.37 | 52.52 / 134.21 | 76.94 / 152.28 |
| 4 | 32.54 / 111.32 | 53.02 / 122.27 | 67.02 / 134.82 | 154.10 / 193.10 |

在装载新 LightOP 的 gfx938 容器内，从 LightOP 仓库根目录运行 `HIP_VISIBLE_DEVICES=0 python3 test/benchmarks/benchmark_paged_mqa_topk_fp4.py`。

## K1 Engram 旁路预取

`k1-engram-prefetch` 在 decode 计算得到哈希后，在独立 HIP stream 上预先读取各层的 per-rank 主机表。原 stream 按层等待各自的事件，再做原有 TP 归约和 WKV 投影。这个顺序保留了 RCCL 的发起次序。prefill、DP attention、CP 和非 per-rank 表走 DAS 自带路径。图重放测试验证了每次都读取更新后的哈希。

nmz26 的八个 rank 均记录预取命中。与先前同配置的 HCU graph 逐轮比较，六轮的 TPOT 都下降。下面是各并发三轮中位数。短提示和成都对话逐 token 一致，4K 重复提示第七个 token 分别为 `271` 和 `12473`。控制组取自此前独立运行，且长提示精度门槛未通过，预取默认关闭。 [逐轮配对数据](../.runtime/performance/nmz26-dsv41-opt-20261202/engram-prefetch/paired-vs-hcu-graph.csv) · [精度和命中](../.runtime/performance/nmz26-dsv41-opt-20261202/engram-prefetch/comparison-status.json)

| 并发 | HCU 原路径 / 预取吞吐（tok/s） | HCU 原路径 / 预取 TPOT（ms） |
| ---: | ---: | ---: |
| 1 | 4.02 / 4.92 | 184.20 / 117.25 |
| 4 | 8.70 / 11.05 | 271.73 / 164.17 |

## K2 mHC post、combine 与下一层 RMSNorm

`k2-mhc-post-norm` 在 DAS 完成现有归约后，把四路残差重建、下一层输入 combine 和 RMSNorm 放入一个 HIP kernel。两个原有 BF16 舍入点都保留。覆盖 5120 hidden、四路 BF16 残差、FP32 混合系数和普通 decode。已有 DAS packed mHC、MXFP8 输入或不兼容 norm 仍由 DAS 处理。

gfx938 单卡的 1/4/13/48 行 graph replay 数值用例通过。首次服务加载了旧开关文件。重跑在八个 rank 确认挂钩已安装，并定位到 DAS 的 MoE 后处理调用省略 `mode`。已让这个调用继承 HCU registry 验证过的普通 decode 作用域。 [实卡算子回归](../.runtime/performance/nmz26-dsv41-opt-20261202/mhc-markov-engram-tests.log)

修正后的 nmz26 服务在八个 rank 均命中。与同配置的旧路径探针对照，短提示 batch 1/4、成都对话和 4K 重复提示的输出均逐 token 一致，两边各有 152 条 graph replay 解码记录。该轮只做精度验证，候选默认关闭。 [真实服务精度](../.runtime/performance/nmz26-dsv41-opt-20261202/mhc-post-norm-after-moe/comparison-status.json)

## DSpark greedy verify 与 Markov

`dspark-greedy-verify` 复用 DAS 原有目标 argmax，把连续匹配、verify 截断、bonus 和裁剪长度合为一次 HIP launch。block 宽度 1、5、16 和无截断、int32、int64 截断共九种 graph replay 用例与 DAS 逐元素一致。以下为 vocab 129280、block 5、相同 DAS fused argmax 下五轮 GPU event 时间中位数。 [逐轮数据](../.runtime/performance/nmz26-dsv41-opt-20261202/dspark-greedy-verify.csv) · [性能曲线](../.runtime/performance/nmz26-dsv41-opt-20261202/optimization-curves.png)

| 请求数 | 无截断 DAS / 融合（µs） | 有截断 DAS / 融合（µs） |
| ---: | ---: | ---: |
| 1 | 11.82 / 9.91 | 15.81 / 10.14 |
| 4 | 23.23 / 21.31 | 27.30 / 21.57 |
| 16 | 41.87 / 39.89 | 46.34 / 40.19 |

`SGLANG_HCU_DSV41_DSPARK_GREEDY_MARKOV=1` 仅用于 unsharded BF16 W2 和 FP32 base logits 的 greedy draft，避免写出完整 vocabulary logits。1/4 行和多次图重放的最终 token 均与参考一致。当前 checkpoint 的 Markov W2 为 `F8_E4M3 [129280, 256]`，带 FP32 per-channel scale，TP shard 也默认开启，因此维持 DAS 的 Markov 路径。KV commit 和采样继续使用 DAS。

首轮 4K 服务对照中，候选在八个 rank 均命中。其有效输入上限为 2810 token，4K 请求被服务拒绝，候选吞吐缺少有效样本。精度复测使用两组相同的 2048 token 输入。 [4K 候选日志](../.runtime/performance/nmz26-dsv41-opt-20261202/dspark-greedy-serving/bench/candidate/server.log)

2K 复测中，短提示 batch 1/4 和成都对话逐 token 一致。固定 32-token 请求两边都进行 11 次 verify，接受 22/55 个 draft token，平均接受长度均为 2.91，接受长度分布也逐项相同。候选在八个 rank 命中。2K 重复提示的第二个输出 token 分别为 `1` 和 `17231`，严格精度门槛未通过，greedy verify 仍为显式实验项。 [2K 服务对照](../.runtime/performance/nmz26-dsv41-opt-20261202/dspark-greedy-2048/comparison-status.json)

```sh
HIP_VISIBLE_DEVICES=0 python3 scripts/bench_dsv41_greedy_verify.py
python3 scripts/bench_fp8_tp8.py --experiment dspark-greedy-verify \
    --output .runtime/performance/dspark-verify --input-lengths 2048 \
    --concurrency 1 4 --output-length 32 --precision-only --verify-generations
```

## 运行

在验证容器内从 `sgl-hcu-mono` 根目录运行。同一个输出目录保存两组的 server 命令、日志、bench 原始数据和启动显存采样。正式对照先跑同图配置的 DAS graph 与 HCU graph。

```sh
python3 scripts/bench_fp8_tp8.py \
    --output .runtime/performance/graph-baseline \
    --input-lengths 4096 65536 --concurrency 1 4 \
    --output-length 128 --repeats 3 --verify-generations
```

实例候选及扩宽对照。

```sh
python3 scripts/bench_fp8_tp8.py \
    --output .runtime/performance/k2i-topk \
    --experiment k2i-topk --input-lengths 65536 --concurrency 1 4 \
    --output-length 128 --repeats 3 --verify-generations

python3 scripts/bench_fp8_tp8.py \
    --output .runtime/performance/wide-decode \
    --experiment wide-decode --input-lengths 4096 65536 \
    --concurrency 1 4 8 16 32 48 56 --output-length 128 --repeats 3
```

V4 KV 写入可以先做单卡内核隔离测试。脚本对比 DAS 的 `_rope_fq4` 加分页写入与 LightOP 融合写入，每轮逐字节比较缓存，交替计时顺序并记录 GPU event 时间。

```sh
export PYTHONPATH="$PWD/../sglang-das/python:$PWD:/tmp/sgl-hcu-mono-runtime"
HIP_VISIBLE_DEVICES=0 python3 scripts/bench_dsv41_v4_store.py \
    --output .runtime/performance/v4-store-kernel.csv
```

复现 56 并发的 fake-prefill 请求。客户端参数与普通真实请求精度用例分别运行。比较吞吐时以服务器实际活跃 decode 行数为准，同时查看是否命中 HCU。56 行大于实验 graph 范围，走 DAS 分派。

```sh
python3 scripts/bench_fp8_tp8.py \
    --output .runtime/performance/fake-prefill-c56 \
    --fake-prefill --input-lengths 65536 --concurrency 56 \
    --output-length 7168 --repeats 1 --port 10016
```

## 比较与纳入默认路径

- `profile.json` 保存配置，`measurements.jsonl` 保存逐轮指标，`curve.csv` 保存各点中位数，`comparison.csv` 按同一输入长度、并发和种子配对。配对曲线列出输出 token/s 的增幅和平均 TPOT 的降幅。
- 同一配置至少重复三轮来判断约 1–2% 的小幅收益。只有目标指标的配对改进能够复现并通过精度验收，才纳入默认路径。记录 P99 TPOT、TTFT 和实际分派。对照和候选两边都需要完成全部请求及输出 token。
- 用普通服务的 batch 1/4、长上下文和固定对话检查生成结果。记录对应社区算子用例的数值对照。对 DSpark 额外核对 draft/target 的状态与接受长度。性能曲线中每个纳入默认路径的点都应有对应的精度和实际命中证据。
