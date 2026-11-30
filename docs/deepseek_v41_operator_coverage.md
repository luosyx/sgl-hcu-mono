# DeepSeek V4.1 Flash 算子适配清单

## 验证环境

| 项目 | 固定版本或配置 |
| --- | --- |
| 社区代码与用例 | `sgl-project/sgl-amd-mono@48b650ef3c794c4872a83048d5158932e9ac0356` |
| LightOP | `luosyx/lightop@183d217235e539ee255ef220424fb06d73501680`，分支 `feat/sgl-hcu-mono-dsv41-gfx938`，提交 `3090cd16ed4ff7fe314b2b1d284d9828fc57d8fb` |
| 节点与设备 | 郑州 nmz22，8 × gfx938，每卡 147440 MiB |
| 容器 | `luoyao_sglang_img1030_sgl-hcu-mono`，镜像摘要 `sha256:3c1571fdd046224c6214f2cefab1f7723412512149550e6d4bc406913dcd9d84` |
| 容器内软件 | Python 3.10.12，SGLang `0.5.18+dtk2604.torch2110.2610301644.g625914.dpskv4`，Torch `2.11.0+dtk2604.2609291046.ge12687`，HIP `6.3.26113`，HIP Clang 17 |
| 本地整模型权重 | `/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8`，channel-wise FP8，40 层，hidden 5120，384 专家，路由 Top 6，索引 Top 512 |

社区模型使用 gfx950、TP2/TP4、MXFP4 专家和 SGLang AMD monokernel registry。
本实现沿用阶段职责和可比的测试方案。指定镜像可加载 SGLang 通用插件，
并应用真实的模型与算子挂钩。整模型测试配置为单节点 TP8。
合成 GPU 测试通过只代表所列子算子及输入布局通过实测。

## 逐项覆盖

| 社区阶段与操作 | gfx938 实现与支持条件 | 验证或回退原因 |
| --- | --- | --- |
| K1 · mHC 输入混合和 Sinkhorn，`stages/hc.py` | `lightop.op.hc_mix_stats_sinkhorn_deepgemm`，预拆 TF32 权重，BF16 `[M,4,5120]`，`1≤M≤48` | `check_k1.py` 与 SGLang 的 FP32 projection 和 Sinkhorn 比较。另取 checkpoint 第 0、1 层的权重验证 1、6、48 行，最大绝对误差为 `2.682e-7`。缺少拆分权重、batch invariant 或超出宽度时使用原路径 |
| K1 · mHC post/combine、RMSNorm、Q/KV 低秩投影和 index-Q，`attention/front.py`、`index_query.py` | 保留 SGLang 的模型路径。镜像的 `dsv41_channelwise_fp8` 自动探针返回 false。本地 `wo_a`、LM head 和 Markov head 的权重头部为 BF16 | 社区的 MXFP8/MXFP4 打包、shuffle 与 gfx950 MFMA 依赖不能直接复用。整段 K1 投影链尚未做等价性验证 |
| K1 · RoPE、FP4 fake quant、分页 KV 写入 | `lightop.op.dsv41_rope_fake_quant_store`。接收 BF16 `[M,512]`、复数或交错 FP32 RoPE、int32/int64 slot，写 584 B/token 的 V4 分页格式 | 与 SGLang 分离的 RoPE、fake quant 和 store 比较整个 cache 字节。SWA 普通写入保持 SGLang。48 行探针对 LightOP 普通 pack/store 发现 21,888 个字节差异，集中在 FP8 payload 和 scale 区域。V41 528 B 与 V41_FP4 288 B 格式也保留 SGLang 路径 |
| K2i · dense/compact FP4 MQA，`indexer/score_fp4.py` | `lightop.op.paged_mqa_logits_fp4`，32 个索引 head，64-slot dense page 或 8-slot candidate block。配对 verify 要求 ABI 3 | 使用社区 tiled fixture 转成 HCU paged layout，按可见列与 FP64 比较。保留 8k、混合、128k、512k 上下文以及 graph replay |
| K2i · 候选块发布，`indexer/candidate_table.py` | LightOP 已有物理候选表和逻辑 mask。新增 `dsv41_candidate_block_table_with_ids` 在同一 HIP launch 返回物理索引、有效长度和逻辑 ID | 用 LightOP CPU 参考验证 ties、部分最新块、空行、LDS 与外部 workspace 路径及 graph replay。旧调用和原 ABI 继续可用 |
| K2i · walk plan、TopK 与 consumer reindex | 复用 HCU LightOP 的 split-KV planner 和 SGLang 的分页 TopK。测试使用逻辑和物理候选表核验 producer/consumer | 不需要移植社区 FlyDSL walk plan 的私有 layout。SGLang TP8 的实际模型 batch 分派还需服务实测 |
| K2 · sparse MLA、输出投影、重排、TP reduce，`attention/back.py` | SGLang 现有 sparse MLA 与 RCCL。LightOP 已有 gather、dequant、packing 等前后处理 | 社区尾部融合 attention+MX 投影和 IPC mailbox 没有经 gfx938 验证的等价实现。TP2/TP4 合成用例只覆盖 RCCL graph replay 与路由 |
| K2 · router logits 的 sqrtsoftplus 与专家 TopK，`stages/router.py` | `lightop.op.moe_fused_gate_sqrtsoftplus_v41_hcu`，FP32 `[M,384]`、FP32 correction bias、Top 6，无 shared slot 或专家映射 | 与 BF16 FFN 之前的标准 torch scoring、TopK 和归一化比较，覆盖社区快速宽度及 graph replay。hash / shared / DeepEP remap 路径保留原实现 |
| K2 · router GEMV、专家 GEMM、SwiGLU、combine，`stages/moe.py` | 保留 SGLang 的 channel-wise FP8 runner。LightOP 有 Mega Gate、FP8 GEMM 与融合 SiLU/量化接口 | 本次只将常规 V4.1 路由 scoring 接进插件。社区 MXFP4 专家权重格式、packing 和端到端 FFN 数值链未验证 |
| Engram 与 KV 压缩，`spec.py`、`attention/front.py` | 保留 SGLang 的 Engram gather/gate 和压缩状态逻辑。LightOP 已含 pair pool、KV pack、metadata 算子 | checkpoint 权重、层压缩比和状态布局尚未通过模型差分验证 |
| DSpark draft、accept、metadata、KV inject，`draft.py`、`glue/*` | 继承 SGLang。target verify 可进入已经接入的子算子 | draft 专用模型和多阶段统一 cache 写入没有接入 HCU 插件，社区的融合副作用与跨阶段布局尚未验证 |
| DSpark Markov，`gfx950/markov` | LightOP 可验证单卡 greedy `markov_gemv_add_argmax` 子操作 | 单测覆盖 BF16 投影加 FP32 logits、token ID 和 20 次 graph replay。跨 rank 随机采样、Philox offset 和整链保留 SGLang |
| Prefill glue，`glue/prefill.py` | 保留 SGLang 自带的 prefill 与压缩候选路由 | 插件限定 decode / target verify。prefill 可用作独立参考 |
| PD、GPU 内 mailbox 与 rank fault injection | 使用 SGLang 的服务与集合通信 | 社区的故障注入依赖 gfx950 monokernel runner 的 mailbox，本插件没有对应机制 |

社区出处见 [spec](https://github.com/sgl-project/sgl-amd-mono/blob/48b650ef3c794c4872a83048d5158932e9ac0356/sgl_amd_mono/deepseek_v41/spec.py)、[阶段实现](https://github.com/sgl-project/sgl-amd-mono/tree/48b650ef3c794c4872a83048d5158932e9ac0356/sgl_amd_mono/deepseek_v41/gfx950)、[算子测试](https://github.com/sgl-project/sgl-amd-mono/tree/48b650ef3c794c4872a83048d5158932e9ac0356/test/kernels) 和 [服务测试](https://github.com/sgl-project/sgl-amd-mono/blob/48b650ef3c794c4872a83048d5158932e9ac0356/test/e2e/test_deepseek_v41_server.py)。

## 实卡结果

- 以固定 LightOP 提交和候选表变更编译 gfx938 wheel 后，适配仓库 **166 个用例通过**，LightOP 候选表 **23 个用例通过**。同一套 166 个用例也通过了镜像自带 LightOP 的验证。K1、K2 测试覆盖 1–48 行，K2i 使用社区输入分布、`1e-5` FP64 相对误差、reindex 集合比较和逐行 Jaccard 判据。K2i 使用 FP64 评分和 SGLang TopK 作为参考，镜像的 AITER 路径未作为 gfx938 oracle。
- TP2 和 TP4 的 K2 RCCL 测试均通过 1–48 行的数据比对和 graph replay。K2i 另覆盖了 8 个 DSpark 请求的 48 行配对 planner，并与逐行 planner 做精确比较。
- 通用插件发现测试覆盖启用和关闭，并用合成张量经过真实 SGLang 挂钩观察到 K1、K2i 和 K2 的 native 分派。显存释放后尝试启动 TP8 文本基线。SGLang 读取了 48/48 个权重分片，但在就绪超时前仍有 worker 停在 MoE 权重和 scale 的复制栈，健康检查未通过。测试进程已清理，插件开启的服务与 GSM8K、KL、passkey 和 DSpark 端到端结果仍未验证。指定镜像缺少上游 AMD monokernel registry。服务脚本通过通用插件启用本适配。
- 复现命令见 [README](../README.md)。nmz22 容器内的项目测试与 TP 日志位于 `/tmp/sgl-hcu-mono-validation`，其中 `model-smoke-0.log` 是 TP8 基线日志。固定版 wheel 为 `/tmp/sgl-hcu-lightop-build/lightop-0.6.0+das.dtk26041-cp310-cp310-linux_x86_64.whl`。
