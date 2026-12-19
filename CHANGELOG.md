# 更新记录

## Unreleased

当前包版本为 `0.1.0.dev0`，处于课程建设阶段，尚未发布稳定版。

### 课程

- 发布 [11.10 分布式启动与排错](docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/README.md)。用四个进程的事件记录排查分布式启动与通信故障，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.9 组合并行与拓扑规划](docs/chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/README.md)。解释角色隔离时 14 张卡为何要用三台八卡机，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.8 序列并行与 Async TP](docs/chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/README.md)。追踪激活行与通信顺序，核对不同版本的融合条件，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.7 解码上下文并行](docs/chapters/part-11-parallelism/07-decode-context-parallelism/README.md)。沿一个查询头对照两种归约路径和完整注意力，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.6 预填充上下文并行](docs/chapters/part-11-parallelism/06-prefill-context-parallelism/README.md)。把长提示词的位置映射到进程组和 KV 槽位，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.5 上下文并行](docs/chapters/part-11-parallelism/05-context-parallelism-concepts/README.md)。用六个位置检验分块注意力的合并公式，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.4 数据并行](docs/chapters/part-11-parallelism/04-data-parallelism/README.md)。对照副本忙时、排队与整批吞吐，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.3 流水线并行](docs/chapters/part-11-parallelism/03-pipeline-parallelism/README.md)。从 12 层模型的微批时间线找出瓶颈阶段，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.2 张量并行](docs/chapters/part-11-parallelism/02-tensor-parallelism/README.md)。两层 MLP 的通信边界与 KV 复制，附中文图解、可复现实验、vLLM 源码导读与练习解答。

- 发布 [11.1 并行维度与通信基础](docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/README.md)。沿同一次矩阵乘法追踪张量分片、通信组与归约结果，配套三张中文图、四种集合通信手算、vLLM v0.34.0 源码导读和 CPU 多进程 Gloo 对照。

- 发布 [10.9 接受率与真实收益](docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/README.md)，第十篇 9 节正文全部完成。新增可复算的草稿成本对照、vLLM v0.34.0 逐请求和逐位置统计导读，以及按同一负载比较吞吐与联合达标请求数的工具。

- 新增 [10.8 推测的缓存与执行组合](docs/chapters/part-10-speculation/08-speculation-caching-and-execution-combinations/README.md)。复现候选被拒绝后的 KV 回退、图回放写错槽位和取消后的迟到回调。附 vLLM v0.34.0 源码导读、单卡恢复实验及 LoRA、量化、多模态与 CP 对照。

- 新增 [10.7 动态推测与自适应验证](docs/chapters/part-10-speculation/07-dynamic-speculation-and-adaptive-verification/README.md)。用两条请求手算验证预算，再用三档到达率复现少验候选、尾延迟反而升高的情形。附 vLLM v0.34.0 源码导读和单卡实验步骤。

- 新增 [10.6 其他草稿与并行提案](docs/chapters/part-10-speculation/06-other-draft-methods-and-parallel-proposals/README.md)。对照多头、占位预测和 Markov 修正，提供 CPU 反例、vLLM 方法注册检查和 Qwen3-4B 与 DSpark 单卡实验步骤。

- 新增 [10.5 MTP 与模型原生多 token 预测](docs/chapters/part-10-speculation/05-mtp-and-native-multi-token-prediction/README.md)。用 DeepSeek-V3 与 Qwen3.5 对照训练目标、权重和草稿执行，提供三轮 CPU 验证、状态回滚反例和单卡实验步骤。

- 新增 10.4 EAGLE 与 EAGLE3，包含移位特征、多层融合与训练时展开、树掩码 CPU 对照、固定 vLLM 链式草稿源码和单卡复现。 [10.4 正文](docs/chapters/part-10-speculation/04-eagle-and-eagle3/README.md)

- 新增 10.3 独立 Draft Model，包括 token ID 对齐、两套权重与 KV 的预算、按位置统计接受并扫描 K、vLLM 运行链路和单卡实验手册。 [10.3 正文](docs/chapters/part-10-speculation/03-separate-draft-models/README.md)
- 新增 10.2 N-gram 与 Suffix，包含最近后缀匹配、频次版限深、重复与开放续写的 CPU 对照、固定 vLLM GPU 查找与单卡探针。 [10.2 正文](docs/chapters/part-10-speculation/02-n-gram-and-suffix-methods/README.md)

- 新增 10.1 Draft、Verify 与拒绝采样，包含目标验证行对齐、接受与残差证明、六条 CPU 固定轨迹、两 token 分布对照与 vLLM 固定源码追踪。 [10.1 正文](docs/chapters/part-10-speculation/01-drafting-verification-and-rejection-sampling/README.md)

- 新增 9.14 从算子收益到端到端推理加速，提供可复算的阶段预算、显存和 Goodput 反例、P/D 卡数枚举及 A100/C500 验收流程。Part 9 的 14 节正文已交付。 [9.14 正文](docs/chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/README.md)

- 新增 9.13 量化路径接入 vLLM，沿 Qwen3-8B-AWQ 追踪配置、融合权重加载、Repack 与设备分派，附 CPU 实验、公开权重头和 A100/C500 四级验收流程。 [9.13 正文](docs/chapters/part-09-quantization/13-integrating-quantization-into-vllm/README.md)

- 新增 9.12 MoE、并行切分与量化，包含 W4 TP、EP 放置和混合精度 CPU 对照、A100/C500 路径与切分契约。 [9.12 正文](docs/chapters/part-09-quantization/12-moe-parallel-sharding-and-quantization/README.md)

- 新增 9.11 KV Cache 量化与 Attention，覆盖量化写读、在线 softmax、容量核算、单卡对照和固定 token 长上下文探针。 [9.11 正文](docs/chapters/part-09-quantization/11-kv-cache-quantization-and-attention/README.md)

- 新增 9.10 激活量化、低精度 GEMM 与融合，包含 W8A8 K 部分和、12 组 CPU 对照、Triton epilogue 消融样例和分项报告。 [9.10 正文](docs/chapters/part-09-quantization/10-activation-quantization-low-precision-gemm-and-fusion/README.md)

- 新增 9.9 Weight-only GEMV / GEMM 课程，包含三基线 CPU 对照、可选 Triton W4A16 示例、A100/C500 分派源码和调优报告。 [9.9 正文](docs/chapters/part-09-quantization/09-weight-only-gemv-gemm-and-tuning/README.md)

- 新增 9.8 位打包、序列化与 Repack，覆盖跨 word 的 INT3/5/6/7、小端黄金文件、非对齐行及 AWQ/GPTQ-direct 双向转换。 [9.8 正文](docs/chapters/part-09-quantization/08-bit-packing-serialization-and-repack/README.md)

- 新增 9.7 Checkpoint Format 与 Quantized Weight ABI。比较两份官方 Qwen INT4 非方阵投影，加入中文图解、CPU 黄金 word、Linear 对照和十道可复算练习。 [9.7 正文](docs/chapters/part-09-quantization/07-checkpoint-formats-and-quantized-weight-abi/README.md)

- 新增 9.6 量化框架与导出流程。包含 checkpoint 预检、公开 W4A16 产物核对、LLM Compressor W8A8 CPU 导出和 LightCompress 固定版本的 CUDA 复现路线。 [9.6 正文](docs/chapters/part-09-quantization/06-quantization-frameworks-and-export/README.md)

- 完成 9.5 的激活量化与混合精度 CPU 课程。固定 W8 对照三种 A8 scale，展示整数部分和、逐层敏感度、27 种策略的预算选择和留出集误差，配套 12 道练习。 [9.5 正文](docs/chapters/part-09-quantization/05-activation-quantization-and-mixed-precision/README.md)

- 新增模型架构解读专题。首篇以 DeepSeek-V4.1-Flash 为例，讲解 CED、CSA2、FP4 KV 和有界回放，附字节核算实验、中文示意图和 vLLM / DeepInfer 阅读路径。 [专题目录](docs/topics/model-architectures/README.md)
- 补充 DeepSeek-V4.1-Flash 源码课。从前缀命中追到 Decoder 回放子批与增量 KV 写入，新增可复算状态的 CPU 实验。 [源码解读](docs/topics/model-architectures/deepseek-v41-flash/runtime.md)
- 扩展 DeepSeek-V4.1-Flash 的 Single-Pass mHC、Engram、视觉与 MoE 路由、DSpark。新增两张中文示意图及四组计算练习，补充 E/P/D 与专家并行的阅读入口。 [模块解读](docs/topics/model-architectures/deepseek-v41-flash/components.md)

- 确定 Part 9 v1.0：四个 Module、14 个教学单元，固定 Qwen3-8B W4A16 主线、Passport 字段规范和统一写作模板；已有 INT4 实验归入 9.8，全课程更新为 19 篇 129 节。此轮仅交付设计与教学计划，GPU/真实模型实验未执行。

- 完成 3.4—3.5：Runner 演进与配置解析；12 张中文原创图、22 个 CPU 案例、28 组练习和 45 项新增测试。固定 v0.8.5 / v0.17.1 阅读状态、拷贝与图分派；逐字段追踪历史 V1 默认值、覆盖和强制规则。保留 GPU 与其他平台待验证边界。
- 完成 3.3：固定 vLLM v0.8.5 的模型加载、权重布局、输入打包、注意力后端与输出过滤；7 张中文原创图、12 个 CPU 案例、16 组练习、30 项新增检查及 15 文件/27 函数/2 类结构的静态核验。张量夹具不代表完整预训练模型或 GPU 执行。

- 完成 3.2：固定 vLLM v0.8.5 的调度与 KV 管理，补充 token/块账本、混合调度、前缀容量、引用、抢占与执行反馈；6 张中文原创图、10 个计数案例、14 组练习、25 项新增检查及 6 文件/11 函数/1 类调度输出核验。

- 完成 3.1：固定 vLLM v0.8.5 提交，讲解请求提交、进程/消息边界、模型迭代、输出与取消回收；5 张中文原创图、25 文件/38 函数/4 类消息的标准库源码核验、双请求示例、12 组练习与 16 项离线工具检查。GPU 运行另行验证。

- 修缮第一篇，重点补充 1.4 的统计口径、1.5 的状态与形状推导、1.6 的分布/数值/停止边界；增加 10 张中文原创图、6 个标准库短示例，以及后半篇 32 组练习和独立实验页，更新与第二篇的衔接。

- 完成 2.7：从 HTTP/SSE 和异步编程基础讲起，接入真实本机服务与客户端，实现有界队列、背压、断连取消与错误收尾；6 张中文原创图、14 个基础案例和 1 个前缀后端案例、14 组练习与 29 项新增检查。

- 完成 2.6：跨请求完整前缀共享、末块重算、真实 K/V、引用计数、哈希隔离与 LRU 逐出；5 张中文原创图、12 个 CPU 案例、12 组练习与 29 项新增检查，调度沿用保守准入。

- 完成 2.5：CPU K/V 张量分页、块表与 slot、有效前缀、整块准入与复用隔离；4 张白底原创插图、11 个案例、8 组练习，新增 26 项检查。

- 完成 2.4：静态组与连续准入、三种预算、FIFO 阻塞与轮转、4 张原创图、6 组双策略回放、8 组练习；新增 23 项标准库测试。

- 完成 2.3：请求状态与资源归属、取消边界、异常回收、4 张原创图、8 组练习；包含 11 个基础案例与 2 个真实模型生命周期案例。

- 完成 2.2：真实 SmolLM2-135M 权重加载、GQA/RoPE 布局、共享参数、33 个阶段对齐、4 张原创图与 8 组练习答案；三组真实输入已在 CPU 上验证。
- 按篇、节重组 19 篇 126 节，保留第一篇正文与专题导读；平台、工程、参考、维护、课程数据分别归类，未完成小节提供教学骨架。
- 完成 2.1：最小 PyTorch Decoder、独立标量参考、RMSNorm/RoPE/SwiGLU、逐层对齐、7 案例、6 组练习与答案。

- 补齐 Part 1 的 1.2—1.6，并深化 1.1：各节包含学习目标、推导、参数命令、预期结果、练习答案、排错与平台边界；新增整篇导航和综合练习。
- 完成第一课 1.1《从 token 到下一步预测》：五词项、二维 Attention 手算、张量形状、最后位置 logits、生成循环、五组练习与答案；首页与学习路线从第一课进入。
- 首页采用自有横幅、居中介绍和中英文切换，保留维护者修改的课程定位；新增完整英文 README。
- 中英文大纲共用编号、进度、阅读链接和来源网址，增加英文翻译清单；文档检查覆盖 HTML 语言入口和本地图片。
- 提供 vLLM 技术地图、结构化目录、特性注册项清单与参考来源。
- 建立学生、工程师、量化方向的学习路线和交叉章节分工。
- 量化算法统一成章，重点覆盖策略、Q/DQ 与打包、GEMV/GEMM、内核优化、KV/MoE 和引擎接入。
- 以单卡 NVIDIA A100、单卡沐曦 C500 为首批计划验证平台。
- 公开参考资料统一使用论文、官方文档和公开源码；移除内部资料引用，增加章节写作规则和自动检查。
- 新增请求/张量、调度/缓存、Attention、编译/Profiling、量化、并行/MoE/PD、推测/服务 7 篇导读；章节名称可直接进入材料。
- 增加 W0—W7 负载和逐项验收，分开版本、算法/存储/内核、runner/图执行与 C600 多卡参考记录。
- 首页增加按基础选择的学习入口，突出量化算子主线；学习路线增加可用现有材料走通的五步练习和结果检查方法。

### 可运行内容

- 新增 `zero2vllm/engine/`、同步请求管理、Tiny 实际 K/V 回收与 2.2 Llama 适配；新增 24 项标准库测试和 `lesson0203` 实验入口。

- 新增 CPU Llama 子集、单文件/分片 safetensors 严格加载、固定快照与摘要检查、`lesson0202` 实验入口及 18 项离线测试；保存真实模型对照记录。
- 新增可选 CPU PyTorch 依赖、`torch-demo` 与 `python -m scripts.experiments.lesson0201`；第一篇保持标准库可运行，CI 分开运行 PyTorch 检查。

- 增加 `phase-demo`、`kv-demo`、`metrics-demo`、`structure-demo`、`sampling-demo` 与 28 案例统一运行器；覆盖工作计数、容量估算、事件指标、位置/递推结构、采样/停止与数值正确性。
- 指标输入明确标为模拟，容量与 Roofline 明确标为假设估算；每次整篇运行保存原始结果、源码摘要和验证状态。
- 新增 `next-token-demo`，输出中间矩阵、词表分布、逐步生成与对照结果；新增手算黄金值、因果性、输入/上下文边界和 CLI 检查，并纳入 CPU CI。
- 标准库 CPU 因果 Attention、KV Cache 对照实验和逻辑块分配器。
- CPU INT4 Q/DQ、半字节打包和 Linear 对照，提供原始输入/输出、误差界与含 scale 的存储账本。
- 只读环境清单与严格的双后端配置检查。
- 课程生成区段同步、本地文档检查及 CPU 回归测试。

### 仓库协作

- 全仓库按归属重构：课程及资源集中到篇/节，中文和英文数据各按 19 篇拆分，脚本与测试按职责分组；个人输出统一写入 `.local/`，历史记录单独归档。
- 增加目录检查：拒绝旧目录、空目录、分区根部散落文件和失效的公开结果引用，纳入 CI。

- 采用 CC BY-NC-SA 4.0，提供简洁的 README 许可区块，并同步许可正文、贡献说明和包元数据。
- GitHub Actions 中配置 Linux/Windows、Python 3.11/3.12 检查矩阵。
- 提供运行问题、课程建议、平台实测三种 Issue 表单及 PR 模板。
- 提供贡献说明、文件格式约定和 GitHub 上传方法。
- 本地参考资料、整理文件与个人运行结果保存在 `.local/`，公开课程与检查不依赖原始 ZIP。

实际验证状态见[验证记录](reports/README.md)。真实模型的 CPU 加载与对齐已在 2.2 交付；GPU 算子及 A100/C500 服务实验仍待交付与实测。
