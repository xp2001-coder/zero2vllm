# 文档导航

课程按 **篇 → 节** 组织。先进入篇目录，再选择小节；每节的正文、实验和练习在同一目录中。135 个小节入口都已建立，状态区分完整课程与待填充骨架。

| 分区 | 内容 |
| --- | --- |
| [chapters/](chapters/README.md) | 19 篇、135 节；正文、实验、示例、输入数据和结果按节就近存放 |
| [topics/model-architectures/](topics/model-architectures/README.md) | 真实模型专题，从结构与配置读到缓存、算子、运行时。首篇为 DeepSeek-V4.1-Flash |
| [platforms/](platforms/README.md) | CPU / NVIDIA A100 / 沐曦 C500 的环境与验证约定 |
| [engineering/](engineering/README.md) | 架构、实验规范、开发路线 |
| [references/](references/README.md) | 官方来源、特性地图、专题导读 |
| [maintenance/](maintenance/README.md) | 目录规范、更新课程、按文件提交 |
| [metadata/](../metadata/README.md) | 课程编排与英文大纲按篇拆分；特性和来源分别维护 |

## 工程进阶入口

**Part 9 量化篇已发布全部 14 节正文。** 可从量化契约、校准和算法一路学到 vLLM 接入及端到端评估。CPU 实验与实机验收分别记录。 [量化篇目录](chapters/part-09-quantization/README.md)

**Part 10 推测解码篇已发布全部 9 节正文。** 可从三词表的拒绝采样开始，逐步比较草稿策略、缓存恢复、逐位置接受率和实际交付。 [推测解码篇目录](chapters/part-10-speculation/README.md)

[13.1 PD分离的收益、代价与适用边界](chapters/part-13-disaggregation/01-prefill-decode-disaggregation/README.md)：正文、同预算协议、6组合成轨迹分析、命令与9组练习。GPU与多机验收留待后续实测。

[13.2 P/D测量协议](chapters/part-13-disaggregation/02-isolated-measurement-and-workload-protocol/README.md)：P输出1token、fake D上下文/计数、客户端门限、窗口与8组离线审计案例。

## 开始学习

| 入口 | 内容 |
| --- | --- |
| [项目首页](../README.md) | 课程定位、快速开始、完整大纲和当前进度 |
| [English README](../README_en.md) | 英文项目介绍与完整 19 篇、135 章大纲；章节正文目前主要是中文 |
| [第一课：从 token 到下一步预测](chapters/part-01-inference/01-next-token/README.md) | 完整正文、二维 Attention 手算、CPU 生成实验与五组练习答案 |
| [Part 1 六节学习与命令总表](chapters/part-01-inference/README.md) | 完整正文、各节代码/参数/练习与 28 案例统一运行入口 |
| [2.1 最小 PyTorch 模型](chapters/part-02-engine/01-pytorch-model/README.md) | RMSNorm / RoPE / Attention / SwiGLU、逐层对齐、7 个案例与 6 组练习 |
| [2.2 加载真实模型权重](chapters/part-02-engine/02-loading-real-model-weights/README.md) | 固定 SmolLM2-135M、严格权重映射、4 张原创图、3 个真实输入与 8 组练习 |
| [2.3 请求与缓存生命周期](chapters/part-02-engine/03-request-and-cache-lifecycles/README.md) | 状态、独立缓存与回收、4 张原创图、11 个基础案例与真实模型扩展 |
| [2.4 静态与连续批处理](chapters/part-02-engine/04-from-static-to-continuous-batching/README.md) | 逐轮补位、三种预算、4 张原创图、6 组双策略回放与 8 组练习 |
| [2.5 分页缓存](chapters/part-02-engine/05-paged-caching/README.md) | 实际 CPU KV 张量、块表、有效前缀、4 张原创图、11 个案例与 8 组练习 |
| [2.6 前缀缓存](chapters/part-02-engine/06-prefix-caching/README.md) | 冷暖对照、真实 KV 共享、末块重算、引用计数、5 张中文图、12 个案例与 12 组练习 |
| [2.7 HTTP 与流式输出](chapters/part-02-engine/07-http-and-streaming-output/README.md) | HTTP/SSE 与异步基础、真实本机服务、背压、断连取消、6 张中文图、15 个案例与 14 组练习 |
| [3.1 vLLM 请求旅程](chapters/part-03-vllm/01-a-request-s-journey-through-vllm/README.md) | 固定源码、进程与消息、取消回收、5 张中文图、CPU 核验与 12 组练习 |
| [3.2 vLLM 调度与 KV 管理](chapters/part-03-vllm/02-scheduling-and-kv-management-in-vllm/README.md) | token 与块账本、抢占和前缀容量、6 张中文图、10 个计数案例与 14 组练习 |
| [3.3 模型执行与注意力后端](chapters/part-03-vllm/03-model-execution-and-attention-backends/README.md) | 权重布局、输入打包与数值对齐、7 张中文图、12 个 CPU 案例与 16 组练习 |
| [3.4 Runner 演进](chapters/part-03-vllm/04-v1-and-modelrunner-evolution/README.md) | 稳定槽位、增量写、拷贝寿命与图模式；6 张图、10 案例、14 组练习 |
| [3.5 配置解析](chapters/part-03-vllm/05-resolving-configuration-and-capabilities/README.md) | 字段来源、默认/强制规则与分层校验；6 张图、12 案例、14 组练习 |
| [9.1 量化系统全景](chapters/part-09-quantization/01-quantization-system-overview/README.md) | 含 zero-point 的 Q/DQ/RQ、repack 区别、6 张中文图、17 个案例、模型 Passport 与 14 组练习 |
| [9.2 数值表示与张量契约](chapters/part-09-quantization/02-numerical-representations-and-tensor-contracts/README.md) | 分组 Q/DQ、FP8/FP4、非零 z 补齐、有效位宽与 20 个 CPU 案例 |
| [9.3 校准与误差测量](chapters/part-09-quantization/03-calibration-observers-and-error-measurement/README.md) | 校准协议、Observer、受控对照、重构输入与 20 个 CPU 案例 |
| [9.4 量化算法与误差控制](chapters/part-09-quantization/04-quantization-algorithms-and-error-control/README.md) | 舍入、GPTQ 补偿、缩放/旋转、STE 与 23 个 CPU 案例 |
| [9.5 激活量化与混合精度策略](chapters/part-09-quantization/05-activation-quantization-and-mixed-precision/README.md) | 静态/动态 INT8、整数分块点积、逐层敏感度、27 种权重策略与留出验证 |
| [9.6 量化框架与导出流程](chapters/part-09-quantization/06-quantization-frameworks-and-export/README.md) | 生产工具与消费端对照、checkpoint 预检、实际 W8A8 CPU 导出与公开 W4A16 证据 |
| [9.7 Checkpoint Format 与 Quantized Weight ABI](chapters/part-09-quantization/07-checkpoint-formats-and-quantized-weight-abi/README.md) | GPTQ/AWQ 非方阵、打包轴与零点 ABI、两份公开产物与 CPU 故障注入 |
| [9.8 位打包、序列化与 Repack](chapters/part-09-quantization/08-bit-packing-serialization-and-repack/README.md) | 跨 word 整数码、小端字节、尾部对齐、AWQ 到 GPTQ-direct 的可逆转换 |
| [9.9 Weight-only GEMV / GEMM](chapters/part-09-quantization/09-weight-only-gemv-gemm-and-tuning/README.md) | W4/W8 三基线、M 扫描、Triton 样例与 A100/C500 分派追踪 |
| [9.10 激活量化、低精度 GEMM 与融合](chapters/part-09-quantization/10-activation-quantization-low-precision-gemm-and-fusion/README.md) | W8A8 动态量化、跨组缩放、INT32 部分和、epilogue 消融与平台路线 |
| [9.11 KV Cache 量化与 Attention](chapters/part-09-quantization/11-kv-cache-quantization-and-attention/README.md) | 量化 KV 写读、scale 位置、分页 GQA、容量模型与长上下文实验 |
| [9.12 MoE、并行切分与量化](chapters/part-09-quantization/12-moe-parallel-sharding-and-quantization/README.md) | W4 TP 切分、跨组约束、EP 放置、专家精度和设备核验 |
| [9.13 量化路径接入 vLLM](chapters/part-09-quantization/13-integrating-quantization-into-vllm/README.md) | 固定源码、QKV 装载和布局转换、CPU 字节实验、A100/C500 Kernel 追踪 |
| [9.14 从算子收益到端到端推理加速](chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/README.md) | 阶段预算、内存、启动摊销、Goodput、P/D 配比与单卡报告 |
| [10.1 Draft、Verify 与拒绝采样](chapters/part-10-speculation/01-drafting-verification-and-rejection-sampling/README.md) | 精确概率质量、首处拒绝、bonus、停止边界与 vLLM 验证源码 |
| [10.2 N-gram 与 Suffix](chapters/part-10-speculation/02-n-gram-and-suffix-methods/README.md) | 最长与最近匹配、频次深度、重复与开放续写对照、GPU 查找源码 |
| [10.3 独立 Draft Model](chapters/part-10-speculation/03-separate-draft-models/README.md) | Qwen3 tokenizer 对齐、独立 KV、TP、K 扫描与显存预算 |
| [10.4 EAGLE 与 EAGLE3](chapters/part-10-speculation/04-eagle-and-eagle3/README.md) | 目标特征、training-time test、草稿树掩码与 vLLM 链式执行 |
| [10.5 MTP 与模型原生多 token 预测](chapters/part-10-speculation/05-mtp-and-native-multi-token-prediction/README.md) | 从训练标签追到草稿复用，手算拒绝后的状态和逐位置接受率 |
| [10.6 其他草稿与并行提案](chapters/part-10-speculation/06-other-draft-methods-and-parallel-proposals/README.md) | 比较并行草稿的位置依赖，复算 Markov 修正，检查 vLLM 方法注册 |
| [10.7 动态推测与自适应验证](chapters/part-10-speculation/07-dynamic-speculation-and-adaptive-verification/README.md) | 给两条请求分配验证预算，改变 QPS 并对照起草量、送验量和尾延迟 |
| [10.8 推测的缓存与执行组合](chapters/part-10-speculation/08-speculation-caching-and-execution-combinations/README.md) | 追踪拒绝后的 KV 边界，核对图回放槽位，验证取消、复用与重试 |
| [10.9 接受率与真实收益](chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/README.md) | 复算逐位置分母和起草成本临界点，按同一到达率比较输出吞吐与联合达标吞吐 |
| [11.1 并行维度与通信基础](chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/README.md) | 找出 rank 5 的通信伙伴，算清环形归约字节数，在四个 CPU 进程上复现选错通信组的错误 |
| [11.2 张量并行](chapters/part-11-parallelism/02-tensor-parallelism/README.md) | 两层 MLP 的通信边界与 KV 复制 |
| [11.3 流水线并行](chapters/part-11-parallelism/03-pipeline-parallelism/README.md) | 从 12 层模型的微批时间线找出瓶颈阶段 |
| [11.4 数据并行](chapters/part-11-parallelism/04-data-parallelism/README.md) | 对照副本忙时、排队与整批吞吐 |
| [11.5 上下文并行](chapters/part-11-parallelism/05-context-parallelism-concepts/README.md) | 用六个位置检验分块注意力的合并公式 |
| [11.6 预填充上下文并行](chapters/part-11-parallelism/06-prefill-context-parallelism/README.md) | 把长提示词的位置映射到进程组和 KV 槽位 |
| [11.7 解码上下文并行](chapters/part-11-parallelism/07-decode-context-parallelism/README.md) | 沿一个查询头对照两种归约路径和完整注意力 |
| [11.8 序列并行与 Async TP](chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/README.md) | 追踪激活行与通信顺序，核对不同版本的融合条件 |
| [11.9 组合并行与拓扑规划](chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/README.md) | 解释角色隔离时 14 张卡为何要用三台八卡机 |
| [11.10 分布式启动与排错](chapters/part-11-parallelism/10-distributed-launch-and-debugging/README.md) | 用四个进程的事件记录排查分布式启动与通信故障 |
| [首次学习的短路线](chapters/learning-paths.md#先用现有材料走通一条短路线) | 从第一课继续完成缓存实验、调度手算、请求图和量化 Linear |
| [CPU KV Cache 实验](chapters/part-01-inference/03-kv-cache/lab.md) | 比较 KV Cache 前后的逐步 logits 与计算工作量 |
| [CPU INT4 Linear 实验](chapters/part-09-quantization/08-bit-packing-serialization-and-repack/lab.md) | 分组缩放、半字节打包、量化 Linear 与误差/存储分析 |
| [7 篇专题导读](references/topic-guides.md) | 请求、缓存、算子、编译、量化、并行、推测的具体学习入口 |
| [学习路线](chapters/learning-paths.md) | 学生、工程师、量化方向的阶段安排与章节分工 |
| [详细课程目录](chapters/README.md) | 各章前置、练习、设备条件和交付状态 |

## 深入工程与实验

- [工程设计](engineering/architecture.md)：教学引擎、正式 vLLM 实验与后端职责。
- [量化篇设计](chapters/part-09-quantization/design.md)：策略、张量契约、算子加速与端到端验证。
- [特性与优化地图](references/feature-map.md)：优化、并行术语、组合约束和注册项清单。
- [CUDA/MACA 环境](platforms/README.md)：A100/C500 配置填写与验证层级。
- [实验规范](engineering/experiments.md)：负载、性能指标、质量与原始证据。
- [开发路线](engineering/roadmap.md)：材料交付顺序及里程碑依赖。
- [参考来源](references/README.md)：上游文档、源码与查阅范围。
- [验证记录](../reports/README.md)：已执行的检查与尚待验证的部分。

## 参与建设

- [贡献说明](../CONTRIBUTING.md)与[更新记录](../CHANGELOG.md)。
- [章节模板](maintenance/templates/lesson.md)、[GPU 运行模板](../configs/templates/gpu-run.json)与[功能验证模板](../configs/templates/feature-validation.json)。
- [课程数据](../metadata/course/catalog.json)与[特性清单](../metadata/upstream/features.json)。
- [维护者上传说明](maintenance/publishing.md)。
