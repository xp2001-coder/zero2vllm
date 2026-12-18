# 迭代计划与验收标准

按可运行成果推进。完整范围见 [课程目录](../chapters/README.md) 和 [特性地图](../references/feature-map.md)，读者的进入顺序见 [学习路线](../chapters/learning-paths.md)。以下是交付顺序，各专题正文和实验继续按阶段完成。

| 阶段 | 交付物 | 验收标准 | 当前状态 |
| --- | --- | --- | --- |
| M0 工程设计 | 架构、目录、CPU 引导实验、版本配置、自动检查 | 无第三方依赖运行；缓存 logits 一致；配置缺项可识别 | 已完成本地首版 |
| M1 双平台运行基线 | A100/C500 各一个固定镜像、小模型、服务示例与原始记录 | 每平台一张完整卡；离线、流式生成成功；版本和模型可追溯 | 待机器环境 |
| M2 PyTorch 教学引擎 | 对等模型、真实权重、生成与 KV Cache | 与参考实现及真实模型参考路径对齐；两平台分别检查 | 2.1—2.7 CPU 教学材料、模型与缓存检查、本机 HTTP 服务已完成；真实权重增量 KV 与 GPU 验证待做 |
| M3 调度与分页 | 请求生命周期、连续批处理、设备缓存存储 | 完成/取消/异常后无块泄漏；输出正确；容量不足行为明确 | 2.3—2.6 已验证 CPU 生命周期、调度、物理块张量存储与前缀共享；共享感知准入、真实模型增量 KV、GPU 算子与张量批执行待做 |
| M4 单卡优化体系 | Part 5—10：KV/APC、调度、Attention、编译/Graphs、量化、推测 | 每类有原理、源码、最小实验与组合条件；两平台各自记录 | Part 9 正文 14/14，已附 CPU 实验及固定源码记录；双平台实测和其他专题按各篇验收 |
| M5 分布式体系 | Part 11—13：TP/PP/DP/EP/CP/PCP/DCP/SP、MoE/DBO/EPLB、PD/EC | 进程组、张量/缓存布局、P/D性能表与配比、KV传输/存储、排队与联合SLO验收 | [11.1](../chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/README.md) 已验证 CPU 进程组和集合通信，跨卡测量待完成 |
| M6 模型与服务体系 | Part 14—16：Pooling/多模态/LoRA、约束生成/工具/推理、权重/RL | 功能与输入输出契约明确，加载/取消/恢复和组合有检查 | 已完成目录设计，正文/实测待做 |
| M7 系统分析与平台扩展 | Part 17—18：bench/profiling/质量/观测、MACA/插件/部署与贡献 | 交付数据、质量与性能报告；维护完整特性台账 | 已有 Profiling 导读与 W0—W7 矩阵；实测待做 |
| M8 教学发布 | 学生/工程师/量化路线、文档站、贡献指南、阶段标签 | 新读者按说明复现；链接/代码/许可证和出处核对完成 | 路线设计已提供，发布待做 |

### 里程碑之间的依赖

- Part 9 的 W4A16 教学主线已完成，覆盖数值契约、打包、Kernel、vLLM 量化路径和服务评估。 [量化篇目录](../chapters/part-09-quantization/README.md)
- 量化 GPU 实验依赖对应平台的 M1 基线，可直接在正式 vLLM 实验层采集。 [9.14 双平台手册](../chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/gpu-lab.md)
- M4 逐专题验收。PCP/DCP 等专题可先交付推导与源码阅读，实际通信实验另需设备。
- Part 17 的基本测量方法随 M1 开始使用；M7 再交付系统分析和综合项目。

## 接下来可直接推进的工作

[Part 1 的 1.1—1.6](../chapters/part-01-inference/README.md)已补齐正文、CPU 代码、参数命令、练习答案和统一运行入口。1.4 为性能指标，1.6 为采样与数值正确性；0.x 作为课前准备。先收集整篇试学反馈，再推进教学引擎。

1. 用 Part 1 的综合练习核对讲解深度、命令可复制性与错误提示；按试学结果调整难度和时长。
2. 试学 [2.1 最小 PyTorch 模型](../chapters/part-02-engine/01-pytorch-model/README.md)与 [2.2 真实权重加载](../chapters/part-02-engine/02-loading-real-model-weights/README.md)，复查逐层对齐与生成结果；试学 [2.3 请求生命周期](../chapters/part-02-engine/03-request-and-cache-lifecycles/README.md)的取消与隔离案例，试学 [2.4 迭代调度](../chapters/part-02-engine/04-from-static-to-continuous-batching/README.md)的六组对照，试学 [2.5 分页缓存](../chapters/part-02-engine/05-paged-caching/README.md)的地址、读取与回收，试学 [2.6 前缀缓存](../chapters/part-02-engine/06-prefix-caching/README.md)的冷暖对照、引用计数与逐出，试学 [2.7 HTTP 与流式输出](../chapters/part-02-engine/07-http-and-streaming-output/README.md)的客户端、背压、取消与错误收尾，3.1—3.5 已完成固定源码、调度/KV、模型执行、Runner 演进和配置解析的 CPU 实验，下一步试学 3.4—3.5，再推进第四篇双平台环境与基线。
3. 收集 A100、C500 的环境信息，选定共同 vLLM 版本候选与各自镜像。
4. 先验证两平台小模型前向及生成，再固定正式部署步骤。
5. 将已交付的专题导读逐步扩展为固定版本的源码实验，继续补齐量化算子与服务的设备记录。 [专题导读](../references/topic-guides.md) · [量化验收报告](../chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/acceptance-report.md)
6. 每轮上游版本更新都核对注册项、废弃参数与章节覆盖，避免只追加关键词而没有练习和证据。

硬件信息到位后，优先完成 M1，尽早暴露 MACA 侧依赖与算子差异。CPU 内容和硬件基线可以分别推进，最后在相同测试约定下对齐。

## M1 实机检查单

- 记录 A100 显存规格/形态、C500 实际型号/显存、主机系统和架构。
- 获得镜像地址与摘要、驱动和容器运行要求；不改动未经确认的现有驱动。
- 容器内只看到一张完整 GPU，保存设备信息。
- 记录实际 PyTorch/vLLM/插件/算子库版本。
- 固定同一个小模型与 Tokenizer revision。
- 保存加载、短生成、流式请求的原始结果和错误。
- 建立并发 1 的性能记录，再尝试并发 4。
- 每个平台独立标记通过状态，不以另一平台的结果替代。

## 完成标准

一个章节完成需要：文字可读、代码能运行、核心结果有检查、平台状态明确、出处可追溯。一个平台可用需要真实执行记录。一个发布版本需要从新环境按文档复现并固定版本。


Part 13共12节，13.1—13.2已交付工程边界、离线SLO分析与P/D测量协议审计。后续建设单阶段性能表和SLO容量查询，再接真实KV传输、Mooncake、Dynamo/llm-d控制面与生产运维验收；具体范围见[本篇规划](../chapters/part-13-disaggregation/README.md)。
