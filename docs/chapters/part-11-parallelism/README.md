# Part 11 · 并行切分与分布式执行

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

从 **11.1** 开始，只需要会算矩阵乘法。后续小节结合 Part 3 和 Part 5—8 的引擎、缓存、调度与算子知识。11.1 已验证 CPU 多进程通信，11.2 至 11.10 均提供可复现的 CPU 实验。全篇 10 节已发布，GPU 多卡通信与多机部署待实测。

先跟着 [rank 5 找到自己的通信伙伴](01-parallel-dimensions-and-communication-basics/README.md)，再[手算四种集合通信](01-parallel-dimensions-and-communication-basics/collectives.md)。没有 GPU 也可以[启动四个 Gloo 进程](01-parallel-dimensions-and-communication-basics/distributed-lab.md)，复现选错组时形状正确、数值错误的现象。对照 [vLLM 源码](01-parallel-dimensions-and-communication-basics/source-walk.md)核对实际分组。

- [11.2 张量并行](02-tensor-parallelism/README.md) · 两层 MLP 的通信边界与 KV 复制 · [实验](02-tensor-parallelism/lab.md) · [源码](02-tensor-parallelism/source-walk.md)

- [11.3 流水线并行](03-pipeline-parallelism/README.md) · 从 12 层模型的微批时间线找出瓶颈阶段 · [实验](03-pipeline-parallelism/lab.md) · [源码](03-pipeline-parallelism/source-walk.md)

- [11.4 数据并行](04-data-parallelism/README.md) · 对照副本忙时、排队与整批吞吐 · [实验](04-data-parallelism/lab.md) · [源码](04-data-parallelism/source-walk.md)

- [11.5 上下文并行](05-context-parallelism-concepts/README.md) · 用六个位置检验分块注意力的合并公式 · [实验](05-context-parallelism-concepts/lab.md) · [源码](05-context-parallelism-concepts/source-walk.md)

- [11.6 预填充上下文并行](06-prefill-context-parallelism/README.md) · 把长提示词的位置映射到进程组和 KV 槽位 · [实验](06-prefill-context-parallelism/lab.md) · [源码](06-prefill-context-parallelism/source-walk.md)

- [11.7 解码上下文并行](07-decode-context-parallelism/README.md) · 沿一个查询头对照两种归约路径和完整注意力 · [实验](07-decode-context-parallelism/lab.md) · [源码](07-decode-context-parallelism/source-walk.md)

- [11.8 序列并行与 Async TP](08-sequence-parallelism-and-async-tp/README.md) · 追踪激活行与通信顺序，核对不同版本的融合条件 · [实验](08-sequence-parallelism-and-async-tp/lab.md) · [源码](08-sequence-parallelism-and-async-tp/source-walk.md)

- [11.9 组合并行与拓扑规划](09-combining-parallelism-and-planning-topology/README.md) · 解释角色隔离时 14 张卡为何要用三台八卡机 · [实验](09-combining-parallelism-and-planning-topology/lab.md) · [源码](09-combining-parallelism-and-planning-topology/source-walk.md)

- [11.10 分布式启动与排错](10-distributed-launch-and-debugging/README.md) · 用四个进程的事件记录排查分布式启动与通信故障 · [实验](10-distributed-launch-and-debugging/lab.md) · [源码](10-distributed-launch-and-debugging/source-walk.md)

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 11.1 | [并行维度与通信基础](01-parallel-dimensions-and-communication-basics/README.md) | 画出 rank 5 的各组成员，复现选错组导致的数值错误，计算每个 rank 与全组的通信量 | 🧩 | 完整课程 |
| 11.2 | [Tensor Parallelism](02-tensor-parallelism/README.md) | 用两层 MLP 定位偏置与分片错误，核算 TP=4 和 TP=8 的 KV 占用 | 🧩 | 完整课程 |
| 11.3 | [Pipeline Parallelism](03-pipeline-parallelism/README.md) | 重画三阶段时间线，解释按耗时分层与增加微批的效果 | 🧩 | 完整课程 |
| 11.4 | [Data Parallelism](04-data-parallelism/README.md) | 比较轮询与按剩余工作量分配的等待时间、忙时和整批吞吐 | 🧩 | 完整课程 |
| 11.5 | [Context Parallelism 概念](05-context-parallelism-concepts/README.md) | 用六个位置复现局部注意力等权平均的错误，核对两种通信方案 | 🧩 | 完整课程 |
| 11.6 | [Prefill Context Parallelism](06-prefill-context-parallelism/README.md) | 手算 TP 与 PCP 组合的进程分工，核对跨块位置与缓存槽位 | 🧩 | 完整课程 |
| 11.7 | [Decode Context Parallelism](07-decode-context-parallelism/README.md) | 追踪分片 KV 的本地输出，复原完整注意力并核算逐卡缓存与通信字节 | 🧩 | 完整课程 |
| 11.8 | [Sequence Parallelism 与 Async TP](08-sequence-parallelism-and-async-tp/README.md) | 核对分行前后的输出和通信，区分历史编译优化与当前 MoE 实现 | 🧩 | 完整课程 |
| 11.9 | [组合并行与拓扑规划](09-combining-parallelism-and-planning-topology/README.md) | 比较 16 个 rank 的两种放置，交付 P/D 资源、显存和链路预算 | 🧩 | 完整课程 |
| 11.10 | [分布式启动与排错](10-distributed-launch-and-debugging/README.md) | 对照多进程事件定位首个异常，区分卡数不足、通信不匹配和等待超时 | 🧩 | 完整课程 |

<!-- END part-index -->
