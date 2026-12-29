# Part 12 · MoE 与通信优化

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

一批 4 行输入经过 top-2 路由，会产生 8 次专家计算。把它们放到两个进程后，有多少行要跨卡传输？如果把最忙的进程从 5 条任务降到 4 条，多发出去的激活和搬迁的权重又要多久才能收回成本？

本篇 6 节共用一张路由表，从逐行手算走到工程调优。前五节保留专家编号与路由权重，按问题更换隐藏维、专家函数或传输宽度。最后一节独立构造两个微批的时长，对照 16 组排程。每节都有可单独运行的 Python 3.11+ 标准库实验。源码导读统一固定在 vLLM v0.34.0。

**第一次接触 MoE**　从 [12.1 手算 t2](01-the-moe-computation-path/README.md) 开始，在 [12.2 追踪回包](02-expert-parallelism/lab.md)。涉及组内编号时可以回看 [11.1](../part-11-parallelism/01-parallel-dimensions-and-communication-basics/README.md)。阅读设备内核前建议补读第 7、8 篇与 [9.12 量化并行](../part-09-quantization/12-moe-parallel-sharding-and-quantization/README.md)。

**排查性能问题**　若输出有误，优先核对槽位、scale 和映射版本。若输出正确但耗时变长，先分开比较专家负载与链路负载，再找最后完成的事件。下表链接直达实验、源码和练习。

| 课程 | CPU 实验 | 延伸阅读 |
| --- | --- | --- |
| [12.1 MoE 计算链路](01-the-moe-computation-path/README.md) | [从四行激活追踪八条任务，核对错排前后的输出](01-the-moe-computation-path/lab.md) | [源码](01-the-moe-computation-path/source-walk.md) · [解答](01-the-moe-computation-path/exercises.md) |
| [12.2 Expert Parallelism](02-expert-parallelism/README.md) | [用发往两位成员的任务表比较三种专家放置](02-expert-parallelism/lab.md) | [源码](02-expert-parallelism/source-walk.md) · [解答](02-expert-parallelism/exercises.md) |
| [12.3 Fused MoE Kernel](03-fused-moe-kernels/README.md) | [从八条任务推导对齐、定容与量化尺度的索引](03-fused-moe-kernels/lab.md) | [源码](03-fused-moe-kernels/source-walk.md) · [解答](03-fused-moe-kernels/exercises.md) |
| [12.4 All-to-All 后端](04-all-to-all-backends/README.md) | [比较总字节与最忙方向，求两种通信方案的耗时交点](04-all-to-all-backends/lab.md) | [源码](04-all-to-all-backends/source-walk.md) · [解答](04-all-to-all-backends/exercises.md) |
| [12.5 EPLB 与弹性专家并行](05-eplb-and-elastic-expert-parallelism/README.md) | [检验热点漂移能否抵消一次迁移的收益](05-eplb-and-elastic-expert-parallelism/lab.md) | [源码](05-eplb-and-elastic-expert-parallelism/source-walk.md) · [解答](05-eplb-and-elastic-expert-parallelism/exercises.md) |
| [12.6 MoE 重叠与综合调优](06-moe-overlap-and-combined-tuning/README.md) | [用 16 组消融区分通信时长和整层完成时间](06-moe-overlap-and-combined-tuning/lab.md) | [源码](06-moe-overlap-and-combined-tuning/source-walk.md) · [解答](06-moe-overlap-and-combined-tuning/exercises.md) |

**验收范围**　正文与 CPU 实验已齐备。下表的 🧩 表示仍有设备验收待完成。实验中的时间与带宽为教学假设，A100、C500、多机通信与弹性恢复未实测。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 12.1 | [MoE 计算链路](01-the-moe-computation-path/README.md) | 手算 top-k 权重，追踪分组下标并核对共享分支与逐行枚举 | 🧩 | 完整课程 |
| 12.2 | [Expert Parallelism](02-expert-parallelism/README.md) | 画出两成员的分发矩阵，区分远程任务数和去重后的激活行数 | 🧩 | 完整课程 |
| 12.3 | [Fused MoE Kernel](03-fused-moe-kernels/README.md) | 核对两种布局下的量化 SwiGLU 输出，复算路由、通信与矩阵乘时间 | 🧩 | 完整课程 |
| 12.4 | [All-to-All 后端](04-all-to-all-backends/README.md) | 比较按目标合并与全收集，核算双向载荷、耗时交点和后端回退 | 🧩 | 完整课程 |
| 12.5 | [EPLB 与弹性专家并行](05-eplb-and-elastic-expert-parallelism/README.md) | 逐槽复算副本分流，比较热点漂移前后的迁移收益与缩容条件 | 🧩 | 完整课程 |
| 12.6 | [MoE 重叠与综合调优](06-moe-overlap-and-combined-tuning/README.md) | 对照 16 组时间线，解释微批、共享分支、融合和量化各自的收益与回退 | 🧩 | 完整课程 |

<!-- END part-index -->
