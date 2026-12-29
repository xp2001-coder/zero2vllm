# Part 12 · MoE 与通信优化

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 7、8、11。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 12.1 | [MoE 计算链路](01-the-moe-computation-path/README.md) | 手算 top-k 权重，追踪分组下标并核对共享分支与逐行枚举 | 🧩 | 完整课程 |
| 12.2 | [Expert Parallelism](02-expert-parallelism/README.md) | 画出两成员的分发矩阵，区分远程任务数和去重后的激活行数 | 🧩 | 完整课程 |
| 12.3 | [Fused MoE Kernel](03-fused-moe-kernels/README.md) | 核对两种布局下的量化 SwiGLU 输出，复算路由、通信与矩阵乘时间 | 🧩 | 完整课程 |
| 12.4 | [All-to-All 后端](04-all-to-all-backends/README.md) | 比较按目标合并与全收集，核算双向载荷、耗时交点和后端回退 | 🧩 | 完整课程 |
| 12.5 | [EPLB 与弹性专家并行](05-eplb-and-elastic-expert-parallelism/README.md) | 逐槽复算副本分流，比较热点漂移前后的迁移收益与缩容条件 | 🧩 | 完整课程 |
| 12.6 | [MoE 重叠与综合调优](06-moe-overlap-and-combined-tuning/README.md) | 建立算子时间线与消融矩阵，解释收益来源 | 📋 | 教学骨架 |

<!-- END part-index -->
