# Part 6 · 调度、批处理与重叠执行

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 2—3、5。

同一批请求换一个准入顺序，首字和后续间隔可能反向变化。用逐轮记录回答谁在等待、哪个预算先耗尽、抢占后要重做什么。最后再判断哪些工作可以并行，哪些依赖必须等到下一轮。

从仓库根目录运行 `python -m scripts.experiments.lesson0601`。默认实验只用 Python 3.11+ 标准库。

## 按问题选实验

| 小节 | 实验与产出 | 对照阅读 |
| --- | --- | --- |
| [6.1 连续批处理与调度策略](01-continuous-batching-and-scheduling-policies/README.md) | [重放长短请求并核对排队、公平性、抢占重算与吞吐](01-continuous-batching-and-scheduling-policies/lab.md) | [源码](01-continuous-batching-and-scheduling-policies/source-walk.md) · [解答](01-continuous-batching-and-scheduling-policies/exercises.md) |
| [6.2 Chunked Prefill](02-chunked-prefill/README.md) | [扫描分块阈值与每步预算，比较首 token 和逐 token 延迟](02-chunked-prefill/lab.md) | [源码](02-chunked-prefill/source-walk.md) · [解答](02-chunked-prefill/exercises.md) |
| [6.3 Token 预算与显存预算](03-token-and-gpu-memory-budgets/README.md) | [逐项核算请求槽、调度 token、KV 块和编码器余量](03-token-and-gpu-memory-budgets/lab.md) | [源码](03-token-and-gpu-memory-budgets/source-walk.md) · [解答](03-token-and-gpu-memory-budgets/exercises.md) |
| [6.4 异步调度与输出处理](04-async-scheduling-and-output-processing/README.md) | [重建输入准备、执行、反馈与取消的依赖时间线](04-async-scheduling-and-output-processing/lab.md) | [源码](04-async-scheduling-and-output-processing/source-walk.md) · [解答](04-async-scheduling-and-output-processing/exercises.md) |
| [6.5 DBO 与 TBO 对照](05-comparing-dbo-and-tbo/README.md) | [计算微批次通信交集并核对阈值与关键路径](05-comparing-dbo-and-tbo/lab.md) | [源码](05-comparing-dbo-and-tbo/source-walk.md) · [解答](05-comparing-dbo-and-tbo/exercises.md) |
| [6.6 调度功能组合与演进](06-scheduling-combinations-and-evolution/README.md) | [核验固定版本组合规则并按同卡数比较混部与分离容量](06-scheduling-combinations-and-evolution/lab.md) | [源码](06-scheduling-combinations-and-evolution/source-walk.md) · [解答](06-scheduling-combinations-and-evolution/exercises.md) |

下表把正文与实验验收分开。✅ 表示所列实验已验收，🧩 表示已有可复现结果，仍有设备或扩展路径待验。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 6.1 | [连续批处理与调度策略](01-continuous-batching-and-scheduling-policies/README.md) | 重放长短请求并核对排队、公平性、抢占重算与吞吐 | 🧩 | 完整课程 |
| 6.2 | [Chunked Prefill](02-chunked-prefill/README.md) | 扫描分块阈值与每步预算，比较首 token 和逐 token 延迟 | 🧩 | 完整课程 |
| 6.3 | [Token 预算与显存预算](03-token-and-gpu-memory-budgets/README.md) | 逐项核算请求槽、调度 token、KV 块和编码器余量 | 🧩 | 完整课程 |
| 6.4 | [异步调度与输出处理](04-async-scheduling-and-output-processing/README.md) | 重建输入准备、执行、反馈与取消的依赖时间线 | 🧩 | 完整课程 |
| 6.5 | [DBO 与 TBO 对照](05-comparing-dbo-and-tbo/README.md) | 计算微批次通信交集并核对阈值与关键路径 | 🧩 | 完整课程 |
| 6.6 | [调度功能组合与演进](06-scheduling-combinations-and-evolution/README.md) | 核验固定版本组合规则并按同卡数比较混部与分离容量 | 🧩 | 完整课程 |

<!-- END part-index -->
