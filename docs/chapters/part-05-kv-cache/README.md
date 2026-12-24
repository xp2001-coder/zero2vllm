# Part 5 · KV Cache、Prefix Cache 与长上下文

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 1—3。

请求前缀相同，哪些计算可以跳过？从单页地址开始，把命中、逐出、分组和跨层状态串起来。调试时先检查位置、槽位和生命周期，再看命中率与容量。长上下文模型还要检查哪一种状态必须保留到下一步。

从仓库根目录运行 `python -m scripts.experiments.lesson0501`。默认实验只用 Python 3.11+ 标准库。

## 按问题选实验

| 小节 | 实验与产出 | 对照阅读 |
| --- | --- | --- |
| [5.1 PagedAttention 与缓存布局](01-pagedattention-and-cache-layouts/README.md) | [核对六种页布局的字节寻址和尾块浪费](01-pagedattention-and-cache-layouts/lab.md) | [源码](01-pagedattention-and-cache-layouts/source-walk.md) · [解答](01-pagedattention-and-cache-layouts/exercises.md) |
| [5.2 Automatic Prefix Caching](02-automatic-prefix-caching/README.md) | [回放整块 APC，核对末 token 和逐出后的重算](02-automatic-prefix-caching/lab.md) | [源码](02-automatic-prefix-caching/source-walk.md) · [解答](02-automatic-prefix-caching/exercises.md) |
| [5.3 缓存键与共享隔离](03-cache-keys-and-sharing-isolation/README.md) | [逐块检查媒体、LoRA 和 salt 改变后的共享边界](03-cache-keys-and-sharing-isolation/lab.md) | [源码](03-cache-keys-and-sharing-isolation/source-walk.md) · [解答](03-cache-keys-and-sharing-isolation/exercises.md) |
| [5.4 缓存生命周期与路由](04-cache-lifecycle-and-routing/README.md) | [回放共享引用、抢占重算和两副本排队](04-cache-lifecycle-and-routing/lab.md) | [源码](04-cache-lifecycle-and-routing/source-walk.md) · [解答](04-cache-lifecycle-and-routing/exercises.md) |
| [5.5 混合模型缓存管理](05-cache-management-for-hybrid-models/README.md) | [核算混合层有效区间、页对齐和共同恢复边界](05-cache-management-for-hybrid-models/lab.md) | [源码](05-cache-management-for-hybrid-models/source-walk.md) · [解答](05-cache-management-for-hybrid-models/exercises.md) |
| [5.6 Mamba 与线性模型状态缓存](06-state-caching-for-mamba-and-linear-models/README.md) | [回放卷积与递推状态，检验草稿回滚后的下一步](06-state-caching-for-mamba-and-linear-models/lab.md) | [源码](06-state-caching-for-mamba-and-linear-models/source-walk.md) · [解答](06-state-caching-for-mamba-and-linear-models/exercises.md) |
| [5.7 KV Offloading 与分层缓存](07-kv-offloading-and-tiered-caching/README.md) | [比较重算、本机换入和远端分层读取的关键路径](07-kv-offloading-and-tiered-caching/lab.md) | [源码](07-kv-offloading-and-tiered-caching/source-walk.md) · [解答](07-kv-offloading-and-tiered-caching/exercises.md) |
| [5.8 上下文扩展与 KV Sharing](08-context-extension-and-kv-sharing/README.md) | [区分长度准入、显存预算、滑窗可见性与跨层共享](08-context-extension-and-kv-sharing/lab.md) | [源码](08-context-extension-and-kv-sharing/source-walk.md) · [解答](08-context-extension-and-kv-sharing/exercises.md) |
| [5.9 IndexCache 与稀疏索引缓存](09-indexcache-and-sparse-index-caching/README.md) | [追踪 DSA 跨层索引来源，衡量选择重叠和输出偏差](09-indexcache-and-sparse-index-caching/lab.md) | [源码](09-indexcache-and-sparse-index-caching/source-walk.md) · [解答](09-indexcache-and-sparse-index-caching/exercises.md) |

下表把正文与实验验收分开。✅ 表示所列实验已验收，🧩 表示已有可复现结果，仍有设备或扩展路径待验。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 5.1 | [PagedAttention 与缓存布局](01-pagedattention-and-cache-layouts/README.md) | 核对六种页布局的字节寻址和尾块浪费 | 🧩 | 完整课程 |
| 5.2 | [Automatic Prefix Caching](02-automatic-prefix-caching/README.md) | 回放整块 APC，核对末 token 和逐出后的重算 | 🧩 | 完整课程 |
| 5.3 | [缓存键与共享隔离](03-cache-keys-and-sharing-isolation/README.md) | 逐块检查媒体、LoRA 和 salt 改变后的共享边界 | 🧩 | 完整课程 |
| 5.4 | [缓存生命周期与路由](04-cache-lifecycle-and-routing/README.md) | 回放共享引用、抢占重算和两副本排队 | 🧩 | 完整课程 |
| 5.5 | [混合模型缓存管理](05-cache-management-for-hybrid-models/README.md) | 核算混合层有效区间、页对齐和共同恢复边界 | 🧩 | 完整课程 |
| 5.6 | [Mamba 与线性模型状态缓存](06-state-caching-for-mamba-and-linear-models/README.md) | 回放卷积与递推状态，检验草稿回滚后的下一步 | 🧩 | 完整课程 |
| 5.7 | [KV Offloading 与分层缓存](07-kv-offloading-and-tiered-caching/README.md) | 比较重算、本机换入和远端分层读取的关键路径 | 🧩 | 完整课程 |
| 5.8 | [上下文扩展与 KV Sharing](08-context-extension-and-kv-sharing/README.md) | 区分长度准入、显存预算、滑窗可见性与跨层共享 | 🧩 | 完整课程 |
| 5.9 | [IndexCache 与稀疏索引缓存](09-indexcache-and-sparse-index-caching/README.md) | 追踪 DSA 跨层索引来源，衡量选择重叠和输出偏差 | 🧩 | 完整课程 |

<!-- END part-index -->
