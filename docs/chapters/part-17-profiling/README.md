# Part 17 · 评测、性能分析与优化方法

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 4；按实验选择 Part 5—16。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 17.1 | [基准测试工具与负载](01-benchmark-tools-and-workloads/README.md) | 生成可重复输入并区分开环 QPS 与闭环并发 | 🧩 | 教学骨架 |
| 17.2 | [延迟目标与参数搜索](02-latency-targets-and-parameter-searches/README.md) | 寻找满足尾延迟目标的配置，计入失败与超时 | 🧩 | 教学骨架 |
| 17.3 | [Profiling 全链路](03-profiling-across-the-stack/README.md) | 无 profiler 测性能，另取匹配负载抓 trace；区分累计 kernel 时间、重叠与墙钟时间 | 🧩 | 教学骨架 |
| 17.4 | [观测与请求级指标](04-observability-and-per-request-metrics/README.md) | 把服务时间线与单请求延迟对应起来 | 📋 | 教学骨架 |
| 17.5 | [质量、复现与 Batch Invariance](05-quality-reproducibility-and-batch-invariance/README.md) | 比较 logits/质量/性能三种结果并解释差异 | 📋 | 教学骨架 |
| 17.6 | [系统消融与综合项目](06-system-ablations-and-capstone-projects/README.md) | 交付可复现优化报告、原始数据及不生效的配置 | 🧩 | 教学骨架 |

<!-- END part-index -->
