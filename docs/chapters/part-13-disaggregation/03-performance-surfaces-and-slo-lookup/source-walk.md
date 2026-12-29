# 13.3 源码导读 · 这个吞吐数来自哪次测量？

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

固定 [Dynamo v1.8.0](https://github.com/ai-dynamo/dynamo/tree/96860ccd59476b3531cde661bd4e381aab0fd16f)。本页按数据来源追踪，不要求安装 Kubernetes。先拿纸写出三列，分别记录数值的产生者、所在维度和使用者。

## 1. 从选择策略开始

从 [profile_sla 的策略分支](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/profile_sla.py#L137-L192) 找到两次不同的调用。进入 [rapid](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/rapid.py#L394-L430)，顺着 AIC 仿真、选择与部署配置生成向前看。还有[不支持的组合走简化配置的分支](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/rapid.py#L152-L177)。检查运行记录时，要能指出该次使用了什么数据和回退。得到一个部署文件不代表机器上完成了测量。

进入 [thorough](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/thorough.py#L490-L552)，分别找预填充和解码的候选测量。查看 [P 的 TTFT 入口](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/thorough.py#L164-L199) 和 [D 的结果组装](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/thorough.py#L287-L330)。注意 ITL 被传给标为 tpot 的参数。迁移前先查它对应哪一组事件、如何聚合，不能仅据字段名称将其与逐请求平均 TPOT 等同。

## 2. 为什么不能直接把插值文件当成本节的表？

[插值入口](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/interpolation.py#L83-L122) 对不同消费者区分文件数据与运行时的性能模型。继续看 [P 侧采样](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/utils/profile_prefill.py#L31-L75)，输入长度是自变量，记录 TTFT 及按设备折算的吞吐。原始数组写进 `raw_data.npz`。与本节固定 1024 输入、沿请求速率变化的曲线相比，横轴已经不同。只拿其中一个长度点不能还原客户端排队。

[D 侧采样](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/profiler/utils/profile_decode.py#L55-L114) 先用 KV token 容量估计可尝试的并发，逐点收集延迟与每卡吞吐。记录的上下文近似为输入长度加一半输出长度，KV 使用率按这个代表长度、请求数和 KV 上限推算。若输入 1024、输出 128、并发 8、上限 16384，代表长度为 1088，估算使用率为 53.125%。这没有逐页读取真实块表，也不含每个请求的峰值。只有一个上下文长度时还要注意代码发出的提示。

## 3. 导入前写一张对照表

| 记录 | 可以支持的判断 | 要补的证据 |
| --- | --- | --- |
| AIC 估算和候选配置 | 缩小 TP 与硬件选择范围 | 实际 backend 命中、版本和负载实测 |
| P 的长度与 TTFT 点 | 对比指定条件下的单点或曲线 | 请求速率、并发、失败和观测窗口 |
| D 的使用率与 ITL 点 | 对比不同上下文与负载 | 每实例 GPU 数、生成口径、请求级联合分布 |
| 本节 `lookup` 报告 | 在一个固定切片筛选已观察速率 | 原始来源真实性、真实交接、端到端验收 |

在[本地实现](../../../../zero2vllm/reference/pd_surface.py)里，先读 `_score` 怎样调用 `audit_phase`，再读 `lookup` 在哪里拒绝混合身份、聚合所有复测并返回空值。最后读 `holdout`，它只验证内部留出点，没有把预测值插进容量集合。若需要把自建数据交给平台，应先定义对应版本的字段转换与验证程序。本节未实现直接导入 Dynamo。
