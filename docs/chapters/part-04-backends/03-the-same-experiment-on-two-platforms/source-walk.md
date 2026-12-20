# 4.3 源码导读 · 两个平台上的同一个实验

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/baseline_comparison.py)

## 从报告倒着读

先打开 [baseline_comparison.py](../../../../zero2vllm/reference/baseline_comparison.py)。第一遍只读 `run_lab`，注意无参数时构造的两份数据来自 `practice`。只有同时给出 `--cuda` 和 `--maca` 时才会读取外部报告。`numeric` 的手算例子与这一分支独立。

第二遍读 `compare`。把局部变量分成三列。

| 变量 | 形成条件 | 下一步 |
| --- | --- | --- |
| `blockers` | 配置不完整、负载或模式不匹配、窗口无效、汇总对不上 | 重建可比条件 |
| `failures` | 预热或运行失败、数量/长度/结束原因不合格、单侧重复请求不一致 | 查日志、预热和逐行错误 |
| `mismatches` | 前两列为空，但跨端 ID 有差异 | 拿到首个分叉前的共同前缀 |

先复核预热，再看正式请求。每一行都必须有合法输入、完整输出和约定的结束原因。同一端应与自己的预热 ID 一致。即使外层状态写着 consistent，若用原始行和窗口重算出的统计与报告矛盾，仍然要复核。

沿 `first_difference` 检查“相同前缀但一侧更短”的路径。若仅写 `zip` 循环，较短序列结束时循环自然退出，会漏掉这个案例。最后检查 `rates if clean else None`，解释为什么即便能算出某一侧的速率也要在比较表中留空。

## ID 从哪里来

从[采集器](../../../../zero2vllm/reference/single_device.py)的 `offline.batch` 看每个 `RequestOutput` 取第一个候选的逻辑。对应上游 v0.22.0 的 [generate](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/llm.py#L422-L473)。再看[流式响应](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/openai/completion/serving.py#L390-L414)，`prompt_token_ids` 和 `token_ids` 分别对应输入与新增输出。抓住协议字段的语义才能拼出可比较的序列。

最后回到 [MetaX 平台选择](https://github.com/MetaX-MACA/vLLM-metax/blob/eda1e4107f73e24e0a983745b7921d254b06c1c5/vllm_metax/platform.py#L375)，记下两端允许出现差异的实现字段。对比器只核对列出的声明与结果，无法证明文件摘要、实际加载的库、设备或时钟可信。迁移报告要附这些独立证据。
