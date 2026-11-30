# 模型架构解读

[文档导航](../../README.md) · [课程目录](../../chapters/README.md)

从一个具体 checkpoint 出发，追踪模型结构如何改变推理。阅读时依次核对模型配置、Prefill 与 Decode 的计算路径、运行时保存的状态、数值格式和后端实现。每篇附带可以在 CPU 上复算的例子。

| 专题 | 要回答的问题 | 前置阅读 |
| --- | --- | --- |
| [DeepSeek-V4.1-Flash](deepseek-v41-flash/README.md) | 40 层如何共享全局 KV？890 B/token 怎样算出？这对 vLLM、DeepInfer 和分离部署意味着什么？ | [1.3 KV Cache](../../chapters/part-01-inference/03-kv-cache/README.md) · [1.5 模型结构](../../chapters/part-01-inference/05-model-structures/README.md) |
| [DeepSeek-V4.1-Flash 源码解读](deepseek-v41-flash/runtime.md) | 跟踪一个请求的前缀缓存、有界回放与增量写入，对照 vLLM 的回放子批 | [模型架构](deepseek-v41-flash/README.md) · [3.3 模型执行](../../chapters/part-03-vllm/03-model-execution-and-attention-backends/README.md) |
| [DeepSeek-V4.1-Flash 残差、记忆、视觉与生成](deepseek-v41-flash/components.md) | 读懂 Single-Pass mHC、Engram、多模态 MoE 和 DSpark，练习容量与工作量核算 | [模型架构](deepseek-v41-flash/README.md) · [Part 10 推测解码](../../chapters/part-10-speculation/README.md) |

第一次读模型论文，可以从本专题的层配置表和字节账本开始。想继续追源码，可以接着读 [3.3 模型执行与 Attention 后端](../../chapters/part-03-vllm/03-model-execution-and-attention-backends/README.md)。做容量规划时，再把状态和阶段边界带入 [Part 13 分离部署](../../chapters/part-13-disaggregation/README.md)。
