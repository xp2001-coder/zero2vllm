# 4.1 源码导读 · CUDA 路径与 A100 基线

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/cuda_baseline.py)

## 从一行生成调用回到两个计时点

为便于和下一节对照，这里固定上游 v0.22.0。先读本仓库的 [single_device.py](../../../../zero2vllm/reference/single_device.py)，在 `offline` 找到构造模型和 `batch` 的两个计时范围，再沿以下路径阅读。

1. [LLM 初始化参数](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/llm.py#L176-L228)。把传给模型的 dtype、TP、显存比例、eager 逐个圈出来。看 [生成入口](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/llm.py#L422-L473) 的返回类型。整批结果有 token 序列，调用者看不到每个 ID 产生时的时间戳。
2. [EngineArgs](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/engine/arg_utils.py#L811) 里查 `enforce_eager`，再查 [利用率](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/engine/arg_utils.py#L1119) 和 [并发序列上限](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/engine/arg_utils.py#L1369)。将实际服务启动行与离线关键字并排抄一遍，避免遗漏参数。
3. [CompletionRequest](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/openai/completion/protocol.py#L134-L150) 中 `return_token_ids` 请求返回整数 ID。留意名称相近的 `return_tokens_as_token_ids` 对 logprobs 表示的作用，不能替代前者。
4. [流式响应构造](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/openai/completion/serving.py#L360-L414) 中跟踪首段 prompt 和之后的增量。到 [尾部用量及结束标记](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/openai/completion/serving.py#L440-L474) 对照 `stream_result`。本课只接受单个 completion、一个 choice、最后独立用量的协议组合。

**读完改一处。** 在 `synthetic` 的第二个输出事件里，把 `[8,9]` 拆成两次交付，结束原因只留在最后一次。保持顺序和总时长。预测交付数会从 2 变为 3，输出长度、首 ID 与吞吐都不变。若结果变了，检查是否把事件数拿来统计 token。
