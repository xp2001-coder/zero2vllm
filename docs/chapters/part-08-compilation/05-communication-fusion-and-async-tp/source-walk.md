# 8.5 源码导读 · 通信融合与 Async TP

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/tp_overlap.py)

这里分开阅读两条实现路线。异步 TP 使用 [PyTorch 的分块通信与计算说明](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487/1) 与[对称内存接口](https://docs.pytorch.org/docs/stable/symmetric_memory.html)。找出通信块就绪、对端可见、消费完成三种事件。对照本课 `start=max(end, ready)`，把一个就绪时间细分成多个事件。

在 vLLM v0.34.0 中具体跟踪 **All-Reduce + RMSNorm**。这条图替换证据不能用来断言某个异步 TP 开关存在。

1. [PassConfig](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L212-L278) 查 `fuse_allreduce_rms` 和大小约束。再到 [pass 注册处](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/pass_manager.py#L168-L196) 看它相对其他模式的顺序。
2. 并排阅读[基础模式与带残差的模式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L349-L487)。对照输入、输出、残差别名与归约前后顺序。画两条线标出要返回给其他消费者的值。
3. [AllReduceFusionPass](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L984-L1147) 里检查平台和参与规模的条件，找到 `is_applicable_for_range`。将当前编译范围和实际输入字节分别记录。遇到未命中时先核对范围与模式，再查执行轨迹。

独立手算时，可以把 `comm` 调至高于 `compute`。此时 `start` 更常被 `ready` 决定。图上的等待落到计算通道，但原因在数据未到。
