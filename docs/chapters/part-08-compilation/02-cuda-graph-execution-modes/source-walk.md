# 8.2 源码导读 · CUDA Graph 执行模式

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/graph_dispatch.py)

**先追配置。** 在 [CUDAGraphMode](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L129-L179) 找 `decode_mode` 和 `mixed_mode`，画出组合模式拆成两个元素的次序。接着读 [resolve_cudagraph_mode_and_sizes](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L1535-L1684)，分别标注 Attention 只支持部分形状、均匀查询长度大于一和缺少分段能力时的处理。不要把所有不支持都写成静默回退。

**再追运行时。** 从 [GPU 图管理器 dispatch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/cudagraph_utils.py#L558-L602) 的 `uniform_token_count` 开始，先找 decode 候选，再看 token 候选和 `_is_compatible`。没有候选时返回的描述符仍保留真实批大小。试解释为什么 token 相等却可能选择不同的图。

**单独读包装器。** [CUDAGraphWrapper](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/cuda_graph.py#L234-L357) 展示模式不匹配时的路径、首次记录输入地址及回放前的调试检查。在 [PyTorch CUDA Graph 说明](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) 中找静态张量和预热示例。不同执行器的实现入口可以不同，切勿把两段独立代码硬连成必经调用栈。

**核对简化。** `graph_dispatch.dispatch` 只看查询长度与桶，`run_lab` 的键仅有模式和容量。写出两项被省略的约束，再用一个微批或带适配器的反例说明真实键为什么需要它们。
