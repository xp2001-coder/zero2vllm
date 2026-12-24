# 7.1 源码导读 · 沿一次循环定位四处数值更新

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/online_attention.py)

以下链接固定到 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）。

## 先在两个入口间作区分

[FlashAttention 后端调用点](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1508-L1551) 将参数交给扩展。继续阅读该文件可以追踪长度、块表、缩放和版本，但这里看不到每一步指数更新。为了检查代数，换到同版本公开的 Triton 实现。两者共享注意力语义，这条阅读路线并不表示调用 FA 后会再执行一遍 Triton。

## 沿一行查变量

1. 在 [初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L489-L505) 确认 `M`、`L` 和 `acc` 的形状。先排除 sinks、滑窗、量化和分段路径。`acc` 多出来的轴对应值通道，和实验中长度为 2 的 `numerator` 对应。
2. [点积与遮挡](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L656-L683) 先形成分数，再把无效项设为负无穷。若有 ALiBi 或其它偏置，要在进入归约前复核每个有效分数。调试时检查遮挡后的第三列即可检测 42 是否泄漏。
3. 打开 [softmax_step](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_attention_helpers.py#L462-L484)。把新旧最大值、指数和与 `alpha` 分别抄到实验第二步。`P` 只含本块相对于运行最大值的指数，尚未除以最终行和。注意负无穷行的安全替代值与返回的最大值承担不同作用。
4. 回到 [累加器缩放和乘 V](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L682-L714)。`alpha[:, None]` 向值通道广播，漏掉这一行会让分母正确而输出错误。再读 [写回分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L753-L781)，区分直接归一化和保留分段中间量。

## 留下可复查的断点

在纸上标出第一块结束、第二块归约后、最后写回三个时点。用 $[4,1]$、$[9,2.25]$ 和 $[6,2]$ 逐一对照，最后一组已经经过除法。如果只在低精度下偏差扩大，优先复核 `P` 转成乘法输入类型的位置，再查量化缩放和输出转换。
