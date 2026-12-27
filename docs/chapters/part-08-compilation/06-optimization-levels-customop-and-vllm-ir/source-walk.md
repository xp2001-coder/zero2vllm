# 8.6 源码导读 · 优化级别、CustomOp 与 vLLM IR

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/ir_dispatch.py)

从模型往下追，同时单独看配置如何生效。以下链接固定到同一版源码。

1. [优化等级和判断函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L161-L205) 给出四种预设的目标。查[具体默认值](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L283-L373)，数出默认字典中有几项是函数。再查[递归补齐逻辑](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1001-L1028)，解释显式 NONE 为什么会保留。
2. [CustomOp.dispatch_forward](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/custom_op.py#L172-L218) 处理平台相关的方法选择。[RMSNorm.forward_native 与 forward_cuda](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/layernorm.py#L79-L121) 显示同一层可以沿哪些路径进入 IR。拿 `residual=None` 跟一遍，再加入残差。
3. [IR 的语义定义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/ir/ops/layernorm.py#L9-L68) 给出参考运算。读 [IrOp.dispatch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/ir/op.py#L321-L359)，分别标出空优先级、实现未受支持、参数不匹配和全部跳过四个分支。教学 `choose` 假设总是给非空优先级，真实空清单的行为另看这段代码。
4. [lower_matched_op](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/ir/lowering_pass.py#L41-L66) 成功匹配后用假参数分派，把选择记录到 `selected_impls`，再替换图。最后读[与缓存有关的 uuid](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/ir/lowering_pass.py#L113-L128)。优先级影响生成的代码，切换时需要考虑旧产物是否仍能复用。
