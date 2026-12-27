# 8.1 源码导读 · torch.compile 集成

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/compile_guards.py)

1. 从 [PyTorch 2.7 的 torch.compile](https://docs.pytorch.org/docs/2.7/generated/torch.compile.html) 查 `dynamic` 和 `fullgraph` 的含义，再读参考实现的 `probe`。在 `backend` 中记录节点只是观察调用，返回 `gm.forward` 才保证后续计算继续。`fullgraph=True` 约束一次捕获的完整性，不承诺未来所有输入复用同一张图。
2. 到固定 v0.34.0 的 [support_torch_compile](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/decorators.py#L122-L185) 找动态输入参数。对照[动态形状与 guard 处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/torch_compile.md#L38-L77)。vLLM 对输入有额外约束，普通 PyTorch 探针不能代表它处理 guard 的逻辑。
3. 读[自定义 Attention 与分段说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/torch_compile.md#L173-L188)，再查 [PiecewiseCompileInterpreter](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/backends.py#L714-L800)。用两种颜色标出 Dynamo 收到的一个自定义节点与后端按 `splitting_ops` 划出的子模块。
4. 选一个具体 lowering。进入 [VllmIRLoweringPass](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/ir/lowering_pass.py#L41-L68)，找假参数、`dispatch`、`selected_impls` 和 `replace_by_example`。将 RMSNorm 代入，注意原地语义和缺省实参。此处生成的是替换后的图，最终 kernel 还要往下查。
5. 沿 [Triton NVIDIA 编译器](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py) 查 `add_stages`、TTIR、TTGIR、LLIR 与后续阶段。此链接跟随上游，复现实验时另存实际安装版本和源码 revision。没有进入 Triton 的路径跳过这一步。

加分练习见 [PyTorch 编译排错指南](https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html)。同一故障先用计数后端复现，然后切到 Inductor。只在第二步出错时，优先收集后端产物。
