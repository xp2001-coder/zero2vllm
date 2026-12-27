# 8.4 源码导读 · 计算融合 Pass

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/norm_fusion.py)

先看 v0.34.0 的 [PassConfig](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L190-L236)，把 `fuse_norm_quant`、`fuse_act_quant`、`fuse_attn_quant` 和 RoPE 系列开关写在图的边上。它们表示哪些替换有机会参加。

1. 进入 [PostGradPassManager.configure](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/pass_manager.py#L147-L256)，按实际顺序记录哪些 pass 会被注册。注意平台分支和几个模式之间的优先关系。
2. 比较 [静态量化模式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/rms_quant_fusion.py#L234-L288)、[组量化模式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/rms_quant_fusion.py#L463-L556) 与[动态量化模式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/rms_quant_fusion.py#L557-L615)。逐个找 scale 由谁提供、替换函数返回什么。课程的 INT8 算术仅用于核对这些契约，不能证明真实后端支持同一组合。
3. 找 [RMSNormQuantFusionPass](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/rms_quant_fusion.py#L772-L844) 的模式注册，再回 [实际执行循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/pass_manager.py#L113-L145) 找范围过滤。检查顺序应为配置、注册、区间适用、图匹配、替换实现、最终轨迹。

最后在 `norm_fusion.run_lab` 里分别标出参考路径和候选路径。它们共用归一化函数，所以共同公式错误可能同时通过。用正文第二行的独立手算以及半步长检查补上这块盲区。
