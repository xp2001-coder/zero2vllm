# 8.7 源码导读 · 多模态图与编译排错

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/vision_replay.py)

1. 固定到 v0.34.0，读 [CompilationConfig 的多模态字段](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L601-L640)。区分显式预算、自动预算上界与媒体项数。另查 [encoder 编译判断](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/decorators.py#L57-L61)。把“选择模型”“允许编译”“允许捕获”列为三个检查点。
2. 到 [VllmConfig 的组合校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1499-L1518) 找禁用多模态处理与图配置的冲突。再看 [DBO 限制列表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3378-L3408)。写下多模态、编码器、LoRA 和图模式的具体判断，避免把某个版本的限制写成所有版本的永久性质。
3. 回到文本解码器，查 [均匀查询长大于 1 的处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L1612-L1629)，以及 [微批候选](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/cudagraph_utils.py#L262-L287) 和[运行时选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/cudagraph_utils.py#L558-L602)。这几处描述解码侧，不要当成 ViT 选桶实现。
4. 打开教学实现 `vision_replay.replay`。对比 `storage[:len(x)] = x` 与读取的两个分支。再到 `run_lab` 查枚举顺序。每次调用 `replay` 都重新分配字典，避免上一次子序列对下一次试验造成污染。五条记录只需考虑至多 31 个非空子序列，长轨迹可先按块删除，再对小窗口穷举。
