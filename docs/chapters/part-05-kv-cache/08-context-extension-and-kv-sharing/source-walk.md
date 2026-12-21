# 5.8 源码导读 · 从 YaRN 的频带走到共享层的查询选择

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 配置落在哪里

[上下文扩展示例](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/context_extension.md#L1-L29) 使用 `--hf-overrides` 的 `rope_parameters`，明确标注旧的 `--rope-scaling` 已不适用。把原始长度、factor、rope_theta 和模型长度上限分别抄下，避免只记上限。参数依赖具体模型配置。

[YaRN 实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/rotary_embedding/yarn_scaling_rope.py#L16-L84) 先确定 mscale，之后在 `_compute_inv_freq` 内生成两组频率、求校正区间并混合。最后对位置向量和逆频率做外积，生成带幅度的正余弦缓存。课堂 `phase` 只演示单通道混合。

## 2. 共享层如何找到生产层

[Gemma3n 投影选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/gemma3n.py#L310-L327) 先计算首个共享层下标，再在[目标命名与 forward](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/gemma3n.py#L355-L423) 中区分滑窗与全注意力的偏移。共享层仍投影 Q 并做位置变换，调用注意力时不再传入新 K/V。该映射来自模型结构，不应在别的模型上按层号盲套。

## 3. 快速路径实际选了哪些行

[fast_prefill_forward](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/gemma3n.py#L947-L1022) 先运行 self_decoder，再根据 `logits_indices_padded` 收集行送入 cross_decoder。缺少相关元数据时观察 `torch.arange` 的回退。最后只按有效索引合并，注意区分补齐行与输出行。

最后检查[开关注释](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/cache.py#L370-L377)中的 LoRA 批次条件和[配置校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1930-L1945)中的目标隐藏状态依赖。仅靠开关为真不足以保证执行了行裁剪。
