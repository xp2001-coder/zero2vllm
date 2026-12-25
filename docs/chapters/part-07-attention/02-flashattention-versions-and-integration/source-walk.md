# 7.2 源码导读 · 从平台探测追到一次变长调用

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/flash_integration.py)

以下链接固定到 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）。

## 1. 先核实版本号的来源

[get_flash_attn_version](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/fa_utils.py#L74-L118) 入口处先区分 XPU 与 ROCm。ROCm 分支的 `None` 用于跳过该版本参数，不能据此宣称该平台没有注意力实现。CUDA 路径取扩展支持信息，按设备选择初值，然后读取显式配置。把“初值”和“用户要求”分栏记下。

[特性修正](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/fa_utils.py#L119-L176) 还会处理 Blackwell 的 FA3 请求、ALiBi、特殊头维和批不变性。继续读 [特殊路径与最终支持检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/fa_utils.py#L178-L221)，上一步有候选并不保证这里能返回。实验只覆盖普通 128 维头与其中几项修改。

## 2. 检查后端输入

[头宽与 KV 类型检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L424-L459) 先看头宽对齐和上限，再看平台与版本；缓存类型有自己的检查函数。调试时同时记录请求值与拒绝分支，尤其关注“计算 BF16，缓存 FP8”这样的混合配置。

## 3. 沿着参数认出布局

在 [提取实际序列长度](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1309-L1327) 和 [调用密集注意力封装](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1428-L1463) 之间追踪同一组变量。`cu_seqlens_q` 描述查询边界，`seqused_k` 配合 `block_table` 表达缓存有效区间，`max_seqlen_k` 还可能为特定路径做页对齐。不要把对齐后的上限当作每条请求都能看见的键数。

对照 [DCP 上下文为空的分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1514-L1547)，这里给 K 和 Q 传入相同累计长度。只有匹配这个上下文前提时才能照用。最后记录 `fa_version` 参数与对应的实际调用，单看封装符号中的版本字样仍然不足。
