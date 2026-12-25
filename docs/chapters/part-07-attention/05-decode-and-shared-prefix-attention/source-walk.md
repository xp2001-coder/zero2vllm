# 7.5 源码导读 · 两种归约接口怎样对应

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/decode_partitions.py)

以下链接固定到 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）。

## 1. 何时出现第三个网格维度

[选择 3D 路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L1217-L1243) 同时检查分片暂存区、查询长、批规模、因果与批不变性等。缺少任意必要工作区时就无法照此切分。[网格构造](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L1376-L1396) 用查询块、KV 头和分片组织工作。实验固定片数，仅检查数值和工作量，没有复刻启发式策略。

## 2. 读取的是分子还是已归一化输出

[有效分片和指数和](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L853-L881) 按当前序列真实长度计算活动片数。还要过滤未访问片的初始最大值，不能仅判断分母大于零。随后 [向量合并](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L883-L903) 对各片向量乘相同尺度再整体除法。此处向量尚未按片归一化。

另一条 [LSE 合并](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_merge_attn_states.py#L158-L184) 接口接受局部输出与 LSE。它先处理空片约定，减去两个 LSE 的较大者，再求指数。[最终加权](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_merge_attn_states.py#L201-L214) 使用归一化系数乘两个局部输出，两边都空时写零。实验的全空返回值为 None，迁移对比时先统一约定。

## 3. 找一个真实调用者

[上下文并行路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1644-L1675) 取得本轮查询段输出与 LSE，再和修正过的历史段状态合并。这里合并的是同一查询的不同键集合。它可以验证正文的代数，但没有证明本次服务跨请求复用了公共前缀。诊断共享效果还要追踪公共页是否被识别、查询如何编组及实际内核启动。
