# 7.4 源码导读 · 追踪潜变量、索引与后端声明

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/latent_attention.py)

以下链接固定到 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）。

## 1. 找吸收发生的位置

先读 [MLA 两种公式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/attention/mla_attention.py#L55-L112)，把 `kv_c`、`W_UK`、`W_UV` 分别标为共享潜变量、内容键投影和值投影。[MHA 与 MQA 调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/attention/mla_attention.py#L1125-L1168) 按路径传递不同形状。[查询变换](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/attention/mla_attention.py#L1352-L1375) 的批量矩阵乘对应正文第一个恒等式。阅读时把头轴、序列轴与潜变量轴各画一列，转置后再对比实验单头向量。

## 2. 三个类声明了什么

| 固定版实现 | 声明的内核块长 | 计算能力主版本检查 |
| --- | --- | --- |
| [FlashMLA](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/mla/flashmla.py#L46-L89) | 64 | 9 或 10 |
| [CUTLASS MLA](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/mla/cutlass_mla.py#L38-L66) | 128 | 10 |
| [FlashInfer MLA](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/mla/flashinfer_mla.py#L193-L241) | 32、64 | 10 |

这只是三个类的局部检查。还要追踪页面与内核块的映射、扩展支持和 `supports_combination`，不能由此宣布某张卡可运行某个模型。[CUDA MLA 排序](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/cuda.py#L98-L152) 对稀疏、架构、头数等另有分支。

## 3. 索引从哪里来，到哪里去

[索引器后端](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/mla/indexer.py#L218-L253) 与 [稀疏实现消费缓冲](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/mla/flashmla_sparse.py#L1515-L1543) 属于两个职责。继续对照 [按请求转换索引](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/mla/flashmla_sparse.py#L922-L961) 的块表、请求 ID、有效长度与分布式过滤。不要用转换后的物理地址作为旋转位置编号。

[模型专用注册项](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/registry.py#L96-L149) 列出若干独立入口。[MiniMax M3 的实现说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/minimax_m3/nvidia/sparse_attention_msa.py#L1-L13) 区分缓存和执行阶段，[读取 top-k 块数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/minimax_m3/nvidia/sparse_attention_msa.py#L182-L198) 与 [消费索引](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/minimax_m3/nvidia/sparse_attention_msa.py#L365-L405) 可验证粒度。实验用 token 粒度的合成选择器，不复刻这些模型的索引算法。
