# 11.2 源码导读 · 在 vLLM 里核对切分轴

[返回正文](README.md) · [实验指南](lab.md) · [练习](exercises.md)

固定 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。建议并排打开模型定义和并行层，先选一条普通 Llama 稠密前向路径，再沿变量往下找。下面的行号只对应这个提交。

## 从模型判断期望得到的布局

1. 看 [LlamaMLP 的构造和前向](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/llama.py#L85-L122)。`gate_up_proj` 传入两个中间宽度，`down_proj` 接回隐藏宽度。`maybe_fused_act_quant` 处要在本地完成门控配对。给定 `F=11008, TP=2`，本地合并投影输出宽度是 `5504 + 5504`，门控后为 `5504`。如果调试时只打印合并宽度，就无法判断两个半区的内容是否配对。
2. 对照 [堆叠权重的加载映射](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/llama.py#L348-L356)。`gate_proj` 和 `up_proj` 分别对应不同的 shard 标识。这里的 shard 标识告诉加载器“属于哪个逻辑投影”，TP rank 告诉它“投影里的哪一段”。用 Q、K、V 三个投影核对同一规则。
3. 看 [LlamaAttention 的整除条件和投影](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/llama.py#L142-L181)，再看[实际前向](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/llama.py#L226-L234)。从本地 QKV 切出 Q、K、V 后先做位置编码和 Attention，再交给 `o_proj`。按正文 TP=8 的例子，三个局部宽度分别为 512、128、128，输入该输出投影的本地宽度为 512。

## 到线性层确认究竟在哪里通信

| 断点 | 跟踪变量 | 预期 |
| --- | --- | --- |
| [列并行构造](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L469-L523) 与[前向](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L620-L634) | `gather_output`、`output_parallel` | 默认关闭收集。打开且 TP 大于 1 时才走这里的 All-Gather |
| [行并行前向](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L1835-L1855) | `input_is_parallel`、`bias_`、`reduce_results` | 已分片输入直接用，完整输入先按最后一维取本 rank 分片。常规归约开启时求和 |
| [行并行的防错条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L1779-L1790) | `skip_bias_add`、`bias` | 关闭归约时检查偏置处理能否交给下游 |

比较正文“先求和再加偏置”和实现的 `bias_`。源码允许 rank 0 在矩阵乘时先加，其余 rank 不加。因为 `(p₀+b)+p₁ = (p₀+p₁)+b`，实数代数上等价，浮点舍入顺序可能有差别。`skip_bias_add` 打开时还要继续跟调用者。`quant_method.apply` 负责本地计算，换低精度实现时仍要核对外围的归约位置。

## TP=8 时为什么 rank 1 也加载 KV0？

[QKVParallelLinear 的头数与副本数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L1105-L1134)先算 `num_kv_head_replicas`。在[这条加载分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L1348-L1364)，Q 和 K/V 的 `shard_rank` 算法不同。TP=8、KV=4 得到复制因子 2。把 0 到 7 分别整除 2，结果为 `0,0,1,1,2,2,3,3`。这一步还没有生成任何运行时缓存，它确定了各 rank 获得的 K/V 投影权重。随后按本地 KV 头存缓存才出现正文中的副本成本。

## 用同一张词表核对两个方向

- [词表补齐](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/vocab_parallel_embedding.py#L286-L301)还考虑新增词。实验只用原始词，补到 8 便于手算。
- 追[本地索引和掩码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/vocab_parallel_embedding.py#L182-L208)以及[查表分支和归约](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/vocab_parallel_embedding.py#L528-L569)。查找 `masked_fill_`。若只把非法本地索引换成 0，漏掉清零，局部第 0 行会泄漏进输出。
- 追 [LogitsProcessor._get_logits](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/logits_processor.py#L180-L199)。先看 `skip_gather` 是否提前返回，再看[收集分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/logits_processor.py#L122-L135)和裁剪。仅目标 rank 接收的 Gather 与每个 rank 都接收的 All-Gather 需要分别记账。[局部候选对通信](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/logits_processor.py#L242-L265)又是另一条路径。检查执行时到底选了哪条，才能把词表大小换算成网络字节。

读完后合上源文件，尝试解释为什么列并行、行并行和查表都返回二维张量，三者对跨卡合并的需求却可以完全不同。
