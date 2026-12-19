# 11.7 源码导读 · 从 DCP 组走到一个输出头

[正文](README.md) · [实验](lab.md) · [习题](exercises.md)

本文追踪 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。先看[部署说明的 DCP 小节](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/context_parallel_deployment.md#decode-context-parallel)建立容量直觉。下面分别跟踪 FlashAttention 和 MLA 的具体分支。两条路径的张量形状和后端选择要各自核对。

## 第一处断点放在模型构造之前

1. 在 [ParallelConfig](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L634-L650) 记录 TP、PCP、DCP。PCP=1 时 DCP 要整除 TP。PCP 大于 1 时，先看 DCP 是 1、PCP 还是 TP×PCP，接着检查 [11.6 的执行器限制](../06-prefill-context-parallelism/source-walk.md)。DCP 不再单独扩大 world size。
2. 在 [ModelConfig](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/model.py#L1578-L1627) 看查询头总数能否被 TP 整除。启用 DCP 且未使用 MLA 时，再看 TP 是否大于总 KV 头数、DCP 是否超过 `TP // KV`、每个 KV 头对应的 Q 头数是否能被 DCP 整除。这些检查之外，模型层还有自己的切分要求。CPU 示例额外要求普通连续分组不跨 KV 副本集合。
3. 在 [parallel_state.py](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2254-L2273) 先看 transpose 再看 reshape。DCP 跨 PCP 优先，组内按全局 rank 排序。TP=4、PCP=1、DCP=2 得到 `[0,1]` 与 `[2,3]`。换成 TP=2、PCP=2、DCP=2 时，同样是四个进程，组变成 `[0,2]` 与 `[1,3]`。

把 `TP=4, KV=2, DCP=4` 写在纸上。第一步能过，第二步会在最大度数 2 处失败。此时先查模型和配置，排查网络没有帮助。

## 第二处断点看历史长度与本步长度

在 [FlashAttention 选择合并函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1182-L1192) 时记下 `self.dcp_combine`。接下来只追踪有历史、实际走到[沿头收集查询的分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1544-L1572)。设 B 是当前展开的查询行数，h 是每个 TP 成员起始的查询头数，D 是组大小。

| 位置 | 观察到的量 | 本例 |
| --- | --- | --- |
| 查询收集前后 | `[B,h,d] → [B,Dh,d]` | `[1,2,128] → [1,4,128]` |
| [历史注意力](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1614-L1636) | `seqused_k` 取每个成员的历史长度，显式要求返回 LSE | 本地分别读 3 行、2 行 |
| [历史归约入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1637-L1645) | 接口将 LSE 的 `[Dh,B]` 转为 `[B,Dh]` | `[4,1] → [1,4]` |
| [当前段与最终合并](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1646-L1675) | 本地 Q 头、当前 K/V、当前段掩码，再合并历史状态 | 两份结果都回到本地的 2 个头 |

这里历史段可见的键都已在当前查询之前，所以这次历史调用可用 `causal=False`。当前段调用另取元数据中的因果标志。看到第一处 False 就推断整个模型关闭了因果掩码，会漏掉长度和分段约束。其他分支可能拆开 decode 与 prefill 或跳过空历史，不能用这张表预言所有内核调用次数。

## 第三处断点对比合并的两个顺序

### 先校正，再归约

打开 [_cp_lse_common](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/dcp.py#L438-L468)。按需处理空分片，沿第 0 维收集 LSE，整成 `[D,B,Dh]`。随后把所有分片的 LSE 和本地 rank 交给 `correct_attn_out`。再到 [cp_lse_ag_out_rs](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/dcp.py#L471-L499)，对已校正的输出沿第 1 维 Reduce-Scatter。若调用者要求全局 LSE，按本地头区间取回相应切片。注意这里的 `Dh` 是一个 DCP 组负责的总头数，不一定等于全模型头数。

### 先按目的头发出，再由接收方合并

打开 [dcp_a2a_lse_reduce](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/dcp.py#L941-L1014)。发送缓冲区形状是 `[D, B, h, d_v + pack]`。第一维枚举接收成员。接收后同一个维度枚举来源成员。沿来源合并，保留本地头。见 [LSE 占位计算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/dcp.py#L604-L610)，FP32 的 LSE 放在 16 位输出缓冲区里要占两个元素。这里是存储占位，不能把这一步理解为把 LSE 降成两个独立的半精度分数。

本例 `[2,1,2,130]` 的 BF16 发送缓冲区共 1040 B，包含留给自己的半份。跨成员有效载荷为 520 B。`all_to_all_single` 使用异步接口后紧跟等待，是否出现有价值的重叠还需实际时间线。检查后端时也要确认 LSE 使用自然对数还是以 2 为底的对数，不能把不同底数直接混用。

## 第四处断点跟踪 MLA 的 Q 复制

先看[配置含义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L439-L459)和[默认值填充](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L686-L699)。模型可先指定偏好，最终还未赋值的设置才走[通用默认值](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1488-L1491)。记录解析后的值。

- 加载时查 [头填充与低精度 BMM 限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/attention/mla_attention.py#L1442-L1455)，再读[复制投影用的权重准备](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/attention/mla_attention.py#L1537-L1555)。这条路线要为额外权重留空间。
- 前向从[查询输入选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/attention/mla_attention.py#L1139-L1151)跟到 [_prepare_mqa_query](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/attention/mla_attention.py#L1382-L1396)。在不开 PCP 的分支里，`qrep_decode` 为真时跳过查询收集。这个条件本身没有取消输出合并。
- 最后看 [MLADCPManager](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/dcp.py#L1538-L1605) 选择的实际路径。还要看[直接通信工作区与普通收集回退](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/dcp.py#L1651-L1680)。只数某一个通信库的 API 调用可能遗漏其他实现。

合上源码，用自己的话解释三个现象。DCP=2 没有多启动两个进程。`a2a` 的发送缓冲区比跨卡发送量大。MLA 跳过 Q 收集后仍然需要组合不同历史分片的结果。三者分别对应进程布局、缓冲区布局和数值依赖。
