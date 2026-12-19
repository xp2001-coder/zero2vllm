# 11.5 源码导读 · 一次 All-Gather 究竟收到了什么

[本节正文](README.md) · [CPU 实验](lab.md) · [练习与答案](exercises.md)

以下链接固定到 [vLLM v0.34.0，提交 `62d4bc3`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L150-L155)，于 2026-12-19 核对。可以只用浏览器读源码。我们要从调用参数还原数据依赖，尤其留意同一个 `all_gather` 名字下传的是什么。本文没有在设备上运行 vLLM。

## 1. 先拆开设计文档里的两个问题

读 [Context Parallel Deployment 的前 21 行](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/context_parallel_deployment.md#L1-L21)。预填充有很多新查询可以分担，关心长提示的首 token 延迟。解码面对的是少量新查询和长历史，关心历史 KV 的容量和可容纳的请求数。文档列出两种预填充思路，一种汇集完整 KV，另一种逐块收发。它也写明这两条路径仍在开发中。要确认某个具体模型怎么执行，必须找到调用点。

回到 `ParallelConfig`，分开读两个字段。

| 源码位置 | 这个字段直接描述什么 | 不能单凭它断言什么 |
| --- | --- | --- |
| [`prefill_context_parallel_size`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L150-L155) | 分担预填充序列计算的 rank 数，会扩大进程规模 | 每卡持久 KV 自动按同样倍数缩小 |
| [`decode_context_parallel_size`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L427-L430) | 对解码 KV 分片的 rank 数，复用已有进程 | 增加一个相同倍数的独立进程轴 |

本节 `--ranks 3` 是纯算法模型里的三个逻辑参与者。它没有配置 TP、PCP 或 DCP，也没有检查 [`ParallelConfig` 的合法组合](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L635-L648)。下面选一条可读出真实合并过程的 FlashAttention **DCP** 分支。读它的目的是找出正文推导的分母在哪里，不能把它当作预填充环形通信的执行记录。

## 2. 跟一条查询走过两次合并

### 第一个断点，先看有没有历史

从 [`flash_attn.py` 的分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1331-L1345) 进入 `_forward_with_dcp`。外层要求 `self.dcp_world_size > 1`，传给函数的 Q、K、V 先按 `num_actual_tokens` 裁剪。

进入函数后，[检查 `max_dcp_context_kv_len`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1518-L1549)。若为 0，当前分支直接以本次的 query、key、value 做注意力并返回。否则继续到 `get_dcp_group().all_gather(query, dim=1)`。

留意参数是 **query**。结合后面的 [`dcp_context_out_spec`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1553-L1578)，第 0 维仍有 $n$ 行，第 1 维是 `num_heads * dcp_world_size`。例如每人 3 行、每行 2 个查询头、每头宽 64，两人组在这里要处理的查询形状就是 `[3,4,64]`。行数没有变成 6，也没有得到两份拼起来的长历史 KV。

### 第二个断点，先合并各进程手上的历史

[第 1580—1613 行](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1580-L1613) 有混合批次的特殊分支。为方便跟踪，选择 `split_dcp_context` 为假的 [普通路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1613-L1644)。逐个对照参数。

| 参数或返回值 | 对应的问题 |
| --- | --- |
| `q=query_across_dcp` | 哪些查询要和本地历史配对 |
| `k=key_cache`、`v=value_cache`、`block_table` | 这个进程到哪里找历史 KV |
| `seqused_k=attn_metadata.dcp_context_kv_lens` | 每条请求有多少有效本地历史 |
| `causal=False` | 此处只读先前的历史，当前新增的 KV 在另一次调用中处理 |
| `return_softmax_lse=True` | 局部输出还必须带上分母信息 |

这里的 `causal=False` 不能照搬到正文的六行预填充。那个例子全部是新位置，若整块放开，$q_4$ 就会读到 $v_5$。还要留意窗口等限制，不能仅靠一个因果开关判断所有可见键。

拿到 `context_attn_out` 和 `context_lse` 后，代码调用 `self.dcp_combine`。它先把 LSE 的头和行两个维度对调，再把合并后的 LSE 转回来。要知道怎样合并，回到[构造时选择的函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1182-L1187)。配置选择 `a2a` 时走 `dcp_a2a_lse_reduce`，另一路指向 `cp_lse_ag_out_rs`。这里只跟后者。

1. [`_cp_lse_common`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/dcp.py#L438-L468) 处理局部 LSE，沿第 0 维收集各 rank 的 LSE，整理成「组成员、查询行、头」三维，调用 `correct_attn_out` 修正本地输出所占的权重。这次 All-Gather 传的是 **LSE**。
2. [`cp_lse_ag_out_rs`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/dcp.py#L471-L500) 对修正后的输出沿头维做 Reduce-Scatter。若 `return_lse=True`，再按组内编号选取对应头的 LSE 返回。沿用前面的数值，输出从 `[3,4,64]` 回到 `[3,2,64]`，每个进程保留自己两个头的历史结果。

为什么不直接对局部输出求和？用正文的 A、B 做一次独立复算。假设它们分属两个进程，对同一行分别返回 $1,\ln 2$ 和 $5,\ln 6$。全局历史权重和为 8，因此各自输出应先变成 $1\times2/8$、$5\times6/8$，相加才是 4。若把 1、5 直接求和得到 6，做平均则是 3。

### 第三个断点，再把本次新 KV 纳入同一行

读[第二次注意力调用与合并](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1646-L1675)。这次输入变成 `query, key, value`，因果参数来自 `attn_metadata.causal`。历史输出和当前输出必须形状一致，LSE 也要对齐。最后 `merge_attn_states` 把这两部分合成一份输出。

继续用位置 4 核算。若先把 A、B 当成历史，C 中当前可见的键 4 单独计算，历史状态为 $4,\ln 8$，当前状态为 $8,0$。于是合并结果为 $(4\times8+8\times1)/9=40/9$。这一次先合并 A、B，与实验先处理 C、B 的顺序不同，最后覆盖相同的键。这个例子只对应算术关系，不规定设备上的缓存分配方式。

## 3. 把 LSE 公式翻译成张量操作

打开 [`merge_attn_states` 的接口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/merge_attn_states.py#L71-L117)。输出布局为 `[token, head, width]`，LSE 为 `[head, token]`。假设每一侧输出为 `[3,2,64]`，对应 LSE 为 `[2,3]`。用一个头的分母去缩放另一个头，即使广播成功也会算错。注意这里还要求两边输出的头维步长相同。

按 [`_merge_attn_states_torch`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/merge_attn_states.py#L9-L68) 逐步看一遍容易读懂的 CPU 实现。

| 行号 | 操作 | 对应的数学量 |
| --- | --- | --- |
| 25—34 | 把输入中作为特殊标记的正无穷 LSE 换成负无穷 | 空侧的指数权重为 0 |
| 36—46 | 仅对指定的前若干行做合并，其余直接取 suffix | 没有历史贡献的行可跳过 |
| 48—54 | 两边 LSE 减去共同最大值再取指数，记录双空掩码 | $w_A,w_B$ 与 $w_A+w_B$ |
| 56—63 | 转置并加一维，把比例变成 `[3,2,1]`，再乘局部输出 | 每个头的一份权重沿 64 个通道广播 |
| 65—68 | 调用方需要时写出新的 LSE | $\max(L_A,L_B)+\log(w_A+w_B)$ |

两侧都空时，该实现把最终输出填为 0、LSE 填为负无穷。标准库实验用空状态做合并的恒等元，并禁止直接读取空状态的输出。这两种接口约定不能混用。这里的正无穷处理也是具体接口行为，不能用来掩盖普通有限输入发生的数值溢出。

再看[平台与类型选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/merge_attn_states.py#L129-L195)。支持的平台、输入类型和头宽满足条件时优先走自定义算子，CPU 走上面的 Torch 路径，其余有 Triton 分支。标准库实验没有调用其中任何一个，不能据此认定某台 A100 或 C500 采用了哪条实现。

## 4. 两个容易误判成 CP 的现场

**现场甲**。在 [`sequence_parallel.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/common/ops/sequence_parallel.py#L25-L44) 里看到 `sp_all_gather`。它有自定义通信入口，回退时用 TP 的 All-Gather 沿第 0 维收集输入。再看 [`sp_reduce_scatter`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/common/ops/sequence_parallel.py#L82-L102)，二维输入先按 TP 规模补齐行数。例子中若是 5 行隐藏状态和 3 个 TP 成员，就补成 6 行、每人两行。这些代码能说明激活的分布，尚未说明历史 KV 由谁持有。

**现场乙**。在调度器的[等待请求分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1382-L1406)里，检查 `enable_chunked_prefill`、`request_token_budget` 和本次新行数。有足够空间且没有其他限制时，长度 6 的请求若每步只有 3 个 token 预算，可在两个调度步中处理。继续看[调度后的进度更新](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1902-L1925)，`num_computed_tokens` 随已安排的 token 数推进，`is_prefill_chunk` 表示是否还有后续分块。这里更新的是调度状态，不能把这一行日志当成 GPU 已执行完的时间点。

下次看到 `all_gather`，先记下函数所在层、组名、张量含义和拼接轴，再看下一行谁消费它。需要把卡数和模型实现也纳入判断时，继续读 [11.6 PCP](../06-prefill-context-parallelism/README.md) 与 [11.7 DCP](../07-decode-context-parallelism/README.md)。
