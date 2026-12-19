# 11.6 源码导读 · 从配置条件到采样前的行恢复

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定在 [vLLM v0.34.0 的同一提交](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。先用[部署说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/context_parallel_deployment.md)区分完整 KV 与分片 KV 的算法选择。判断一个模型能否运行时，还要依次核对配置、具体 runner、层使用的后端和实际硬件。这里选 V1 GPU Model Runner V2（MRV2）的基础 `PCPManager` 与 MLA 路径。

## 1. 先确认配置会走到哪一步

| 先看这里 | 要写进排查记录的内容 |
| --- | --- |
| [ParallelConfig 的度数校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L634-L650) | 关 PCP 时 DCP 必须整除 TP。开 PCP 时可选 DCP 度数为 1、PCP 或 TP×PCP。CPU 例子只做前两种 |
| [普通 TP 分组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2162-L2187)与 [PCP 分组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2275-L2292) | TP 位于最后一维。交换 PCP 与 TP 两维后再展平，能得到固定 TP 坐标的组 |
| [GPU runner 创建 manager](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L325-L330) 和 [工厂函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L901-L930) | PCP 不超过 1 时不建 manager。这里读取的 rank 是组内编号。先查传入的类，派生实现可能改变限制 |
| [基础实现的配置检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L157-L215) | 核对 MLA、编码器解码器结构、多模态输入、LoRA、投机配置、CUDA Graph 模式和 DCP 组合 |
| [逐层后端检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/cp_utils.py#L21-L46) | 对纳入检查且暴露后端的层，查询 `supports_pcp()`。投机解码叠加非平凡交错粒度另有条件 |

举例，TP=2、PCP=2、DCP=2 的组数校验可以通过。基础实现却要求 PCP 与 DCP 同开时使用稀疏 MLA，并检查 `dcp_comm_backend` 为 `ag_rs`。普通稠密 MLA 不能据此直接启用这组配置。对 `use_mla=False` 的模型，基础实现更早就会拒绝。因此不能把 [11.2 的 GQA 例子](../02-tensor-parallelism/README.md)直接改一个参数就当作本节的 GPU 启动命令。

## 2. 跟一个请求穿过分块循环

从 [runner 的 partition_batch 调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1661-L1669)进入 [PCPManager.partition_batch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L456-L491)。记录 `num_scheduled_tokens`、`num_computed_tokens_np`、`is_prefilling_np`。它们分别回答本轮有多少行、之前算了多少行、当前请求处在哪一阶段。图捕获模式可能指定更大的补齐长度，教学程序只取本次各 rank 的最大行数。

接着沿 [replicated_requests 和 _iter_rank_chunks](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L244-L305) 看实际分支。在一张纸上写下 `P=2, T=6`。

1. 计算 `num_chunks=4`、`chunk_size=2`。最后一块起点 `3×2=6`，这块没有有效行。
2. 对正在 prefill 的请求，`dcp_world_size=1` 时不会因空尾块触发整条复制。遍历块时跳过空块，rank 0 有两行，rank 1 有四行。
3. `dcp_world_size>1` 时才额外检查是否少一块。此例会复制请求。两人各拿六行，随后要去重。核对[上游短请求测试](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/worker/test_gpu_pcp_manager.py#L621-L648)。

同一个循环也处理 decode。看见 `replicated_requests` 的返回值后还要向下看 `shard_decode_requests` 分支。按[配置属性](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L705-L717)，只启用 PCP 时，缓存有副本，普通 decode 请求可以轮流指派给 PCP 成员。DCP 需要多个成员一起读历史。CPU 实验只模拟一条 prefill，没用这个分支去模拟下一步解码。

## 3. 找出三张表的方向

在 [_build_batch_layout](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L330-L412) 暂停。把 T 改成 7，组内行数为 3 和 4，按四行对齐。以下均为本轮行号，假设单请求且 H=0。

| 字段 | 本例数值 | 如何使用 |
| --- | --- | --- |
| `_padded_gather_idx` | `[0,1,6,0,2,3,4,5]` | 从原始七行取出数据，排列成两个等长区段。填充处的 0 是临时索引 |
| `_gathered_kv_write_mask` | `[1,1,1,0,1,1,1,1]` | 第四个格子不允许写入。若整条复制，非规范副本也不重复写 |
| `_hidden_restore_idx` | `[0,1,4,5,6,7,2]` | 从收集后的八行中选出七行，还原给原始请求 |

不妨用符号 A 到 G 演算一次。第一张表会生成 `A B G A C D E F`，第二张表让多出来的 A 不写缓存。第三张表从实际收集到的 `A B G _ C D E F` 中取回 `A B C D E F G`。只看两个索引数组的长度和最大值，无法检查填充是否被误写。

## 4. 写缓存与恢复隐藏状态分开追

**缓存。** [runner 的 DCP 属性](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L271-L275)和 [BlockTables 构造](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L752-L767)连起来看，`cp_size` 收到的是 `self.dcp_size`。这解释了为什么只开 PCP 时没有沿这个轴条带化存储。再到 [slot mapping 内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/block_table.py#L370-L411)，核对 `dcp_sharded` 是否为真。分片组按虚拟块、交错粒度和 owner 求本地槽号，非本地行置成无效槽。未分片组继续用原始位置。

[prepare_slot_mappings](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L774-L786)从全局批次的绝对位置计算槽号，[转换函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L793-L819)再按收集顺序选出槽号并应用写掩码。最后对照 [MLA 缓存输入收集](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/pcp.py#L10-L88)，看 `kv_c_normed` 和 `k_pe` 两种输入怎样处理。按行估算字节时要分别确认本地实际形状与 dtype。不能直接搬用 GQA 全头 K、V 的大小。

**采样。** [restore_hidden_states](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L821-L825) 先沿 PCP 组收集，然后用恢复索引访问。回到[最后一个 PP 阶段采样的位置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2259-L2269)，确认调用 `sample` 之前，隐藏状态与输入批次已经重新对应。若第一步生成的 token 就错，先比恢复前后的最后一个真实位置。若第一步正确、第二步开始错，再核对实际写入和下一步读出的 KV 槽。

## 5. 从源码判断走到验证

先挑一条[上游行序测试](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/worker/test_gpu_pcp_manager.py#L567-L620)和一个[补齐长度测试](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/worker/test_gpu_pcp_manager.py#L192-L238)，把测试输入抄成纸面表格，预测有效行与填充行。再用本节[标准库实现](../../../../zero2vllm/reference/prefill_parallel.py)交叉核对单请求部分。上游测试是阅读入口，本课没有执行其 GPU 依赖。复现实际部署时请保存提交号、模型配置、runner 类、选中的 attention backend、并行度与启动日志，分别记录配置被拒、后端不支持、执行错误和有效测量。
