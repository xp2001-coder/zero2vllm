# 11.8 源码导读 · 从一次分行追到两种不同的融合

[正文](README.md) · [CPU 实验](lab.md) · [练习](exercises.md)

先固定 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。在纸上画三列，依次记录输入是部分和还是完整副本，当前成员保留第几行，下一步需要什么布局。前四段沿这一版追踪。第五段单独回看已经移除的实现。

## 1. 谁决定进入 MoE 前要切行？

打开 [ParallelConfig.use_sequence_parallel_moe](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L850-L877)。注释从注意力的输出投影说起，TP 的 All-Reduce 使所有成员都拥有整批 token 的激活副本。下面的属性把四个条件用逻辑与连接。每次改动其中一个，判断同一个模型是否走分行分支。

| 例子 | TP | DP | 开启专家并行 | all2all_backend | 这个属性 |
| --- | ---: | ---: | --- | --- | --- |
| A | 2 | 2 | 是 | `allgather_reducescatter` | 真 |
| B | 2 | 1 | 是 | 同 A | 假 |
| C | 1 | 2 | 是 | 同 A | 假 |
| D | 2 | 2 | 否 | 同 A | 假 |

换成其他后端时，在同一段代码里核对允许列表。紧接着的 [use_all2all](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L879-L885) 采用另一组条件。例如 D 的 DP 大于 1，后一个属性为真。仅凭发生跨成员交换，不能断言模型做了 SP。表中只推算属性的布尔值，尚未检查模型和设备是否支持这组配置。

在普通启动方式下，[单副本 world_size](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1055-L1065) 由 PP、TP 和 PCP 相乘，再从 [world_size_across_dp](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L701-L704) 读跨副本总数。A 若 PP=PCP=1，共四个进程。实验只画其中一个 TP 组的两名成员。遇到 `external_launcher` 时还要核实该分支如何处理 DP，避免重复计数。

## 2. 从 Qwen3-MoE 的构造函数跟到返回值

1. 在 [Qwen3MoeAttention](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L294-L300) 中找到 `RowParallelLinear`，再看[注意力输出经过 o_proj](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L345-L347)。先问进入 MoE 前是否已有完整副本。若仍是部分和，直接截取各自的一段会丢失数据。
2. 到 [Qwen3MoeSparseMoeBlock](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L133-L158) 核对 `is_sequence_parallel` 的来源。这里还检查 TP 是否超过专家数。继续看 [FusedMoEFactory](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L203-L217)，它同时接收 `top_k`、专家并行和分行信息。分行只决定同一输入行由哪个 TP 成员提交，路由选择由专家模块处理。
3. 在 [forward](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L219-L241) 圈出 `num_tokens` 的保存位置。以二维输入为例，分行开关为真时调用 `sequence_parallel_chunk`，然后进入 `self.experts`。返回后沿维度 0 做 TP All-Gather，最后取 `[:num_tokens]`。若在切分后才记录长度，默认例就会被裁成三行。

这段代码明确把收集放在专家模块外。即使内部通信后端名字中也含有 `allgather`，做流量归因时仍需通过调用位置、进程组和张量形状区分这几次操作。

## 3. 展开自定义算子，核对一次补齐

[包装入口与实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/utils.py#L1288-L1314) 读取 TP 组大小和组内编号。输入 `[5,2]`、TP=2 时，余数为 1，`pad` 的四元组是 `(0,0,0,1)`。最后一维左右都不补，倒数第二维末尾补一行。局部长度为 3，成员 1 以 `start=3` 做 `narrow`。它的本地索引 2 取到填充行。

把输入改成 `[6,2]`。没有填充，两个成员的输出仍是 `[3,2]`，内存行为却不同。因为 `narrow` 产生视图，不补齐时视图和原输入共用存储，源码显式克隆以满足该自定义算子的要求。只按局部形状估显存，容易漏记这些临时分配。

再看 [fake 实现与注册](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/utils.py#L1317-L1331)。形状推断使用向上取整，T=1、TP=4 时每个成员的形状都是 `[1,H]`。只有成员 0 拿到真实行。把假实现的返回形状当成有效行数，会误报四倍工作量。

## 4. 当前版本的 All-Reduce 融合做了什么？

从 [PassConfig](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L189-L217) 的 `fuse_allreduce_rms` 走到 [PostGradPassManager.configure](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/pass_manager.py#L147-L184)，根据 AITER 条件区分 ROCm 分支和 `AllReduceFusionPass`。以下只看后者。

| 检查位置 | 读图时要回答的问题 |
| --- | --- |
| [初始化和大小上限](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L984-L1034)、[工作区](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L1036-L1066) | TP 是否大于 1，模型配置、FlashInfer 通信模块、尺寸上限和工作区是否可用？上限会结合工作区宽度、元素大小和调度器 token 预算 |
| [管理器调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/pass_manager.py#L113-L124)、[编译区间与命中数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L1128-L1141) | pass 即使被加入列表，也要通过区间检查。这里看区间上界是否不超过最大 token 数。随后才统计实际匹配数量 |
| [带残差的匹配和替换](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L435-L483) | 原片段先做 TP All-Reduce，再做残差加法与 RMSNorm。替换为 FlashInfer 的融合操作，并考虑只使用第一个返回值的情形 |

仅从这个融合无法推出后续激活已经缩到 `[N/P,H]`。要证明运行时发生重叠，还需结合执行图和设备时间线。CPU 例子中的 $\epsilon=1$ 用于手算，[这里注册的模式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L1068-L1076)采用另一些数值。

## 5. 历史对照，两个旧 pass 怎样配合？

[移除提交 194bd72](https://github.com/vllm-project/vllm/commit/194bd72be7b9eb1c406e090328ddaf09a4e2d6eb) 和 [合并说明 #60517](https://github.com/vllm-project/vllm/pull/60517) 解释了版本差异。以下链接固定在其父提交 [072d49b](https://github.com/vllm-project/vllm/tree/072d49bb6eb017a1e33bf3d016a979972438a90f)。这里的 `enable_sp`、`fuse_gemm_comms`、`sp_min_token_num` 已从 v0.34.0 的 PassConfig 移除。

**先改布局。** [旧管理器](https://github.com/vllm-project/vllm/blob/072d49bb6eb017a1e33bf3d016a979972438a90f/vllm/compilation/passes/pass_manager.py#L154-L163) 在 SP 分支中先追加 `SequenceParallelismPass`，再按条件追加 `AsyncTPPass`。[第一处模式](https://github.com/vllm-project/vllm/blob/072d49bb6eb017a1e33bf3d016a979972438a90f/vllm/compilation/passes/fusion/sequence_parallelism.py#L132-L182) 把全归约改成沿第 0 维求和分发，在本地做 RMSNorm 后收集。注意两个返回值，一个交给后续全行计算，一个仍是局部残差。

**检查中间层的残差。** [中间层模式](https://github.com/vllm-project/vllm/blob/072d49bb6eb017a1e33bf3d016a979972438a90f/vllm/compilation/passes/fusion/sequence_parallelism.py#L201-L247) 需要兼容前一层还没改写的情形。若残差仍是全长，就得按 TP 编号截取。若前一层也被改写，残差已缩短，重复切片会越界。结合[区间判断与末尾清理](https://github.com/vllm-project/vllm/blob/072d49bb6eb017a1e33bf3d016a979972438a90f/vllm/compilation/passes/fusion/sequence_parallelism.py#L590-L620) 阅读，注意这里按区间下界判断最小 token 数，并清掉冗余操作。正文的“所有人都取第 0 段”反例对应前一种全长输入。

**再匹配矩阵乘法。** [GEMM → RS](https://github.com/vllm-project/vllm/blob/072d49bb6eb017a1e33bf3d016a979972438a90f/vllm/compilation/passes/fusion/collective_fusion.py#L341-L376) 替换成沿第 0 维做 sum 分发的融合算子。[AG → GEMM](https://github.com/vllm-project/vllm/blob/072d49bb6eb017a1e33bf3d016a979972438a90f/vllm/compilation/passes/fusion/collective_fusion.py#L383-L419) 则调用聚集与矩阵乘法的融合算子。[注册逻辑](https://github.com/vllm-project/vllm/blob/072d49bb6eb017a1e33bf3d016a979972438a90f/vllm/compilation/passes/fusion/collective_fusion.py#L917-L943) 会准备 TP 组的对称内存，并按设备和精度增加模式。最后看[匹配计数](https://github.com/vllm-project/vllm/blob/072d49bb6eb017a1e33bf3d016a979972438a90f/vllm/compilation/passes/fusion/collective_fusion.py#L1000-L1013)。没有相应的邻接关系时，即使 pass 被调用，命中数也可能为零。

复核一份旧性能报告时，先对齐提交、runner、模型和图模式，再找实际被替换的算子、命中范围、通信组和时间线。若只有一行参数或某个类名，最多能说作者尝试启用该路径。这里没有在 A100、C500 或多卡环境运行上游代码。
