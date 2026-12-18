# 11.1 源码导读 · rank 5 的部分和该交给谁

[本节正文](README.md) · [CPU 实验](lab.md) · [下一节 11.2](../02-tensor-parallelism/README.md)

rank 5 打印了一个形状为 `[1, 4]` 的张量，数值是 `[10, 20, 30, 40]`。它要做一次求和归约。找 rank 4 能得到 `[11, 22, 33, 44]`，找 rank 1 却得到 `[30, 60, 90, 120]`。两边恰好都是两人组，张量长度和类型也都对。沿哪几行代码，能证明第一组才是这层需要的？

沿用[正文](README.md)的逻辑拓扑，固定 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。选单机多进程、两个 DP 分区共同参与的 MoE 模型，以其中一个普通的线性投影为例。设 `DP=2, PP=2, PCP=1, TP=2, DCP=1`，关闭 Elastic EP，不使用 `external_launcher`。以下数值均可手算，未启动八卡实例。

## 1. 为什么会同时读到 4、8 和 2

先停在 [`init_worker_distributed_environment`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu_worker.py#L1826-L1864)。它先把 `parallel_config.world_size` 和传入的 `rank` 交给分布式初始化函数，再按 TP、PP、PCP、DCP 的顺序传入四个度数。第二次调用在首次建组时会进入 [`initialize_model_parallel`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2410-L2434)。此时的 rank 已经换了一次编号。

| 停在哪里 | 这个数在数谁 | 本例 |
| --- | --- | --- |
| [`ParallelConfig.__post_init__`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1055-L1065) | 一个 DP 分区里的 worker，`PP × TP × PCP` | `world_size = 4` |
| [`world_size_across_dp`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L701-L704) | 同一个分布式作业中所有 DP 分区的 worker | `4 × 2 = 8` |
| [`GroupCoordinator.world_size`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L502-L524) | 当前通信组的成员数 | TP 组有 2 人 |

跟着第二个 DP 分区的第 2 个 worker 走一次，编号从 0 起算。

1. [多进程执行器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L215-L239)在单机上从 0 开始编号，这个 worker 拿到分区内的 `rank=1`。注意这里的局部变量甚至叫 `global_rank`。
2. [`init_distributed_environment`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1861-L1879)把 DP 偏移加进去。`data_parallel_rank=1`，因此新的 `rank = 1 × 4 + 1 = 5`，同时把传给分布式环境的规模改为 8。
3. [建组代码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2148-L2176)重新读 `torch.distributed.get_rank()` 和 `get_world_size()`，这才得到这一轮要排列的 5 和 8。

还有一个容易混淆的 `local_rank`。[GPU worker 选择本机设备](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu_worker.py#L450-L464)时会过一遍 [`get_local_gpu_index`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L934-L948)。本例若本机 DP 序号也为 1，逻辑设备号碰巧为 `1 + 1 × 4 = 5`。换到另一台主机，或者换了设备可见顺序，仍需单独记录主机和设备映射。仅凭 rank 5 无法确定物理设备。

**把模型换成 Dense 会怎样？** 在这条 [V1 EngineCore 进程启动路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L1718-L1728)中，非 MoE 的两个副本各自运行。[重配函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1284-L1293)将内部 `data_parallel_size` 设成 1、`data_parallel_rank` 设成 0，外面的 `data_parallel_index` 仍能分辨实例。于是可以有两个不同 world 的 rank 1。各自日志都写 `world_size=4`，不会凭空出现跨副本的 `[1, 5]` 通信组。

还有两条边界。`external_launcher` 已在配置初始化时将 DP 乘进 `world_size`，前面的 rank 偏移分支会跳过它。Elastic EP 使用[独立的局部编号表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2125-L2149)。这两种情况都要从各自启动路径重算。

## 2. 从一行 reshape 读出五个组

[`all_ranks` 的轴顺序](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2155-L2176)是 `[ExternalDP, DP, PP, PCP, TP]`。第一个维度由 `-1` 推断，本例是 `8 / (2 × 2 × 1 × 2) = 1`。把它和长度为 1 的 PCP 轴暂时藏起来，最后一维 TP 变化最快。

```text
                        TP0  TP1
DP0   PP0                0    1
      PP1                2    3
DP1   PP0                4    5   ← 当前 worker
      PP1                6    7
```

代码把想要变化的轴挪到最后，再把每一行拆成一个通信组。只要固定其余坐标，就能直接找出含 5 的那一行。

| 分组入口 | 允许变化的坐标 | 含 5 的组 | 5 在该组的 `rank_in_group` |
| --- | --- | --- | ---: |
| [TP](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2172-L2187) | 同一分区、同一阶段的张量分片 | `[4, 5]` | 1 |
| [PP](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2294-L2310) | 同一分区、同一 TP 位置的阶段 | `[5, 7]` | 0 |
| [DP](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2312-L2328) | 同一阶段、同一 TP 位置的分区 | `[1, 5]` | 1 |
| [PCP](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2275-L2292) | 预填充上下文分片 | `[5]` | 0 |
| [DCP](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2254-L2273) | 本例不切解码 KV | `[5]` | 0 |

注意 PP 组里的 rank 0 是全局 5。读调试器里的 `group.rank` 和 `group.rank_in_group` 时，前者保留全局编号，后者才是列表下标。这里有个实际用处，线性层中只有 TP rank 0 加偏置时，本组执行加法的是全局 4。

### 组建好后怎样查证

[`GroupCoordinator` 的默认建组路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L487-L528)让所有 worker 按相同顺序遍历组列表，分别为设备通信和 CPU 协调创建进程组，再保留自己所在组的句柄。若照着写练习，先用 `if rank in ranks` 把非成员跳过去，可能会卡在建组阶段。可对照 [PyTorch `new_group` 的默认建组约定](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/distributed/distributed_c10d.py#L4996-L5011)。这里的顺序要求针对建组，组建好以后，一次组内归约只由该组的成员参与。

在已完成初始化的 **worker 内部**，可以在调试器里运行这几行。单独开一个 Python 终端还没有这些组。

```python
from vllm.distributed import parallel_state as ps

for name in ("tp", "pp", "dp", "pcp", "dcp"):
    group = getattr(ps, f"get_{name}_group")()
    print(name, group.rank, group.ranks, group.rank_in_group, group.world_size)
```

按表格推算，rank 5 的第一行应为 `tp 5 [4, 5] 1 2`。如果不能加断点，可以先查[初始化日志](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2394-L2407)或[进程名生成代码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L1238-L1263)。前者显示 DP、PP、PCP、TP 等组内序号，后者还会在 DCP 度数大于 1 时加上相应后缀。验证成员列表时仍需读 `group.ranks`。

## 3. 跟着四个数走完一次 All-Reduce

### 第一个断点放在本地矩阵乘之后

回到[`RowParallelLinear` 的定义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L1686-L1713)。按数学记号写 `Y = XW`，先不加偏置。DP1 的输入 `X=[1,2]`。矩阵的两行分别是 `[1,2,3,4]` 和 `[5,10,15,20]`。现在沿乘法中被求和的那一维切开。

| 全局 rank | TP 组内编号 | 本地输入 | 部分和 `output_parallel` |
| --- | ---: | --- | --- |
| 4 | 0 | `[1]` | `[1, 2, 3, 4]` |
| 5 | 1 | `[2]` | `[10, 20, 30, 40]` |

若查看未量化权重刚创建时的形状，会发现它是 `[4, 1]`。这是因为[分配参数时](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L193-L205)按 `[输出维, 输入维]` 存，数学矩阵的一行对应参数的一个输入通道。[构造函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L1738-L1743)把输入宽度从 2 除到 1，输出宽度仍是 4。切换为量化权重后，还得核对打包轴和加载后的布局。

停在 [`forward`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L1832-L1858)，依次看三个条件。

1. `input_is_parallel` 为真时，上游已把输入分好。为假时，按最后一维切输入，取 `self.tp_rank` 对应的那份。全局 rank 5 要取下标 1。
2. `quant_method.apply` 计算本地贡献。若加入偏置且没有推迟相加，只有 TP 组内编号 0 获得偏置。否则两份部分和相加后，偏置也会翻倍。
3. `reduce_results` 为真且 `tp_size > 1`，才在此处对部分和做归约。若上层选择保留部分和，继续追到使用这个输出的地方，确认合并位置。做个对照，[`ColumnParallelLinear.forward`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/linear.py#L619-L633)中控制拼接的是 `gather_output`，下游能直接消费输出分片时，这一步也可能省下。

### 第二个断点看实际传入的组

[`tensor_model_parallel_all_reduce`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/communication_op.py#L12-L28)只有一行实质逻辑，先取 [`get_tp_group()`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1598-L1600)，再调它的 `all_reduce`。这行代码确定了参与者，参数形状并不能替它做决定。

用 Python 3.11 或更高版本试试把两人组换掉。下面只对列表求和，不发起跨进程通信，避免让真实 worker 等待一个不会来的同伴。

```python
partial = {
    1: [20, 40, 60, 80],  # DP0 处理的输入是 [3, 4]
    4: [1, 2, 3, 4],
    5: [10, 20, 30, 40],
}

def reduce_sum(ranks):
    columns = zip(*(partial[r] for r in ranks), strict=True)
    return [sum(col) for col in columns]

assert reduce_sum([4, 5]) == [11, 22, 33, 44]
assert reduce_sum([1, 5]) == [30, 60, 90, 120]
```

`[1, 5]` 里两人都用了权重第二行，一个乘以 4，一个乘以 2。结果缺少第一行对 DP1 的贡献，还掺入了 DP0 的请求。排查这类错误时，把请求位置、输入分片编号和参与者列表一起打印。只检查同组各端输出是否一致，两组都能通过。

### 第三个断点看谁真正执行通信

[`GroupCoordinator.all_reduce`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L730-L756)有三种走法。

- 组内只有自己，原样返回。单卡运行到这个函数并不能证明触发了跨卡传输。
- [平台选择自定义算子入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L574-L578)时，调用 `torch.ops.vllm.all_reduce`。它传递字符串 `group_name`，经[注册入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L399-L415)和[按名称查组的实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L199-L208)回到 `_all_reduce_out_place`。这样图里只需携带组名。
- 其余情况直接进入 `_all_reduce_out_place`。两条多成员路径最终都调用 `self.device_communicator.all_reduce`。

[设备通信器由平台选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L552-L565)。下面只沿 NVIDIA CUDA 路径读 [`CudaCommunicator.all_reduce`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L389-L442)。它检查已建好的后端、各自开关和当前输入是否合适。上一步见到 `torch.ops.vllm.all_reduce`，仍不能确定这次会执行 `ca_comm.custom_all_reduce`。

继续看[函数末尾](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L454-L473)。前面各分支都没有返回时，若 `pynccl_comm` 不存在或被禁用，就复制一份输入，在 `self.device_group` 上调用 `torch.distributed.all_reduce`。若调用了 PyNccl 但返回 `None`，也会走这条回退。这里没有吞掉任意异常再重试的逻辑。

同样的四个 BF16 元素，单份张量有 8 字节。按两人 Ring 的单向发送量估算，每人发送 $2(2-1)/2\times8=8$ 字节。这个数字依赖算法假设。[启动时打印的后端列表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L341-L387)只是候选，设备时间线才能回答某个消息大小到底走了哪条路径。C500 需要从所用平台插件返回的通信器读起，不能把这里的 CUDA 分支当成 MACA 实测。

## 4. 哪些名字会改变进程数

### PCP 和 DCP 都开到 2 时，和谁一起算

先只改主例中的 DCP，从 1 改为 2。PCP 仍为 1，rank 5 的 DCP 组变为 `[4, 5]`。它和 TP 组恰好同成员，职责却不同。一个按上下文划分解码 KV，一个在层内切张量。进程总数仍是 8。

再换个小实验，`DP=PP=1, PCP=TP=2`。按 `[PCP, TP]` 写下 `[[0, 1], [2, 3]]`。现在 TP 的两人组是 `[0, 1]`、`[2, 3]`。对照[度数检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L635-L648)与[实际组装顺序](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2254-L2267)，分别改 DCP。

| DCP | 建组时的排列 | rank 1 的 DCP 组 |
| ---: | --- | --- |
| 1 | 每人单独一组 | `[1]` |
| 2 | 先换轴，同一个 TP 坐标的 PCP 成员连在一起 | `[1, 3]` |
| 4 | 换轴后展平为 `[0, 2, 1, 3]`，再按全局编号排序 | `[0, 1, 2, 3]` |
| 3 | 不符合度数限制，无法进入这一步 | 无 |

PCP 为 1 时，DCP 必须整除 TP。PCP 大于 1 时，DCP 只能取 1、PCP 或 `TP × PCP`。注意上表的排序。若把换轴后的位置 2 当成 rank 1 在四人组中的编号，按组序取回的张量就会读错一块。

在 [`pcp_shard_decode_requests`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L706-L717) 中，只有 PCP 大于 1 且 DCP 为 1 时，才允许将不同解码请求分给不同的 PCP 成员。此时 KV 在 PCP 成员上有副本。若 DCP 切了 KV，处理同一个解码请求就需要相应组员共同参与。

这张表只回答能否按度数组装。例如另接 [NixlConnector](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1519-L1537) 时，该版本另有 `DCP ∈ {1, max(TP, PCP)}` 约束，DCP 大于 1 还要求模型使用 MLA。上表的 4 能通过第一处检查，却会在此处被拦下。

### 有 EP 组，专家就已经分给不同卡了吗

回到最初八人的图。[建 EP 组的代码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2333-L2348)在已知为 MoE 模型时，固定 PP 阶段，再把 DP、PCP、TP 展平。rank 5 所在的 EP 组是 `[0, 1, 4, 5]`，组内编号为 3。它与另一个 PP 阶段的专家不在同一个组。

继续追到 [`FusedMoEParallelConfig.flatten_tp_across_dp_and_pcp`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/config.py#L1142-L1151)，给这层传入完整的三个度数。展平后编号是 $1\times1\times2+0\times2+1=3$。再看 [`make` 如何读取 `enable_expert_parallel`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/config.py#L1235-L1281)。

| 该层选择 | 专家层内 TP 规模与编号 | 专家层内 EP 规模与编号 |
| --- | --- | --- |
| 关闭 EP | 4，编号 3 | 1，编号 0 |
| 开启 EP | 1，编号 0 | 4，编号 3 |

普通投影仍按两人 TP 组计算。读一份写着 `EP rank 3` 的初始化日志，还需要核对专家层自己的配置，才能知道权重怎么切。

还有一个看似矛盾的现象。打开专家分发后，时间线上可能只出现 All-Gather 和 Reduce-Scatter。[默认的 `allgather_reducescatter`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L229-L234) 可以进入 [`AgRsAll2AllManager`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L213-L220)。它[按输入分片方式选组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L66-L76)，在 [`dispatch` 和 `combine`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L118-L163) 中分别调用 `all_gatherv` 和 `reduce_scatterv`。前者还要收集路由权重和专家编号。估算通信量时，先确认用了哪种实现，再决定统计哪些张量。把每个 token 发给哪个专家的逻辑路由表，不能直接当作链路流量表。

### SP 在网格的哪里

再读一个独立的[序列并行辅助函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/common/ops/sequence_parallel.py#L25-L44)。它先检查是否启用和 token 数门槛，然后复用 TP 组。若取 3 行激活、TP 为 2，[`sp_reduce_scatter`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/common/ops/sequence_parallel.py#L82-L102)会沿第 0 维补到 4 行，再把归约后的结果分为每人 2 行。第 4 行是填充，[掩码也要同步分片](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/common/ops/sequence_parallel.py#L105-L120)。这里只有两个 rank，激活的归属变了。

这是模型可调用的一组函数，具体层是否使用要查调用点。另一个例子是 [MoE 输入的序列分片条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L850-L877)，还涉及通信后端、EP 开关和 TP、DP 的大小。它解决的是避免多个 TP 成员把重复的激活送给专家。看到序列维被切开，先问切的是临时激活，还是会被后续解码反复读取的 KV。

## 5. 给一次归约留下可复查的记录

回到最初的四个数字。只拿到 `shape=[1,4]` 和「All-Reduce 成功」还无法判断是否算对。请把这一行补进[实验记录](lab.md)，再把主角从 rank 5 换成 rank 7，自己重新走一遍。

| 检查项 | 本例的答案 |
| --- | --- |
| 请求与位置 | DP1 的同一个 token，两个输入分片 |
| 起点 | 全局 5，PP0，TP 组内编号 1 |
| 通信对象 | TP 组 `[4, 5]`，两份部分和逐元素求和 |
| 预期值 | 两端得到相同的 `[11, 22, 33, 44]`，与未切分结果核对 |
| 尚缺的证据 | 实际通信实现、耗时和链路流量，需在对应设备上采集 |

rank 7 与 rank 5 在同一个 PP 组，到了下一阶段后，rank 7 的 TP 同伴换成了 6。下一层读进来的激活和权重也可能变了。能沿用的是查组的方法，具体数值要在那一层重新算。
