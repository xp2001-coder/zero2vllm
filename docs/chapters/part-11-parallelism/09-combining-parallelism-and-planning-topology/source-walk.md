# 11.9 源码导读 · 为什么配置写 8，通信组里却有 rank 13？

[正文](README.md) · [CPU 实验](lab.md) · [练习](exercises.md)

以下源码链接全部固定在 [vLLM v0.34.0 的同一提交](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。我们只跟踪非弹性、没有额外 ExternalDP 副本的普通多进程路径。先在纸上记下 `DP=PP=PCP=TP=DCP=2`，两台机器，每台一个 DP 成员。目标是还原 rank 13 看到的编号和通信伙伴。这个网格用来读代码，没有选定能跑通所有开关的真实模型。

## 1. 给每个 world_size 标上范围

先看 [`ParallelConfig.__post_init__`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1055-L1066)。普通路径赋值为 PP×TP×PCP，得到 8。`external_launcher` 分支还会乘 DP。后续推导只取普通分支。再看 [`world_size_across_dp`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L701-L704)，这里才把前面的 8 乘 DP 得到 16。只读字段旁的短注释会漏掉 PCP，最好把实际赋值与使用处配对。

[`nnodes_within_dp` 和 `local_world_size`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L899-L932)回答单个 DP 成员跨几台机器、每台起几个 worker。设 `nnodes=2, data_parallel_size=2, data_parallel_size_local=1`。按普通分支，先算数据并行的节点组数 `2 // 1 = 2`，再算每个 DP 成员跨 `2 // 2 = 1` 台，最后得到本机 `8 // 1 = 8` 个 worker。

| 量 | 本例 | 到哪里交叉检查 |
| --- | ---: | --- |
| 单个 DP 成员的 worker 数 | 8 | [`MultiprocExecutor` 的度数断言](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L163-L174) |
| 单个执行器在本机的 worker 数 | 8 | [`_get_parallel_sizes`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L327-L338) 先检查能否按节点均分 |
| 调整后的分布式 world 大小 | 16 | [`init_distributed_environment`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1861-L1879) 检查后端、DP、节点与弹性条件 |

对照一个失败点。若单个 DP 成员有 8 个 worker，却要求普通多进程执行器把它均分到 3 台机器，即使有 24 张卡，`8 % 3` 仍然非零。这里先失败的是分配规则。

## 2. 追到第二台机器的本地 rank 5

[执行器创建 worker](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L213-L251)时，起点等于 `local_world_size × node_rank_within_dp`。每个 DP 成员只占一台机器，两台机器各自在自己的 DP 成员内部编号为 0。因此节点 1 的 local rank 5 进入执行器时得到 `0 × 8 + 5 = 5`。

然后回到[分布式初始化的偏移](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1864-L1878)。DP 编号 1 让它变成 `1 × 8 + 5 = 13`。这两个 5 和一个 13 可以同时正确。读日志时先标明数字来自哪个函数。

[`get_local_gpu_index`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L934-L948)则在计算主机内的逻辑卡号。本例每台只有一份 DP，本机 DP 编号为 0，卡号仍是 5。若把两个单机 DP 成员放在同一台机器，在该函数列出的普通后端条件下，第二份的卡号还要加一个 `world_size` 偏移。实际物理设备仍要结合可见设备列表和 UUID 核对。把全局 13 直接用作设备下标可能越界。

## 3. 从 reshape 重建六份成员名单

在 [`initialize_model_parallel` 的网格构造](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2155-L2187)处，原始编号排成 `[ExternalDP, DP, PP, PCP, TP]`。最后一维变化最快。用 13 减去第一份 DP 的 8，再看余下的 5，就能复用正文的推导。13 的坐标为 `(1,1,0,1)`。

| 源码操作 | 包含 13 的组 | 手算方法 |
| --- | --- | --- |
| [TP 直接取末维](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2172-L2187) | `[12,13]` | 固定前三个坐标 |
| [PCP 与 TP 换轴](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2275-L2292) | `[13,15]` | 保持 t=1，跨过两个 TP 位 |
| [PP 与 TP 换轴](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2294-L2310) | `[9,13]` | 两阶段相隔 PCP×TP=4 |
| [DP 与 TP 换轴](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2312-L2328) | `[5,13]` | 两份数据相隔 PP×PCP×TP=8 |
| [DCP 先转置再分段排序](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2254-L2273) | `[13,15]` | DCP=2 先沿 PCP 取满 |
| [EP 将 PP 提到 DP 前面](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2333-L2366) | `[4,5,6,7,12,13,14,15]` | 固定 s=1，展开 DP、PCP、TP |

DCP 的排序很容易漏。把 DCP 改成 4，最后两个轴换位后会先读出 `[12,14,13,15]`，排序后实际名单是 `[12,13,14,15]`。如果沿用换轴后的临时次序，13 的组内编号会从 1 错记成 2。用它解释集合通信返回的第几片，形状可以全对，所有者却错了。

EP 部分还要看 `model_config.is_moe` 条件。给定普通稠密模型时这里跳过 EP 组。对 MoE，读完组成员再看 [`use_all2all`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L879-L885)。DP、序列并行 MoE 以及专家并行与 PCP 的组合都可能影响这个判断。单凭 EP 组宽无法确定实际通信原语，更无法算出每台网卡收到多少 token。

在本库运行下面的命令，对照 [`RankGrid.groups`](../../../../zero2vllm/reference/parallel_groups.py) 的结果。CPU 代码枚举成员，未创建底层进程组。

```bash
python -m scripts.experiments.lesson1109 --probe-rank 13 --dcp 4 --output .local/runs/topology/rank13.json
```

## 4. 能分组以后还会在哪一步被拒绝？

按下表逐层检查。排查顺序用于缩小范围，具体启动过程可能先触发其他校验。

| 检查位置 | 可构造的反例 | 失败依据 |
| --- | --- | --- |
| [`ParallelConfig._validate_parallel_config`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L635-L648) | TP=2、PCP=2、DCP=3 | 允许集合为 1、2、4 |
| [`ModelConfig.verify_with_parallel_config`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/model.py#L1577-L1596) | 查询头 32、TP=3，或未实现 PP 支持的模型开 PP | 头数整除与模型注册能力分别检查 |
| [非 MLA 的 DCP 条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/model.py#L1598-L1627) | GQA 有 8 个 KV 头，TP=4、PCP=1、DCP=2 | TP 必须大于 KV 头数。还要查 DCP 上限及每个 KV 头对应查询头数的整除关系 |
| [`VllmConfig` 对 NixlConnector 的限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1519-L1537) | MLA、TP=4、PCP=1、DCP=2 | 基础度数成立，这条连接器路径却要求 DCP 为 1 或 max(TP,PCP)，此处为 1 或 4。模型存在且 DCP 大于 1 时还要求 MLA |

再读 [`get_num_kv_heads`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/model.py#L1688-L1703)。本课稠密 GQA 的 8 个 KV 头可整分到 TP=2 和 4，分别得到每卡 4 个和 2 个。若 TP 比头数还大，这个分支至少保留一个头，不能继续按 `总 KV 字节 / TP` 机械缩减。MLA 另有逻辑，不能把上午的抽象网格代入下午的 GQA 显存公式。

## 5. 把预期值交给启动验证

在两台机器上分别记录模型与框架版本、执行器、DP 和节点参数、可见设备顺序、进程 PID、原始和调整后的 rank、设备 UUID、控制面地址、通信组成员及网卡。核对 [NVIDIA 拓扑矩阵](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology)与 [NCCL 设备通信排查说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)，区分设备间点对点能力与 GPU 到网卡的直接传输。其他平台要查对应运行时和通信库的证据。本节没有运行这些实机步骤。

到 [11.10](../10-distributed-launch-and-debugging/README.md) 时可以用 rank 13 做第一条检查。若它压根没出现，查启动和可见设备。若出现了却与 5 一起加入 TP，查组名和坐标。若伙伴正确但执行很慢，再按端点查物理路径、并发与时间线。
