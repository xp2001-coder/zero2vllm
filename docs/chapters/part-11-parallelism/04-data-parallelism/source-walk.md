# 11.4 源码导读 · 一条新请求为什么去了 DP 3

[本节正文](README.md) · [CPU 实验](lab.md) · [练习](exercises.md) · [上游部署说明](https://docs.vllm.ai/en/v0.34.0/serving/data_parallel_deployment/)

沿 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) 的线上 V1 多进程路径阅读，核对日期为 2026-12-19。以下固定普通生成请求，关闭弹性 EP 和容错，使用两节点混合负载均衡。全局四个 DP rank，甲机运行 0、1，乙机运行 2、3。上游把请求发到了乙机。先猜一下，如果 DP 0 正好空闲，乙机能选它吗？

## 1. 从参数找出候选集合

先查 [`arg_utils.py` 的互斥条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L2414-L2423)，再追踪[外部和混合选项的归一化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L2481-L2559)。下表只列出区分路由范围的参数，省略了模型、设备、节点地址和端口。这样可以在纸上逐行读配置，无需启动集群。

| 模式 | 参数中应当核对的部分 | 一处容易踩到的边界 |
| --- | --- | --- |
| 内部 | 单机例子为 `--data-parallel-size 4` | [跨两机的例子](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/data_parallel_deployment.md#L39-L49)中第二台带 `--headless`，只运行引擎 |
| 混合 | 两台都给 `--data-parallel-size 4 --data-parallel-size-local 2 --data-parallel-hybrid-lb`，`--data-parallel-start-rank` 分别为 0、2 | 各节点都暴露 API。不能与 `--headless` 或显式外部模式同时启用 |
| 外部，跨 rank 协作的 MoE | 逐个入口给 `--data-parallel-size 4 --data-parallel-rank r`，$r$ 逐个取 0 到 3 | 显式指定 rank 即走外部模式。本地数量为 1 或省略。同机进程需要分开设备和 HTTP 端口 |
| 外部，独立 Dense | 分别启动完整服务，交给上游选择 | 此版本[拒绝为非 MoE 显式配置多 rank 外部 DP](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L2490-L2499)。独立服务省略所有 `--data-parallel-*` 参数 |

尤其要区分 `start-rank` 和 `rank`。前者给出本地连续范围的起点。在已给本地数量且有 API 的分支，指定起点可推断出混合模式。后者直接指定外部入口对应的一个 rank。混合分支若本地数量为 1 会切换到外部模式，本地数量等于全局数量时会关闭混合模式。检查最终配置比只查命令行中有没有某个开关更可靠。

接着打开 [`local_engines_only`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L727-L732) 和 [`engine_ranks_managed`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core_client.py#L768-L785)。本例在乙机有

```text
data_parallel_index = 2
local_engines_only = True
num_ranks = 2
engine_ranks_managed = [2, 3]
```

**DP 0 根本没进入比较。** 本地数组下标 0 指 DP 2，下标 1 指 DP 3。这里的下标也不等于某个 TP 进程的全局 rank。

## 2. 前端怎样知道谁忙

[`make_async_mp_client`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core_client.py#L151-L186)在多 DP 的外部模式返回 `DPAsyncMPClient`，其[默认选择函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core_client.py#L1676-L1690)返回指定引擎。需要在多个引擎之间选择时，用其子类 `DPLBAsyncMPClient`。内部和混合模式都走这个子类，区别就在候选集合。

沿一个统计值走一次，看看前端数据有多新。

1. [引擎判断是否上报](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L1386-L1393)。有协调器且不处于外部模式才开启这一条负载统计通路。
2. [普通引擎](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L1807-L1818)和 [MoE 引擎](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L2718-L2733)在请求计数变化时把 KV 占用率一并装入统计消息。单独改变 KV 占用率，未必触发这段代码立刻重发。
3. [协调器更新三列](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/coordinator.py#L406-L413)。依次为等待数、运行数、KV 占用率。只看类开头的文字说明容易漏掉第三列。
4. [前端读取最新消息并切片](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core_client.py#L1646-L1669)。乙机收到全局快照后只保留 `counts[2:4]`。

快照会落后。若新请求连续到达，而协调器还没来得及更新，前端还握有自己的在途请求记录。下一步会用到它。

## 3. 为什么运行三条的副本还能胜出

先读[评分前的分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core_client.py#L1818-L1835)。已有在途映射的流式输入会话可直接回到原引擎。请求显式指定了目标或特定池化逻辑已经选出目标时，也会跳过下面的比较。本例都没有命中这些分支。

在[普通评分循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core_client.py#L1835-L1878)中，令 $W$ 为等待数，$R$ 为运行数，$U$ 为 KV 占用比例，$I$ 为本前端发给这个引擎、尚未完成的请求数，$C$ 为此处的 `client_count`。分数越低越好。

$$
\text{score}=\max(W+R,C I)+6W\max(0,U-0.5).
$$

取 $C=2$，代入[实验记录](results/cpu-summary.json)的 `fixed_snapshot`。

| 候选 | $W$ | $R$ | $U$ | $I$ | 基础分 | KV 惩罚 | 总分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DP 2 | 1 | 1 | 0.875 | 1 | 2 | 2.25 | 4.25 |
| DP 3 | 0 | 3 | 0.500 | 2 | 4 | 0 | 4.00 |

先看 DP 3。快照中有 3 条，本地有 2 条，按前端数放大得到 4。取两者较大值，避免重复加总。再看 DP 2。虽然只运行 1 条，但已有 1 条在等，KV 占用高于一半，额外加 $6\times1\times0.375=2.25$。因此选本地下标 1，对应全局 DP 3。若只把 DP 2 的占用率改为 0.5，惩罚消失，它便以 2 分胜出。这些分数用于排序，不能换算成毫秒。

```python
from zero2vllm.reference.data_parallel import snapshot_score

print(snapshot_score(1, 1, 0.875, 1, 2))  # 4.25
print(snapshot_score(0, 3, 0.500, 2, 2))  # 4.0
print(snapshot_score(1, 1, 0.500, 1, 2))  # 2.0
```

普通评分分支用严格小于更新胜者，平分时保留扫描中先遇到的一方。随后把选中引擎的本地等待估计加上 $C$，轮转下一次扫描起点，并记录请求归属、递增在途数。[处理完成消息时](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core_client.py#L1900-L1907)再删除映射、扣回在途数。CPU 代码中的 `snapshot_score` 只复算单次评分，`simulate` 则独立研究三种队列策略。两者没有串成一个 vLLM 模拟器。

## 4. 从 DP 3 追到另一个空闲引擎

同样接到一条请求，Dense 和分布式 MoE 进入[不同的引擎路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L1718-L1728)。

- Dense 保留原 `data_parallel_index` 标识副本，再[把独立引擎内部的 DP 大小重设为 1、rank 设为 0](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1284-L1293)。前端发给 DP 3，内部日志出现 rank 0，并不矛盾。
- 多 DP 的 MoE 保留 DP rank，进入 `DPEngineCoreProc`。即使外部负载均衡把 HTTP 请求只发到了 DP 3，其他成员仍可能要与它共同执行专家层。

[协调器负责唤醒同一轮工作的其他引擎](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/coordinator.py#L33-L53)。检查[空载批次的条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L2774-L2799)时要同时看本地是否执行、本地是否有未完成工作、各引擎是否处于运行状态以及执行器是否休眠。

最后跟进[全局未完成判断](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L2834-L2855)。第 1 步和之后满足同步间隔的步才进入 [`sync_dp_state`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L961-L986)。这里对两个整数做 SUM All-Reduce。假设没有暂停请求，只有 DP 3 仍有工作。

```text
DP 0      DP 1      DP 2      DP 3        SUM
[0, 0] + [0, 0] + [0, 0] + [1, 0]  →  [1, 0]
```

第一项大于 0，大家继续推进。第二项统计申请暂停的成员数，部分成员申请时仍要等集体达成一致。这次归约回答的是「能否一起停下」，和每次前向中专家层交换 token 或合并计算结果属于不同操作。排查空闲引擎时，把请求 ID、DP 编号、工作轮次 `current_wave`、步号、是否执行空载批次放在同一份记录里，再去找谁还没有完成。
