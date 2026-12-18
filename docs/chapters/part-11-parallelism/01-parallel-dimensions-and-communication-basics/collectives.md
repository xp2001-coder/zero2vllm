# 11.1 集合通信手算 · 同样的四个数，为什么有四种去向

[本节正文](README.md) · [CPU 实验](lab.md) · [参考实现](../../../../zero2vllm/reference/collectives.py) · [单元测试](../../../../tests/reference/test_collectives.py)

假设你停在一层线性变换之后。全局 rank 4 和 5 手里各有四个数。下一层在 rank 5 上要读第三个输出。它该读 30，还是 33？

如果两边算的是同一组输出的部分和，答案是 $3+30=33$。如果两边各自算出了不同的四列，就得先问「第三个」是全局第三列还是分片内的第三列。全局第三列在 rank 4 上，数值为 3。rank 5 的局部第三列对应全局第七列，数值为 30。**相同的 shape 可以装着不同含义的数据。**

## 1. 两个 rank 同时拿起笔

沿用正文的 TP 组 `[4, 5]`。这组有两个成员，组内编号从 0 开始，后面切块、拼接都按组内编号。这里借这组数据练习四种操作，每次都从同一对向量重新开始。实际的 TP 层只会按张量含义选择所需的操作。

```text
组内 0  →  全局 4        1   2  │   3   4
组内 1  →  全局 5       10  20  │  30  40
                        第 0 块   第 1 块
```

先把右面两列遮住，按第二列的要求写出自己的答案。

| 操作 | 下游需要什么 | 全局 4 得到 | 全局 5 得到 |
| --- | --- | --- | --- |
| All-Reduce，SUM | 每人都要完整的逐项和 | `[11,22,33,44]` | `[11,22,33,44]` |
| All-Gather | 每人都要两个原始分片 | `[1,2,3,4,10,20,30,40]` | `[1,2,3,4,10,20,30,40]` |
| Reduce-Scatter，SUM | 每人只要逐项和的一块 | `[11,22]` | `[33,44]` |
| All-to-All | 每人只要各来源发给自己的块 | `[1,2,10,20]` | `[3,4,30,40]` |

### 谁把 3 和 30 加了起来

All-Reduce 的两个输入都在说「第三个输出」。例如一次点积在输入通道上拆成两段，rank 4 算出前半段贡献 3，rank 5 算出后半段贡献 30。要让两端都能拿到完整结果，就逐位置相加，再把相同的和交给两端。

Reduce-Scatter 也需要这个 33。但下一步只让 rank 5 处理后半块，rank 4 可以不保存它。对于本例，rank 4 把 `[3,4]` 发到 rank 5，rank 5 把 `[10,20]` 发到 rank 4。各自收到后在本地相加，到这里就能停。

如果再交换一次，把加好的两个分片拼回去，就得到了 All-Reduce 的结果。用仓库根目录下的 Python 3.11 或更高版本运行下列代码，无需 PyTorch。

```python
from zero2vllm.reference.collectives import all_gather, all_reduce, demo, reduce_scatter

rows = demo()["inputs"]
shards = reduce_scatter(rows)
print(shards)                     # [[11, 22], [33, 44]]
print(all_gather(shards)[1])      # [11, 22, 33, 44]
print(all_gather(rows)[1])        # [1, 2, 3, 4, 10, 20, 30, 40]
assert all_gather(shards) == all_reduce(rows)
```

注意两次 `all_gather` 的输入。第一次每人只贡献刚求出的两个和，拼出四项。第二次每人贡献起初的四项，拼出八项。不能把两次的通信量当成一样。这个整数等式可以用来检查操作语义。实际浮点归约还要考虑加法顺序和舍入，验收时单独说明误差容限。

### 谁把 3 和 30 送到了同一个地方

All-to-All 中，输入已经按目的地排好。每个来源把第 0 块送给组内 0，第 1 块送给组内 1。只看 rank 5，来自 rank 4 的 `[3,4]` 排在前面，自己的 `[30,40]` 排在后面。3 和 30 属于两条独立记录，不能相加。

Reduce-Scatter 与 All-to-All 在这个例子里恰好交换了相同的两个块。**收到后是累加还是保留来源顺序**，决定了输出只有两项还是仍有四项。可以对照 [NCCL 集合通信定义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)检查每个 rank 最终看到的缓冲区。

## 2. 计算通信量时，先把本地那一份划掉

为了手算，假设每个元素按 2 B 传输。上面的 Python 使用整数保留精确结果，2 B 只用于通信预算。把一条从 rank 4 发往 rank 5 的消息计作一次发送，rank 5 的接收记录和它对应。若想知道全组对外发送的总量，就把每个 rank 的发送相加。再加所有接收会把同一份数据数两次。

这里对前三种操作采用等块环形算法，对 All-to-All 采用直接交换。只统计 rank 之间的有效载荷，留在自己手里的块不计。单位均为字节。

| 操作 | 每人输入 | 每人输出 | 每人发送 | 每人接收 | 全组发送 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All-Reduce | 8 | 8 | 8 | 8 | 16 |
| All-Gather，直接拼原始输入 | 8 | 16 | 8 | 8 | 16 |
| Reduce-Scatter | 8 | 4 | 4 | 4 | 8 |
| All-to-All，等分 | 8 | 8 | 4 | 4 | 8 |
| All-Gather，接在 Reduce-Scatter 之后 | 4 | 8 | 4 | 4 | 8 |

第一行的 8 B 可以拆成第三行的 4 B 加最后一行的 4 B。若下游接受分片，就有机会省掉后一步。若下游第一件事就是收齐所有分片，单独把 All-Reduce 改写成两次调用，并没有减少这两步的合计载荷。

## 3. 换成三个人，为什么每人要发四次

另取三个组内 rank，沿 `0 → 1 → 2 → 0` 传递数据。每人有六个元素，切成 A、B、C 三块，每块两项。$A_1$ 表示 rank 1 最初持有的 A 块，$A$ 表示三份 A 的逐项和。最后希望 0 持有 A，1 持有 B，2 持有 C，再按需要收齐全部块。

| 步骤 | 0 发给 1 | 1 发给 2 | 2 发给 0 | 收到后做什么 |
| --- | --- | --- | --- | --- |
| 归约第 1 步 | $C_0$ | $A_1$ | $B_2$ | 与本地同名块相加 |
| 归约第 2 步 | $B_2+B_0$ | $C_0+C_1$ | $A_1+A_2$ | 再与本地同名块相加，各得一个完整和 |
| 收集第 1 步 | $A$ | $B$ | $C$ | 保存新收到的块 |
| 收集第 2 步 | $C$ | $A$ | $B$ | 保存最后缺的块 |

只追 A 块。第 1 步，1 把 $A_1$ 发给 2。第 2 步，2 把 $A_1+A_2$ 发给 0，0 加上自己的 $A_0$。现在只有 0 有完整的 A。接下来 0 先把它发给 1，再由 1 转交给 2。每一步三个 rank 都在发送，各自只发一个块。每人发送 $4\times2\times2=16$ B，三人共发 48 B。

推广到 $P$ 个 rank。记 $S$ 为完整向量的字节数。All-Gather 取每人**输出**的字节数，其他三种取每人**输入**的字节数。等分后一块有 $S/P$ B，每个环形阶段走 $P-1$ 步。均匀 All-to-All 直接给其他 $P-1$ 个成员各发一块。

| 操作 | 每个 rank 的单向发送量 |
| --- | ---: |
| Reduce-Scatter 或 All-Gather | $(P-1)S/P$ |
| All-Reduce | $2(P-1)S/P$ |
| 均匀 All-to-All | $(P-1)S/P$ |

这些系数也出现在 [NVIDIA nccl-tests 的带宽折算说明](https://github.com/NVIDIA/nccl-tests/blob/2aba2b06a8a90ef2d2c57daf5672c37889182b9c/doc/PERFORMANCE.md#summary)中。相同系数并不保证相同耗时。环形相邻传输与直接交换的通信对象不同，实际执行还会受算法、拓扑、消息大小和并发争用影响。这里没有计入协议头、填充、转发跳数，也没有测量物理链路流量。

### 一次解码需要多少数据

假设某一层有 4 个 TP rank，每个 rank 产生一个形状为 `[1, 4096]` 的 BF16 部分和。目标是让每个成员都得到完整输出。单份输入为 $4096\times2=8192$ B。每人发送 $2\times3\times8192/4=12288$ B，即 12 KiB。全组发送 48 KiB。若一次合并 32 行同样的向量，等块模型下每人发送 384 KiB。此处只算这一层的一次通信。

```python
from zero2vllm.reference.collectives import wire_budget

one = wire_budget("all_reduce", full_elements=4096, group_size=4, element_bytes=2)
batch = wire_budget("all_reduce", 32 * 4096, 4)
assert one["send_per_rank"] == 12 * 1024
assert one["group_send"] == one["group_recv"] == 48 * 1024
assert batch["send_per_rank"] == 384 * 1024
assert wire_budget("all_gather", 4, 2)["send_per_rank"] == 4
assert wire_budget("all_gather", 8, 2)["send_per_rank"] == 8
```

`full_elements` 填元素个数。权重文件如果采用 INT4，先看集合通信的输入是否依然为 BF16 激活。只要这份输入的形状与 dtype 没变，以上字节数也就没变。

两个边界很容易自检。$P=1$ 时没有远端成员，发往远端的字节数为零。若两人各拿三项，逐项求和仍然成立，但每人无法把三项等分成两份整数长度的块。此时 `all_reduce` 可以算出正确结果，`wire_budget` 会拒绝套用等块公式。需要先确认真实算法怎样处理尾部。

## 4. 专家路由不均时，按目的地逐项数

回到组 `[4, 5]` 做一次路由练习。设每项代表一条已经按目的地排好的记录。数字是便于追踪的标签。现在 rank 4 给自己留一条，给 rank 5 三条。rank 5 的四条都留给自己。

| 来源 | 去 4 | 去 5 | 本地原有 |
| --- | ---: | ---: | ---: |
| 4 | 1 | 3 | 4 |
| 5 | 0 | 4 | 4 |
| 接收总条数 | 1 | 7 | 8 |

读一行得到一个来源的切分长度，读一列得到一个目的地从各来源接收的长度。全局 5 需要接收的分块长度为 `[3,4]`，其中 4 条来自本地。对应到 [PyTorch 2.7 的 all_to_all_single](https://docs.pytorch.org/docs/2.7/distributed.html#torch.distributed.all_to_all_single)，它的 `input_split_sizes` 是 `[0,4]`，`output_split_sizes` 是 `[3,4]`。每个来源发给某个目的地的条数，必须和那个目的地为该来源预留的条数一致。

```python
from zero2vllm.reference.collectives import all_to_all, demo, exchange_budget

rows = demo()["inputs"]
counts = [[1, 3], [0, 4]]
routed = all_to_all(rows, counts)
assert routed == [[1], [2, 3, 4, 10, 20, 30, 40]]
assert all_to_all(routed, list(zip(*counts))) == rows

traffic = exchange_budget(counts, element_bytes=4096 * 2)
assert traffic["send_per_rank"] == [24576, 0]
assert traffic["recv_per_rank"] == [0, 24576]
assert traffic["group_send"] == 24576
```

最后三项断言按每条记录携带 4096 个 BF16 特征来算。矩阵的单位是记录，所以把每条记录的字节数传给 `element_bytes`。对角线两块都留在本地，跨 rank 的只有三条，共 24 KiB。两端最初各有四条，路由后却分别处理一条和七条。用平均工作量估算这一次的完成时间，会漏掉第二个 rank 的负担。

这里的反向交换只把已分组的标签送回来源。真实 MoE 如果在 dispatch 前按专家重排过 token，还要保存并撤销这次重排。若同一 token 送给多个专家，返回后还需要按路由权重合并。上表只计一次 dispatch 的特征，不含返回、路由索引或额外填充。

从仓库根目录运行测试，核对不同组大小下的两种等式、单成员、空分块、错位长度与非均匀交换。

```bash
python -m unittest tests.reference.test_collectives -v
```
