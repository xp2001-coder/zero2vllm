# 11.7 CPU 实验 · 把最后一行的巧合拆掉

[正文](README.md) · [实现](../../../../zero2vllm/reference/decode_parallel.py) · [入口](../../../../scripts/experiments/lesson1107.py) · [测试](../../../../tests/reference/test_decode_parallel.py) · [默认报告](results/cpu-summary.json)

在仓库根目录使用 Python 3.11 或 3.12。实验用标准库模拟单个 DCP 组。数学计算用标量，字节预算另取 128 维 BF16 头。没有发起设备通信。

## 1. 先复现正文

```bash
python -m scripts.experiments.lesson1107
python -m unittest tests.reference.test_decode_parallel -v
```

默认写入 `.local/runs/part-11-parallelism/07-dcp/summary.json`。`--history` 只数旧位置，`--tp` 指总 TP 度数，`--dcp` 指单个 DCP 组成员数，`--interleave` 指同一成员连续保管的行数。

```text
DCP [0, 1] history counts [3, 2]
head   owner  history    AG+RS     A2A      dense
   0      0   4.44444   5.00000   5.00000   5.00000
   1      0   3.63636   5.00000   5.00000   5.00000
   2      1   4.00000   5.00000   5.00000   5.00000
   3      1   4.76190   5.00000   5.00000   5.00000
send/rank (B) 1032
```

`history` 是归约后的旧位置输出，最后三列才包含当前项。打开 JSON 核对 `head0_shards`。两个成员对头 0 的 LSE 分别约为 1.0986 与 1.7918，取指数得到 3 和 6。沿 `positions` 逐项复算，再检查 `wrong_mean_history` 为什么是 4.1667。

## 2. 四个头都得到 5，可能是广播错了吗？

查询倍率依次为 1、−1、0、2。默认六个值可配成 `(0,10) (2,8) (4,6)`。每对内部的键相同，无论查询取多少，每对的加权均值都是 5。即使交换最终结果中的两个头也看不出来。

```bash
python -m scripts.experiments.lesson1107 --history 6 --output .local/dcp-six.json
```

这次新位置为 6，V 为 12，键为 0。头 0 得到 `(50+12)/(10+1) = 62/11`，头 2 的查询为 0，所有位置等权，结果为 6。四个头按编号依次约为 `5.63636, 6.23529, 6.00000, 5.30435`。对照 `owner` 检查归约回来的头是否排对。若只有第一个实验通过，优先查头偏移、目的 rank 与返回的切片。

## 3. 从只有一行历史开始

```bash
python -m scripts.experiments.lesson1107 --tp 8 --dcp 4 --history 1 --output .local/dcp-short.json
python -m scripts.experiments.lesson1107 --tp 8 --dcp 4 --history 9 --interleave 1 --output .local/dcp-i1.json
python -m scripts.experiments.lesson1107 --tp 8 --dcp 4 --history 9 --interleave 4 --output .local/dcp-i4.json
```

第一份应有三个 `null` 历史状态，四个头都得到 1。空成员依旧要按相同顺序参加通信。第二份和第三份的历史行数分别是 `[3,2,2,2]` 和 `[4,4,1,0]`。同一查询看到的键集合不变，结果应在数值容差内相等。若短历史出现 NaN，先检查是否对空集合取了对数，或把未定义的输出乘了零。

## 4. 让缓存和通信分别变化

以下片段可以在仓库根目录的 Python 交互环境逐句执行。

```python
from zero2vllm.reference.decode_parallel import kv_budget, payload

for n in (5, 8, 9, 8192):
    print(n, kv_budget(n, 2))

base = payload(4, 1, q_width=576, out_width=512)
rep = payload(4, 1, q_width=576, out_width=512, replicate_q=True)
print(base, rep)
assert base["total_per_path"] - rep["total_per_path"] == 3456
assert rep["total_per_path"] == 3084
```

`kv_budget` 取每个位置 16384 B，按本地块大小 4 计算。8 行到 9 行之间，`reserved_bytes_per_rank` 由 65536 跳到 131072。`payload` 第二组参数假设一个 MLA 风格的查询宽度与输出宽度，先按 4 路组、每人 1 头算，再假定本地具备生成组内所有 Q 的权重。输出差值只计省掉的 Q 收集，没有扣掉冗余投影的代价。

## 5. 试一次必然失败的组合

```bash
python -m scripts.experiments.lesson1107 --tp 4 --dcp 4
```

期望退出码 2，提示 DCP 超过单个 KV 头的 TP 副本数。再把 DCP 改为 3，错误会提前到进程整除检查。实验仅覆盖 8 个 Q 头、2 个 KV 头、TP 至少为 2、普通连续分组、1 到 4096 行历史。容量函数可以单独核算更长的缓存。更换模型时回到[源码导读](source-walk.md)重新核对支持条件。

## 图稿说明

[历史与当前项 SVG](assets/history.svg) · [PNG](assets/history.png) 由默认报告的 `positions` 和 `head0_shards` 绘制，权重取 `exp(qk)`。分子等于各自的指数权重与 V 的乘积之和。[通信顺序 SVG](assets/collectives.svg) · [PNG](assets/collectives.png) 使用 `_combine_ag_rs` 和 `_combine_a2a` 的发送与计算顺序，底部两框按 `heads[].owner` 分配。箭头只表示依赖关系，不按耗时缩放。
