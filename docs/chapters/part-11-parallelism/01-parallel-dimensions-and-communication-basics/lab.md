# 11.1 CPU 实验 · 改一个坐标，通信伙伴如何变化

[本节正文](README.md) · [运行入口](../../../../scripts/experiments/lesson1101.py) · [分组实现](../../../../zero2vllm/reference/parallel_groups.py) · [通信实现](../../../../zero2vllm/reference/collectives.py) · [参考结果](results/README.md)

这节有两种实验。先在一个 Python 进程里枚举进程组、模拟张量、核算字节。想看不同进程真正交换数据，再做[多进程 Gloo 实验](distributed-lab.md)。前一种可以随意构造八个甚至更多逻辑 rank，不分配同样数量的 CPU 进程或 GPU。

## 1. 默认配置先找同伴

在仓库根目录使用 Python 3.11 或以上版本，不需要安装 PyTorch。

```bash
python -m scripts.experiments.lesson1101
```

先不要改参数。把输出与[默认记录](results/cpu-summary.json)逐行比对。

```text
rank 5 of 8 coordinates {'dp': 1, 'pp': 0, 'pcp': 0, 'tp': 1}
DP [1, 5] index 1
PP [5, 7] index 0
PCP [5] index 0
TP [4, 5] index 1
DCP [5] index 0
EP [0, 1, 4, 5] index 3
TP ring bytes: tensor 8192 send/rank 8192 recv/rank 8192 send/group 16384
Fixed rank 5: TP [11, 22, 33, 44] wrong DP [30, 60, 90, 120]
```

脚本末尾打印检查结果和路径。默认写入 `.local/runs/part-11-parallelism/01-groups/summary.json`。再次使用同一文件名会更新它，下面各组实验用不同的 `--output` 保存。

| 参数 | 默认值 | 改动范围 |
| --- | --- | --- |
| `--dp`、`--pp`、`--pcp`、`--tp` | 2、2、1、2 | 依次决定数据分组、流水线阶段、预填充分片和张量分片，乘积是本实验的逻辑规模 |
| `--dcp` | 1 | 在既有的 TP 和 PCP 轴上取组 |
| `--rank` | 5 | 要查看的全局编号，从 0 开始。若改到不足 6 个进程，记得一并修改 |
| `--tokens`、`--hidden` | 1、4096 | **每个参与者**本次参与一次 TP 归约的张量行数、列数 |
| `--element-bytes` | 2 | 每个通信元素的字节数。改变预算，不改变整数算例的精度 |
| `--output` | 见上文 | 保存本次 JSON 结果 |

报告中，`layout` 和 `tp_all_reduce` 随参数更新。`fixed_examples` 始终保留开头的 rank 5 错组案例和四种集合通信演算。这样即使把逻辑规模改为 1，也能对照原来的部分和。末行 `Fixed rank 5` 指这个固定案例。

## 2. 只换人，保持布局不变

先手算 rank 7 的坐标。对比 rank 5，只有 PP 编号变化。它和谁共享一段层？谁会把前一段的激活传给它？

```bash
python -m scripts.experiments.lesson1101 --rank 7 --output .local/runs/part-11-parallelism/01-groups/rank7.json
```

此时 TP 是 `[6,7]`，PP 是 `[5,7]`，DP 是 `[3,7]`，EP 是 `[2,3,6,7]`。PP 成员没换，组内编号从 0 换到 1。专家组也换到了流水线阶段编号为 1 的那一段。

若想检查所有人，在仓库根目录打开 Python，粘贴下面的代码。集合推导会把同一个组去重，否则每个成员都会把它打印一次。

```python
from zero2vllm.reference.parallel_groups import RankGrid

grid = RankGrid()
for axis in ("tp", "pp", "dp", "ep"):
    groups = {tuple(grid.groups(r)[axis]) for r in range(grid.total)}
    print(axis, sorted(groups))
    assert sorted(r for members in groups for r in members) == list(range(grid.total))
```

最后一行检查同一种分组是否恰好覆盖每个进程一次。跨不同分组时同一编号当然可以出现多次。这里得到的是成员集合，真实程序还需要让各进程遵循一致的建组次序。

## 3. 总人数不变，改成两行四列

```bash
python -m scripts.experiments.lesson1101 --dp 1 --pp 1 --pcp 2 --tp 4 --dcp 2 --rank 5 --tokens 128 --output .local/runs/part-11-parallelism/01-groups/pcp2.json
python -m scripts.experiments.lesson1101 --dp 1 --pp 1 --pcp 2 --tp 4 --dcp 8 --rank 5 --tokens 128 --output .local/runs/part-11-parallelism/01-groups/dcp8.json
```

两次的 `coordinates` 都是 `(0,0,1,1)`。先把输出里的 DCP 行遮住，只看其余行能否判断 DCP 度数。

| 项目 | 第一次 | 第二次 |
| --- | --- | --- |
| TP | `[4,5,6,7]` | `[4,5,6,7]` |
| PCP | `[1,5]` | `[1,5]` |
| DCP | `[1,5]` | `[0,1,2,3,4,5,6,7]` |
| rank 5 在 DCP 组内的编号 | 1 | 5 |
| 这一次 TP 归约，每个成员发送 | 1,572,864 B | 1,572,864 B |

只看最后一行分不出差别。这个预算只核算一处指定形状的 **TP All-Reduce**，没有加入 DCP 注意力的交换。要估计整层总量，先在对应模型的执行路径里数清还发生了哪些操作。详细条件见[源码导读](source-walk.md)。

下面故意给一个错误组合，命令应以非零状态退出。虽然 $8/4=2$，但 `PCP=2` 时本版本允许的 DCP 只有 1、2 和 8。

```bash
python -m scripts.experiments.lesson1101 --dp 1 --pp 1 --pcp 2 --tp 4 --dcp 4 --rank 5
```

## 4. 把通信量还原到单个块

```python
from zero2vllm.reference.collectives import wire_budget

for rows in (1, 128):
    for p in (1, 2, 4):
        result = wire_budget("all_reduce", rows * 4096, p, element_bytes=2)
        print(rows, p, result["send_per_rank"], result["group_send"])
```

用 128 行、4 个参与者复核。每人有 524,288 个元素，每块 131,072 个元素。按两字节计，每步发 262,144 B，归约与收集各三步。若每步少乘了元素大小，会得到正确值的一半。若把接收也加进发送量，结果又会多一倍。

再跑一个退化到一人的例子，检查是否还有跨进程流量。

```bash
python -m scripts.experiments.lesson1101 --dp 1 --pp 1 --tp 1 --rank 0 --output .local/runs/part-11-parallelism/01-groups/one.json
```

此时张量仍有 8192 B，`steps` 和各项收发量都为 0。这个对照可以发现把本地张量大小直接填进通信量的错误。

## 5. 验收和边界

```bash
python -m unittest tests.reference.test_parallel_groups tests.reference.test_collectives -v
```

- [布局测试](../../../../tests/reference/test_parallel_groups.py)按坐标独立枚举组成员，检查 rank 往返、每种组的顺序、非法度数、错组、单人和默认快照。
- [通信测试](../../../../tests/reference/test_collectives.py)覆盖四种操作、先归约分块再收集、非均匀 All-to-All 与无效输入。
- 实验要求正整数度数、合法编号、正整数消息尺寸。为了限制教学报告大小，脚本最多列出 4096 个逻辑 rank。它直接用等块公式，要求 `tokens × hidden` 能被 TP 整除。实际通信库可以选择其他分块或尾块处理方式，不能把这个脚本的约束当成后端限制。

提交一张表，至少列出默认 rank 5、同布局 rank 7 和两行四列中的 rank 5。每行写明编号范围、组内编号、张量代表的部分、操作、每人发送、全组发送和一项尚未验证的假设。最后解释为什么修改 DCP 后，本实验的 TP 字节数不变。
