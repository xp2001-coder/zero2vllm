# 11.8 CPU 实验 · 对照残差、补齐和传输时间线

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/sequence_parallel.py) · [实验入口](../../../../scripts/experiments/lesson1108.py) · [默认 JSON](results/cpu-summary.json) · [单元测试](../../../../tests/reference/test_sequence_parallel.py)

在仓库根目录用 Python 3.11 或 3.12 运行。一个进程模拟一组 TP 成员。稠密投影和玩具 MoE 是**两个独立的数值例子**，共享行数与切点。时间线是单独的假设模型。无需安装 vLLM 或下载模型。

## 第一步，先查真实行与填充行

```bash
python -m scripts.experiments.lesson1108
python -m unittest tests.reference.test_sequence_parallel -v
```

默认写入 `.local/runs/part-11-parallelism/08-sp/summary.json`。后续可以用 `--output` 单独保留每次记录。默认终端输出如下。

```text
rows: [[0, 1, 2], [3, 4, None]]
max error, correct / wrong residual: 0.0 0.2359439
send B/rank: {'all_reduce': 24, 'reduce_scatter': 12, 'all_gather': 12}
MoE real rows, replicated / sharded: 10 5 match: True
ticks, serial / pipelined: 32 25
```

JSON 里 `row_ids_by_rank` 的 `null` 对应终端的 `None`。把两段按顺序拼在一起，去掉填充后应恰为 0 到 4，每个编号出现一次。不要据此删掉对应的通信负载，补齐格子也被收集。

| 参数 | 默认值 | 实验范围与用途 |
| --- | ---: | --- |
| `--tokens`、`--tp` | 5、2 | 正整数，最多 512 行和 32 个逻辑成员。改变 TP 也会改变合成投影的输入特征数 |
| `--element-bytes` | 2 | 正整数，只控制载荷字节预算。归一化使用 Python 浮点数 |
| `--tiles` | 4 | 1 到 128，时间模型中的等大分块数 |
| `--comm`、`--gemm` | 3、5 | 每块的传输和计算拍数，均为正整数 |
| `--overhead` | 2 | 流水方案额外启动成本，非负整数 |

## 第二步，用一行数值验证另一种布局

在 `_dense` 中，合成矩阵 X 的第 i 行、第 r 列为 `i+1+r`，权重 W 的偶数行取 (3,0)，奇数行取 (0,2)。TP=2 时，完整乘积第 i 行是 `(3(i+1),2(i+2))`。加入残差 (1,2i)，得到 (3i+4,4i+4)。程序用 [11.1 的整数集合通信](../../../../zero2vllm/reference/collectives.py) 分别做 AR 和 RS，局部归一化后的浮点行直接按成员编号拼接。

在 Python 中独立复算第 3 行。JSON 展示的归一化结果保留八位小数，误差统计在展示舍入之前计算。

```python
from math import sqrt
from scripts.experiments.lesson1108 import run_lab

report = run_lab()
d = report["dense"]
assert d["sums_by_rank"][1][0] == [12, 10]
actual = d["norm_after_gather"][3]
expected = [v / sqrt((13**2 + 16**2) / 2 + 1) for v in (13, 16)]
assert max(abs(a - b) for a, b in zip(actual, expected)) < 1e-8
assert d["max_abs_error"] == 0
assert d["wrong_residual_max_abs_error"] > 0.23
```

最后一项故意把全部成员的残差起点设为零。再试 `run_lab(tp=1)`。错误分支的最大误差也会变成零，因为这时只有成员 0。用单卡正确性结果验证多卡偏移逻辑，会漏掉什么问题？

## 第三步，检查显式切行和恢复

`_moe` 从相同的完整副本开始，每个真实输入为 (i+1,T−i)。玩具门控规定 x≥y 时选专家 0，给 x 加 10。否则选专家 1，给 y 加 20。默认第 2 行 (3,3) 落到专家 0，返回 (13,3)。对比 `moe.gathered_before_trim` 和 `moe.restored`，最后一个 (10,0) 只会出现在前者。这个偏置用来暴露漏裁剪问题。实际后端如何处理填充需要另查。

```bash
python -m scripts.experiments.lesson1108 --tokens 5 --tp 3 --overhead 10 --output .local/sp-three.json
python -m scripts.experiments.lesson1108 --tokens 1 --tp 4 --tiles 1 --output .local/sp-one.json
```

| T / TP | 各成员真实行数 | 含填充的总行数 | 每人 RS + AG 发送 | 串行 / 流水 |
| --- | --- | ---: | ---: | ---: |
| 5 / 3 | 2、2、1 | 6 | 16 + 16 B | 32 / 33 拍 |
| 1 / 4 | 1、0、0、0 | 4 | 12 + 12 B | 8 / 10 拍 |

第二行中，重复提交原始行会产生 4 份真实输入。切行后只有 1 份真实输入，却还有 3 份填充。这个例子能验证分行与裁剪算法，不对应某个能直接启动的四卡模型。对照[源码导读](source-walk.md)中的 DP、EP、专家数和后端要求。

## 第四步，找出重叠能抵消多少额外成本

读取 `timing_model.trace`，每个区间都是左闭右开。块 1 在第 8 拍到达，要等块 0 到第 10 拍结束才能开始计算。逐块按 `max(本块到达时刻,上一块计算结束)` 排出开始时刻。再运行以下命令。

```bash
python -m scripts.experiments.lesson1108 --overhead 9 --output .local/sp-tie.json
python -m scripts.experiments.lesson1108 --comm 5 --gemm 3 --output .local/sp-slow-transfer.json
```

第一次两种方案都是 32 拍。第二次总长仍为 25 拍，但块 1 要等到第 12 拍才到，上一块已在第 10 拍结束。空闲的资源换成了计算单元。调整 `--tiles` 时每块成本保持不变，总工作量会变，不能当作同一任务的分块调优曲线。

**验收与排错**　保存一份含行号、最大误差、裁剪前后结果、单成员发送量和两个时间区间的记录。试 `--tp 0` 或 `--overhead -1`，参数检查应拒绝运行。若数值相等却没看到速度改善，先核实版本和融合命中，再看真实时间线。此脚本没有计时，不能报告 GPU 延迟或吞吐。

## 图稿依据

- [分行示意 SVG](assets/rows.svg) · [PNG](assets/rows.png)　依据默认的 `row_ids_by_rank` 和 `padded_rows` 手绘。为了比较两个路径，图中两边都按六行对齐。
- [流水时间线 SVG](assets/overlap.svg) · [PNG](assets/overlap.png)　依据默认的 `timing_model.trace` 手绘，每拍 26 个图形单位。串行对照先传完四块再开始计算。图中没有设备采样数据。
