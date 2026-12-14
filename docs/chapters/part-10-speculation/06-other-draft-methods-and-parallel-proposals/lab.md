# 10.6 CPU 实验 · 第三个候选和目标选的一样，为什么还得丢掉？

[返回正文](README.md) · [结果记录](results/README.md) · [实验入口](../../../../scripts/experiments/lesson1006.py) · [草稿与验证代码](../../../../zero2vllm/reference/parallel_draft.py)

取一张纸，写下草稿 `1 1 0`。在它下面对齐目标模型给出的前三个 ID `1 0 0`。第一列和第三列的数字都相同。**目标到底能接受几个草稿？** 先别数勾，试着在每个目标 ID 上方写出它看见的前缀。

## 1. 在普通电脑上跑两组对照

在仓库根目录使用 Python 3.11 或更高版本，只依赖标准库。

```bash
python -m scripts.experiments.lesson1006
python -m unittest tests.reference.test_parallel_draft -v
```

默认报告写在 `.local/runs/part-10-speculation/06-parallel-draft/summary.json`，也可以用 `--output` 指定路径。控制台前六行如下。

```text
alternate: target=[1, 0, 1, 0]
  independent: first=[1, 1, 0] accepted=1 rounds=2 rows=7
  markov: first=[1, 0, 1] accepted=3 rounds=1 rows=4
repeat: target=[1, 1, 1, 1]
  independent: first=[1, 1, 0] accepted=2 rounds=2 rows=6
  markov: first=[1, 0, 1] accepted=1 rounds=2 rows=7
```

`first` 和 `accepted` 只描述第一轮。`rounds` 和 `rows` 统计完整生成 4 个新 token 用了几轮验证、共评分多少行。两组都沿用同一张草稿分数表，先研究交替输出的 `alternate`，最后再看重复输出的 `repeat`。

## 2. 同一张表，读出两条草稿

词表只有 0、1。每行两个分数依次对应这两个 ID。Greedy 取较大分数所在的列，相同时取较小 ID。锚点 $x_0$ 是已提交前缀的最后一个 token，这里取 0。它不计入本次要求生成的四个新 token。

实验用一张固定表 $U$ 代替一次前向得到的多行基础 logits。独立读出时，每行可以直接取 argmax。加上 Markov 偏置后，上一项是 0 就给 ID 1 加 3 分，上一项是 1 就给 ID 0 加 3 分。写成公式是

$$
x_j=\arg\max_{v\in\{0,1\}} \left(U_{j,v} + B_{x_{j-1},v}\right),
\qquad
B=\begin{bmatrix}0 & 3\\3 & 0\end{bmatrix}.
$$

| 位置 | 基础分数 | 独立选择 | Markov 读到的上一项 | 加的偏置 | 修正后分数 | Markov 选择 |
| ---: | --- | ---: | --- | --- | --- | ---: |
| 1 | `[0, 4]` | 1 | 锚点 0 | `[0, 3]` | `[0, 7]` | 1 |
| 2 | `[0, 1]` | 1 | 第 1 位选出的 1 | `[3, 0]` | `[3, 1]` | 0 |
| 3 | `[2, 0]` | 0 | 第 2 位选出的 0 | `[0, 3]` | `[2, 3]` | 1 |

计算第三行时特别容易出错。Markov 路径的第二位已经改成了 0，此时若继续用独立路径里的 1 查表，得到的就会是 `[5, 0]`。可以在报告的 `cases.alternate.markov.blocks[0].effective_logits` 里对照每一行。

这里并行产生的是整块基础分数，Markov 读出仍然逐步依赖刚选出的 ID。[DSpark 论文式 (4)–(5)](https://arxiv.org/html/2607.05147v1#S3.SS1) 将这项偏置分解成低秩查表和投影。本实验用手写的 $2\times2$ 矩阵直接查值，只保留前一项对后一项的影响。没有训练模型，也不模拟 GPU 并行、置信度调度或真实设备时延。

## 3. 去掉无效前缀，再回答开头的问题

`alternate` 的目标规则很简单，看到上一项 $x$，下一项就选 $1-x$。从锚点 0 开始，逐 token 基线是 `1 0 1 0`。让目标模型沿独立草稿 `1 1 0` 评分，得到以下四行。

| 行号 | 包含锚点的前缀 | 目标选择 | 待验草稿 | 实际决定 |
| ---: | --- | ---: | --- | --- |
| 0 | `0` | 1 | 第 1 位是 1 | 接受 |
| 1 | `0 1` | 0 | 第 2 位是 1 | 拒绝，用 0 纠正，本轮结束 |
| 2 | `0 1 1` | 0 | 第 3 位是 0 | 这一行已算出，但验证没有走到这里 |
| 3 | `0 1 1 0` | 1 | 无 | 前面已有拒绝，不能发 bonus |

因此只有 **1 个**草稿被接受，本轮总共交付 `[1, 0]`。比较下面两条路径就能找到错因。

- 第 2 行的目标选择是 0，因为目标看到的最后一个 ID 是被拒绝的 **1**。
- 纠正后有效前缀变成 `0 1 0`。目标看到的最后一个 ID 已经是 **0**，下一项应该是 1。

如果直接拼上旧的第三位，会输出 `1 0 0`，偏离基线 `1 0 1`。这个错误保存在 `counterexample`。报告中每轮的 `rejected_position` 从 1 开始计数，`target_choices` 的 Python 行索引从 0 开始。打开 `cases.alternate.independent.positions[2]`，可以看到第三位提议 1 次、实际比较 0 次，因此以比较次数为分母的接受率是 `null`。

代码将两边的 Greedy 选择各转换成 one-hot 分布，再送给 [10.1 验证器](../../../../zero2vllm/reference/speculation.py)。这时匹配必然接受，不匹配必然拒绝并补上目标选择。若改成随机采样，必须提供产生候选时实际使用的条件概率，包括加过偏置后的分布。不能把只保留 argmax 的实验当作随机采样验证。

## 4. 为什么相同输出有时用 7 行，有时用 4 行

本实验每轮提出 `min(3, 剩余输出预算)` 个候选。每次都先为所有候选及末尾 bonus 位置准备 $K+1$ 行目标分数，再由验证器按顺序决定。即使预算不足以交付 bonus，实验仍将最后一行计入工作量。计数沿用 [10.3 的统计器](../../../../zero2vllm/reference/draft_budget.py)。

- **独立读出**第一轮提出 3 项，评分 4 行，交付 `1 0`。第二轮剩 2 个输出位置，取基础表前两行，提出 `1 1`，评分 3 行，再交付 `1 0`。两轮合计 7 行。
- **Markov 读出**第一轮提出 `1 0 1`。目标在这条路径上的选择为 `1 0 1 0`。三次比较全部通过，最后一行补出 0。共 4 行，交付了全部 4 项。

`repeat` 让目标一直复制上一项，锚点取 1。第一轮独立草稿 `1 1 0` 能过前两位，Markov 草稿 `1 0 1` 在第二位就失败。之前鼓励交替的偏置这次妨碍了重复。两种读出都要两轮，前者用 6 行，后者用 7 行。**改变目标规律，固定偏置的收益就可能反向。** 实际性能还要算草稿网络、串行读出和目标验证的时间。

## 5. 只改一个数，找出翻转点

把偏置强度依次改成 0、1、2、3。先预测哪个强度能让交替目标一次接受三个候选，再运行下方代码。可以直接粘贴进仓库根目录启动的 Python 解释器。

```python
from scripts.experiments.lesson1006 import BASE, alternate
from zero2vllm.reference.parallel_draft import greedy_round

for b in range(4):
    result = greedy_round(alternate, [0], BASE, [[0, b], [b, 0]])
    print(b, result["draft_ids"], result["verification"]["accepted_draft_tokens"])
```

`b=1` 时第二行变成 `[1, 1]`，按约定选择 0，第二位开始通过。`b=2` 时第三行变成 `[2, 2]`，同样选择 0，第三位依然失败。直到 `b=3`，第三行的 ID 1 才严格胜出。四次接受数依次是 `1, 2, 2, 3`。
