# 10.2 CPU 实验 · 命中到实际提交

[正文](README.md) · [固定源码](source-walk.md) · [练习与答案](exercises.md)

从课程仓库根目录运行，使用 Python 3.11 及以上标准库。

```bash
python -m scripts.experiments.lesson1002
python -m unittest tests.reference.test_prompt_lookup -v
```

报告默认写入 `.local/runs/part-10-speculation/02-prompt-lookup/summary.json`。可用 `--output` 指定其他位置。实验使用固定 token 序列与目标 Greedy 轨迹。每个 $K+1$ 目标行在 CPU 上顺序构造，统计的轮数和行数对应逻辑工作量。 [公开报告](results/cpu-summary.json) · [实验入口](../../../../scripts/experiments/lesson1002.py) · [参考实现](../../../../zero2vllm/reference/prompt_lookup.py)

## 1. 手算最近匹配和提前停止

`hand_case` 的词表是 `A,B,C,D,X,Y,Z`，对应 0 至 6。历史为 `[A,B,C,D,A,B,X,Y,A,B,X,Z,A,B]`，限制 $n=2,k=3$。先看 `match_starts=[0,4,8]`，再验证两条提议：

| 方法 | 提议 | 验证过程 | 提交 | 目标行数 |
| --- | --- | --- | --- | ---: |
| N-gram | `X,Z,A` | 接受 X，Z 处拒绝，改为目标 Y | `X,Y` | 4 |
| 频次版 Suffix | `X` | 接受 X，从目标 bonus 位得到 Y | `X,Y` | 2 |

本轮两种方法推进了相同的前缀。目标轨迹要求 `X,Y,A`，因此最近的一条历史在第二个 token 失配。查 `first_round.ngram.steps` 可见第三个候选已经计算过目标行，却因第二处拒绝没有进入判断。

查看 `suffix_adaptive.decisions`。首层有 3 个活跃窗口，X 得 2 票，比例 $2/3$，阈值比较含等号。选择 X 后只保留两个匹配，再投票得到 Y、Z 各 1 票，因支持数和比例均不够而止步。已到历史边界的活跃窗口也记入该层分母，这样最后一个可读到的 token 不会因其他历史到头而虚增可信比例。票数并列时用较小 token ID 打破并列。

可在 Python 中放宽阈值。把支持数设为 1、阈值改为 0.5 后，第二层会选 Y，随后只查 Y 分支，得到 `[4,5,0]`。

```python
from scripts.experiments.lesson1002 import HAND_HISTORY
from zero2vllm.reference.prompt_lookup import suffix_lookup

result = suffix_lookup(HAND_HISTORY, min_match=2, max_match=2, max_proposals=3,
                       min_support=1, min_confidence=0.5)
print(result["draft_token_ids"], result["decisions"])
```

## 2. 相同 prompt，两种目标

初始 prompt 为 `[0,1,2,3]` 重复三次，两个目标均输出 12 token。重复轨迹继续重复该周期，开放轨迹依次产生 4 到 15。N-gram 查询长度 2 至 3，每轮最多提议 3。Suffix 教学版沿用这个候选上限，增加频次约束。两组各自用 target-only 作为 Greedy 基线。对同一目标和输入，三种方法最终的 token ID 序列应一致。

| 负载 | 方法 | 目标轮数 | 提议轮 / 查找轮 | 接受 / 草稿 | 实际判断位置 | 目标评分行 | 提交 / 轮 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 重复 | 仅目标 | 12 | — | — | 0 | 12 | 1 |
| 重复 | N-gram | 3 | 3/3 | 9/9 | 9 | 12 | 4 |
| 重复 | 频次版 Suffix | 3 | 3/3 | 9/9 | 9 | 12 | 4 |
| 开放 | 仅目标 | 12 | — | — | 0 | 12 | 1 |
| 开放 | N-gram | 12 | 1/12 | 0/3 | 1 | 15 | 1 |
| 开放 | 频次版 Suffix | 12 | 1/12 | 0/3 | 1 | 15 | 1 |

重复任务每轮接受 3 个历史草稿，并从额外目标行提交第 4 个 token。开放任务首轮也查到了历史延续，但提交的第一个目标 token 是 4，历史草稿在第一处拒绝，之后的尾部包含新 token 而无可用匹配。首轮预先评分 4 行，后面各 1 行，所以共有 15 行。表里的 3 枚草稿有 1 枚进入接受判断，另 2 枚位于已拒绝分支之后。把 (0/3) 与每到达位置的接受比区分开。

设备上一轮批量评分的成本取决于实际 batch、上下文、后端和缓存，相同的行数也可能对应不同耗时。若要判断提速，按 [单卡实验](gpu-lab.md) 保存设备配置、计数与耗时，再做同负载对照。

## 3. 确定查找如何接入随机目标

报告 `one_hot_rejection` 固定提议 A，目标为 $p=(1/2,3/8,1/8)$。草稿有效 $q=(1,0,0)$，A 的接受率为 0.5。拒绝后从 `[0,0.75,0.25]` 抽样。两条路径合并后仍是 $p$。本例有一条种子下接受 A 的轨迹，也有一条拒绝后抽到 C 的轨迹。频次匹配的票数只参与选草稿。 [10.1 残差推导](../01-drafting-verification-and-rejection-sampling/README.md)

## 实验验收

复算查询切片、左右并列、重叠窗口、历史边界以及本轮预算。保留一例命中后全部接受和一例命中后立即拒绝。分别说明什么量已经计数、什么量需要实机运行。
