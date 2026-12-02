# 10.1 CPU 实验 · 核对分布与提交边界

[正文](README.md) · [逐段读源码](source-walk.md) · [练习与答案](exercises.md)

标准库 Python 3.11+ 即可运行。在课程仓库根目录执行。

```bash
python -m scripts.experiments.lesson1001
python -m unittest tests.reference.test_speculation -v
```

默认报告写入 `.local/runs/part-10-speculation/01-rejection-sampling/summary.json`。默认每组采样 10,000 次并使用种子 2026，也可用 `--trials`、`--seed` 和 `--output` 控制。 [公开参考结果](results/cpu-summary.json) · [实验脚本](../../../../scripts/experiments/lesson1001.py)

| 报告字段 | 能检查什么 |
| --- | --- |
| `one_token` | 接受质量、拒绝概率、归一化残差、正确和错误回退的输出分布 |
| `fixed_block` | 两个草稿的 $q$、三行目标 $p$、固定随机数与实际提交 |
| `boundary_laws` | 分布相同和支持集不相交时的结果 |
| `greedy` | 一次故意出错的提议如何恢复，以及与目标单独生成的完整 ID 序列 |
| `two_token_joint` | 逐序列的精确目标概率、经验频率与总变差 |

## 1. 复算概率质量

运行以下代码可直接看单步输出分布，无需采样试验。

```python
from zero2vllm.reference.speculation import one_token_law

p = (0.5, 0.375, 0.125)
q = (0.75, 0.25, 0.0)
print(one_token_law(p, q))
```

预期接受质量为 `[0.5, 0.25, 0.0]`，拒绝概率为 `0.25`，残差分布为 `[0.0, 0.5, 0.5]`。组合结果严格等于这组可以用二进制浮点表示的 $p$。把拒绝路径改成直接抽 $p$，组合变为 `[0.625, 0.34375, 0.03125]`。

## 2. 跟一次两 token 验证

词表顺序始终是 A、B、C，草稿 ID 是 `[0,1]`。所有行都以同一侧的真实或暂定前缀为条件。

| 行 | 前缀 | $p$ | $q$ |
| --- | --- | --- | --- |
| 第一位 | $h$ | `[1/2,3/8,1/8]` | `[3/4,1/4,0]` |
| 第二位 | $h,A$ | `[1/8,5/8,1/4]` | `[1/8,3/4,1/8]` |
| 额外位 | $h,A,B$ | `[0,1/4,3/4]` | — |

逐个消耗固定随机数。每个到达的候选位置先用一个 $u$ 作接受判断，第一次拒绝后再用一个随机数从补偿分布抽取。全接受且仍有预算时，从额外位抽取。

| 案例 | 随机数顺序 | 手算和预期提交 |
| --- | --- | --- |
| `first_rejection` | 0.9、0.8 | $0.9>2/3$，A 拒绝，补偿抽到 C。提交 `[2]` |
| `second_rejection` | 0.3、0.95、0.6 | A 接受，$0.95>5/6$，B 拒绝，第二行残差全在 C。提交 `[0,2]` |
| `all_accepted` | 0.3、0.75、0.8 | A、B 均接受，第三行抽到 C。提交 `[0,1,2]` |
| `accepted_eos` | 0.3、0.75 | B 接受且 B 是 EOS。提交 `[0,1]` |
| `fallback_eos` | 0.9、0.8 | A 拒绝，补偿 C 是 EOS。提交 `[2]` |
| `remaining_budget` | 0.3 | 仅余一个输出位置，A 接受后耗尽。提交 `[0]` |

`rejected_position` 从 0 开始。`unchecked_draft_tokens` 统计已提出但尚未走到判断的候选，它不包括已被拒绝的那个位置。`bonus_token_id` 和 `fallback_token_id` 分别反映两种额外提交的来源。路径表中的 EOS 作为模型 ID 保留。

试着只传两行 $p$，或在首个位置传入 C 作为草稿。前一种情况缺少用于 bonus 的一行，后一种情况下该候选不在对应 $q$ 的支持内。参考实现会提前报错。主循环会按剩余 token 数限制草稿长度；单轮接口的固定预算用例故意传入更长的候选，用来检查提交边界。 [CPU 参考实现](../../../../zero2vllm/reference/speculation.py)

## 3. 对比整个短序列

只看第一个 token 会漏掉前缀错位。考虑长度为 2 的输出。目标模型产生 `A,B` 的概率为

$$
p(A\mid h)\,p(B\mid h,A) = \tfrac12\cdot\tfrac58 = \tfrac5{16}.
$$

脚本对全部九个长度为 2 的序列计算精确基线，再分别运行目标单独采样与推测采样。总变差定义为

$$
\mathrm{TV}(\hat p,p)=\tfrac12\sum_{x_1,x_2}|\hat p(x_1,x_2)-p(x_1,x_2)|.
$$

默认固定种子下，两组相对精确目标分布的总变差分别约为 **0.00930** 和 **0.01135**。两者都是有限样本估计。用更多样本或不同种子观察统计波动。分布保持由正文的分解证明，数值对照用来检查代码实施是否与推导一致。

```bash
python -m scripts.experiments.lesson1001 --trials 30000 --seed 7 --output .local/runs/part-10-speculation/01-rejection-sampling/seed7.json
```

最后看 `greedy` 两个分支的 `new_token_ids`。它们使用相同的 argmax tie-break 和停止规则，应逐 token 一致。脚本 CPU 参考逐个构造因果前缀并计算这些分布。用它核对位置和提交语义，目标 GPU 验证算子、KV 管理与计时需要各自运行。

## 4. 验收产物

保留 JSON、单位置的手算表、一条有拒绝的轨迹，并写出两 token 分布如何构造。解释为何目标贪心和随机模式采用不同的验收方法。下一节将比较草稿来自重复上下文时，候选长度及确定提议的特点。 [10.2](../02-n-gram-and-suffix-methods/README.md)
