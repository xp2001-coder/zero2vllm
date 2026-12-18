# 10.9 CPU 实验 · 同一份草稿，最多值得花多少时间？

[本节正文](README.md) · [消融报告](results/README.md) · [实验入口](../../../../scripts/experiments/lesson1009.py) · [参考实现](../../../../zero2vllm/reference/speculative_gains.py) · [单元测试](../../../../tests/reference/test_speculative_gains.py)

假设同事给了你一段解码记录。两条请求一共交付 24 个 token，草稿提了 20 个，通过 17 个。目标单独跑时，每生成一个 token 要 10 ms。你能答应给起草阶段每个候选 8 ms 吗？

可以先算一个上界。即便一次验证只花一个普通目标步的时间，7 轮验证也要 70 ms。基线总共 240 ms，余下 170 ms，看起来够付 $20\times 8=160$ ms。问题在于，**所有额外开销加起来只剩 10 ms 的余量**。下面沿着逐轮记录，找出这 10 ms 到底够不够。

## 1. 先运行，再核对比较对象

在仓库根目录使用 Python 3.11 或更新版本，只需要标准库。

```bash
python -m scripts.experiments.lesson1009
python -m unittest tests.reference.test_speculative_gains -v
```

默认写到 `.local/runs/part-10-speculation/09-speculative-gains/summary.json`，可以和[已保存的 JSON](results/cpu-summary.json)对照。终端中，`R` 计轮数，`D` 计实际提出并送验的候选数，`A` 计接受的候选数。

```text
case           R   D   A  output   accept       ms  token/s  speedup
target_only   24   0   0      24        -   240.00   100.00    1.00x
fast_k1       12  12  12      24  100.00%   180.00   133.33    1.33x
fast_k3        7  20  17      24   85.00%   144.00   166.67    1.67x
slow_k3        7  20  17      24   85.00%   264.00    90.91    0.91x
```

脚本在 CPU 上实际计算每一轮的 Greedy ID 和接受数。表里的时间由一组**人为设定的串行成本**算出，范围从各自的锚点之后开始，到两条请求分别交付 12 个新 ID 为止。没有排队、Prefill、EOS、并发、设备计时或模型下载。改变 CPU 的主频不会改变表里的 token/s。

## 2. 还原一次纠正和一次全接受

沿用 [10.8 的目标函数](../08-speculation-caching-and-execution-combinations/lab.md)。给定完整可见历史 $x$，下一项为 $(\sum_i x_i+\operatorname{len}(x))\bmod 10$。两条请求只有前缀的第一个 ID 不同。先让目标逐项预测，第一项作为已给定的锚点，后续 12 项作为这一轮实验的标准答案。

| 请求 | 前缀 | 锚点 | 基线交付的 12 项 |
| --- | --- | ---: | --- |
| A | `3 2 3 4 3 1` | 2 | `5 1 3 7 5 1 3 7 5 1 3 7` |
| B | `1 2 3 4 3 1` | 0 | `1 3 7 5 1 3 7 5 1 3 7 5` |

为控制错误发生在哪一轮，实验把草稿写成查表数据。通常按已经交付的长度 `start` 取接下来的正确 ID。请求 B 有两行例外，`start=0` 时给出 `[1, 1, 0]`，`start=6` 时给出 `[7, 5, 0]`。每次只截取本轮允许的候选数。错误绑定在**轮首历史和轮内位置**上，第一项始终正确。这就解释了为什么 $K=1$ 能全部通过。这种构造只用于控制变量，无法估计真实草稿模型的命中率。

用 Python 单独看请求 B。

```python
from zero2vllm.reference.speculative_gains import replay

base = replay("B", k=0)
trial = replay("B", k=3)
assert trial["output_ids"] == base["output_ids"]
for r in trial["rounds"]:
    print(r["start"], r["draft_ids"], r["target_ids"], r["accepted"], r["output_ids"])
```

| 轮首已交付 | 草稿 ID | 目标各行预测 | 接受数 | 新交付 ID |
| ---: | --- | --- | ---: | --- |
| 0 | `1 1 0` | `1 3 5 6` | 1 | `1 3` |
| 2 | `7 5 1` | `7 5 1 3` | 3 | `7 5 1 3` |
| 6 | `7 5 0` | `7 5 1 2` | 2 | `7 5 1` |
| 9 | `3 7` | `3 7 5` | 2 | `3 7 5` |

第一轮的 `target_ids` 里有 4 项。目标读完锚点给出 1，读完候选 1 再给出 3，这时第二项候选 1 已经错了。后面的 5 和 6 都是沿错误历史得到的，全部舍弃。下一轮把 `[1, 3]` 追加到原历史上，目标预测又从 7 开始。第二轮三项全对，目标多给的 3 也能交付。

末轮只剩 3 个输出名额。脚本预留一个给目标纠正或追加，故实际提出 $d=\min(K,\text{剩余名额}-1)=2$ 项。留意两次接受数同为 2 的轮次。第三轮拒绝了第 3 项，第四轮根本没有提第 3 项。两个事件的成本不同。

## 3. 给第三个位置选分母

请求 A 的三轮都提 3 项、接受 3 项。加上刚才的 B，拿一张纸给每轮的每个位置做记号。

| 请求与轮次 | 第 1 项 | 第 2 项 | 第 3 项 |
| --- | --- | --- | --- |
| A 第 1、2、3 轮，各自 | 接受 | 接受 | 接受 |
| B 第 1 轮 | 接受 | 拒绝 | 前面已拒绝 |
| B 第 2 轮 | 接受 | 接受 | 接受 |
| B 第 3 轮 | 接受 | 接受 | 拒绝 |
| B 第 4 轮 | 接受 | 接受 | 未提出 |

对照 `cases.fast_k3.positions[2]`。同样是 4 次接受，可以回答三个问题。

| 问题 | 分母 | 结果 | JSON 字段 |
| --- | ---: | ---: | --- |
| 每轮有多大比例能靠第 3 项多交付一个 token？ | 全部 7 轮 | 4/7 | `accepted_per_round` |
| 花成本提了第 3 项后，有多少最终交付？ | 提出过 6 次 | 4/6 | `accepted_per_offered` |
| 前两项通过且确实有第 3 项时，第 3 项有多大比例通过？ | 有机会判定 5 次 | 4/5 | `accepted_per_reached` |

`reached` 指顺序验收能够走到那里。第一轮三个候选都已送验，只有前两个有机会决定最终输出。若要复原整段接受数，可以把三列的接受次数相加，得到 $7+6+4=17$。再加上 7 次目标纠正或追加，恰好交付 24 项。基线没有提出候选，接受率记为 `null`，终端显示 `-`。

## 4. 让两种实现给同一条轨迹计价

设每个候选的起草成本是 $c$ ms，有草稿时每轮验证花 $10+d$ ms，管理再花 2 ms。零候选的轮次只付 10 ms。默认两组 $K=3$ 直接共用 `traces.k3`，不需要把草稿再跑一遍。

```python
from zero2vllm.reference.speculative_gains import PREFIXES, price_case, replay

traces = {name: replay(name, 3) for name in PREFIXES}
for c in (2, 6.8, 8):
    case = price_case(traces, k=3, draft_ms=c)
    print(c, case["cost_ms"], case["total_ms"], case["speedup"])
```

7 轮验证花 $7\times10+20=90$ ms，管理花 $7\times2=14$ ms。开头估计时遗漏了 $20+14=34$ ms，超过了 10 ms 的余量。现在解出刚好打平基线的价格。

$$
90+14+20c=240,\qquad c=6.8\ \mathrm{ms}.
$$

把这个数传给命令行，会在四行默认对照下追加一行 `custom_k3`。`--draft-ms` 的单位是每个候选的毫秒数。这个小实验接受 0 到 1000 之间的数值，最多保留六位小数。

```bash
python -m scripts.experiments.lesson1009 --draft-ms 6.8 --output .local/runs/part-10-speculation/09-speculative-gains/break-even.json
```

打开 `cases.custom_k3.requests`。A 的用时为 $39+6+9\times6.8=106.2$ ms，B 为 $51+8+11\times6.8=133.8$ ms。各自的基线都是 120 ms。**整组刚好打平时，B 已经多等了 13.8 ms**。如果线上请求组成变了，固定的 6.8 就不再是这组负载的打平点。

## 5. 自己补一组 $K=2$

先猜一猜。若接受率介于 85% 和 100% 之间，用时一定也介于 144 ms 和 180 ms 之间吗？保留 $c=2$，在上面的 Python 例子中同时把 `replay` 和 `price_case` 的 `k` 改成 2。打印 `traces["B"]["rounds"][-1]`，再核对总时间。

<details>
<summary>展开核对尾轮和成本</summary>

B 的轮首已交付数依次为 0、2、5、8、11。最后一轮只剩一个名额，草稿为空，目标独自交付 5。A 有 4 轮，B 有 5 轮，总计 9 轮，其中 8 轮有草稿。实际提出 16 项、接受 15 项，接受率 93.75%。总费用为

$$
10+8\times(10+2)+8\times2+16\times2=154\ \mathrm{ms}.
$$

这次用时确实落在两者之间。若仍把末轮当成一次完整的双候选验证，结果就会算错。费用由轮数、实际宽度和各项单价共同决定，从接受率的排序推不出用时排序。

</details>

提交实验记录时，请附上逐请求输出校验、逐位置分母、各项成本和一个会使结论反转的设置。可以参照[本次消融报告](results/README.md)。做[单卡实验](gpu-lab.md)时，另行记录请求何时到达、首项何时返回、每次流式返回交付多少项以及最后一项何时完成。只有这些时间戳齐全，才能继续分析用户实际感受到的等待。
