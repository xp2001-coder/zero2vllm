# CPU 实验：扫描草稿长度与独立模型的额外成本

[本节正文](README.md) · [结果](results/README.md) · [单卡实验](gpu-lab.md)

这个实验用两个确定的提议器代替草稿模型。目标模型的 Greedy 输出固定为 24 个 token，拒绝后走 [10.1 验证器](../01-drafting-verification-and-rejection-sampling/README.md)的补偿路径。改变草稿产生错误的位置，观察还要花多少工作才能得到同一串输出。成本和显存来自显式输入，用 CPU 就能复算。

## 1. 运行

在仓库根目录执行。Python 3.11 及以上即可，无需下载模型。

```bash
python -m scripts.experiments.lesson1003 --output .local/runs/part-10-speculation/03-draft-model/summary.json
python -m unittest tests.reference.test_draft_budget -v
```

- **target-only** 每轮对当前前缀评分并提交 1 个 token，共 24 轮。
- **aligned** 从 0 开始编号，草稿在位置 `index % 5 == 4` 故意出错。
- **mismatched** 仅在 `index % 4 == 2` 提议正确 token。这里不同的是预测行为，仍使用同一个玩具 ID 空间。
- 两种 draft 各扫 `K=1,2,4,8`。提议长度受剩余输出限制，验证器在第一次不相同的位置提交目标 token。八组结果都逐 ID 等于 baseline。

打开 JSON 的 `variants`，查看同一 `profile` 下的 `counts`。`proposed` 计入已经生成的候选，`reached` 排除首次拒绝后未走到的候选，`accepted` 只计通过验证的草稿。`committed` 还包括有效的 correction 或 bonus。目标评分行数统计参考验证器实际构造的行。一次验证调用可以包含多行。

## 2. 先手算，再读分位置计数

以 aligned 的第一个 `K=8` 轮次为例。输出编号 0–3 的四个草稿通过，编号 4 处拒绝。该轮提交 5 个 token，编号 4 的 token 来自 target，已经生成的编号 5–7 的候选不再比较。下一轮从编号 5 开始，四个连续正确的位置再次出现。

看整个 aligned `K=8` 对照。第 1–4 个草稿位置每个都提交 5 次。第 5 个位置提议 4 次，验证走到了 4 次，接受 0 次。第 6–8 个位置都提议 4 次，验证走到的次数为 0，故 `accepted / reached` 未定义。这里把条件比例写成 0 会误导读者，以为这些位置已经被验证过。

| 轨迹 | K | 轮次 | 提议 | 验证到达 | 接受 | 目标评分行 | 估算总成本 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| target-only | 0 | 24 | 0 | 0 | 0 | 24 | 91.2 |
| aligned | 1 | 14 | 14 | 14 | 10 | 28 | 70.0 |
| aligned | 2 | 10 | 19 | 19 | 15 | 29 | 60.8 |
| aligned | 4 | 5 | 20 | 20 | 20 | 25 | 43.0 |
| aligned | 8 | 5 | 36 | 24 | 20 | 41 | 62.2 |
| mismatched | 1 | 18 | 18 | 18 | 6 | 36 | 90.0 |
| mismatched | 2 | 18 | 36 | 24 | 6 | 54 | 111.6 |
| mismatched | 4 | 18 | 69 | 24 | 6 | 87 | 151.2 |
| mismatched | 8 | 18 | 126 | 24 | 6 | 144 | 219.6 |

两种 profile 的 `K=8` 都做了很多额外草稿。aligned 已在 `K=4` 用 5 轮完成，继续增大只多花评分和提议费用。mismatched 的接受集中在特定输出位置。它从 `K=1` 到 `K=8` 始终要 18 轮，最大的 K 花了 baseline 约 2.4 倍的估算时间。

## 3. 改草稿成本，重新判断是否值得

默认每轮固定部分 3.0 ms，每提议一个草稿增加 0.4 ms，每构造一行目标评分增加 0.8 ms。这个模型给了所有评分行相同的增量成本，方便复算。真实算子有批次、形状、内存访问与融合的差异。这里的 43.0 ms 和 2.12 倍都只是输入成本参数下的结果。

把草稿单 token 成本改成 3.0 ms 再运行。

```bash
python -m scripts.experiments.lesson1003 --draft-token-ms 3.0 --output .local/runs/part-10-speculation/03-draft-model/slower-draft.json
```

aligned `K=4` 的目标轮数和接受数相同，总成本改成 $5\times3+20\times3+25\times0.8=95$ ms，超过 91.2 ms 的 target-only。这样可以区分**候选预测的准确性**和**产生候选的代价**。在 GPU 上，改换小模型、调时钟、并发压力及图执行都会改变这些成本，需要重新采样。

## 4. 算权重与 KV

用名义 8B 和 0.6B 参数、2 bytes/参数，理想权重分别是 16.0 GB、1.2 GB，这里 GB 是十进制。KV 账本按四个并发序列、每条 4,095 个已用位置、16 token 一页计算。baseline 没有投机预留，推测组用两边各预留 $K$ 的教学假设。模型实际参数量、缓存池大小及 lookahead 规则由实际配置和 profiler 单独记录。

| 配置 | 每序列按页取整的槽数 | 权重 + 四序列 KV payload bytes |
| --- | ---: | ---: |
| target-only | 4,096 | 18,415,919,104 |
| 双模型 K=1 | 4,096 | 21,494,967,296 |
| 双模型 K=2 / 4 / 8 | 4,112 | 21,511,744,512 |

复算 `K=2`。请求 4,097 个位置，下一页边界为 4,112。双模型合计每槽 $144+112=256$ KiB，四个请求跨页多用 $4\times16\times256=16{,}384$ KiB。即使它和 `K=8` 落在同一个页数档位，两者的验证行也可能不同。

验收时保留一个原始 JSON、一张对照表和三个判断。说明何处首次拒绝、哪种假设令收益反转，以及哪个设置跨过 KV 页边界。
