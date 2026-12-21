# 5.2 实验 · 让多一个输入位置减少三行计算

[正文](README.md) · [实现](../../../../zero2vllm/reference/prefix_boundaries.py) · [入口](../../../../scripts/experiments/lesson0502.py) · [测试](../../../../tests/reference/test_prefix_boundaries.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0502
python -m unittest tests.reference.test_prefix_boundaries -v
```

默认写入 `.local/runs/part-05-kv-cache/02/summary.json`。可用 `--output` 另存。

## 1. 检查对照是否独立

默认 B=4，保留 4 个完成块。`cases` 各行都从空档案开始，先写入一条参考请求，再查询一次。普通参考 ID 为 1 到 10。`before/aligned/after/tail` 只保留前 3、4、5、9 个 ID，其余改成 0。`unrelated` 从头替换，`isolated` 则保留 9 个 ID，仅把域从 A 改成 B。

依次预言 `skipped` 为 0、4、4、8、0、0。再看 `same_full` 和 `same_plus_one`，`matched` 同为 8，`computed` 分别为 4 和 1。所有行检查 `output == cold_output`，且 `computed + skipped == length`。这是等权标量注意力的末行校验，不是模型 logits 实测。

## 2. 单独改变块大小和容量

```bash
python -m scripts.experiments.lesson0502 --block 1 --output .local/52-token.json
python -m scripts.experiments.lesson0502 --capacity 1 --output .local/52-tight.json
python -m scripts.experiments.lesson0502 --capacity 6 --output .local/52-roomy.json
```

第一份把整块重复的重算下限变成 1。注意此时教学输入长度也随 B 缩放，不能拿两份报告的执行位置数当固定负载的吞吐对照。

后两份看 `pressure`，它连续发参考、全 0、全 99、参考。默认容量 4，第三次插入后参考的两个块都被挤掉，最后 `skipped=0`。容量 6 时最后可跳过 8 个。容量 1 时每条请求仅保留最前一块，单独的 `tail` 行只能跳过 4。`evicted_prefix_lengths` 记被删键所覆盖的前缀长度，重复数值可能属于不同请求。

## 3. 验收与排错

课堂档案用完整 ID 元组表示前缀，容量只管完成后的档案，不限制在跑请求。小容量仍能接收长请求。`--block` 取 1 到 64，容量须为正，非法值退出 2。若热请求未命中，先检查是否错把独立的 cases 当作连续轨迹，再按域、首个不同 ID、整块、逐出顺序复核。

交付一份八行对照和一条压力轨迹。记录每行的候选、跳过、重算、节省对数、输出一致性。另列 A100 与 C500 待测表，加入真实引擎版本、启动配置、实际命中增量及请求计时窗口。
