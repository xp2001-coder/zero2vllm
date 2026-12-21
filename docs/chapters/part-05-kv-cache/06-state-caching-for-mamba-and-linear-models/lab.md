# 5.6 实验 · 拒绝最后一步，再输入同一个 9

[正文](README.md) · [实现](../../../../zero2vllm/reference/state_checkpoints.py) · [入口](../../../../scripts/experiments/lesson0506.py) · [测试](../../../../tests/reference/test_state_checkpoints.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0506
python -m unittest tests.reference.test_state_checkpoints -v
```

默认写入 `.local/runs/part-05-kv-cache/06/summary.json`。可用 `--output` 另存。

## 1. 先从冷路径建立答案

固定前缀 [1,2,3,4]，草稿 [5,6,7]。`--accepted` 表示从左起接受几项，默认 2。`--stride` 表示存完整快照的间隔，默认 4。`trajectory` 开头包含初始状态 0。先对照 0、1、5、15、37、83、177、367，再查 `target=6`、`restore_from=4`、`replay=[5,6]`。

`variants` 的 cold 仅消费接受后的输入。restored 从最近合法检查点重放。stale 保留全部草稿。missing_conv 在读取快照时丢掉上个输入。四者的 `next_memory` 依次为 369、369、750、353。应同时比较 `last` 和 `memory`，不能只核对下一步的单个值。

## 2. 验证三个边界

```bash
python -m scripts.experiments.lesson0506 --stride 2 --output .local/56-exact.json
python -m scripts.experiments.lesson0506 --accepted 0 --output .local/56-none.json
python -m scripts.experiments.lesson0506 --accepted 3 --stride 9 --output .local/56-all.json
```

第一份目标恰在快照，重放为空。missing_conv 的主状态也是 177，下一步却只有 363。第二份全部拒绝，回到 (4,37)，下一步为 87。第三份全部接受，stale 与 cold 相同，跨度超过序列长度，只能从初态重放 7 步，丢弃初态卷积不会产生差异。

步长小于 1、接受数超出 0 到 3 都退出 2。单测扫描多种跨度与全部接受数，另用含负值的输入检查恢复点永不落在目标之后。

## 3. 验收

交付每组的目标长度、快照位置、重放输入、两项状态和下一步输出。若当前值正常而续算不同，先查卷积历史，再查是否把已拒绝的记录一并提交。真实设备需固定 dtype、检查点模式、草稿数和批次重排，逐步比较冷路径与恢复路径的 logits、误差与状态写入量。A100、C500 的模型及内核组合均待核实。
