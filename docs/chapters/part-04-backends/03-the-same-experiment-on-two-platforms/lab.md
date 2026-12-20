# 4.3 实验 · 给一对跨平台结果签字前

[正文](README.md) · [代码](../../../../zero2vllm/reference/baseline_comparison.py) · [实验入口](../../../../scripts/experiments/lesson0403.py) · [测试](../../../../tests/reference/test_baseline_comparison.py) · [参考结果](results/cpu-summary.json)

## CPU 反例

```bash
python -m scripts.experiments.lesson0403
python -m scripts.experiments.lesson0403 --atol 0 --output .local/exact-zero.json
python -m unittest tests.reference.test_baseline_comparison -v
```

在 `.local/runs/part-04-backends/03-the-same-experiment-on-two-platforms/summary.json` 里检查 `cases` 的六行。`aligned` 是唯一有两个速率的行。`weight` 和 `dtype` 记录阻断字段。`prompt` 首个差异为 2，`output` 为 1，`failed` 记录 timeout。第二个命令把 `outside` 从空列表变成 `[0]`，两个 argmax 仍分别为 2 和 1。

## 验证脚本不会误收计划

```bash
python -m scripts.experiments.lesson0401 --output .local/plan-a.json
python -m scripts.experiments.lesson0402 --output .local/plan-c.json
python -m scripts.experiments.lesson0403 --cuda .local/plan-a.json --maca .local/plan-c.json --output .local/plan-review.json
```

查看 `records.blockers`，应能找到两处 `wrong_target_or_plan`。命令生成了有效的审核报告，因此可以正常退出。验收时检查报告里的 `alignment`，不要只读进程退出码。单独给一边路径、负容限、把输出指向输入文件，应在生成报告前报错。

## 可选，审核真实报告

先按 [4.1](../01-the-cuda-path-and-a100-baseline/lab.md) 和 [4.2](../02-the-maca-path-and-c500-baseline/lab.md) 取得同组负载的原始结果。把四份 JSON 放进同一复核目录，保留原始日志和模型文件清单。路径、机器名等信息对外分享前需要脱敏。

```bash
python -m scripts.experiments.lesson0403 --cuda .local/a100-offline.json --maca .local/c500-offline.json --output .local/offline-review.json
python -m scripts.experiments.lesson0403 --cuda .local/a100-stream.json --maca .local/c500-stream.json --output .local/stream-review.json
```

每一对报告写下以下五项。

1. 两份分片摘要、tokenizer 与快照是否逐个核过。
2. 配置差异和实际硬件差异分两列。字段缺失时回到采集端补录。
3. 第一条失败请求，或首个不同 ID 的样本号与位置。两者都没有也要注明。
4. 合格组从总输出数和窗口手算速率，精确到三位小数。
5. 哪个结论还不能得出。例如缺真实算子轨迹时，不能断言某个 Attention 内核导致差异。
