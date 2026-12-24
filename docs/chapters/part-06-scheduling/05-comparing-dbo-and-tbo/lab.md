# 6.5 实验 · 在阈值两侧重画微批次

[正文](README.md) · [命令入口](../../../../scripts/experiments/lesson0605.py) · [实现](../../../../zero2vllm/reference/microbatch_overlap.py) · [单测](../../../../tests/reference/test_microbatch_overlap.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，使用 Python 3.11+ 标准库。默认写入 `.local/runs/part-06-scheduling/05/summary.json`，可用 `--output` 指定独立文件。

```bash
python -m scripts.experiments.lesson0605
python -m unittest tests.reference.test_microbatch_overlap -v
```

## 1. 区分门槛和反事实时间线

默认两个 rank 分别是 64 和 48 个 token，假设都已允许 DBO。`gate` 报告门槛和对齐到原始最大计数的最少填充量，未加入图档位的额外填充。`counterfactuals` 总是构造两套时间线，便于在未达门槛时研究“假如切分”。`selected_time` 只在门槛通过时取双通道时间，否则取等量工作串行值。

```bash
python -m scripts.experiments.lesson0605 --tokens 64 --peer 31 --output .local/below.json
python -m scripts.experiments.lesson0605 --tokens 64 --peer 32 --output .local/equal.json
python -m scripts.experiments.lesson0605 --prefill --output .local/mixed.json
python -m scripts.experiments.lesson0605 --prefill --tokens 520 --peer 512 --output .local/prefill.json
```

判定依次为不通过、通过、不通过、通过。`--query` 调整统一查询宽度引起的最小门槛，仅用于检查阈值，脚本不校验真实请求边界，也没有把 token 数转换成硬件时长。

## 2. 用事件算两遍

按 `events` 给每个 batch 画 A、D、E、C。每个事件的开始时间取其前序工作完成时间与对应通道可用时间的较大者。检查同一通道没有自我重叠。默认最后一个 C 的结束为 21。

```python
from zero2vllm.reference.microbatch_overlap import sketch

r = sketch()
s = r["summary"]
print(r["intersections"])
assert sum(x["end"] - x["start"] for x in r["intersections"]) == 9
assert s["core_span"] == s["serial_work"] - s["intersection"] + s["both_idle"]
```

若用于真实多 stream 记录，要先分别合并同类重叠区间再求交。本实验每个通道本来就串行，直接两两相交不会重复计数。

## 3. 保持交集，翻转结论

```bash
python -m scripts.experiments.lesson0605 --overhead 10 --output .local/costly.json
python -m scripts.experiments.lesson0605 --comm 12 --expert 5 --output .local/slow-link.json
```

第一条保留 9 个单位交集，净节省变成 -1。第二条让通信本身变慢，查看最后一次 combine 的尾部暴露。`--comm`、`--expert`、`--tokens`、`--peer` 和 `--query` 必须为正整数，额外开销非负。`python -m scripts.experiments.lesson0605 --tokens 0` 退出码 2，零工作 rank 的 dummy 执行不在教学模型内。

## 4. 多卡验收

交一张两通道时间线及阈值边界表，附“有重叠却变慢”的反例。离线只验证合成依赖。

设备对照固定权重、DP/EP、路由分布、图模式、通信后端、预热和到达轨迹。先禁用重叠作基线，随后启用并核对有效阈值。逐 rank 保存有效数、填充数、微批次数、设备事件和接收等待。按同层同轮对齐，在每个 rank 上求交，再看最慢一侧。比较有效 token/s、TTFT、ITL 和输出正确性。若只能看到 CPU 线程切换，证据尚不足。
