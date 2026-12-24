# 6.1 实验 · 让同一批客流走五种队列

[正文](README.md) · [命令入口](../../../../scripts/experiments/lesson0601.py) · [实现](../../../../zero2vllm/reference/batch_fairness.py) · [单测](../../../../tests/reference/test_batch_fairness.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，使用 Python 3.11+ 标准库。默认写入 `.local/runs/part-06-scheduling/01/summary.json`，可用 `--output` 指定独立文件。

```bash
python -m scripts.experiments.lesson0601
python -m unittest tests.reference.test_batch_fairness -v
```

本实验执行确定性事件重放。所有时间以轮为单位，不调用模型或测量设备。

## 1. 对齐同一时刻的事件

先看 `jobs` 中的到达、长度和优先级，再读 `runs.fcfs.timeline[4]`。上一轮 B 已出队，本轮刚到的 S2 也有资格竞争。`produce` 应含 A、C。切换到 `priority` 则为 A、S0。`timeline` 只写有服务的轮，分析自定义稀疏到达时以 `step` 为准。

对任一请求，从 `metrics.<ID>.ticks` 取首、末时刻，各减 arrival 得到 TTFT 和完成延迟。`waiting` 是累计排队轮数，含被抢占后的排队，不含重算。检查 interrupt 下 B 的首次产出与后续停顿为何可以同时出现。

## 2. 验证工作量

```python
from zero2vllm.reference.batch_fairness import run_lab

data = run_lab()
for policy, run in data["runs"].items():
    s = run["summary"]
    y = sum(len(m["ticks"]) for m in run["metrics"].values())
    assert y == 22
    assert 2 * s["elapsed"] == y + s["replay_steps"] + s["idle_slots"]
    print(policy, run["metrics"]["B"]["ticks"])
```

静态、连续 FCFS、priority 的空闲各为 8、0、2。interrupt 有 2 个重算位置，B 的输出轮次应严格递增。若重放也记成产出，上面的第一条断言会失败。

## 3. 增大优先级压力

```bash
python -m scripts.experiments.lesson0601 --slots 1 --burst 30 --output .local/burst30.json
python -m scripts.experiments.lesson0601 --slots 1 --burst 60 --output .local/burst60.json
python -m scripts.experiments.lesson0601 --slots 4 --long-length 18 --output .local/wide.json
```

30 条突发时，B 的 TTFT 在 FCFS、priority、aging 下分别为 10、40、13。第一条命令固定服务能力。第二条只增加 S 的数量，严格 priority 的 B 再多等 30 轮。第三条同时改变服务能力和任务大小，适合检查守恒，不能用于归因其中一个变量。

`--slots` 取 1 至 16，`--burst` 取 1 至 64，`--long-length` 取 2 至 128，仅改变 A。`python -m scripts.experiments.lesson0601 --slots 0` 应以状态码 2 退出。区间是为了控制轨迹大小。

## 4. 提交与复核

交一张每策略一行的表，附 S0、B、C 的时间戳证据和两种突发长度下的组内最坏值。至少解释一次相同吞吐下的延迟差异。

实机对照应先固定模型、精度、KV 容量、输出限制和到达序列。保持相同的开环发送时刻，切换调度策略前分别预热。记录实际输出长度、命中率、每步调度量、抢占、分组成功率与未完成数。客户端超时应单列。若所有请求都在首轮进入，优先级可能根本没有竞争机会。
