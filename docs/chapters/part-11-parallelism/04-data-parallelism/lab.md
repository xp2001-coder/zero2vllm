# 11.4 CPU 实验 · 把八条请求放进不同的队列

[本节正文](README.md) · [模拟实现](../../../../zero2vllm/reference/data_parallel.py) · [运行入口](../../../../scripts/experiments/lesson1104.py) · [默认结果](results/cpu-summary.json) · [测试](../../../../tests/reference/test_data_parallel.py)

用同一批请求做三次对照。先固定副本数，改变选择规则。接着改变到达间隔。最后保持请求和规则不变，只限制每次能选的副本。每一步先预测哪条请求要等，再打开 JSON 对照。

## 1. 输入和输出

在仓库根目录运行，Python 3.11 或更高版本即可。样本用 Python 3.12.10 生成，仅使用标准库。脚本在单个进程里模拟逻辑时间，不使用模型、网络或设备计时。

```bash
python -m scripts.experiments.lesson1104
```

默认结果写到 `.local/runs/part-11-parallelism/04-data-parallelism/summary.json`。使用相同文件名会更新该文件。终端输出应包含以下各行。

```text
round_robin busy [32, 8] span 32 mean_wait 7.5 p95_wait 24 req/tick 0.25
least_requests busy [32, 8] span 32 mean_wait 7.5 p95_wait 24 req/tick 0.25
least_work busy [20, 20] span 20 mean_wait 7.5 p95_wait 18 req/tick 0.4
Global least_work (DP, span): [(1, 40), (2, 20), (4, 12), (8, 8)]
Fixed scores: [4.25, 4.0]
```

| 参数 | 默认 | 改了什么 |
| --- | --- | --- |
| `--service` | `8 2 8 2 8 2 8 2` | 各请求独占副本的正整数拍数，按到达顺序给出。请求 0 到 7 对应正文 A 到 H |
| `--gap` | 0 | 相邻两次到达相隔的非负整数拍数。第 $i$ 条于 $i\times\text{gap}$ 到达，编号从 0 开始 |
| `--dp` | 2 | `policies` 部分的总副本数。教学报告限制为 1 至 256 |
| `--local-size` | 等于 `--dp` | 每个节点可供选择的副本数，各节点等大。上游在节点间轮询 |
| `--output` | 见上文 | 可指定独立结果文件，脚本创建所需的父目录 |

报告的 `policies` 给出当前配置下的三次运行。`global_least_work` 使用同一批请求和到达间隔，始终让全部副本参与选择，分别扫过 1、2、4、8 个副本。`fixed_snapshot` 始终复算[源码导读](source-walk.md)的两个静态分数，与排队实验独立。`checks` 检查服务工作量、请求编号、候选范围和总用时下界。

## 2. 逐行核对请求 C

从 `policies.least_work.trace` 找出第三行。

```json
{
  "request": 2,
  "arrival": 0,
  "rank": 1,
  "inflight_before": 1,
  "start": 2,
  "finish": 10,
  "wait": 2
}
```

第 0 拍，副本 1 已接收 B，还要忙 2 拍。此时 C 加入，`inflight_before` 记录的是选中副本接到 C **之前**尚未完成的请求数，包括正在执行的 B。C 等到第 2 拍开工，连续服务 8 拍后在第 10 拍完成。它的总停留时间是 10 拍，排队时间只有 2 拍。这里没有记录第一个输出 token 的时刻，不能据此求出 TTFT。

三种策略都把当前节点的候选列表轮转，第一次从本地 0 开始，第二次从本地 1 开始，依次循环。比较分数时，同分保留先看到的副本。

- `round_robin` 直接选当前列表的第一项。
- `least_requests` 比较未完成请求数。每次分配前，先移除完成时刻小于或等于当前到达时刻的请求。
- `least_work` 比较最早可开工时刻。理想化地知道已分配请求的准确剩余时间，不用尚未到达的请求，也不根据当前新请求的长度预排后续顺序。

默认八条同时到达，分派期间没有任何请求完成。所以轮询和比较未完成请求数得到完全相同的记录。下面改变这一点。

**图稿说明。** [正文时间线](assets/replica-timeline.svg)按[默认记录](results/cpu-summary.json)中的 `round_robin` 和 `least_work` 两份 `trace` 手绘。每个色块画在其 `rank` 行，横向区间为 `[start, finish)`，每拍 26 个 SVG 坐标单位。轮询时第二行的空白长 $32-8=24$ 拍，换策略后全批提前 $32-20=12$ 拍结束。

## 3. 拉开到达间隔

```bash
python -m scripts.experiments.lesson1104 --gap 2 --output .local/runs/part-11-parallelism/04-data-parallelism/gap2.json
python -m scripts.experiments.lesson1104 --gap 8 --output .local/runs/part-11-parallelism/04-data-parallelism/gap8.json
```

间隔 2 拍时，B 在第 2 拍到达，第 4 拍结束。C 恰好也在第 4 拍到达，副本 1 的未完成数已经归零。按未完成数选，C 立即开工。轮询仍把 C 交给副本 0，那里 A 要到第 8 拍才结束。

| 间隔 2 拍 | 各副本忙碌拍数 | 全批用时 | 平均等待 | P95 等待 | 请求/拍 |
| --- | --- | ---: | ---: | ---: | ---: |
| 轮询 | 32、8 | 32 | 3.00 | 12 | 0.2500 |
| 按未完成数 | 18、22 | 24 | 2.75 | 8 | 0.3333 |
| 按剩余工作量 | 20、20 | 22 | 1.50 | 4 | 0.3636 |

最后一行两边忙时都是 20，第二个副本在第 2 拍才开始工作，故全批用时是 22。`busy_fraction` 以两边总忙时除以总可用时间，得到 $40/(2\times22)\approx90.9\%$。这是逻辑服务器忙碌比例，不能解释为 GPU 利用率。

等待时间的 P95 使用升序排列后从 1 开始的第 $\lceil0.95N\rceil$ 项。这里 $N=8$，恰好是最大等待。小样本适合手算，不能据此推断线上长尾分布。

间隔拉到 8 拍，最后一条在第 56 拍到达，服务 2 拍。即使一个副本也无需排队，所有扩容方案都花 58 拍。把这里的 $8/58$ 当成服务器满载能力，会把客户端发得慢误判成服务器处理得慢。

## 4. 四个副本，谁有资格接 C

```bash
python -m scripts.experiments.lesson1104 --dp 4 --output .local/runs/part-11-parallelism/04-data-parallelism/global.json
python -m scripts.experiments.lesson1104 --dp 4 --local-size 2 --output .local/runs/part-11-parallelism/04-data-parallelism/two-nodes.json
```

只对比 `policies.least_work`。全局选择时 C 能去空闲的 2。限制为两台各两个副本，上游把 C 送到甲机，它只能在 0、1 中选，于是去 1。继续把 D 至 H 排完。

| 可选范围 | 各副本忙碌拍数 | 全批用时 | 相对单副本加速比 | 扩展效率 |
| --- | --- | ---: | ---: | ---: |
| 全局 | 10、10、8、12 | 12 | $40/12\approx3.33$ | 83.3% |
| 上游轮询节点，节点内选择 | 16、16、4、4 | 16 | $40/16=2.5$ | 62.5% |

如果上游能识别长短请求，结果可能改变。这两次只比较给定上游轮询条件的影响。`--local-size` 描述教学模型中可见的候选范围，不会启动 vLLM 的混合部署。

## 5. 反例、失败检查和验收

```bash
python -m scripts.experiments.lesson1104 --service 2 1 1 2 --output .local/runs/part-11-parallelism/04-data-parallelism/counterexample.json
python -m unittest tests.reference.test_data_parallel -v
```

先试着解释为什么第一条命令中轮询用 3 拍，按剩余工作量却要 4 拍。第二条会检查逐条时间关系、节点范围、恰好同时完成与到达、快照评分，以及默认报告能否逐字段重现。[参考答案](exercises.md)给出手算过程。

再故意运行一条非法配置。命令应返回非零状态并提示 `local_size must divide dp`。这里要求节点等大是模拟器的简化。

```bash
python -m scripts.experiments.lesson1104 --dp 3 --local-size 2
```

验收时保留每组输入及对应 JSON，选出一条去向改变的请求，列出两次的候选范围、开始和结束时刻。再报告整批等待、吞吐和基于相同到达间隔的单副本加速比。最后写清楚连续批处理、缓存命中、取消和 MoE 同步分别会改变模型中的哪一项假设。本实验没有测试多卡设备，也无法预测 CUDA 或 MACA 的吞吐。
