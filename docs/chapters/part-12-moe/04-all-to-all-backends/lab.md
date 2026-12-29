# 12.4 CPU 实验 · 哪个方向还在等？

[正文](README.md) · [源码导读](source-walk.md) · [练习](exercises.md) · [参考实现](../../../../zero2vllm/reference/moe_transport.py) · [实验入口](../../../../scripts/experiments/lesson1204.py) · [结果样本](results/cpu-summary.json)

在仓库根目录用 Python 3.11 或更高版本运行。实验只用标准库，不需要下载模型。程序在单进程中模拟两个 rank，先检查四行标量结果，再依据假设的行宽与链路计算数据量和时间。没有调用通信库或计时器。

## 1. 先让两个 rank 算对同一行

```bash
python -m scripts.experiments.lesson1204
python -m unittest -v tests.reference.test_moe_transport
```

默认写入 `.local/runs/part-12-moe/04-all-to-all-backends/summary.json`。以下是默认输出。

```text
correct / wrong rows: [1.5, 3.0, 7.5, 6.0] [1.5, 9.75, 3.75, 3.0]
ag_rs dispatch rows: [2, 2] round trip B: 65536
per_expert dispatch rows: [1, 2] round trip B: 49152
per_rank dispatch rows: [1, 2] round trip B: 49152
low_startup synthetic round trip us: 6.0
high_rate synthetic round trip us: 16.5
```

按顺序查看 JSON 的 `one_batch`。`direct` 在单个循环里算加权和，作为数值对照。`partials` 的两行分别存两个 rank 对四个 token 的贡献，`reduce_scatter` 是逐位置求和后各自拿回的结果。`remote_packets` 记录实际要交给另一个逻辑 rank 的行，`by_destination` 把本地计算和远端返回的贡献加回原位置。代码要求这两条路径都和 `direct` 完全相同。本例的权重可精确表示，真实浮点归约应按 dtype 与误差来源选容差。

`wrong_compaction` 故意删掉部分和中的零再末尾补齐。请把它与 `direct` 逐位置相减，找到第一处偏差和对应来源。再看 `_trace` 中的 `packets`，它的键是 (行号, 目的 rank)，值是该行在该目的地的**全部**专家选择。代码中保留本地包参与计算，只有跨 rank 的包进入通信统计。

## 2. 把两个专家搬到同一边

```bash
python -m scripts.experiments.lesson1204 --placement round_robin --output .local/moe-round.json
python -m scripts.experiments.lesson1204 --split 1 --output .local/moe-split.json
python -m scripts.experiments.lesson1204 --split 0 --output .local/moe-empty.json
```

每条命令都从默认参数开始。`--split N` 表示前 N 行由 rank 0 提交，其余由 rank 1 提交。下表的每个数组依次表示 rank 0、rank 1 向对方派发的行数，不含回传。

| 变化 | AG / RS | 每个远端专家发一份 | 同一目的 rank 只发一份 | 后者往返字节 |
| --- | --- | --- | --- | ---: |
| 轮转放置 | [2,2] | [1,4] | [1,2] | 49152 |
| 第 1 行起归 rank 1 | [1,3] | [1,4] | [1,3] | 65536 |
| rank 0 不提交输入 | [0,4] | [0,5] | [0,4] | 65536 |

第一组的 `remote_packets` 中，第 2 行有两个专家和一个回传值 7.5。逐专家派发的往返量反而超过 AG/RS，达到 81920 B。第二组把第 1 行交给 rank 1 后，两个专家都在对面。第三组中，rank 0 没有本地输入，依然计算 E0、E1 的五项任务，回传四行。可在 `traffic.per_rank.combine_bytes` 看到 `[32768,0]`。真实实现可能对空批补行，见[双边 NVLink 实现](source-walk.md)。

## 3. 改变消息大小，再限制链路

```bash
python -m scripts.experiments.lesson1204 --copies 8 --output .local/moe-tie.json
python -m scripts.experiments.lesson1204 --copies 16 --output .local/moe-large.json
python -m scripts.experiments.lesson1204 --copies 16 --cap-kib-us 16 --output .local/moe-cap.json
```

`--copies` 表示在**同一次交换**里装入多少份相同的四行模式。`one_batch` 仍只存一份数值复演，`traffic` 中乘上份数。只给 `per_rank` 方案套用两组假设参数，分别读 `per_rank_model.low_startup` 和 `per_rank_model.high_rate` 的 `total_us`。

| 份数 | 单向速率上限（KiB/μs） | 每阶段最忙方向（KiB） | 低启动开销（μs） | 高带宽（μs） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 16 | 6 | 16.5 |
| 8 | 64 | 128 | 20 | 20 |
| 16 | 64 | 256 | 36 | 24 |
| 16 | 16 | 256 | 36 | 48 |

最后一行的 `effective_kib_us` 对两种方案都为 16。若你看到的设备流量远小于理论峰值，把峰值填进模型会低估用时。先在相同方向、并发通信组、消息大小和拓扑下测出可持续速率。还有启动、排队和同步时，单次小消息的字节数除以总延迟也不能当作持续速率。

## 4. 只压缩去程

```bash
python -m scripts.experiments.lesson1204 --dispatch int8 --output .local/moe-int8.json
python -m scripts.experiments.lesson1204 --dispatch int8 --hidden 129 --output .local/moe-tail.json
```

`--hidden` 决定预算中的列数，`--dispatch` 只影响去程行宽。默认两程均用 FP16 宽度。改成 INT8 后，每组最多 128 个数，每组一个 2 B 尺度，没有零点和额外补齐。查看 `row_bytes` 与 `traffic.per_rank`。

- H=4096 时，单行去程 4160 B、回程 8192 B。最忙方向依次发 8320 B 和 16384 B，低启动开销方案合计约 5.51 μs。
- H=129 时，有一组完整的 128 个数和一组尾数，单行去程为 129+4=133 B。往返共 1173 B。若结果少 6 B，检查是否对组数向下取整，遗漏了三行各自的最后一个尺度。

这些算式隔离了行宽变化。去程节省的时间还要支付量化与恢复的成本。上述两个例子既不校验 INT8 精度，也不代表任何后端接受 H=129。无效参数如 `--split 5` 或 `--copies 0` 应被拒绝，完整边界见[专项测试](../../../../tests/reference/test_moe_transport.py)。

## 5. 把实验带到多卡机

先固定模型与版本、路由输入、TP/DP/PCP、专家放置和每个 rank 的 token 数。挑选一组能同时运行的候选。若不同后端必须换专家内核或图模式，单独标记为组合实验。以下字段在有实际记录时再填写。

| 要保存的证据 | 具体做法 |
| --- | --- |
| 身份与拓扑 | 记录设备、运行时、依赖版本、机内互联、跨机网卡与 GPU 亲和性，保留请求后端、回退日志和实际管理器 |
| 正确性 | 固定路由先测一层，按原行号比较最大绝对误差。单测空来源、两个专家同目的地和不等长输入 |
| 收发 | 每个成员记录本地 token、远端任务、去重行数、实际张量与尺度字节。另列链路计数器，说明统计的方向、时间窗和共享者 |
| 计时 | 分别预热小批解码和大批预填充，记录样本数。对齐同一步各 rank 的派发、专家和汇总完成事件，异步路径包含等待接收的时间。先逐步取关键路径，再算分位数 |
| 服务结果 | 记录并发、输入输出长度、吞吐与 TTFT、TPOT 的分位数。通信事件有重叠时保留时间线，不能直接把各阶段分位数相加 |

本节未实测 GPU 或网络性能。若现阶段只有 CPU，请交付第 2、3 步的表格，解释最忙方向和专家负载为何可以分别变化。

## 图稿依据

- [派发与行序 SVG](assets/exchange.svg) · [PNG](assets/exchange.png)　根据默认 `one_batch.partials` 和 `remote_packets` 绘制，左图按全局行号对齐，右图只画跨卡派发。
- [交点 SVG](assets/crossover.svg) · [PNG](assets/crossover.png)　按第 3 步的前 3 组数据与正文模型绘制。横轴每 KiB 对应 2.5 个图形单位，纵轴每 μs 对应 8 个图形单位。
