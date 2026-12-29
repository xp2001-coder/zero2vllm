# 12.3 CPU 实验 · 换布局、查精度、算时间

[正文](README.md) · [源码导读](source-walk.md) · [参考实现](../../../../zero2vllm/reference/moe_kernel.py) · [命令入口](../../../../scripts/experiments/lesson1203.py) · [默认结果](results/cpu-summary.json) · [单元测试](../../../../tests/reference/test_moe_kernel.py)

在仓库根目录使用 Python 3.11 或 3.12。数值部分由标准库计算两个小投影，时间部分读取独立的事件表。改变矩阵块大小不会改写时间表。程序没有启动 GPU，也没有安装 vLLM、下载权重或发起网络通信的步骤。

## 实验一，给四行输入排出两张任务表

```bash
python -m scripts.experiments.lesson1203
python -m unittest tests.reference.test_moe_kernel -v
```

默认写到 `.local/runs/part-12-moe/03-fused-moe/summary.json`。先核对终端前三行。

```text
routes per expert: [4, 1, 3, 0]
aligned IDs: [0, 2, 5, 6, 3, 8, 1, 4, 7, 8]
aligned / batched slots: 10 16
```

在 [`_layouts`](../../../../zero2vllm/reference/moe_kernel.py) 里，先遍历 `ROUTES` 把 p 放进专家对应的桶。`-len(ids) % block` 是当前桶还需要补的格数。B=2 时 E0 已经有 4 行，所以补 0，E1 有 1 行，所以补 1。E3 有 0 行，块对齐无需补位，定容方案仍预留四个位置。

把下面几行放进 Python 交互环境，独立检查每条路由的专家归属。

```python
from scripts.experiments.lesson1203 import run_lab

r = run_lab()
flat = [0, 2, 0, 1, 2, 0, 0, 2]
seen = []
for index, p in enumerate(r["aligned_ids"]):
    if p == r["sentinel"]:
        continue
    expert = r["block_experts"][index // r["block"]]
    assert expert == flat[p]
    seen.append(p)
assert sorted(seen) == list(range(len(flat)))
assert r["batched_ids"][2] == [1, 4, 7, 8]
```

只检查专家计数会漏掉错误。例如把 E0 的 p5 和 E2 的 p4 交换，两位专家的负载仍是 4、3，token 2 的输出却会改变。`flat[p]` 正好能发现这种交换。

## 实验二，每次只动一个参数

```bash
python -m scripts.experiments.lesson1203 --block 1 --output .local/moe-b1.json
python -m scripts.experiments.lesson1203 --block 4 --output .local/moe-b4.json
python -m scripts.experiments.lesson1203 --block 8 --output .local/moe-b8.json
python -m scripts.experiments.lesson1203 --capacity 8 --output .local/moe-c8.json
```

| B / C | 按块对齐后的总格数 | 定容总格数 | 有效路由数 | 相对同精度逐行参考的最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| 1 / 4 | 8 | 16 | 8 | 0 |
| 2 / 4 | 10 | 16 | 8 | 0 |
| 4 / 4 | 12 | 16 | 8 | 0 |
| 8 / 4 | 24 | 16 | 8 | 0 |
| 2 / 8 | 10 | 32 | 8 | 0 |

`--block` 和 `--capacity` 都接受 1 至 128 的整数。当前运行同时检查两种布局，定容值还必须装得下最繁忙的 E0。试一次预期失败的命令。

```bash
python -m scripts.experiments.lesson1203 --capacity 3
```

应报告 `capacity 3 < busiest expert load 4`，退出码为 2。这个检查刻意放在写入缓冲之前。实际系统可采用拆批或重新分配等策略，不能把超出的行静默截掉。表中 B=1 只是对齐下界，不代表真实硬件上的高效配置。

## 实验三，分开测量量化误差和重排误差

先看 `_direct`。它对每个 token 的两个槽位直接代入标量公式，计算时从未排序。`_grouped` 采用另一条路径，先按 p 找输入，用 `_project` 做两次矩阵投影，在每条路由上加权，最后按 p 写回并相加。两条实现共享原始路由和输入，计算次序与表达式相互独立。

| JSON 字段 | 对照方法 | 默认最大绝对误差 |
| --- | --- | ---: |
| `qdq_vs_original` | 同一标量公式，先后用原输入和逐行 INT8 反量化输入 | 0.03092957 |
| `aligned_vs_qdq` | 块对齐方案与同精度标量公式 | 0 |
| `batched_vs_qdq` | 定容方案与同精度标量公式 | 0 |
| `swapped_scales_vs_qdq` | 只互换第 1、2 行的 scale，保留原量化码 | 21.35480073 |
| `twice_weighted_vs_qdq` | 对每个分支输出重复乘一次路由权重 | 7.37670201 |

这里 QDQ 表示先量化、再反量化。JSON 中的输出和最大绝对误差保留八位小数，误差在展示舍入前求出。先核对 `int8[2] = [127,32]` 和 `scales[2] = 4/127`，再比较 `original[2]`、`qdq_direct[2]`、`aligned[2]`。如果后两者已经相等，继续调对齐参数不会消除第一份参考与第二份参考的差异。

## 实验四，把两类计时相加前，先看看是否重叠

打开结果里的 `events`。每条事件为 `[类别, 开始, 结束]`，按左闭右开区间计算，起止点取同一时钟下的非负整数，结束必须大于开始。默认数据对应[正文的时间线](assets/timeline.svg)。

| 类别 | 默认区间 | 对应工作 | 同类区间并集长度 |
| --- | --- | --- | ---: |
| `route` | [0,2) | 路由 | 2 |
| `comm` | [2,6)、[6,9)、[13,16)、[21,24) | A、B 两次派发与两次回传 | 13 |
| `gemm` | [6,10)、[11,13)、[13,17)、[18,20) | 两个分块各有两次投影 | 12 |
| `act` | [10,11)、[17,18) | 激活和逐元素乘 | 2 |
| `fused` | 无 | 无法再拆分的融合事件可放这里 | 0 |

`summarize` 把区间按起点排序，记住目前到达的最右端，只累计没有覆盖过的长度。先在每个类别内做一次，再把所有事件放在一起做一次。`category_sum − busy_union` 给出重复计时的量。本例为 6 拍。若同一拍同时覆盖三个类别，这一拍会多算两次，因此 `extra_counted` 不能一般化为「发生并发的拍数」。

时间窗从第一个事件开始，到最后一个事件结束。`gap` 是其中未被任何输入事件覆盖的时间。漏采的内核、主机等待或真实空闲都可能形成空档。没有其他证据时，只能说这段未被记录覆盖。

### 换成自己的事件

先用下面的命令生成一份新样本。假设派发、专家计算和回传合成一个不可拆分的调用，输入数据仍为构造值。

```bash
python -c "import json, pathlib; pathlib.Path('.local').mkdir(exist_ok=True); pathlib.Path('.local/moe-events.json').write_text(json.dumps([['route',10,12],['fused',13,31]]), encoding='utf-8')"
python -m scripts.experiments.lesson1203 --events .local/moe-events.json --output .local/moe-combined.json
```

`window` 是 21，`busy_union` 是 20，`gap` 是 1。`comm` 和 `gemm` 都为 0，只能说明事件表没有单独列出它们。不要再把那 18 个时间单位同时计入通信和计算。`--events` 只替换时间线，结果中的投影和精度数据仍来自同一个四行样本。

若要分析设备记录，先选同一层、同一进程、同一次前向的设备区间，所有流沿用同一个起点和时间单位。建议保留整数纳秒。只输入已核对过归属的事件，避免把包围子内核的主机区间也加进来。原始 profiler 文件须先整理成上述 JSON 数组。跨进程对照时每个 rank 分开记录，未经对时的时间戳不能直接拼接。

**验收记录**　至少交付两份不同 B 的结果、一份失败案例以及一张分类表。附上来源、单位、形状、每专家有效行数、是否有融合事件和时间窗边界。把模拟数据与真实观测分栏，不能据此给出 A100 或 C500 性能排名。

## 图稿依据

- [任务表 SVG](assets/layout.svg) · [PNG](assets/layout.png)　按 `aligned_ids` 和 `batched_ids` 排列，深蓝边框跟踪 p5，灰色 8 表示无效格。
- [时间线 SVG](assets/timeline.svg) · [PNG](assets/timeline.png)　按 `EVENTS` 绘制，横坐标每拍 35 个图形单位。黄色底标出重叠，灰色底标出空档。
