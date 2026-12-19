# 11.9 CPU 实验 · 从设备表复算通信范围和容量预算

[正文](README.md) · [源码导读](source-walk.md) · [练习](exercises.md) · [参考实现](../../../../zero2vllm/reference/parallel_topology.py) · [实验入口](../../../../scripts/experiments/lesson1109.py) · [默认 JSON](results/cpu-summary.json) · [单元测试](../../../../tests/reference/test_parallel_topology.py)

在仓库根目录使用 Python 3.11 或 3.12。默认结果由 Python 3.12.10 生成。程序使用标准库，单进程枚举 rank 和整数预算，不读取真实设备、模型或网络。两份报告共享八卡机的假设，各自从节点 0 开始编号。

## 1. 先复现，再改输入

```bash
python -m scripts.experiments.lesson1109
python -m unittest tests.reference.test_parallel_topology -v
```

默认写入 `.local/runs/part-11-parallelism/09-topology/summary.json`。用 `--output` 可换文件。下面是默认终端输出，`cross-node groups` 按整组计数。

```text
MoE workers: 16 probe: 5 {'dp': [5, 13], 'pp': [1, 5], 'pcp': [5, 7], 'tp': [4, 5], 'dcp': [5, 7], 'ep': [4, 5, 6, 7, 12, 13, 14, 15]}
packed cross-node groups: {'dp': 8, 'pp': 0, 'pcp': 0, 'tp': 0, 'dcp': 0, 'ep': 2}
striped cross-node groups: {'dp': 0, 'pp': 0, 'pcp': 0, 'tp': 8, 'dcp': 0, 'ep': 2}
GQA P/D instances: 1 3 cards: 14 node lower bound: 2 dedicated nodes: 3
MiB/rank P,D: 20480 22528 shared MiB/s: 4915.2
P/D: candidate
```

先保留第一次输出，后续命令分别写入独立文件。

| 参数 | 默认值 | 作用范围 |
| --- | --- | --- |
| `--dp --pp --pcp --tp --dcp` | 各 2 | `grid` 的五个度数。DCP 沿已有坐标取组 |
| `--probe-rank` | 5 | `grid` 中要展开查看的全局 rank，从 0 开始 |
| `--request-rate --headroom-percent` | 8、20 | `pd` 的原始目标 req/s、额外余量百分比 |
| `--q-p --q-d` | 10、4 | 每个 P、D 实例的假设请求容量，单位 req/s |
| `--available-nodes` | 3 | 供 P/D 使用的八卡机数，整机按角色隔离 |
| `--d-active` | 32 | 每个 D 实例预留的满长请求数 |
| `--limit-mib --link-mib-s` | 24576、6144 | 单卡显存上限 MiB 与共享单向有效带宽 MiB/s |

所有参数值都用整数，余量允许为 0。为使报告可读，网格最多 256 个 rank，P、D 两边各最多 256 个实例。修改 `--tp` 只会改变第一题。第二题固定 P 的 TP=2、D 的 TP=4 和头分配方式，避免把同一个实测速率套给不同的并行配置。

## 2. 不看汇总，自己数一遍跨机组

在 Python 解释器运行以下代码。组成员来自 [11.1 的 RankGrid](../../../../zero2vllm/reference/parallel_groups.py)。把每个 rank 的 TP 名单转成元组，用集合去重。然后去设备表中查所有伙伴的节点号。

```python
from scripts.experiments.lesson1109 import run_lab
from zero2vllm.reference.parallel_groups import RankGrid

report = run_lab()
grid = report["grid"]
ranks = RankGrid(**grid["degrees"])
groups = {tuple(ranks.groups(r)["tp"]) for r in range(ranks.total)}
assert len(groups) == 8
for name in ("packed", "striped"):
    rows = grid[name]["workers"]
    print(name, rows[5])
    remote = [g for g in sorted(groups) if len({rows[r]["node"] for r in g}) > 1]
    print(remote)
    assert len(remote) == grid[name]["groups_by_span"]["tp"]["cross_node"]
```

连续放置输出空列表，轮流放置输出 `[(0,1), (2,3), …, (14,15)]`。把两处 `"tp"` 都换成 `"ep"`，两次都应得到两个跨机组。如果直接对每个成员的跨机标志求和，EP 的结果会变成 16。

`groups_by_span` 的四类互斥。单成员为 `singleton`。多成员先看是否跨机 `cross_node`，再看是否同机跨域 `cross_domain`，余下为同一高速域 `one_domain`。域号是节点内编号，不能把节点 0 的域 0 和节点 1 的域 0 视为同一块互连。

### 只改 DCP，检查成员复用

```bash
python -m scripts.experiments.lesson1109 --dcp 4 --output .local/runs/topology/full.json
python -m scripts.experiments.lesson1109 --pcp 1 --tp 4 --dcp 2 --output .local/runs/topology/tp.json
```

第一条命令把 rank 5 的 DCP 组改成 `[4,5,6,7]`。第二条将 PCP 缩成 1，TP 扩成 4，DCP 组变成 `[4,5]`。两次都保留 16 个 worker。若想试单卡，把五个度数全部置 1，并传 `--probe-rank 0`。保留默认 rank 5 会越界。

## 3. 从实例分配表反查第 14 张卡

在默认报告里找 `pd.d.placements[2]`。D2 在节点 2 的 `gpu_by_tp_rank` 是 `[0,1,2,3]`。第 3 号本地 TP 成员拿到该节点的卡 3。D0 的同号成员也拿卡 3，但节点号为 1，两人没有冲突。逐槽位判重需要 `(node, gpu)` 一对数，逐进程查日志还要带角色和实例号。

```python
from scripts.experiments.lesson1109 import run_lab

b = run_lab()["pd"]
slots = {}
for role in ("p", "d"):
    for instance in b[role]["placements"]:
        for rank, gpu in enumerate(instance["gpu_by_tp_rank"]):
            key = instance["node"], gpu
            assert key not in slots
            slots[key] = role, instance["instance"], rank
assert len(slots) == b["cards"] == 14
assert slots[2, 3] == ("d", 2, 3)
assert {n for n, gpu in slots} == {0, 1, 2}
```

再用 `pd.one_handoff` 检查所有头号 0—7 恰好出现一次。每个 D rank 收两个头，每个 P rank 发四个头。四条记录只描述**一条请求**。这里没有给三个 D 实例各发一份，也没有把接收端计数再次加进单向载荷。

## 4. 找到刚好过线的那一个值

```bash
python -m scripts.experiments.lesson1109 --d-active 40 --output .local/runs/topology/edge.json
python -m scripts.experiments.lesson1109 --available-nodes 2 --d-active 41 --link-mib-s 4096 --output .local/runs/topology/blocked.json
python -m scripts.experiments.lesson1109 --request-rate 10 --headroom-percent 0 --q-d 5 --link-mib-s 5120 --output .local/runs/topology/saturated.json
```

| 结果 | 先看哪个数 | 如何判断 |
| --- | --- | --- |
| `edge` | D 每卡 24576 MiB | 等于题设预算，`candidate`。实机仍需核对分配峰值 |
| `blocked` | 需 3 台，D 每卡 24832 MiB，需 4915.2 MiB/s | `issues` 同时列出节点、D 显存和共享链路三项 |
| `saturated` | 10 req/s × 512 MiB 正好 5120 MiB/s | P、D 各需要 1、2 个实例。链路满载无排队余量，按本题严格小于的准入规则被挡下 |

`blocked` 时 `placements` 仍保留所需布局，让你能看出缺的是哪一台。返回码为 0 表示分析已完成，自动处理时请读 `pd.screen` 和 `pd.issues`。`candidate` 只表示满足这几条静态不等式。实验不模拟网络并发、块池分配、实际路由或端到端延迟。

**输入错误另算。** 运行 `python -m scripts.experiments.lesson1109 --dcp 3`，应看到 `with PCP>1, DCP must be 1, PCP or TP*PCP`。再试 `--q-d 0`，应看到 `q_d must be an integer >= 1`。非法输入由命令行解析器报错并返回 2，原输出文件保持不变，不要把旧报告当成新结果。

## 5. 图稿说明与验收记录

两幅图均为本节原创，数据来自[默认结果](results/cpu-summary.json)。

- 图 1 [SVG](assets/rank-placement.svg) · [PNG](assets/rank-placement.png)。按 `grid.packed.workers` 和 `grid.striped.workers` 的节点号排成两行，再按卡号排序。每四格画一个域，突出 `probe_groups.tp` 的成员 4、5。
- 图 2 [SVG](assets/pd-budget.svg) · [PNG](assets/pd-budget.png)。按 `pd.p.placements`、`pd.d.placements` 逐台填槽。用 `3 × 8 − 14 = 10` 复核留空格数。

提交时保留命令、默认报告、一份被拒方案与一份修正方案。写明修正改变了哪个假设。例如把整机隔离改为混部需要重新测量实例能力。若只把 `--available-nodes` 改为 3，第二条命令中的另两项冲突仍在。
