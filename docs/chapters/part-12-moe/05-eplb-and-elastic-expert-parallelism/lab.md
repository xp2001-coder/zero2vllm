# 12.5 CPU 实验 · 交换专家，再交换 token 的行序

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/moe_balance.py) · [命令入口](../../../../scripts/experiments/lesson1205.py) · [默认结果](results/cpu-summary.json) · [测试](../../../../tests/reference/test_moe_balance.py)

在仓库根目录执行。只用 Python 3.11 或 3.12 标准库，一个进程模拟两个来源 rank。实验计算了逐条路由和标量输出。它没有启动 vLLM、测量 GPU 延时或调用集群控制接口。

## 1. 先看对照组

```bash
python -m scripts.experiments.lesson1205
python -m unittest tests.reference.test_moe_balance -v
```

默认结果保存到 `.local/runs/part-12-moe/05-eplb/summary.json`。不传 `--output` 时会覆盖上一次的默认记录。建议给下面的每组对照指定不同文件名。

```text
rank load: [5, 3] -> [4, 4]
stale weights correct: False
replicas, original / swapped: [4, 4] [3, 5]
exposed us: 400 first strict win if stable: 5
stay / move / saved us: 4000 3600 400
slot margins at 2 / 3 / 1 ranks: [2, 5, -1]
```

这里有三组相互独立的实验。`migration` 每个 rank 两槽，只换位置。`replicated` 和 `swapped` 每人三槽，只改行序。`capacity_only` 固定每人三槽，改变成员数量。不要把第一组的迁移代价套到第二组。

## 2. 用原始 token 顺序核对输出

打开默认 JSON，先把 `migration.initial.visits_token_expert_slot` 读成八张小票。每项依次记录原始 token 编号、逻辑专家、物理槽。对比 `migration.rearranged` 中的同名字段，只有 `[1,1,1]` 变成 `[1,1,3]`。E3 的权重也移动了，但本次没有 E3 的小票。由此不能仅凭路由记录反推一共搬了几份权重。

用一个不读取放置表的公式手算期望值。输入 $x_i=i+1$，专家 $F_e(x)=(e+1)x$。例如 t2 选 E2 和 E0，得到 $0.75\times9+0.25\times3=7.5$。四行的输出顺序必须始终为 t0 到 t3。以下 Python 片段可在仓库根目录进入交互解释器后执行。

```python
from scripts.experiments.lesson1205 import run_lab

r = run_lab()
m = r["migration"]
expected = [1.5, 3.0, 7.5, 6.0]
for row in (m["initial"], m["rearranged"], r["replicated"], r["swapped"]):
    assert sum(row["expert_load"]) == sum(row["slot_load"]) == sum(row["rank_load"]) == 8
    assert row["output"] == expected

bad = m["stale_weights"]
assert bad["rank_load"] == m["rearranged"]["rank_load"]
assert bad["output"] == [1.5, 5.0, 7.5, 6.0]
```

`stale_weights.correct` 必须为 false。程序刻意将新分发映射和旧权重组合。若你删除 t1，恰好不会访问 E1 和 E3，就测不到这类错误。这里所有权重均能用二进制浮点精确表示。真实 BF16 或量化 GEMM 还需设置误差容限，并核对权重配套的 scale、布局和量化分组。

## 3. 看同一张直方图为什么有两个结果

比较六槽实验里的两组输出。按 `visits_token_expert_slot` 的第一项还原 token 编号，找出 E2 的三张小票。

| 记录 | E2 服务的原始 token | 分配的槽，按左列顺序 | 六槽收到的行数 | 每卡总计 |
| --- | --- | --- | --- | --- |
| `replicated` | t0、t2、t3 | 2、2、3 | 2、0、2、1、1、2 | 4 / 4 |
| `swapped` | t0、t2、t3 | 3、2、3 | 2、0、1、2、1、2 | 3 / 5 |

在 `replay` 的循环上打断点。变动的是 `row`，它决定 `local` 和副本选择。`token` 仍用于取输入及写输出。如果误用全局 token 编号取代本地行号，换序后第二次实验会错误地继续得到 4 / 4。对照[源码中的行号来源](source-walk.md)。

## 4. 让方案从盈利变成亏损

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `--steps` | 8 | 切换后比较多少批，正整数 |
| `--drift-after` | 同 steps | 前几批沿用旧路由，范围 0 到 steps，余下批次改用新流量 |
| `--transfer-mib-ms` | 16 | 两方向合计的有效 MiB/ms，正整数 |
| `--hide-percent` | 80 | 传输开销被其他工作隐藏的百分比，0 到 100，不抵扣切换成本 |
| `--remote-us` | 0 | 每一对跨 rank 路由额外暴露的微秒数，非负整数。仅为敏感性分析 |

以上数值参数都取整数。传输时间按微秒向上取整，能隐藏的微秒数向下取整。切换开销固定 200 微秒。忽略填充、设备争用和统计成本。按下式算一步的代价，p 是 `--remote-us`，M 是跨 rank 路由对数。

$$
t=100\max(L_0,L_1)+pM\quad(\mu s)
$$

```bash
python -m scripts.experiments.lesson1205 --steps 4 --output .local/eplb-tie.json
python -m scripts.experiments.lesson1205 --steps 5 --output .local/eplb-win.json
python -m scripts.experiments.lesson1205 --hide-percent 0 --output .local/eplb-visible.json
python -m scripts.experiments.lesson1205 --drift-after 3 --output .local/eplb-drift.json
python -m scripts.experiments.lesson1205 --remote-us 100 --output .local/eplb-link.json
python -m scripts.experiments.lesson1205 --transfer-mib-ms 8 --output .local/eplb-slow.json
```

| 变动 | 保持原布局 / 微秒 | 迁移后含切换 / 微秒 | 净节省 / 微秒 | 若流量始终不变，首次严格获益的步数 |
| --- | ---: | ---: | ---: | ---: |
| 4 步 | 2,000 | 2,000 | 0 | 5 |
| 5 步 | 2,500 | 2,400 | 100 | 5 |
| 传输全部暴露 | 4,000 | 4,400 | −400 | 13 |
| 3 步后换流量 | 3,500 | 5,100 | −1,600 | 5 |
| 远程每对额外 100 微秒 | 6,400 | 6,800 | −400 | 不存在 |
| 有效吞吐减半 | 4,000 | 3,800 | 200 | 7 |

第四行的最后一列是反事实。`first_strict_win_if_stable` 假设最初的负载一直延续，不能拿它给已经变化的工作负载做保证。`drift_after=3` 将后续批次的 E1、E2、E3 分别改为 E2、E3、E1。逻辑调用次数变为 `[4,0,1,3]`，保留原布局与迁移后的最高负载分别为 4 和 7。两类批次分开累计，不在比较过程中重新选择方案。

第五行的 `first_strict_win_if_stable` 为 JSON 的 `null`。两种布局每步都要 800 微秒，迁移还额外多出 400 微秒。此时无论保持多少步，都收不回成本。

## 5. 试一个不合法的输入，再看一个合法但不可行的场景

```bash
python -m scripts.experiments.lesson1205 --steps 2 --drift-after 3
```

这条命令应以参数错误退出，因为要在两步内观测三步旧流量。已有结果不会被本次错误覆盖。再看默认输出的 `capacity_only`。一个 rank、三个槽是合法的算术输入，却放不下四位专家，所以 `fits=false`。即便 `fits=true`，仍要核对所有逻辑专家是否覆盖、正确权重能否加载及后端是否支持目标拓扑。

**交付记录**　保留两组净节省符号相反的 JSON，给出每一步最忙的 rank、远程对数和切换时间。若有真实多卡环境，可固定模型版本、权重精度、输入到达序列和并发，分别尝试不重排、只重排、带副本。按层记录物理槽负载和执行时间，另记迁移峰值显存、KV 可用空间、通信时间线、吞吐和 P99 ITL。只有拿到时间线后，才可以用实际暴露开销替换这里的假设。未验证的后端请单独标注。

## 图稿依据

- [权重交换 SVG](assets/remap.svg) · [PNG](assets/remap.png)　按 `migration.initial`、`migration.rearranged` 的物理槽和远程计数绘制。虚线表示两份参数改变位置。
- [迁移回本 SVG](assets/payback.svg) · [PNG](assets/payback.png)　上排按照默认合成时间比例绘制，下排每格代表切换后的一批。
