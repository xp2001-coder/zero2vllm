# 12.6 实验 · 用 16 组消融找到最后一个等待点

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/moe_overlap.py) · [入口](../../../../scripts/experiments/lesson1206.py) · [默认输出](results/cpu-summary.json) · [单元测试](../../../../tests/reference/test_moe_overlap.py)

## 1. 先看一行，再还原这行的事件

在仓库根目录用 Python 3.11+ 执行，无需 GPU、vLLM 或第三方依赖。

```bash
python -m scripts.experiments.lesson1206
python -m unittest tests.reference.test_moe_overlap -v
```

结果默认保存在 `.local/runs/part-12-moe/06-overlap/summary.json`。四个开关依次是双微批、共享分支并行、节省启动开销、低精度路径。每次枚举全部 16 组，方便只更改一列做对照。以下摘出六行供复核。

```text
DBO shared_overlap fusion quant | ticks comm overlap
0 0 0 0 | 28 12 0
0 1 0 0 | 24 12 4
1 0 0 0 | 23 14 7
1 1 0 0 | 19 14 11
1 1 1 0 | 17 10 8
1 1 1 1 | 13 8 6
```

`ticks` 为第一个事件到两条分支均完成的跨度。`comm` 为通信流忙碌区间的长度。`overlap` 计算通信与任一计算流同时忙碌的时长，每一拍最多计一次。最后两行的重叠时间更短，整段却更快。减少工作量也会减少可重叠的时间，单独追求最大的重叠比例会选错方案。

`traces` 保留四种典型排程。打开 `both.events`，或直接运行以下 Python 片段。

```python
from zero2vllm.reference.moe_overlap import schedule

r = schedule(dbo=True, overlap=True)
for e in r["events"]:
    print(e["lane"], e["op"], e["batch"], e["start"], e["end"])
print(r["lane_end"])
```

`lane_end` 给出主流 16、辅助流 4、通信流 19。找到 G B，它需要等待 D B 在第 8 拍结束，且主流须在第 10 拍空闲，因此开始于 10。改变输入时如需绘图，将每个事件画成左闭右开区间，用最晚的结束时间画竖线。

## 2. 三个反例

```bash
python -m scripts.experiments.lesson1206 --split-tax 3 --output .local/split.json
python -m scripts.experiments.lesson1206 --quant-cost 5 --output .local/quant.json
python -m scripts.experiments.lesson1206 --shared-cost 11 --output .local/shared.json
```

| 参数 | 影响哪段 | 应比较的两行或两个时间 |
| --- | --- | --- |
| `--split-tax 3` | 仅拆分时每个 G 增加 3 拍，模拟小矩阵效率下降 | 1100 由 19 变成 25，比 0100 的 24 慢 1 拍 |
| `--quant-cost 5` | 每半批 Q 需要 5 拍，整批为 10 | 1111 变成 20，比 1110 的 17 慢 3 拍 |
| `--shared-cost 11` | 每半批 S 变成 11 拍 | 1100 的通信结束于 19，辅助流结束于 22，最终等待者改变 |

`--split-tax`、`--quant-cost`、`--shared-cost` 都必须是非负整数。尝试 `--split-tax -1`，应在写入前被拒绝。零成本允许某一项从事件表消失。

## 3. 独立验证重叠时长

实现复用 [12.3 的区间并集](../../../../zero2vllm/reference/moe_kernel.py)。把所有主流与辅助流片段归为一类，把通信归为另一类。测试另外逐拍建立三个集合，检查同一条流上的事件互斥，计算 `len(comm & (main | aux))`，逐一核对 16 组数据。最后检查同一微批的 Q、D、G、C 次序。这样可以发现按事件逐对相加而重复计算的错误。

## 4. 把“可以拆分”和“拆了有利”分开

`decisions` 只演示固定版本 V2 路径的一部分判断，与 `cases` 独立。传入的 `graph_size` 表示一个已经匹配的 FULL 图候选。没有传就走 eager 示例。这里模拟默认门槛，既不探测本机设备也不验证实际安装的后端。

```python
from zero2vllm.reference.moe_overlap import decision

print(decision([64, 31]))
print(decision([64, 32], graph_size=64))
print(decision([64, 32], graph_size=80))
print(decision([512, 511], uniform_decode=False))
```

四种模式应依次为 `unsplit`、`full`、`eager`、`unsplit`。把最后一个 511 改成 512，阈值检查就能通过。若任何一个成员不同意，传 `eligible=False`。要核对真实部署，再读[源码导读](source-walk.md)中的模型、执行器与通信限制。

## 5. 实机复做时的记录表

先用同版本同模型确认可用配置。每次只切换一个有效因素，保持输入、到达过程、路由样本和测量窗口一致，预热与图捕获单列。先检查模型输出，若低精度路径改变 top-k，同时保留固定路由对照和重新选路后的质量结果。各进程分别采集自己的流事件，使用设备同步或显式事件依赖包住两条分支。不要直接相减不同主机上未经校准的绝对时间戳。

| 试验 | 实际后端及精度 | 有效行/补齐行 | 每位任务数 | 图模式与拆分 | 通信、计算及交集 | 层跨度与服务结果 |
| --- | --- | --- | --- | --- | --- | --- |
| 基准 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 单项变化 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

硬件不支持、插件缺失、执行器拒绝、运行中回退应分别记录。表内空项不填零。单卡记录到专家计算即可，跨进程重叠需要真实多卡环境。

## 图稿与数据

- [执行区间 SVG](assets/overlap.svg) · [PNG](assets/overlap.png)　取 `serial` 与 `both` 的事件区间，同一拍只计一次交集。
- [拆分条件 SVG](assets/gating.svg) · [PNG](assets/gating.png)　对照 `decisions` 中有效行数与候选图行数的边界。
