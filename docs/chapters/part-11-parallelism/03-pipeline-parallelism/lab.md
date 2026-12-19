# 11.3 CPU 实验 · 用两段等待时间还原整个流水线

[本节正文](README.md) · [命令行入口](../../../../scripts/experiments/lesson1103.py) · [模拟器](../../../../zero2vllm/reference/pipeline_parallel.py) · [公开样本](results/cpu-summary.json) · [单元测试](../../../../tests/reference/test_pipeline_parallel.py)

全部命令在仓库根目录运行，使用 Python 3.11 或更高版本的标准库。公开样本由 Windows 上的 Python 3.12.10 生成。每个数字都是确定性事件模拟的结果。程序不计 CPU 墙钟时间，不加载权重，不启动分布式进程。

## 1. 先抄下第 16 拍的现场

```bash
python -m scripts.experiments.lesson1103
```

默认报告写到 `.local/runs/part-11-parallelism/03-pipeline/summary.json`。末行打印路径。重复运行会更新同一文件，后面的对照实验各用一个不同文件名。

```text
default layers [4, 4, 4] ticks [6, 4, 8]
  PP 0 [0,6) [6,12) [12,18) [18,24)
  PP 1 [6,10) [12,16) [18,22) [24,28)
  PP 2 [10,18) [18,26) [26,34) [34,42)
  done [18, 26, 34, 42] span 42 idle 42.86%
balanced layers [4, 6, 2] ticks [6, 6, 6]
  PP 0 [0,6) [6,12) [12,18) [18,24)
  PP 1 [6,12) [12,18) [18,24) [24,30)
  PP 2 [12,18) [18,24) [24,30) [30,36)
  done [18, 24, 30, 36] span 36 idle 33.33%
```

每一行 PP 后面四个左闭右开区间依次对应 A、B、C、D。第一组第 16 拍，首段正在算 C，中段刚结束 B，末段还在算 A。接下来两拍发生了两件事。

- 中段等 C，资源空了 2 拍。
- B 等末段，结果滞留了 2 拍。

它们恰好同时发生。算设备空闲时只记第一笔，算 B 的排队时记第二笔。读 [JSON 样本](results/cpu-summary.json)里的 `plans.default.timeline`，第一个下标选阶段，第二个下标选微批。可以在 Python 里换个下标检查 D。

```python
from scripts.experiments.lesson1103 import run_lab

rows = run_lab()["plans"]["default"]["timeline"]
for j in range(1, 4):
    start = rows[2][j][0]
    ready = rows[1][j][1]
    free = rows[2][j-1][1]
    print(j, "activation waits", start - ready, "stage waits", start - free)
```

B、C、D 进入末段前分别等 2、4、6 拍，末段在它们之间一次都没停。注意这是从末段处理完 A 后开始算的，最初等待 A 的 10 拍要另算。首尾气泡和阶段间的空档都已计入 `idle_by_stage`。

## 2. 改一个切点，检查层区间

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--layers`、`--pp` | 12、3 | 解码器层数、连续阶段数。每层耗时固定为 1 拍 |
| `--embed`、`--head` | 2、4 | 每批在首段和末段额外占用的拍数 |
| `--send` | 0 | 各非末段每批发送占用该段的拍数，传完才释放，接收方不重复计费 |
| `--microbatches` | 4 | 一共要执行的等工作量微批数 |
| `--streams` | 默认等于微批数 | 轮流提交的独立请求链数，每条链内部前后依赖。与 GPU 执行流无关 |
| `--split` | 未设置 | 增加一组自定义方案，按 PP 顺序给出各段层数，以空格分隔 |
| `--output` | 见上文 | JSON 写入位置，缺少的父目录自动建立 |

```bash
python -m scripts.experiments.lesson1103 --split 5 4 3 --output .local/runs/part-11-parallelism/03-pipeline/custom.json
python -m scripts.experiments.lesson1103 --layers 14 --pp 4 --output .local/runs/part-11-parallelism/03-pipeline/four.json
```

第一条会额外输出 `custom`。首段接管原先中段的第 4 层，中段接管原先末段的第 8 层。区间 `[0,5)`、`[5,9)`、`[9,12)` 对应成本 `[7,4,7]`。第一批仍是 18 拍，后面每隔 7 拍一批，总历时 39 拍。

第二条检验余数。`default` 采用[固定版源码的余层分配顺序](source-walk.md)，得到 `[3,4,4,3]`。`balanced` 给出 `[3,5,5,1]`，各段均为 5 拍。观察 `ranges` 的相邻端点，后一段起点始终等于前一段终点。

### balanced 是怎么选的

[`Pipeline.balanced_counts`](../../../../zero2vllm/reference/pipeline_parallel.py) 先为每段保留一层，再把剩余层逐个给当前成本最少的阶段。若一样少，取编号小的。这里层的代价全相等，只需决定数量，再从左到右还原连续区间。

可以用反证检查结果。假设要让所有阶段都不超过 $q$ 拍，第 $i$ 段有 $h_i$ 拍固定开销，则它最多接 $q-h_i$ 层。任一上限小于 1，或所有上限相加放不下全部层，目标就不可行。以正文为例，想做到 5 拍，三个上限是 3、5、1，合计只有 9 层。做到 6 拍时恰好能放 4、6、2 层。

`checks.optimal_peak` 用比实际最大耗时少 1 拍的目标执行这个反证。若层成本各不相同，或存在显存上限，要重新搜索可行切点。这里的贪心法没有处理这些约束。

## 3. 减少能同时推进的请求

```bash
python -m scripts.experiments.lesson1103 --streams 2 --output .local/runs/part-11-parallelism/03-pipeline/two.json
python -m scripts.experiments.lesson1103 --streams 1 --output .local/runs/part-11-parallelism/03-pipeline/serial.json
```

设有 $R$ 条链，微批编号从 0 开始。第一轮各链输入初始已知。之后，当 $j\ge R$ 时，第 $j$ 批必须等同一条链上第 $j-R$ 批的输出回到首段。模拟器假设回传不耗时。对 $R=2$，A、C 属于甲，B、D 属于乙。

| 独立链数 | 均分方案完成时刻 | 按耗时分层后完成时刻 |
| ---: | --- | --- |
| 4 | 18、26、34、42 | 18、24、30、36 |
| 2 | 18、26、36、44 | 18、24、36、42 |
| 1 | 18、36、54、72 | 18、36、54、72 |

沿着均分方案检查第 3 个微批 C。甲上一次输出在 18，首段在 12 就做完了乙的 B，所以 C 必须从 18 才能开始。此时继续套用独立输入公式会低估 2 拍。

## 4. 空闲率下降，为什么结束得更晚

```bash
python -m scripts.experiments.lesson1103 --send 2 --split 4 6 2 --output .local/runs/part-11-parallelism/03-pipeline/send.json
python -m scripts.experiments.lesson1103 --pp 1 --output .local/runs/part-11-parallelism/03-pipeline/single.json
```

第一条加入不能重叠的发送。默认方案成本变成 `[8,6,8]`，首批耗 22 拍，后面仍隔 8 拍完成一批，总历时从 42 增至 46。空闲率却从 42.86% 降到 36.23%。本模型把发送阻塞的时间也算进阶段占用，不能把占用率当作有效计算利用率。此时 `balanced` 挑出 `[4,5,3]`，与手动指定的 `[4,6,2]` 最大成本同为 8，三种方案都在 46 拍结束。

第二条只有一个阶段，首尾开销都加到该段，四批总历时 72，空闲率为 0。即便这两个对照里空闲率都下降了，用户也没有更早拿到最后一批。

## 5. 验收和错误排查

下面故意少分一层，预期非零退出，提示 `layer counts must sum to layers`。输入校验在写文件之前完成。

```bash
python -m scripts.experiments.lesson1103 --split 4 4 3
```

层数、段数、微批数、链数和分给每段的层数都需是正整数。首尾与发送开销允许为 0。报告最多接收 4096 层以及 4096 个「阶段 × 微批」区间，避免误生成巨大表格。这些限制仅用于教学程序。

```bash
python -m unittest tests.reference.test_pipeline_parallel -v
```

测试包括小规模穷举所有连续切点、用独立公式核对每一格、重放单链与双链依赖、单段退化和公开样本复核。提交两份不同参数的时间线，圈出至少一个等待区间，说明是谁在等谁、空闲率的分母是什么、哪项条件一改就需要重算。

**图稿复核。** [进程图](assets/handoff.svg)取全局编号 $r=2p+t$，纵列固定阶段 $p$，横行固定 TP 编号 $t$。[时间线](assets/timeline.svg)的每个矩形对应默认报告中的一个 `[start,end)`，左边界横坐标为 $136+20\times start$，宽度为 $20\times(end-start)$。两组使用相同刻度。
