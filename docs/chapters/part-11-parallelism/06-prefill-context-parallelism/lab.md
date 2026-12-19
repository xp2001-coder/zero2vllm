# 11.6 CPU 实验 · 改一个参数，检查哪些位置跟着变

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/prefill_parallel.py) · [实验入口](../../../../scripts/experiments/lesson1106.py) · [默认 JSON](results/cpu-summary.json) · [测试](../../../../tests/reference/test_prefill_parallel.py)

使用 Python 3.11 或 3.12，在仓库根目录运行。一个进程模拟一条 prefill，不加载 vLLM。位置标签替代真实张量，所以可以直接观察重排，数值归一化请用 [11.5 的实验](../05-context-parallelism-concepts/lab.md) 核对。

## 第一步，把上节的 6 行重新分给 3 个人

```bash
python -m scripts.experiments.lesson1106 --tokens 6 --prefix 0 --pcp 3 --tp 1 --output .local/six.json
```

先只看 `Q` 和 `pairs`。三组查询是 `[0,5] [1,4] [2,3]`，各算 7 对。恢复索引 `[0,2,4,5,3,1]` 的最后一个数是 1，所以位置 5 在收集缓冲区的第 1 行。对比连续切分时的 3、7、11 对。两次都要算 21 对，最忙的成员少算了 4 对。

## 第二步，检查默认结果中的每个字段

```bash
python -m scripts.experiments.lesson1106
python -m unittest tests.reference.test_prefill_parallel -v
```

默认输出 `.local/runs/part-11-parallelism/06-pcp/summary.json`。不想覆盖它时，用 `--output` 指定另一个文件。终端应看到如下内容。

```text
PCP groups: [[0, 2], [1, 3]]
TP [0, 1] Q [2, 3, 8, 9] pairs 26 slots [30, 31, 36, 37, 12, 13, 14, 15]
TP [2, 3] Q [4, 5, 6, 7] pairs 26 slots [30, 31, 36, 37, 12, 13, 14, 15]
restore: [0, 1, 4, 5, 6, 7, 2, 3] send/rank: 64
```

每一行 `TP` 代表一个 PCP 坐标下的 TP 组。`Q` 是本组计算的查询位置。`slots` 是**收集后**的写入目标，因此长度可以大于 `Q`。每个 TP 成员按自己的局部内容写，报告只展示一份行布局。`one_gather` 给出单个 PCP 组交换一种示例张量的字节量。

| 可改参数 | 默认值 | 变化影响 |
| --- | ---: | --- |
| `--prefix`、`--tokens` | 2、8 | 已有历史行数、本轮新行数。只有新行参加分块 |
| `--tp`、`--pcp` | 2、2 | 进程网格宽、高。改变 TP 不会改变本例的查询分配 |
| `--dcp` | 1 | 仅模拟 1 或与 PCP 相等。后者示范一个可分片的缓存组 |
| `--block-size`、`--interleave` | 4、2 | 每个本地块的容量、一次轮转的连续位置数。后者须整除前者 |
| `--row-bytes` | 16 | 单次收集的示例行宽，单位为字节，不含额外元数据 |

## 第三步，故意丢掉恢复索引

在 Python 解释器里运行。把每个隐藏行想成写着绝对位置的卡片。即使两种读法都能拿到一行，卡片上的数字也不同。

```python
from zero2vllm.reference.prefill_parallel import plan

r = plan()
g = r["gathered_positions"]
ix = r["restore_index"]
print(g[-1], g[ix[-1]])  # 7 9
assert [g[i] for i in ix] == list(range(2, 10))
slots = r["ranks"][0]["slots_in_gather_order"]
assert slots[ix[-1]] == 37
```

进一步把最后一行的断言改成 `slots[-1] == 37`，它会失败。索引错误常常要到下一步读 KV 时才暴露，测试应同时验证隐藏行和槽号。

## 第四步，把八行减到七行，再减到六行

```bash
python -m scripts.experiments.lesson1106 --prefix 0 --tokens 7 --output .local/seven.json
python -m scripts.experiments.lesson1106 --prefix 0 --tokens 6 --output .local/six-p2.json
python -m scripts.experiments.lesson1106 --prefix 0 --tokens 6 --dcp 2 --output .local/six-dcp.json
```

| 新行 / DCP | 有效查询行数 | 每个成员的收集宽度 | 每成员发送 | 检查点 |
| --- | --- | ---: | ---: | --- |
| 7 / 1 | 3、4 | 4 | 64 B | 收集第 3 行对应填充，槽号应为 `null` |
| 6 / 1 | 2、4 | 4 | 64 B | 最后一块为空，跳过空块 |
| 6 / 2 | 6、6 | 6 | 96 B | 两人都算六行，第二份重复行不写缓存 |

最后一组里，前六行仍按 owner 选择本地槽，后六行全部标成无效。`null` 是 JSON 表达的无效槽，终端显示 `None`。当某个 rank 的查询为空时仍要参与收集，不能在调用集合通信前单方面退出。

## 第五步，保持八行，只改变缓存分片

```bash
python -m scripts.experiments.lesson1106 --dcp 2 --output .local/striped.json
python -m scripts.experiments.lesson1106 --dcp 2 --interleave 1 --output .local/striped-i1.json
```

第一条命令中，两个成员的 `slots` 分别为 `[None,None,12,13,30,31,None,None]` 和 `[28,29,None,None,None,None,30,31]`。对齐按列看，每个有效位置恰有一位写入者。第二条命令将交错粒度缩小到 1，位置 9 换到成员 1，恢复索引不变。不要把两个成员的本地槽号放进同一个集合判重。

## 如何判定实验通过

交一份包含组成员、查询分工、原序与收集序的对应关系、有效写入者、单次收集字节的记录。再试 `--interleave 3` 和 `--dcp 4`，两条都应在本实验被拒绝。第一条违反块对齐要求。第二条超出模拟范围，不能据此判定真实 vLLM 一定拒绝。出于可读性，程序最多列 64 个 rank、512 个新位置、8192 个总位置。
