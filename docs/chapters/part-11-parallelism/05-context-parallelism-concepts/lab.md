# 11.5 CPU 实验 · 逐行查出丢掉的权重

[本节正文](README.md) · [发布样本](results/cpu-summary.json) · [源码导读](source-walk.md) · [练习与答案](exercises.md)

目标是做两次独立核对。一份记录回答「位置 4 算出的数对不对」，另一份记录回答「应该出现的每个键是否恰好用了 1 次」。单看输出可能碰巧相等，单看覆盖范围又查不出归一化错误。

## 1. 先跑不改参数的版本

在仓库根目录执行，Python 3.11 或更高版本，无需安装 PyTorch、vLLM 或模型。发布样本在 Windows、CPython 3.12.10 上由标准库单进程程序生成。rank 是列表里的逻辑编号，整个实验没有通过网络发包。

```bash
python -m scripts.experiments.lesson1105
python -m unittest tests.reference.test_context_parallel -v
```

默认文件为 `.local/runs/part-11-parallelism/05-context-parallelism/summary.json`。第一条命令的关键输出如下。

```text
Query 4 KV order [2, 1, 0]
dense 4.4444444444
all_gather 4.4444444444
ring 4.4444444444
local_only 8.0
unweighted 4.6666666667
Visible pairs by rank [3, 7, 11]
```

[实验脚本](../../../../scripts/experiments/lesson1105.py) 为每个位置生成标量 Q、K、V。Q 恒为 1，K 是重复序列 `[1,1,3,3]` 对应元素的自然对数，V 是全局位置的两倍。改变长度会延伸或截断同一个序列。范围限制用于控制教学程序的计算量。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--tokens` | 6 | 一条提示的长度，1 至 512 |
| `--ranks` | 3 | 参与者数量，1 至提示长度，每人至少一行 |
| `--query` | `min(4, tokens-1)` | 额外记录哪一行的逐块过程，从 0 编号。每次都校验全部行 |
| `--output` | 上述默认路径 | 可自行指定 JSON 路径，重跑会覆盖对应文件 |

### 五条路径用了什么输入

打开 [`compare_paths`](../../../../zero2vllm/reference/context_parallel.py)，从位置 `i` 的可见键集合开始读。

1. `dense` 直接取 K 和 V 的前 `i+1` 项，调用[未分块的 softmax](../../../../zero2vllm/reference/attention.py)。这条路径不看分片边界，不调用 `Partial.merge`。
2. `all_gather` 把所有 KV 块拼成带全局位置的列表，再用 `j <= i` 筛选键。为节省 CPU 内存，所有逻辑 rank 共用这一个拼接结果。
3. `ring` 不读拼接结果。依次访问拥有者 `(rank-step) % ranks` 的 KV 块，先筛位置，再调用 `block` 和 `Partial.merge`。代码逐行重放同一条收发顺序，通信量按整个 rank 统计一次。
4. `local_only` 只用第一块。`unweighted` 给每个非空块的局部输出同样权重。这两条故意出错的路径用来检查测试能否识别问题。

报告中 `ranks[*].query_rows` 是左闭右开区间，`[4,6]` 代表行 4、5。`mismatch_rows` 按路径给出与参考不一致的行。脚本在舍入前按绝对误差不超过 $10^{-10}$ 检查正确路径，JSON 中浮点结果四舍五入到小数点后 10 位。这个容差只针对这里的 Python 浮点输入。

## 2. 用一支笔重放位置 4

在 [JSON 样本](results/cpu-summary.json) 中找到 `probe_trace`，先用纸遮住 `running_output` 和 `running_lse`。

| step | KV 来源 | visible | block_output | block_lse 对应的原始权重和 |
| ---: | ---: | --- | ---: | ---: |
| 0 | 2 | `[4]` | 8 | $\exp(0)=1$ |
| 1 | 1 | `[2,3]` | 5 | $\exp(\ln 6)=6$ |
| 2 | 0 | `[0,1]` | 1 | $\exp(\ln 2)=2$ |

将可见位置拼接后排序，应恰好得到 `[0,1,2,3,4]`。这里不要先转成集合，否则同一块重复出现也可能通过。把每个块的局部输出乘回它的权重和，累计分子分别是 8、38、40，累计分母分别是 1、7、9。于是输出依次为 8、$38/7$、$40/9$，累计 LSE 为 0、$\ln7$、$\ln9$。上面的反指数运算只为手算小数值，实际合并要先减最大值。

报告里的五项 `checks` 分别核对两条正确路径、全序列的可见配对总数、跟踪行的键覆盖和全组收发守恒。再看 `mismatch_rows.unweighted`，错在 2、3、4 三行。位置 5 刚好没错，所以测试还需要特意覆盖分片边界。

## 3. 改成七行，制造一个全被遮住的块

```bash
python -m scripts.experiments.lesson1105 --tokens 7 --ranks 3 --query 3 --output .local/runs/part-11-parallelism/05-context-parallelism/uneven.json
```

余数优先分给前面的 rank，三个块变成 `[0,3)`、`[3,5)` 和 `[5,7)`。位置 3 在 rank 1，依次遇到 1、0、2。第一步只看到键 3，输出为 6。下一步读到 0、1、2，得到 $(18+0+2+12)/8=4$。最后一步两个键都在未来，`visible=[]`，`block_output` 和 `block_lse` 记作 `null`，累计结果仍为 4。

| rank | 查询行数 | 可见配对 | 发出 KV 行 | 收到 KV 行 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3 | 6 | 5 | 4 |
| 1 | 2 | 9 | 5 | 5 |
| 2 | 2 | 13 | 4 | 5 |

rank 0 先发自己的 3 行，再转发 rank 2 的 2 行。收到的两块各有 2 行。全组只数发送得到 $5+5+4=14$ 行，恰好是 $7\times(3-1)$。一行指同一位置的 K 和 V 一起。真实等长通信接口可能需要填充或换用变长协议，实际字节数要按发送缓冲区重算。

## 4. 两次边界检查

```bash
python -m scripts.experiments.lesson1105 --tokens 6 --ranks 1 --query 4 --output .local/runs/part-11-parallelism/05-context-parallelism/single.json
python -m scripts.experiments.lesson1105 --tokens 2 --ranks 3
```

第一条命令没有跨 rank 的发送，全部 21 对由一个进程负责，五种算法给出相同的值。第二条命令应以退出码 2 结束，提示 `1 <= ranks <= tokens`。教学程序要求每人初始块非空，允许一个非空块对某个查询完全不可见。这两种「空」要分开处理。

[单元测试](../../../../tests/reference/test_context_parallel.py) 还做了两个有用的扰动。将各块的分数同时加 1000，改变合并次序，检查输出仍为 $40/9$ 且 LSE 增加 1000。另一个测试用不同的 Q，把最后一个位置的 K 改成 999、V 改成 20，确认此前所有行完全不变。

## 5. 出现偏差时先查哪里

| 现象 | 先核对的变量 |
| --- | --- |
| 每块第一行开始偏离 | 本地行号、全局查询位置、KV 块起点、缓存前缀长度 |
| 所有键都在，值却像块平均 | 是否保留 LSE，合并时分子与分母是否一起换到共同最大值 |
| 空块后出现 NaN | 是否在两个负无穷之间做了减法，是否对空块做了除法 |
| 只有非等长版本收发数对不上 | 是否重复计入最后一轮转发，是否把填充当成有效行 |

**验收**需要交出默认行和七行实验各一份逐步记录，标出第一次看见远端历史的位置、归一化权重以及收到却不能使用的键。另用一句话说明为什么这些结果无法预测 A100 或 C500 的耗时。到真实部署时，另行记录模型、设备与互连、后端版本、实际进程组、上下文长度、有效批量、传输事件和峰值显存，在同等输出下比较首 token 延迟或解码吞吐。
