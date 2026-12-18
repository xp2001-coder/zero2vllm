# 10.8 CPU 实验 · 同样交付了 1 和 3，为什么下一项变成 0？

[本节正文](README.md) · [结果记录](results/README.md) · [模拟器](../../../../zero2vllm/reference/speculative_cache.py) · [实验入口](../../../../scripts/experiments/lesson1008.py) · [单元测试](../../../../tests/reference/test_speculative_cache.py)

两份程序对同一份草稿都接受了第一项，纠正了第二项，都向用户交付 `[1, 3]`。下一次调用，一份给出 7，另一份却给出 0。先别查采样温度。用几行代码就能把这个错误定位到上一次验证结束时留下的一个整数。

## 1. 跑一次默认对照

在仓库根目录用 Python 3.11 或更新版本运行，仅需标准库。

```bash
python -m scripts.experiments.lesson1008
python -m unittest tests.reference.test_speculative_cache -v
```

默认报告在 `.local/runs/part-10-speculation/08-speculative-cache/summary.json`。打开其中的 `cases.verify_3`，或者直接看[已保存的报告](results/cpu-summary.json)。先对照这一行。

```text
case           cap  V  A  written  valid  context  next  no_rewind
verify_3        12  3  1       10      8        9     7          0
```

模拟器只研究目标侧的可见范围。用一个数字代替某个位置的 K/V，物理块与逻辑块按同一顺序排列，默认每块放四个位置。一次调用借用一份四行输出缓冲区。真实模型会按层、按头读写向量，一个请求的物理块也未必连续。这里没有分配显存、捕获 CUDA Graph 或执行 vLLM。

## 2. 让历史中的一个错误能影响下一项

[10.7 的交替规则](../07-dynamic-speculation-and-adaptive-verification/lab.md)只看最后一个 ID。即便多读了两项旧数据，只要最后一个 ID 还是 3，依赖末项的模型就可能看不出区别。这次用十个数字作词表，规定整段可见历史为 $x$ 时，目标的下一项是

$$
F(x)=\left(\sum_i x_i+\operatorname{len}(x)\right)\bmod 10 .
$$

加上长度后，多读一个 0 也会影响输出。这个函数只用来构造可手算的 Greedy 对照，不能代替实际的 Attention 算子或真实模型的精度测试。

前六个位置是 `[1, 2, 3, 4, 3, 1]`，和为 14，目标已经处理完。下一项为 $(14+6)\bmod 10=0$。这个 0 已进入上下文，尚未写入缓存，称为锚点。先不看草稿，在 Python 中逐项运行目标，得到基线。

```python
from zero2vllm.reference.speculative_cache import PREFIX, predict

history = list(PREFIX)
for _ in range(6):
    history.append(predict(history))
print(history[6:])  # [0, 1, 3, 7, 5, 1]
```

现在让草稿从锚点后提出 `[1, 1, 0]`，三项全部送验。目标一次收到锚点和三个候选。下表从位置 0 编号，按每行能看到的前缀分别手算。

| 写入位置 | 写入 ID | 前缀和 | 写完这一行的长度 | 预测的下一项 | 用途 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 6 | 0 | 14 | 7 | 1 | 第一项候选通过 |
| 7 | 1 | 15 | 8 | 3 | 第二项候选为 1，用 3 纠正 |
| 8 | 1 | 16 | 9 | 5 | 前缀已含错误的第二项 |
| 9 | 0 | 16 | 10 | 6 | 仍在错误路径上 |

到位置 7 为止，两边看到的历史完全相同。位置 7 的计算给出了纠正值 3，**并没有把 3 写到位置 8**。那里现在放着刚刚被拒绝的 1。

## 3. 把缓冲区停在验收之后

模拟器先按排入的候选数预留容量，再按送验数写入。用 `TargetCache` 重放这一步。`score` 返回真实输入行对应的预测，`rewind` 只移动可见边界。

```python
from zero2vllm.reference.speculative_cache import PREFIX, TargetCache

cache = TargetCache(block_size=4)
owner = cache.bind(PREFIX)
cache.reserve(10)
print(cache.score([0, 1, 1, 0]))  # [1, 3, 5, 6]
print(cache.valid)                # 10，尚未验收
cache.rewind(owner, 8)
print(cache.valid)                # 8
print(cache.slots[8:])            # [1, 0, None, None]
print(cache.score([3]))           # [7]
print(cache.slots[8:])            # [3, 0, None, None]
```

验收结束、下一次 `score([3])` 尚未开始时，能同时读到五个不同含义的长度。

| 字段 | 本轮值 | 如何得到 |
| --- | ---: | --- |
| `reserved_length` | 10 | 6 个已有位置、1 个锚点、3 个排入候选 |
| `capacity` | 12 | 10 个位置向上取整到 3 个块 |
| `written_length` | 10 | 这次全部送验，所以临时写到位置 9 |
| `valid_length` | 8 | 保留原有 6 个、锚点 1 个、接受的候选 1 个 |
| `context_length` | 9 | 在有效的 8 个位置之外，再加已交付、待处理的 3 |

一般地，设原有可见长度为 $L$，排入 $S$ 项，送验 $V$ 项，连续接受 $A$ 项。按这个模拟器的约定，保留一项下一轮要处理的目标输出，并假设请求还在继续。

$$
\begin{aligned}
L_{\mathrm{reserved}} &= L + 1 + S, \\
L_{\mathrm{written}} &= L + 1 + V, \\
L_{\mathrm{valid}} &= L + 1 + A, \\
L_{\mathrm{context}} &= L_{\mathrm{valid}} + 1 .
\end{aligned}
$$

沿着已写位置看，回退量是 $V-A$。若从一开始排入的上界算起，缩短量是 $S-A$。试着打开 `verify_2`。这次三项中只送验两项，预留 10，写了 9，保留 8。最后一项没写过，不能把它当成一次拒绝。阅读[实际源码](source-walk.md)时，先确认手里的进度从哪个阶段计起。

## 4. 把相同的纠正值写到两个不同的位置

`run_round` 拷贝验收前的工作区，分别做三次恢复。打印报告中的 `resume` 字段即可逐项核对。

```python
from zero2vllm.reference.speculative_cache import run_round

r = run_round()
print(r["output_ids"])                     # [1, 3]
resume = r["resume"]
print(resume["reference_next_id"])         # 7
print(resume["next_id"])                   # 7
print(resume["cleared_next_id"])           # 7
print(resume["no_rewind_next_id"])         # 0
```

1. **回退到 8，保留尾部。** 在位置 8 写入 3，随后只读取位置 0 到 8。可见前缀的和为 18，长度 9，下一项是 $(18+9)\bmod 10=7$。位置 9 仍有一个旧的 0。
2. **回退到 8，清掉尾部。** 同样写入 3，得到同样的 7。是否擦掉不可见区域，没有改变这次预测。
3. **故意漏掉回退。** 写指针仍指向 10。把 3 写到位置 10 时，多读了旧位置 8、9 的 `[1, 0]`。和变成 19，长度变成 11，下一项是 $(19+11)\bmod 10=0$。

第一个错误的输出出现在逻辑位置 9。若只比较前一轮的 `[1, 3]`，三组都会通过。若只测试全接受，临时写入长度和应保留长度恰好相等，漏掉回退也可能通过。单元测试枚举 1,000 条三位草稿和 4 种送验深度，逐一对照当前输出和再向前一步的 ID。

### 改一改块大小

```bash
python -m scripts.experiments.lesson1008 --block-size 5 --output .local/runs/part-10-speculation/08-speculative-cache/block5.json
```

此时位置 5 到 9 在同一块内。有效位置 5、6、7 和失效位置 8、9 共享一个块。整块丢弃会丢掉前三项，整块可读又会多读两项。检查 `verify_3`，容量从 12 变成 10，保留长度仍为 8，恢复后仍预测 7。模拟器在回退时保留整份存储。实际分配器何时归还整块、是否仍有共享引用，要单独查实现。

## 5. 同样的两项输出，一次要继续，一次要结束

对比 `verify_3` 与 `stop_at_3`。前者在第二个候选上发生纠正，下一次应补算 3。后者使用全对的 `[1, 3, 7]`，若没有停止条件，会交付 `[1, 3, 7, 5]`。现在声明 3 为停止 ID，并约定保留该 ID，实际只交付 `[1, 3]`。

这里的 `A` 记录停止裁剪前的接受数，所以第二组为 3。停止后，模拟器解除当前请求对工作区的占用，`valid_length` 置零，`resume` 为 `null`。这并不意味着已经把底层存储清零。不能从可见输出长度倒推验收时的原始接受数，也不能给已结束的请求再提交一个 bonus。

## 6. 取消、复用和迟到的回调

最后看报告中的 `cancel_and_reuse`。让旧请求完成四行写入，但在发布输出前取消。**本实验假设写操作已全部结束**，只延迟一个负责回退长度的主机回调。新请求这时借用同一份缓存和四行预测缓冲区。

| 时间 | 事件 | 四行缓冲区 | 当前应读 |
| --- | --- | --- | --- |
| 旧请求写完 | 送验三个候选 | `[1, 3, 5, 6]` | 取消后不交付 |
| 新请求写完 | 用七个 0 作历史，锚点 7，只送验一个 5 | `[5, 1, 5, 6]` | 前两行 `[5, 1]` |
| 旧回调到达 | 要求回退到 8 | 仍为 `[5, 1, 5, 6]` | 按当前请求的代次拒绝旧回调 |

新请求已处理七个 0、锚点 7 和接受项 5，共 9 个位置。下一次处理刚得到的 1，和为 13，长度 10，预测 3。若让旧回调把它退回 8，那个被接受的 5 便会被 1 覆盖，错误预测为 $(8+9)\bmod 10=7$。

这次有两道独立检查。输入行数决定输出缓冲区的可读范围，请求代次决定回调能否更改进度。代次检查只保护这里的主机操作。若旧设备任务仍可能写同一地址，还需要在复用前确认写完成。Python 列表没有模拟设备并发和流间同步，也不能据此推断某版引擎支持哪些图执行组合。

验收时请保留默认与五位置块的两份 JSON，圈出 `verify_2` 与 `verify_3` 中唯一多写的一行，解释为什么它们的正确下一项相同。再打开[单卡实验](gpu-lab.md)，找出哪些量可以直接观测，哪些还需要额外插入记录点。
