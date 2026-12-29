# 12.2 实验 · 同一批路由换三种专家放置

[正文](README.md) · [实现](../../../../zero2vllm/reference/moe_placement.py) · [入口](../../../../scripts/experiments/lesson1202.py) · [测试](../../../../tests/reference/test_moe_placement.py) · [默认结果](results/cpu-summary.json)

使用 Python 3.11+ 标准库。以下命令在仓库根目录运行。一个进程模拟多个 rank，程序没有建立通信组。我们要验证地址变换和数值等价，实机集合通信的正确性与性能需要另外测试。

```bash
python -m scripts.experiments.lesson1202
python -m scripts.experiments.lesson1202 --placement round_robin --output .local/rr.json
python -m scripts.experiments.lesson1202 --placement replicate --output .local/copy.json
python -m unittest tests.reference.test_moe_placement -v
```

默认报告位于 `.local/runs/part-12-moe/02-ep/summary.json`。`--ranks` 取 1、2、4，便于均分这四行。`--top-k` 取 1 到 4。`replicate` 是为两位成员手工设计的一种布局，不能直接作为 vLLM 启动参数。

| placement | source_to_dest | jobs_per_rank | remote_jobs | remote_token_dest_pairs | physical_slots |
| --- | --- | --- | ---: | ---: | ---: |
| linear | [[3,1],[2,2]] | [5,3] | 3 | 3 | 4 |
| round_robin | [[3,1],[4,0]] | [7,1] | 5 | 3 | 4 |
| replicate | [[4,0],[0,4]] | [4,4] | 0 | 0 | 6 |

## 拆一条返回记录

打开默认报告的 `packets`，找到 `source=1, row=0, slot=1`。用下面的交互代码把逻辑编号找回来。

```python
from zero2vllm.reference.moe_placement import simulate

r = simulate()
p = next(p for p in r["packets"] if (p["source"], p["row"], p["slot"]) == (1, 0, 1))
print(p)
print(r["local_to_logical"][p["dest"]][p["local_expert"]])
print(r["output"][2])
```

应得到目标 0、本地专家槽 0、权重 0.25，查表得到逻辑 E0，最后一行输出 `[0.25, 0.0, 3.75, 0.0]`。把第一行调用换为 `simulate(policy="replicate")`，目标变为 1、本地专家槽为 2，逻辑编号和输出不变。这是定位局部编号错误最快的一组对照。

## 为什么同时检查任务数、地址与数值？

`reconstruct` 把 `(source,row,slot)` 放进集合，逐项检查范围和重复，最后检查集合大小。丢一份回包再重复另一份，总数仍是八，地址检查会报 `duplicate reply`。若地址齐全但查错了本地专家槽，地址检查会通过，还必须和 12.1 的全专家枚举比较。三个默认布局的 `dense_max_error` 都为 0。

```bash
python -m scripts.experiments.lesson1202 --ranks 4
python -m scripts.experiments.lesson1202 --ranks 1 --top-k 4
```

前者的工作量为 [4,1,3,0]。r3 需要为自己的 t3 取回两条结果，即使自己收到的专家计算任务为零。后者有 16 次本地计算、零次跨进程任务。若用 `--ranks 4 --placement replicate`，命令会拒绝不匹配的布局。可在[测试](../../../../tests/reference/test_moe_placement.py)中继续查看缺失专家、错地址和非整除放置的独立案例。

## 图稿与数据

- [回包 SVG](assets/round-trip.svg) · [PNG](assets/round-trip.png)　图中两条路线对应第 2 号输入行的两个槽。
- [成员负载 SVG](assets/placement.svg) · [PNG](assets/placement.png)　每种布局取报告中的 `source_to_dest`，按列相加得到最下方负载。
