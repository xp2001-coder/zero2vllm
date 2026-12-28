# 12.1 实验 · 分组计算与逐行枚举能否得到同一个结果？

[正文](README.md) · [实现](../../../../zero2vllm/reference/moe_routing.py) · [命令入口](../../../../scripts/experiments/lesson1201.py) · [默认结果](results/cpu-summary.json) · [测试](../../../../tests/reference/test_moe_routing.py)

在仓库根目录用 Python 3.11+ 运行。只依赖标准库，使用四维整数输入与 Python 浮点数。无需模型、GPU 或网络。先做一遍不带参数的实验。

```bash
python -m scripts.experiments.lesson1201
python -m unittest tests.reference.test_moe_routing -v
```

默认保存到 `.local/runs/part-12-moe/01-routing/summary.json`。多次运行想保留对比时，分别指定 `--output`。

## 对照输出检查三件事

```text
count_by_expert [4, 1, 3, 0]
packed_to_flat [0, 2, 5, 6, 3, 1, 4, 7]
output [[2.75, 0.0, 0.25, 0.0], [0.5, 2.5, 0.0, 0.0], [0.25, 0.0, 3.75, 0.0], [4.25, 0.0, 0.75, 4.0]]
dense_max_error 0.0
wrong_order_max_error 3.0
```

1. **读路由。** 第 5 号任务在 `routes[5]`。它保存 `token=2, slot=1, expert=0, weight=0.25`。用 `packed_to_flat.index(5)` 得到 2。反过来读 `packed_to_flat[5]` 得到 1，两种方向不可混用。
2. **读专家输出。** `packed_values[2]` 是 E0 算 t2 的结果 $(1,0,1,0)$，尚未乘权重。`packed_values[6]` 是 E2 的 $(0,0,4,0)$。分别乘 1/4 和 3/4，再加半个输入向量，得到 `output[2]`。
3. **判断对照是否独立。** `dense` 也使用这批路由，但给四位专家都算一遍，再按原行、原专家编号点乘。它能识别错排，无法独立识别共同的路由错误。测试因此另外固定了八个专家编号、分数及四行手算输出。

## 三次只改一个条件

```bash
python -m scripts.experiments.lesson1201 --no-shared --output .local/m1.json
python -m scripts.experiments.lesson1201 --no-shared --no-renorm --output .local/m2.json
python -m scripts.experiments.lesson1201 --top-k 1 --output .local/m3.json
```

| 对照 | 先预测 | 核对 |
| --- | --- | --- |
| 默认 → m1 | 分组不变，第四行少掉半个输入 | 第四行从 (4.25,0,0.75,4) 变为 (3.75,0,0.75,3) |
| m1 → m2 | 每行按自己保留的概率总量缩小 | t0 的前一项从 2.25 变成 27/14，t1 乘 9/10 |
| 默认 → m3 | 每行只剩一位，t1 的平局按本实验规则处理 | 计数变为 [3,0,1,0]，t1 的输出为 (1,1.5,0,0) |

`--top-k 4` 时每位专家收到 4 行，取消再归一化应不影响输出。`--top-k 0` 和 `--top-k 5` 会在写文件前报参数错误。若只在大分数时出现非有限值，先检查 softmax 是否减了本行最大值。若只在开共享分支时出现误差，比较两次结果之差是否为 $X/2$。

本实验只验证路由、分组与合并。CPU 的循环时间不能外推 A100、C500 的矩阵乘和跨卡通信时间。

## 图稿与数据

- [路由分数 SVG](assets/router.svg) · [PNG](assets/router.png)　由默认四行输入投影后取指数，每行框出两个入选专家。
- [行序 SVG](assets/dispatch.svg) · [PNG](assets/dispatch.png)　按默认 `packed_to_flat` 连接原任务与分组位置。
