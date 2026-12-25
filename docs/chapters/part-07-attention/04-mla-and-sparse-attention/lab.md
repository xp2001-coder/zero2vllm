# 7.4 实验 · 验证潜变量吸收等价性并量化稀疏选取误差

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/latent_attention.py) · [命令入口](../../../../scripts/experiments/lesson0704.py) · [单元测试](../../../../tests/reference/test_latent_attention.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，默认路径只用 Python 3.11+ 标准库。

```bash
python -m scripts.experiments.lesson0704
python -m unittest tests.reference.test_latent_attention -v
```

默认写入 `.local/runs/part-07-attention/04-mla-and-sparse-attention/summary.json`。用 `--output` 指定单独文件，保留各组结果。非法输入如 `--top-k 0` 应以退出码 2 结束。

## 1. 把两种误差分栏

默认 `full.logits` 为 [0,1,−1,3,−2]，`selected.ids` 为 [2,4]。检查两组 `error` 都小于 $10^{-12}$，`retained_mass` 约 0.0207024，`selection_error` 约 5.37573。`expanded` 与 `absorbed` 是两条独立计算路径。脚本用标量位置项代替完整旋转过程。

## 2. 扫描 k 和因果边界

```bash
python -m scripts.experiments.lesson0704 --top-k 1 --output .local/k1.json
python -m scripts.experiments.lesson0704 --top-k 4 --output .local/k4.json
python -m scripts.experiments.lesson0704 --top-k 5 --output .local/k5.json
python -m scripts.experiments.lesson0704 --top-k 3 --visible 4 --output .local/prefix4.json
```

前四名按索引分降序、同分按位置升序得到 [2,4,1,0]，直到 k 为 5 才取回位置 3。仅允许前四个位置时，前三名变成 [2,1,0]。要求 $1\le k\le visible\le5$。若先从五个里挑再删未来位置，可能返回不足 k 个。全选时概率质量应接近 1，输出差应接近 0。

## 3. 手动替换索引器

```python
from zero2vllm.reference.latent_attention import compare

print(compare([3, 1]))
print(compare([1, 3]))
```

互换顺序后输出应在舍入误差内相同。再分别尝试重复索引 [1,1] 和越界索引 [−1]，均应抛出 ValueError。这里故意拒绝负数，与真实内核内部用哨兵表示空槽的约定分开。

## 4. 记录成本

`latent_elements`、`position_elements` 统计全量持久元素，`gathered_elements` 是选中项的逻辑载荷。默认依次为 10、5、6，不含索引评分和物理页事务。提交每次的三个计数、候选顺序、保留质量及两种误差。真实设备上另报索引器与内核各自时延、峰值空间和端到端质量。本实验未运行模型专用 GPU 内核。
