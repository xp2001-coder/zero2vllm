# 7.1 实验 · 分块归约注意力并核对概率、输出与掩码

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/online_attention.py) · [命令入口](../../../../scripts/experiments/lesson0701.py) · [单元测试](../../../../tests/reference/test_online_attention.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，默认路径只用 Python 3.11+ 标准库。

```bash
python -m scripts.experiments.lesson0701
python -m unittest tests.reference.test_online_attention -v
```

默认写入 `.local/runs/part-07-attention/01-flashattention-principles/summary.json`。用 `--output` 指定单独文件，保留各组结果。非法输入如 `--tile 0` 应以退出码 2 结束。

## 1. 先算最后一项

`scores` 已包含缩放，脚本不再除以头宽平方根。`values` 每行两个通道，`visible` 的真值表示保留。`row.trace` 中 `stop` 是右开边界，`valid` 只统计本块。检查三行的有效项数 2、1、1，`mass` 为 2、1.5、1.75，第二行 `alpha` 为 0.25，最后 `output` 为 [6,2]。

`row.dense` 先取全局最大值，再用 `math.fsum` 累加。`error` 取概率与输出所有分量的最大绝对差，默认应小于 $10^{-12}$。概率审计重新遍历了输入，轨迹也保留了各步向量，不能拿 Python 内存峰值作为融合内核占用。

## 2. 改变归约顺序和原点

```bash
python -m scripts.experiments.lesson0701 --tile 1 --output .local/one.json
python -m scripts.experiments.lesson0701 --tile 8 --output .local/full.json
python -m scripts.experiments.lesson0701 --tile 3 --shift 1000 --output .local/high.json
python -m scripts.experiments.lesson0701 --tile 3 --shift -1000 --output .local/low.json
```

第一组第三步应保持上一状态，第二组只有一步。后两组的分数相差 2000，指数直接求和可能溢出或下溢，减最大值后输出仍在 [6,2] 的 $10^{-10}$ 绝对误差内。`--shift` 限有限数且绝对值不超过 10000。

## 3. 给未来位置极端值

```python
from zero2vllm.reference.online_attention import attention

for keep in (False, True):
    print(attention([1e4, 0], [[-9], [7]], [keep, True], 1)["output"])
```

预期依次为 [7] 和接近 [−9]。若第一项就错，检查掩码是在求最大值前生效，还是只在值向量上生效。再核对默认 `fully_masked` 的输出和误差均为 null。

## 4. 提交记录

交付三种块宽的轨迹、概率、误差和一条故障预测。迁移到设备时固定 Q/K/V、偏置和遮挡语义，以更高精度的稳定密集计算为参照，同时记录最大绝对误差、非有限项数量及坐标。另用设备分析工具记录完整前向的读写字节、寄存器和时延，保留设备、软件版本、预热与同步方式。本实验没有采集 GPU 数据。
