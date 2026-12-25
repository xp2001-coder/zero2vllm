# 7.5 实验 · 对照分页分区和共享前缀归约，扫描长度和批量

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/decode_partitions.py) · [命令入口](../../../../scripts/experiments/lesson0705.py) · [单元测试](../../../../tests/reference/test_decode_partitions.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，默认路径只用 Python 3.11+ 标准库。

```bash
python -m scripts.experiments.lesson0705
python -m unittest tests.reference.test_decode_partitions -v
```

默认写入 `.local/runs/part-07-attention/05-decode-and-shared-prefix-attention/summary.json`。用 `--output` 指定单独文件，保留各组结果。非法输入如 `--splits 0` 应以退出码 2 结束。

## 1. 查三种路径的数值与计数

默认 `rows` 是最长长度 32、1024 和批量 1、8 的四种组合。`direct` 逐请求按页表读取，`split` 按键区间分别读取后合并，`cascade` 把公共 KV 从页表读到列表一次，仍逐个查询计算。每条都与不经过页表的完整逻辑序列对齐。输出和 LSE 最大绝对差必须不超过 $10^{-12}$，否则停止。`first_output` 仅为方便阅读而保留 9 位小数。

```bash
python -m scripts.experiments.lesson0705 --splits 7 --output .local/uneven.json
python -m scripts.experiments.lesson0705 --splits 128 --prefix-pages 0 --output .local/empty.json
python -m scripts.experiments.lesson0705 --splits 1 --prefix-pages 3 --output .local/common.json
```

`--splits` 范围 1 到 128，实际只创建非空片。公共段限制为 0 到 3 个完整页，每页 8 项。空前缀时 `direct_reads` 与 `cascade_reads` 相同。三页时短批 8 条只需从页表收集 $244-7\times24=76$ 项。重算输入时公共长度改变会重新构造私有键值，因此不同前缀配置的输出无需相等。

## 2. 单独运行计时

```bash
python -m scripts.experiments.lesson0705 --repeats 21 --output .local/decode-times.json
```

可取 1 到 100 次，0 表示关闭计时。每条路径先运行一次校验作为预热，随后用 `perf_counter_ns` 包围一次完整 `execute`，包括分页读取、Python 分配、标量运算和合并，不含数据构造、连续参照与写文件。每组固定次序采样，记录原始样本和中位数。

[一次实际记录](results/cpu-timing.json) 来自 Windows、Python 3.12.10、Intel64 Family 6 Model 181，默认 4 片与 16 项前缀，21 次的中位数，单位为微秒/整批。

| 最长长度 | 批量 | 直接 | 分片 | 级联 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 6.4 | 10.3 | 8.1 |
| 32 | 8 | 165.5 | 80.3 | 56.5 |
| 1024 | 1 | 164.7 | 177.1 | 172.0 |
| 1024 | 8 | 1329.8 | 1520.4 | 1274.0 |

这里没有并行执行分片。短批 8 条的直接路径与单条结果不成比例，应先检查原始样本、系统负载与执行顺序，再独立复跑，不能用单轮排序证明加速。验收只要求数值成立、计时范围清楚和样本齐全。

## 3. 设备端如何比较

固定模型层、Q/KV 头数与精度、页表、长度分布和实际前缀占比。分开记录首次编译及图捕获，预热后用设备事件覆盖所有分片与最终归约，确认相关流已完成。轮换执行顺序，报告每组 p50、p95、临时显存和实际后端。若无法强制某种路径，明确标记缺测，不用上述 CPU 时间补齐。
