# 8.5 实验 · 把通信隐藏比例和净收益分开算

[正文](README.md) · [代码](../../../../zero2vllm/reference/tp_overlap.py) · [实验入口](../../../../scripts/experiments/lesson0805.py) · [测试](../../../../tests/reference/test_tp_overlap.py) · [参考结果](results/cpu-summary.json)

```bash
python -m scripts.experiments.lesson0805
python -m scripts.experiments.lesson0805 --barrier --output .local/barrier.json
python -m scripts.experiments.lesson0805 --tax 20 --output .local/expensive.json
python -m scripts.experiments.lesson0805 --comm 101 --compute 59 --chunks 3 --tax 0 --output .local/remainder.json
python -m unittest tests.reference.test_tp_overlap -v
```

取 `.local/runs/part-08-compilation/05-communication-fusion-and-async-tp/summary.json` 的 `timeline`，按左闭右开区间重算。默认最后时刻 150，`hidden_share_of_chunked_comm=0.75`。加屏障时，通信完成前不能开算，最后时刻为 216。高开销案例 `net_saving_us=-40`，仍存在正重叠。不能整除的案例把余数分给前面的块，各通道总工作量守恒。

## 真实多卡扩展

1. 固定 TP 组、互联、每 rank 的输入形状和 dtype。用小张量的同步结果校验各 rank 的输出及拼接顺序。先不要开额外融合。
2. 分别记录大块串行、小块加屏障、小块去屏障。分块大小一致才能隔离重叠效果。对比异步前后的 GEMM 时长与通信时长，检查是否争用。
3. 在同一时钟域按 stream 合并区间，再求通信区间并集与计算区间并集的交集。若采集范围不止两条通道，直接相加会重复计时。分 rank 报告，并以最迟完成者核对整步关键路径。
4. 单独切换 All-Reduce 与 RMSNorm 的融合，验证残差、归一化和下游输出。最后关掉 profiler 再测固定工作量。

交付时附时间线、分块额外成本、净节省、数值误差和至少一个负收益案例。无多卡时，提交合成记录与不能从中推断的三项设备属性。
