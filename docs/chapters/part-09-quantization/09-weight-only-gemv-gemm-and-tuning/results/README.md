# 9.9 公开实验记录

[cpu-summary.json](cpu-summary.json) 由 `python -m scripts.experiments.lesson0909` 生成。包含 32 组输入、三路线正确性、分块反量化次数和片段大小。它提供 CPU 数值与循环结构证据。

A100 和 C500 的时延、带宽与实际 kernel 分派待实机采集。使用 [调优报告](../kernel-report.md) 保存相应环境和原始数据。
