# 9.5 参考结果

[实验手册](../lab.md) · [输入](../data/fixture.json) · [输出](summary.json) · [CPU Passport](cpu-passport.json)

在仓库根目录运行 `python -m scripts.experiments.lesson0905`。默认把两份 JSON 写入 `.local/runs/part-09-quantization/05-activation/`。公开结果由同一输入在 Python 3.12 的标准库上生成，比较不同解释器结果时允许极小的浮点舍入差异。

- `activation_comparison` 保存共享 W8 网格、各输入的输出误差、激活 scale、码值和按 $K$ 块划分的整数部分和。带 `output_error_at_fixed_w8` 的对照固定权重误差，参考输出使用相同的 W8 反量化权重与未量化激活。
- `mixed_precision` 保存 27 个分层策略在选择集上的 NMSE 与逻辑字节数，以及两种约束选中的策略、三种单一精度基线和对应的留出集结果。逻辑字节只计每个权重缓冲区及其 FP32 scale，对应文件大小和设备分配需要实测。

记录范围为 CPU 合成数据与矩阵数学核验。真实模型质量、硬件吞吐和 kernel 选型是后续的实验。
