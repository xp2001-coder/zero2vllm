# 9.10 Low Precision GEMM 分项报告

[正文](README.md) · [实验手册](lab.md) · [模型 Passport](../templates/model-passport.md)

按实际设备分别写报告。当前 A100 和 C500 的执行与计时证据待填。

## 1. 运行信息和数值约定

| 字段 | 记录值 |
| --- | --- |
| 卡、驱动、镜像 | 卡型与显存、CUDA 或 MACA、镜像摘要 |
| 软件与算子 | PyTorch、Triton、vLLM/Fork、mcoplib、实际注册与 kernel 名 |
| 矩阵与权重 | M/K/N、目标模型或 seed、权重版本、code 布局 |
| 激活 | static/dynamic、per-token 或 block、scale/zero-point、全零行约定、舍入 |
| 权重 | 码类型、scale/zero-point 粒度、K 分段、尾部对齐 |
| GEMM 与 epilogue | 指令及累加类型、缩放位置、bias/非线性、输出 cast 或 requantization |
| 正确性 | 整数 oracle 的检查范围、数值容差、最大绝对误差、RMSE、相对 L2 |
| 计时 | 暖机、sample 数、每组迭代数、是否清缓存、是否含启动或数据传输 |

## 2. 分项与整条链

以同一激活和同一份 W8A8 量化权重比较 B、C。总时间单独测，每行按相同口径记录中位数和原始数据路径。

| 方案 | amax / scale / Q | INT8 dot | scale / Bias / Cast | 单独测的总时间 | 时间线证据 |
| --- | --- | --- | --- | --- | --- |
| A 原始 A16 | | | | | |
| B 分离路径 | | | | | |
| C GEMM+epilogue | | 整个融合 kernel | 随融合 kernel 执行 | | |

若动态量化将 amax、scale、Q 融成一次调用，报告合计时长。若要研究它内部的边界，可以另定义拆分变体，保持 scale 和输出码一致后再量化差异。每次分项值注明采样方法与是否共享同样的中间态。

## 3. 先算中间量，再用 profiler 验证

| 路径 | 公式 | 实测字段 |
| --- | --- | --- |
| 物化 INT32 点积 | 容量 $4MN$ B，写读 $8MN$ B | L2、DRAM、额外 launch 与活跃缓冲 |
| Norm + Quant 消除 A16 中间 | 理论写读 $4MK$ B | 实际融合匹配、相关数据访问 |
| 融合量化和 GEMM | 可能减少 A8 写回，统计仍依赖整行或 block | 是否重复统计、scale 复用、CTA 与同步 |

## 4. 写结论

列出通过正确性验收的 M/K/N 范围，说明收益来自减少哪个中间张量、减少调用，还是来自后端的执行差异。把静态、动态和 FP8/FP4 的不同实验分开记录。每一次更换 scale 粒度同时改变量化契约和 kernel 路径，需要重新对照数值。
