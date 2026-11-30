# 9.12 Distributed Quantization Contract 与 MoE Case Report

[正文](README.md) · [实验手册](lab.md) · [模型 Passport](../templates/model-passport.md)

每次实验先保存这一层真正的运行约定，再填结果。单卡、CPU 模拟和多卡是不同的测量范围。

## 1. 切分契约

| 字段 | 记录内容 |
| --- | --- |
| 版本和目标 | GPU 型号、镜像、vLLM/Fork、quantization plugin、实际后端 |
| 逻辑矩阵 | 投影名、$K,N$、TP/DP/PCP、expert TP/EP、设备 rank、输入和输出的逻辑范围 |
| 量化数据 | qweight dtype/shape/pack 轴与位序、每组大小和轴、scale/zero-point 物理 shape |
| 组映射 | 全局与本地 K 区间、`g_idx`、跨组处理、组参数复制或局部重映射 |
| 融合投影 | Q/K/V 或 gate/up 的 shard ID、局部偏移、head/通道映射、彼此布局与 dtype |
| 运行布局 | loader 到本地 qweight、scale、zero-point 的变换，repack 方式、尾部对齐 |
| 输出 | 拼接或归约、通信组、bias/非线性时机、累加 dtype 和容差 |

先对齐逻辑码、scale、zero-point、g_idx。再分别测量化与未量化差异，以及切分输出对同一份未切分量化权重的差异。

## 2. MoE 路径

| 字段 | 记录内容 |
| --- | --- |
| Router | 模型、输入来源、top-k、分数函数、归一化、共享专家或副本、weight 乘入位置 |
| 主机/设备映射 | 全局 expert ID、local expert ID、owner、副本、token 来源 rank |
| Dispatch | dispatch backend、A/metadata dtype、发送的实际聚合/去重/补齐方式 |
| Expert | 每个专家的实际输入行、padding 后行数、W1/W2 shape 与量化策略、执行 kernel |
| Combine | 归并原 token 顺序、权重乘入、TP 归约、返回 dtype |
| 数值 | 固定路由的 dense reference、量化差、重组差、混合精度算法和验收样本 |

## 3. 结果表

| 形状或负载 | GPU / rank 组合 | 有效 / padding 行 | 最忙 rank 与分位数 | Send / return 字节 | 局部 GEMM / 通信 / combine | 整层时延 | 准确性 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 待填 | | | | | | | |

同时记录传输与计算的重叠、初次加载与 repack、实际驻留权重和峰值暂存。CPU 的路由条数和按元素算的字节可作对照。多卡通信列填 trace 或计数器，单卡案例在多卡字段写 `not_run`。
