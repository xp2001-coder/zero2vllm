# Part 7 · Attention 与高性能算子

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 1、3、5；补充 GPU 编程。

先用手算和 CPU 参考核对位置、掩码与归一化，再沿真实分派路径找后端。写算子时固定形状、布局和容限，检查边界行、尾块和特殊模型条件。阅读支持清单后，仍需在目标卡上确认实际选中的实现。

从仓库根目录运行 `python -m scripts.experiments.lesson0701`。默认实验只用 Python 3.11+ 标准库。

## 按问题选实验

| 小节 | 实验与产出 | 对照阅读 |
| --- | --- | --- |
| [7.1 FlashAttention 原理](01-flashattention-principles/README.md) | [分块归约注意力并核对概率、输出与掩码](01-flashattention-principles/lab.md) | [源码](01-flashattention-principles/source-walk.md) · [解答](01-flashattention-principles/exercises.md) |
| [7.2 FlashAttention 版本与接入](02-flashattention-versions-and-integration/README.md) | [校验变长因果边界并区分包、后端与内核证据](02-flashattention-versions-and-integration/lab.md) | [源码](02-flashattention-versions-and-integration/source-walk.md) · [解答](02-flashattention-versions-and-integration/exercises.md) |
| [7.3 注意力后端选择](03-selecting-an-attention-backend/README.md) | [构造能力矩阵并追踪自动选择与显式拒绝](03-selecting-an-attention-backend/lab.md) | [源码](03-selecting-an-attention-backend/source-walk.md) · [解答](03-selecting-an-attention-backend/exercises.md) |
| [7.4 MLA 与稀疏 Attention](04-mla-and-sparse-attention/README.md) | [验证潜变量吸收等价性并量化稀疏选取误差](04-mla-and-sparse-attention/lab.md) | [源码](04-mla-and-sparse-attention/source-walk.md) · [解答](04-mla-and-sparse-attention/exercises.md) |
| [7.5 Decode 与共享前缀注意力](05-decode-and-shared-prefix-attention/README.md) | [对照分页分区和共享前缀归约，扫描长度和批量](05-decode-and-shared-prefix-attention/lab.md) | [源码](05-decode-and-shared-prefix-attention/source-walk.md) · [解答](05-decode-and-shared-prefix-attention/exercises.md) |
| [7.6 线性层与融合算子](06-linear-layers-and-fused-kernels/README.md) | [从向量加到注意力逐级检查尾块与步长，计时小算子](06-linear-layers-and-fused-kernels/lab.md) | [源码](06-linear-layers-and-fused-kernels/source-walk.md) · [解答](06-linear-layers-and-fused-kernels/exercises.md) |
| [7.7 Kernel 选择与调优](07-kernel-selection-and-tuning/README.md) | [复核量化布局、切分形状与调优成本](07-kernel-selection-and-tuning/lab.md) | [源码](07-kernel-selection-and-tuning/source-walk.md) · [解答](07-kernel-selection-and-tuning/exercises.md) |

下表把正文与实验验收分开。✅ 表示所列实验已验收，🧩 表示已有可复现结果，仍有设备或扩展路径待验。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 7.1 | [FlashAttention 原理](01-flashattention-principles/README.md) | 分块归约注意力并核对概率、输出与掩码 | 🧩 | 完整课程 |
| 7.2 | [FlashAttention 版本与接入](02-flashattention-versions-and-integration/README.md) | 校验变长因果边界并区分包、后端与内核证据 | 🧩 | 完整课程 |
| 7.3 | [注意力后端选择](03-selecting-an-attention-backend/README.md) | 构造能力矩阵并追踪自动选择与显式拒绝 | 🧩 | 完整课程 |
| 7.4 | [MLA 与稀疏 Attention](04-mla-and-sparse-attention/README.md) | 验证潜变量吸收等价性并量化稀疏选取误差 | 🧩 | 完整课程 |
| 7.5 | [Decode 与共享前缀注意力](05-decode-and-shared-prefix-attention/README.md) | 对照分页分区和共享前缀归约，扫描长度和批量 | 🧩 | 完整课程 |
| 7.6 | [线性层与融合算子](06-linear-layers-and-fused-kernels/README.md) | 从向量加到注意力逐级检查尾块与步长，计时小算子 | 🧩 | 完整课程 |
| 7.7 | [Kernel 选择与调优](07-kernel-selection-and-tuning/README.md) | 复核量化布局、切分形状与调优成本 | 🧩 | 完整课程 |

<!-- END part-index -->
