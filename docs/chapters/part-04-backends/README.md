# Part 4 · CUDA 与 MACA 单卡基线

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 0、1、3。

从可复算的流式事件开始，分别检查 A100 与 C500，最后用同一份输入复核两个平台。只有一张卡时，先完成对应的环境、离线和在线记录。只有 CPU 时，可以复现断流、版本冲突与数值分叉。真机路径需要另存设备、镜像和请求证据。

从仓库根目录运行 `python -m scripts.experiments.lesson0401`。默认实验只用 Python 3.11+ 标准库。

## 按问题选实验

| 小节 | 实验与产出 | 对照阅读 |
| --- | --- | --- |
| [4.1 CUDA 路径与 A100 基线](01-the-cuda-path-and-a100-baseline/README.md) | [核对 A100 环境，采集离线生成和流式请求](01-the-cuda-path-and-a100-baseline/lab.md) | [源码](01-the-cuda-path-and-a100-baseline/source-walk.md) · [解答](01-the-cuda-path-and-a100-baseline/exercises.md) |
| [4.2 MACA 路径与 C500 基线](02-the-maca-path-and-c500-baseline/README.md) | [核对 MACA 插件与库版本，采集 C500 独立基线](02-the-maca-path-and-c500-baseline/lab.md) | [源码](02-the-maca-path-and-c500-baseline/source-walk.md) · [解答](02-the-maca-path-and-c500-baseline/exercises.md) |
| [4.3 两个平台上的同一个实验](03-the-same-experiment-on-two-platforms/README.md) | [对齐双端输入与采样，定位首个分叉后复核吞吐](03-the-same-experiment-on-two-platforms/lab.md) | [源码](03-the-same-experiment-on-two-platforms/source-walk.md) · [解答](03-the-same-experiment-on-two-platforms/exercises.md) |

下表把正文与实验验收分开。✅ 表示所列实验已验收，🧩 表示已有可复现结果，仍有设备或扩展路径待验。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 4.1 | [CUDA 路径与 A100 基线](01-the-cuda-path-and-a100-baseline/README.md) | 核对 A100 环境，采集离线生成和流式请求 | 🧩 | 完整课程 |
| 4.2 | [MACA 路径与 C500 基线](02-the-maca-path-and-c500-baseline/README.md) | 核对 MACA 插件与库版本，采集 C500 独立基线 | 🧩 | 完整课程 |
| 4.3 | [两个平台上的同一个实验](03-the-same-experiment-on-two-platforms/README.md) | 对齐双端输入与采样，定位首个分叉后复核吞吐 | 🧩 | 完整课程 |

<!-- END part-index -->
