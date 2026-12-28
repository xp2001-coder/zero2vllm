# Part 8 · 编译、CUDA Graph 与执行优化

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 3、6、7。

从一次重复编译追到图回放、算子融合和平台分派。8.1 有实际 PyTorch CPU 捕获记录，8.2—8.7 用可逐步复算的实验解释开销和故障。设备图、通信和内核执行另需实测。遇到跨请求才出现的错误，可以从最后一节反查。

从仓库根目录运行 `python -m scripts.experiments.lesson0801`。默认实验只用 Python 3.11+ 标准库。

## 按问题选实验

| 小节 | 实验与产出 | 对照阅读 |
| --- | --- | --- |
| [8.1 torch.compile 集成](01-torch-compile-integration/README.md) | [比较 guard 失效与断图，实测 CPU 上 FX 图的捕获次数](01-torch-compile-integration/lab.md) | [源码](01-torch-compile-integration/source-walk.md) · [解答](01-torch-compile-integration/exercises.md) |
| [8.2 CUDA Graph 执行模式](02-cuda-graph-execution-modes/README.md) | [对照五种图模式，核算启动、输入占用和回退](02-cuda-graph-execution-modes/lab.md) | [源码](02-cuda-graph-execution-modes/source-walk.md) · [解答](02-cuda-graph-execution-modes/exercises.md) |
| [8.3 形状特化与编译缓存](03-shape-specialization-and-compilation-caches/README.md) | [区分跨进程编译命中、重新捕获和稳态复用](03-shape-specialization-and-compilation-caches/lab.md) | [源码](03-shape-specialization-and-compilation-caches/source-walk.md) · [解答](03-shape-specialization-and-compilation-caches/exercises.md) |
| [8.4 计算融合 Pass](04-compute-fusion-passes/README.md) | [核对融合前后的逐行 scale、INT8 结果与旁路写回](04-compute-fusion-passes/lab.md) | [源码](04-compute-fusion-passes/source-walk.md) · [解答](04-compute-fusion-passes/exercises.md) |
| [8.5 通信融合与 Async TP](05-communication-fusion-and-async-tp/README.md) | [画出分块通信依赖，复算隐藏比例和净节省](05-communication-fusion-and-async-tp/lab.md) | [源码](05-communication-fusion-and-async-tp/source-walk.md) · [解答](05-communication-fusion-and-async-tp/exercises.md) |
| [8.6 优化级别、CustomOp 与 vLLM IR](06-optimization-levels-customop-and-vllm-ir/README.md) | [沿 RMSNorm 追踪优化默认值、提供方与参数匹配](06-optimization-levels-customop-and-vllm-ir/lab.md) | [源码](06-optimization-levels-customop-and-vllm-ir/source-walk.md) · [解答](06-optimization-levels-customop-and-vllm-ir/exercises.md) |
| [8.7 多模态图与编译排错](07-multimodal-graphs-and-compilation-debugging/README.md) | [复现跨批旧值，缩减视觉编码器失败序列并校验修复](07-multimodal-graphs-and-compilation-debugging/lab.md) | [源码](07-multimodal-graphs-and-compilation-debugging/source-walk.md) · [解答](07-multimodal-graphs-and-compilation-debugging/exercises.md) |

下表把正文与实验验收分开。✅ 表示所列实验已验收，🧩 表示已有可复现结果，仍有设备或扩展路径待验。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 8.1 | [torch.compile 集成](01-torch-compile-integration/README.md) | 比较 guard 失效与断图，实测 CPU 上 FX 图的捕获次数 | 🧩 | 完整课程 |
| 8.2 | [CUDA Graph 执行模式](02-cuda-graph-execution-modes/README.md) | 对照五种图模式，核算启动、输入占用和回退 | 🧩 | 完整课程 |
| 8.3 | [形状特化与编译缓存](03-shape-specialization-and-compilation-caches/README.md) | 区分跨进程编译命中、重新捕获和稳态复用 | 🧩 | 完整课程 |
| 8.4 | [计算融合 Pass](04-compute-fusion-passes/README.md) | 核对融合前后的逐行 scale、INT8 结果与旁路写回 | 🧩 | 完整课程 |
| 8.5 | [通信融合与 Async TP](05-communication-fusion-and-async-tp/README.md) | 画出分块通信依赖，复算隐藏比例和净节省 | 🧩 | 完整课程 |
| 8.6 | [优化级别、CustomOp 与 vLLM IR](06-optimization-levels-customop-and-vllm-ir/README.md) | 沿 RMSNorm 追踪优化默认值、提供方与参数匹配 | 🧩 | 完整课程 |
| 8.7 | [多模态图与编译排错](07-multimodal-graphs-and-compilation-debugging/README.md) | 复现跨批旧值，缩减视觉编码器失败序列并校验修复 | 🧩 | 完整课程 |

<!-- END part-index -->
