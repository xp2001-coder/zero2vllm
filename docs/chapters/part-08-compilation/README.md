# Part 8 · 编译、CUDA Graph 与执行优化

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 3、6、7。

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
| 8.7 | [多模态图与编译排错](07-multimodal-graphs-and-compilation-debugging/README.md) | 对齐图执行结果并保存最小失败场景 | 📋 | 教学骨架 |

<!-- END part-index -->
