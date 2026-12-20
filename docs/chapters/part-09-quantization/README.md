# Part 9 · 量化算法、格式、算子与推理系统

> **Quantization from Algorithms to Systems**

[课程总目录](../README.md) · [学习路线](../learning-paths.md) · [v1.0 总设计](design.md) · [Passport 规范](templates/model-passport.md)

**v1.0 正文完结（14/14）。** 四个 Module 从量化算法、Checkpoint 格式和算子讲到 vLLM 运行时与端到端验收。

Qwen3-8B W4A16 G128 贯穿主线；依次扩展 INT8 W8A8、硬件相关低精度路径、KV 与 MoE/并行。CPU 小矩阵 → 少量层 → 完整模型；MobileNetV2/MQBench 为经典 PTQ/QAT 支线。

从 [9.1 完整课程](01-quantization-system-overview/README.md)开始：含 zero-point 的 Q/DQ/RQ、Linear 手算、17 个 CPU 案例、两份 Passport、6 张中文图与 14 组练习。接着学习 [9.2 数值表示与张量契约](02-numerical-representations-and-tensor-contracts/README.md)：分组 Q/DQ、低精度浮点、尾组与存储开销，含 20 个 CPU 案例和 7 张中文图。随后用 [9.3 校准与误差测量](03-calibration-observers-and-error-measurement/README.md)完成 Observer、受控对照、协议记录与重构目标。[9.4 量化算法与误差控制](04-quantization-algorithms-and-error-control/README.md)进一步推导 GPTQ、比较舍入与缩放，配合可手算的 CPU 实验。另有 [9.8 CPU INT4 打包实验](08-bit-packing-serialization-and-repack/lab.md)和[专题导读](guide.md)。真实模型与 GPU 实测继续单独验收。

前置：Part 1—3 与矩阵运算；CPU 从 9.1 开始；GPU 实验补读 Part 4、7—8，MoE/并行补读 Part 11—12。

## 四个 Module

| Module | 教学范围 | 小节 |
| --- | --- | --- |
| A · Quantization Foundations | 数值、契约与校准 | 9.1—9.3 |
| B · Algorithms & Model Production | 算法、策略与模型生产 | 9.4—9.6 |
| C · Format, Packing & Kernel | 格式、packing、repack 与算子 | 9.7—9.10 |
| D · Runtime State & Systems | KV/MoE、vLLM 与端到端验证 | 9.11—9.14 |

**重点区域：9.7—9.10、9.13—9.14。** 格式、repack、kernel、vLLM 与实测收益需要完整代码和证据。

## 本篇章节

下表的进度列记录各节验收范围。9.14 的阶段成本、请求指标与 P/D 配比已完成 CPU 复算。9.6 的 LightCompress 完整 CUDA 导出，以及 9.9—9.14 的设备实验仍待验收。 [9.14 双平台手册](14-from-kernel-gains-to-end-to-end-acceleration/gpu-lab.md)

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 9.1 | [量化系统全景与术语分层](01-quantization-system-overview/README.md) | 20 个术语、17 个 CPU 案例、两份 Passport、6 张中文图与固定源码核验 | ✅ | 完整课程 |
| 9.2 | [数值表示、量化公式与张量契约](02-numerical-representations-and-tensor-contracts/README.md) | 20 个 CPU 案例、两份参数 Passport、7 张中文图、16 组练习与 512 个 FP8 位模式对照 | ✅ | 完整课程 |
| 9.3 | [Calibration、Observer 与误差测量](03-calibration-observers-and-error-measurement/README.md) | 20 个 CPU 案例、校准协议与 Passport、7 张中文图、16 组练习及 PyTorch Observer 对照 | ✅ | 完整课程 |
| 9.4 | [量化算法与误差控制](04-quantization-algorithms-and-error-control/README.md) | 23 个 CPU 案例、GPTQ 核心参考与受控对照、8 张中文图、18 组练习及 PyTorch 数学核验 | ✅ | 完整课程 |
| 9.5 | [Activation Quantization 与混合精度策略](05-activation-quantization-and-mixed-precision/README.md) | 同 W8 的三种 A8 契约、整数部分和、逐层敏感度图、27 种联合策略、约束与留出验证、12 道练习 | ✅ | 完整课程 |
| 9.6 | [量化框架、导出流程与生态](06-quantization-frameworks-and-export/README.md) | 框架对照、checkpoint 预检、公开 W4A16 产物核对和 LLM Compressor W8A8 CPU 导出；LightCompress 完整导出待验收 | 🧩 | 完整课程 |
| 9.7 | [Checkpoint Format 与 Quantized Weight ABI](07-checkpoint-formats-and-quantized-weight-abi/README.md) | 同一 INT4 Linear 的三种编码与三组故障注入、Qwen GPTQ/AWQ 非方阵投影的公开文件头核对 | ✅ | 完整课程 |
| 9.8 | [位打包、序列化与 Repack](08-bit-packing-serialization-and-repack/README.md) | 重建跨 word 黄金字节、行边界与尾部、AWQ/GPTQ-direct 双向 Repack 和 Linear 故障对照 | ✅ | 完整课程 |
| 9.9 | [Weight-only GEMV / GEMM 与调优](09-weight-only-gemv-gemm-and-tuning/README.md) | CPU W4/W8 三基线、M 扫描与工作量核算；用单卡 Triton 样例、源码分派和报告完成 GPU 消融 | 🧩 | 完整课程 |
| 9.10 | [激活量化、低精度 GEMM 与融合](10-activation-quantization-low-precision-gemm-and-fusion/README.md) | 12 组 CPU 整数部分和对照、token-local 调度、单卡 W8A8 epilogue 消融与分项报告 | 🧩 | 完整课程 |
| 9.11 | [KV Cache 量化与 Attention 协同](11-kv-cache-quantization-and-attention/README.md) | 分页 GQA、K/V 独立量化与因果截止的 28 组 CPU 对照、容量计算与单卡长上下文实验记录 | 🧩 | 完整课程 |
| 9.12 | [MoE、并行切分与量化](12-moe-parallel-sharding-and-quantization/README.md) | W4 TP 重组、固定路由 EP 放置与同预算专家精度消融、Distributed Quantization Contract | 🧩 | 完整课程 |
| 9.13 | [量化路径接入 vLLM](13-integrating-quantization-into-vllm/README.md) | 固定 Qwen3-8B-AWQ 文件头与 vLLM 源码，复现 CPU 装载、Repack、故障对照并追踪单卡的四级证据 | 🧩 | 完整课程 |
| 9.14 | [从算子收益到端到端推理加速](14-from-kernel-gains-to-end-to-end-acceleration/README.md) | 复算阶段成本、两条同负载 Goodput 轨迹和八卡 P/D 分配，分别填写 A100/C500 端到端报告 | 🧩 | 完整课程 |

<!-- END part-index -->

## 写作与验收

每节沿用[15 项统一结构](templates/lesson.md)，每个实验维护[模型 Passport](templates/model-passport.md)。课程进度、CPU/源码验证、A100/C500/多卡实测分开标记。
