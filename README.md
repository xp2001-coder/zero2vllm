<div align="center">
  <img src="docs/assets/zero2vllm-banner.webp" alt="zero2vllm：理解推理，手写算子" width="100%">
  <h1>zero2vllm</h1>
  <p>
    <a href="README.md"><img src="https://img.shields.io/badge/简体中文-2563eb?style=for-the-badge" alt="简体中文"></a>
    <a href="README_en.md"><img src="https://img.shields.io/badge/English-6b7280?style=for-the-badge" alt="English"></a>
  </p>
  <h3>📚《从零手搓 vLLM》</h3>
  <p><em>从理解大模型如何生成，理解其推理过程中的缓存与调度，到手写算子以及对应的优化手段，让我们更能彻底地理解vLLM。</em></p>
</div>

<div align="center">
  <a href="https://github.com/xp2001-coder/zero2vllm/stargazers"><img src="https://img.shields.io/github/stars/xp2001-coder/zero2vllm?style=flat&amp;logo=github" alt="GitHub stars"></a>
  <a href="https://github.com/xp2001-coder/zero2vllm/forks"><img src="https://img.shields.io/github/forks/xp2001-coder/zero2vllm?style=flat&amp;logo=github" alt="GitHub forks"></a>
  <a href="https://github.com/xp2001-coder/zero2vllm"><img src="https://img.shields.io/badge/GitHub-Project-2563eb?style=flat&amp;logo=github" alt="GitHub 项目"></a>
  <img src="https://img.shields.io/badge/README-中文%20%7C%20English-16a34a?style=flat" alt="中英文 README">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat&amp;logo=python&amp;logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/GPU_targets-A100%20%7C%20C500-0f766e?style=flat" alt="GPU 实验目标：A100 与 C500">
  <a href="docs/README.md"><img src="https://img.shields.io/badge/课程导航-开始阅读-2563eb?style=flat&amp;logo=gitbook&amp;logoColor=white" alt="课程导航"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey?style=flat" alt="CC BY-NC-SA 4.0"></a>
</div>

<div align="center">
  <p>推理原理 · 量化算子 · CPU 入门 · NVIDIA CUDA / 沐曦 MACA</p>
  <p>从最小实验出发，逐步构建教学推理引擎，再深入真实 vLLM 源码。</p>
</div>

---

[第一次来](#第一次来从这里开始) · [快速开始](#快速开始) · [课程大纲](#课程大纲) · [特性与优化地图](#特性与优化地图) · [学习路线](#学习路线) · [框架阅读地图](#框架阅读地图) · [当前进度](#当前进度) · [参与贡献](#参与贡献)

[文档导航](docs/README.md) · [开发路线](docs/engineering/roadmap.md) · [更新记录](CHANGELOG.md) · [使用许可](LICENSE)

<!-- BEGIN lesson-count -->

**19 篇 · 正文 95/135 节**　[课程目录与实验验收](docs/chapters/README.md) · [学习路线](docs/chapters/learning-paths.md)

<!-- END lesson-count -->

**模型架构解读**从真实模型出发，追踪架构如何影响计算、缓存和算子。首篇用 CPU 实验复算 DeepSeek-V4.1-Flash 的 890 B/token 全局 KV，并对照 vLLM 与 DeepInfer 的实现。 [专题目录](docs/topics/model-architectures/README.md) · [DeepSeek-V4.1-Flash](docs/topics/model-architectures/deepseek-v41-flash/README.md)

**Part 9 量化篇 · v1.0 正文完结（14/14）。** 课程从算法、格式和算子讲到 vLLM 接入与服务验收。已发布 CPU 实验、固定版本源码追踪和双平台手册，A100/C500 实测仍待补齐。 [量化篇目录](docs/chapters/part-09-quantization/README.md) · [终章验收](docs/chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/README.md)

**Part 10 推测解码篇 · 正文完结（9/9）。** 从拒绝采样到缓存回退，最后用同一批请求对照接受率、解码耗时与达标吞吐。CPU 实验已验证，A100/C500 待实测。 [推测解码篇目录](docs/chapters/part-10-speculation/README.md) · [10.9 接受率与真实收益](docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/README.md)

> **课程建设中。** Part 1 的 1.1—1.6 已提供完整正文、CPU 代码、操作命令、练习答案和统一检查入口；另有 INT4 Linear 实验、7 篇专题导读和双后端配置模板。2.1—2.7 的模型构建、真实权重加载、请求生命周期、迭代调度、CPU 张量分页、前缀共享与 HTTP 流式服务已完成 CPU 验证，3.1—3.5 已提供固定版本源码阅读、调度/KV 与执行张量实验、Runner 演进、配置解析及 CPU 静态核验。9.1 已提供含 zero-point 的量化/反量化/重量化、模型 Passport、6 张中文图与 17 个 CPU 案例。9.2 进一步提供非方阵分组 Q/DQ、FP8/FP4 表示、尾组补零与有效位宽计算，含 20 个 CPU 案例和 7 张中文图。9.3 已补充校准协议、Observer、有效 token 预算及权重/层/任务误差对照。9.4 已补充量化误差控制推导、GPTQ 核心参考、缩放/旋转与 STE 实验。9.5 已交付 INT8 激活量化、整数部分和及 27 种混合精度策略的 CPU 对照。13.1已提供PD适用边界正文、2张中文示意图、6组合成请求轨迹、SLO分析器与9组练习。13.2进一步补齐P/D测量合同、客户端门限回放、8组协议审计和10组练习。第13篇面向工程师，12节覆盖P/D性能建模、SLO配比、Mooncake/KV系统、Dynamo与llm-d控制面，以及生产运维验收。全部 135 节已有独立目录；后续引擎功能逐节推进，A100/C500 的 GPU 实验尚待实机验证。

## 第一次来，从这里开始

根据已有基础选一个入口，完成后再沿[学习路线](docs/chapters/learning-paths.md)深入。课程的完整范围保留在后面的 **19 篇、135 章**大纲中。

| 你的起点 | 第一份材料 | 做完后得到什么 |
| --- | --- | --- |
| 会 Python，想理解推理 | [第一课：从 token 到下一步预测](docs/chapters/part-01-inference/01-next-token/README.md) | 手算一次 Attention，解释最后一行 logits 怎样选出下一个 token |
| 已用过模型部署，想读源码 | [请求、状态与张量](docs/chapters/part-03-vllm/guide.md) | 一张请求调用链，分清调度决策与模型执行 |
| 做量化或想写算子 | [CPU INT4 Linear 实验](docs/chapters/part-09-quantization/08-bit-packing-serialization-and-repack/lab.md) → [量化导读](docs/chapters/part-09-quantization/guide.md) | 一份位布局、误差和存储报告，再推进到 GPU 内核 |
| 已有可用 GPU 环境，想做优化 | [实验规范](docs/engineering/experiments.md) → [Profiling 导读](docs/chapters/part-08-compilation/guide.md) | 一份固定负载的实验设计，区分正确性、质量与性能 |

首次学习可按[现有材料的短路线](docs/chapters/learning-paths.md#先用现有材料走通一条短路线)推进。算法统一在 **9.4 量化算法与误差控制**，量化主线重点是策略、数据布局、算子实现、内核调优与 vLLM 接入。

**完整学习第一篇：**[Part 1 学习与命令总表](docs/chapters/part-01-inference/README.md)，从生成原理走到缓存、性能指标、模型结构和采样正确性。

**继续第二篇：**[2.1 构建最小 PyTorch 模型](docs/chapters/part-02-engine/01-pytorch-model/README.md)，在 CPU 上运行两层 Decoder，逐层对齐 RMSNorm、RoPE、Attention 与 SwiGLU。

接着学习 [2.2 加载真实模型权重](docs/chapters/part-02-engine/02-loading-real-model-weights/README.md)：加载固定版本的 SmolLM2-135M，理解权重布局、GQA、RoPE 和共享参数，在 CPU 上与 Transformers 逐层对齐。

再通过 [2.3 请求与缓存生命周期](docs/chapters/part-02-engine/03-request-and-cache-lifecycles/README.md)处理完成、取消与异常，观察独立缓存和运行额度如何回收。
随后在 [2.4 静态与连续批处理](docs/chapters/part-02-engine/04-from-static-to-continuous-batching/README.md)中让调度器选择每轮工作，比较补位、等待与输出间隔。
在 [2.5 分页缓存](docs/chapters/part-02-engine/05-paged-caching/README.md)中把物理块池接到 K/V 张量，验证地址映射、因果读取和释放复用。
继续在 [2.6 前缀缓存](docs/chapters/part-02-engine/06-prefix-caching/README.md)中让请求复用真实 K/V，用冷暖对照、分叉请求与内存压力解释命中、共享和逐出。
在 [2.7 HTTP 与流式输出](docs/chapters/part-02-engine/07-http-and-streaming-output/README.md)中，从 HTTP 和异步编程基础开始，把引擎接到真实本机服务，检查客户端慢读、断连、超时与错误收尾。

继续阅读 [3.1 vLLM 请求旅程](docs/chapters/part-03-vllm/01-a-request-s-journey-through-vllm/README.md)与 [3.2 调度与 KV 管理](docs/chapters/part-03-vllm/02-scheduling-and-kv-management-in-vllm/README.md)：沿固定源码追踪请求，再手算和回放逐轮调度、块分配、共享引用与抢占。随后在 [3.3 模型执行与注意力后端](docs/chapters/part-03-vllm/03-model-execution-and-attention-backends/README.md)把计划变成张量，核对数值和输出归属。继续在 [3.4 Runner 演进](docs/chapters/part-03-vllm/04-v1-and-modelrunner-evolution/README.md)理解状态组织与图模式，再用 [3.5 配置解析](docs/chapters/part-03-vllm/05-resolving-configuration-and-capabilities/README.md)追踪最终参数。这些基础部分不依赖 GPU。

其余学习入口见[七篇专题导读](docs/references/topic-guides.md)。课程总表统计正文进度，各节另列实验验收范围。

## 为什么做这门课

调用模型生成一句话，是理解推理系统的起点。继续往下看，还会遇到许多具体问题：

- 为什么读入一段长文本，与逐个生成 token，表现出不同的性能瓶颈？
- 历史 token 的 K/V 应该怎样保存？并发请求增加时，显存又该如何分配？
- 一个请求提前结束后，新的请求怎样进入正在运行的批次？
- 同一份模型切换到另一种 GPU，哪些逻辑可以共用，哪些算子和依赖需要适配？
- 怎样用正确性检查和性能数据判断一次修改是否有效？

**zero2vllm 围绕这些问题组织课程，以 vLLM 为主要源码学习对象。** 我们从可手算的小例子开始，逐步实现模型前向、生成循环、KV Cache、调度和服务，再把教学实现与真实推理框架对应起来。

课程采用“**问题 → 原理 → 最小实现 → 实验 → 源码对应**”的学习方式。各章围绕可以运行、观察或检查的结果组织，进阶部分再讨论性能与平台差异；已交付的内容以各章状态为准。

## 你将学到什么

以下是完整课程的建设目标，已完成内容见[当前进度](#当前进度)。

- **理解推理过程**：串起 Tokenizer、Attention、Prefill、Decode 与逐 token 生成。
- **构建教学引擎**：从简单循环走到缓存管理、连续批处理、分页缓存和流式服务。
- **阅读 vLLM 源码**：追踪请求入口、调度器、KV 管理、模型执行与注意力后端。
- **系统学习优化策略**：APC、FlashAttention、编译与图执行、权重/激活/KV 量化、推测解码和 DBO。
- **掌握分布式设计**：TP、PP、DP、EP、CP、PCP、DCP、SP，以及 MoE、KV 传输与分离式部署。
- **认识完整服务能力**：多模态、Pooling、LoRA、结构化输出、工具调用、推理输出、权重更新与运维。
- **设计可信的实验**：比较输出正确性，测量首响应、生成速度、吞吐与尾延迟。
- **理解跨平台适配**：在 CUDA 与 MACA 两条路径中辨认公共逻辑、运行环境和算子差异。
- **学习工程协作**：固定实验版本，整理最小复现，阅读补丁并验证改动。

## 适合谁

**学生与初学者**：会写基础 Python，希望理解推理系统如何工作。可以从 CPU 实验开始，沿基础路线学习；矩阵乘法、PyTorch 与 Transformer 的必要知识会在课程中补充。

**有基础的工程师**：已了解 PyTorch 或模型部署，希望进一步掌握调度、缓存、源码、性能分析和国产 GPU 适配。可以按问题进入相应章节的工程进阶部分。

前置知识：

- 必需：Python 的函数、类、列表和基本调试。
- 建议：了解矩阵运算、神经网络前向计算；进入真实模型章节前熟悉基础 PyTorch。
- 按需学习：CUDA/GPU 编程、C++ 和底层算子，在后端与优化专题中逐步引入。

## 学习路线

| 路线 | 从哪里进入 | 主线与阶段产出 |
| --- | --- | --- |
| 学生 | CPU 引导实验，0.1/0.3 与 Part 1 | 数学参考 → 请求/缓存模拟 → 真实小模型 → vLLM 映射；逐步交付可解释的教学引擎 |
| 工程师 | 固定一种平台基线，提前使用 Part 17 的测量方法 | 调用链与瓶颈 → 单项优化 → 组合回归 → 平台与分布式扩展 |
| 量化方向 | 建立基线后，从 9.1/9.2 契约与 9.5 策略进入 | 张量契约 → Q/DQ 与打包 → 量化 GEMV/GEMM → 调优 → vLLM 接入与服务消融 |

具体章节顺序、阶段交付物、GPU 条件与交叉章节分工见[学习路线](docs/chapters/learning-paths.md)。每章共用基础正文，附工程进阶与平台说明；完整技术范围见[课程目录](docs/chapters/README.md)。

**现在就能做：**完成 Part 1 六节与 2.1—2.7 CPU 实验，继续运行 INT4 Linear 实验，阅读专题导读、检查逻辑块分配和配置模板。2.2 的真实权重实验不需要 GPU；0.2 的 vLLM 生成体验可后置。

### 根据手头硬件选择实验

| 手头的环境 | 可以从哪里开始 | 后续实践 |
| --- | --- | --- |
| 普通电脑 CPU | 当前的因果 Attention、KV Cache 实验与逻辑块模拟，完成 CPU 代码练习 | 学习基础原理，分析已有实验记录 |
| 可用的 NVIDIA GPU | 在所选版本与显存允许时运行小模型 | 沿 CUDA 路径完成 GPU 章节 |
| 沐曦 C500 | 使用对应的官方软件栈 | 沿 MACA 路径完成 GPU 章节 |

**A100 和 C500 是我们首批计划验证的设备。** 学生可以只选择一种 GPU 路径；最低显存要求会随具体模型和实验的实测结果公布。

## 快速开始

### 1. 完成第一课：从 token 到下一步预测

需要 **Python 3.11+**。在仓库根目录执行，不需要第三方包、模型下载或 GPU：

```bash
python -m zero2vllm next-token-demo --output .local/runs/part-01-inference/01-next-token/default.json
```

从五个教学词项和二维向量开始，逐项观察 Embedding、Q/K/V、因果 Attention、logits 和生成循环。默认输入“我 喜欢”，第一步选中 ID `2`；`verification.passed` 应为 `true`。权重是为手算设置的，没有训练语言能力。

阅读[第一课正文与五道练习](docs/chapters/part-01-inference/01-next-token/README.md)，对照[实际运行结果](docs/chapters/part-01-inference/01-next-token/results/initial-baseline.json)。预计 60—90 分钟完成手算、实验和自查。

整篇六节的命令、参数说明和练习见 [Part 1 总表](docs/chapters/part-01-inference/README.md)。一次运行 28 个案例、全套测试与文档检查：

```bash
python -m scripts.experiments.part01
```

结果保存在 `.local/runs/part-01-inference/summary.json` 及各案例文件中。性能指标使用标明来源的模拟时间线，容量/Roofline 为假设估算，均不代表 GPU 实测。

### 2. 继续观察 KV Cache

下载并解压仓库，或克隆到本地后，在包含 `pyproject.toml` 的根目录执行。需要 **Python 3.11+**，无需下载模型或安装第三方包。

```bash
python -m zero2vllm demo
```

这个实验使用固定随机权重的单头 Attention 模型，分别运行“完整重算”和“使用 KV Cache”的生成过程，比较每一步整个词表上的输出分数（logits）。

默认输入 4 个 token，生成 8 个新 token。检查结果：

| 检查项 | 预期 |
| --- | --- |
| 生成的 token ID | 两条路径一致 |
| 最大 logits 误差 | 不超过 `1e-12` |
| Q/K/V 投影处理的位置数 | 完整重算 60，缓存路径 11 |

这是用于学习计算过程的小模型，token ID 没有自然语言含义；投影位置计数也不能直接换算为 GPU 加速倍数。

继续阅读[引导实验：KV Cache 前后是否计算一致](docs/chapters/part-01-inference/03-kv-cache/lab.md)，或查看[已运行的结果](docs/chapters/part-01-inference/03-kv-cache/results/initial-baseline.json)。

### 3. 保存结果与运行检查

```bash
python -m zero2vllm demo --output .local/runs/part-01-inference/03-kv-cache/cpu-kv-cache.json
python -m unittest discover -s tests -v
```

试着改变 prompt 或输出长度，先预测重复计算量，再检查结果。

### 4. 量化方向：运行 INT4 Linear

```bash
python -m zero2vllm quant-demo --output .local/runs/part-09-quantization/08-bit-packing-serialization-and-repack/cpu-int4-linear.json
```

这是 CPU 数学参考，包含沿 K 分组的 Q/DQ、有符号 INT4 打包、尾组和奇数打包。报告分别记录实现误差、量化误差与 scale 的存储开销。学完后可沿 9.13 追到 vLLM 的加载、Repack 和 Kernel 分派。 [CPU 实验](docs/chapters/part-09-quantization/08-bit-packing-serialization-and-repack/lab.md) · [vLLM 接入](docs/chapters/part-09-quantization/13-integrating-quantization-into-vllm/README.md)

### 5. 准备 GPU 路径

```bash
python -m zero2vllm doctor --output .local/environment/host.json
python -m zero2vllm profile configs/platforms/cuda/a100.toml
python -m zero2vllm profile configs/platforms/maca/c500.toml
```

这一步用于整理环境信息和检查配置。模板会列出尚未填写的实际版本；配置完整后可预览容器内的启动参数。正式部署步骤随 A100、C500 实机验证补齐，见[双后端环境与配置](docs/platforms/README.md)。

## 课程大纲

<!-- BEGIN course-outline -->

本版共 **19 篇、135 节**。每节有独立目录。前置知识、练习产出和设备条件见[详细课程目录](docs/chapters/README.md)。

**正文状态**　✅ 表示本版已收录完整正文。实验验收单独记录，涉及 GPU 和集群的项目以实测记录为准。

[✅ CPU 引导实验：KV Cache 前后是否计算一致](docs/chapters/part-01-inference/03-kv-cache/lab.md)

[✅ CPU 量化实验：INT4 打包、分组缩放与 Linear](docs/chapters/part-09-quantization/08-bit-packing-serialization-and-repack/lab.md)

| 篇 | 专题范围 | 正文已发布 / 总节数 |
| --- | --- | --- |
| [Part 0](docs/chapters/part-00-orientation/README.md) | 开始之前 | 3/3 |
| [Part 1](docs/chapters/part-01-inference/README.md) | 理解大模型推理 | 6/6 |
| [Part 2](docs/chapters/part-02-engine/README.md) | 从零构建教学推理引擎 | 7/7 |
| [Part 3](docs/chapters/part-03-vllm/README.md) | 走进真实 vLLM | 5/5 |
| [Part 4](docs/chapters/part-04-backends/README.md) | CUDA 与 MACA 单卡基线 | 3/3 |
| [Part 5](docs/chapters/part-05-kv-cache/README.md) | KV Cache、Prefix Cache 与长上下文 | 9/9 |
| [Part 6](docs/chapters/part-06-scheduling/README.md) | 调度、批处理与重叠执行 | 6/6 |
| [Part 7](docs/chapters/part-07-attention/README.md) | Attention 与高性能算子 | 7/7 |
| [Part 8](docs/chapters/part-08-compilation/README.md) | 编译、CUDA Graph 与执行优化 | 7/7 |
| [Part 9](docs/chapters/part-09-quantization/README.md) | 量化算法、格式、算子与推理系统 | 14/14 |
| [Part 10](docs/chapters/part-10-speculation/README.md) | Speculative Decoding 推测解码 | 9/9 |
| [Part 11](docs/chapters/part-11-parallelism/README.md) | 并行切分与分布式执行 | 10/10 |
| [Part 12](docs/chapters/part-12-moe/README.md) | MoE 与通信优化 | 6/6 |
| [Part 13](docs/chapters/part-13-disaggregation/README.md) | 分布式推理工程：PD 分离、KV 系统与集群调度 | 3/12 |
| [Part 14](docs/chapters/part-14-model-types/README.md) | 模型类型、多模态与适配器 | 0/7 |
| [Part 15](docs/chapters/part-15-serving/README.md) | 服务接口与生成能力 | 0/7 |
| [Part 16](docs/chapters/part-16-weight-loading/README.md) | 权重加载、内存与 RL 推理生命周期 | 0/6 |
| [Part 17](docs/chapters/part-17-profiling/README.md) | 评测、性能分析与优化方法 | 0/6 |
| [Part 18](docs/chapters/part-18-deployment/README.md) | 平台扩展、部署生态与开源贡献 | 0/5 |

<details>
<summary>Part 0 · 开始之前（3 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 0.1 [读者路线与环境准备](docs/chapters/part-00-orientation/01-learning-paths-and-environment-setup/README.md) | Python、Linux、容器、驱动/运行时/框架版本、CPU 与双后端路线 | ✅ 已发布 |
| 0.2 [第一次模型生成](docs/chapters/part-00-orientation/02-your-first-model-generation/README.md) | 离线 LLM、在线服务、流式请求、Tokenizer 与 chat template | ✅ 已发布 |
| 0.3 [实验与源码工作方法](docs/chapters/part-00-orientation/03-working-with-experiments-and-source-code/README.md) | 固定 revision、阅读配置/日志/调用链、最小复现与原始数据 | ✅ 已发布 |

来源与阅读入口：[Datawhale zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang) · [vLLM Quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/) · [GPU 安装与设备条件](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)。

</details>

<details>
<summary>Part 1 · 理解大模型推理（6 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 1.1 [从 token 到下一步预测](docs/chapters/part-01-inference/01-next-token/README.md) | Tokenizer、Embedding、Transformer、因果 Attention、LM Head | ✅ 已发布 |
| 1.2 [Prefill 与 Decode](docs/chapters/part-01-inference/02-prefill-decode/README.md) | 计算密集/带宽密集、HBM/SRAM、Roofline、算术强度 | ✅ 已发布 |
| 1.3 [KV Cache 的作用](docs/chapters/part-01-inference/03-kv-cache/README.md) | 缓存更新、位置偏移、MHA/MQA/GQA、每 token 显存 | ✅ 已发布 |
| 1.4 [如何读性能结果](docs/chapters/part-01-inference/04-performance-metrics/README.md) | TTFT、TPOT、ITL、吞吐、Goodput、P50/P95/P99、排队 | ✅ 已发布 |
| 1.5 [模型结构与长上下文基础](docs/chapters/part-01-inference/05-model-structures/README.md) | RoPE、ALiBi、Sliding Window、MLA、稀疏/线性 Attention、SSM | ✅ 已发布 |
| 1.6 [采样与数值正确性](docs/chapters/part-01-inference/06-sampling-correctness/README.md) | Greedy、temperature、top-k/top-p/min-p、penalty、seed、EOS/stop | ✅ 已发布 |

来源与阅读入口：[模型支持与任务](https://docs.vllm.ai/en/stable/models/supported_models/) · [Generative Models](https://docs.vllm.ai/en/stable/models/generative_models/) · [Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)。

</details>

<details>
<summary>Part 2 · 从零构建教学推理引擎（7 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 2.1 [构建最小 PyTorch 模型](docs/chapters/part-02-engine/01-pytorch-model/README.md) | 模型前向、生成循环、RMSNorm/RoPE/MLP、与 CPU 参考对齐 | ✅ 已发布 |
| 2.2 [加载真实模型权重](docs/chapters/part-02-engine/02-loading-real-model-weights/README.md) | 配置与 revision、safetensors、权重映射与共享、Tokenizer、GQA/RoPE 布局、逐层对齐 | ✅ 已发布 |
| 2.3 [请求与缓存生命周期](docs/chapters/part-02-engine/03-request-and-cache-lifecycles/README.md) | 请求状态、准入额度、取消边界、异常回收、独立 KV 与共享模型 | ✅ 已发布 |
| 2.4 [从静态批处理到连续批处理](docs/chapters/part-02-engine/04-from-static-to-continuous-batching/README.md) | 静态组与逐轮补位、三种预算、FIFO 阻塞、轮转公平性、首项与输出间隔 | ✅ 已发布 |
| 2.5 [分页缓存](docs/chapters/part-02-engine/05-paged-caching/README.md) | 块表与 slot 映射、CPU KV 张量、有效前缀、整块准入、隔离与回收 | ✅ 已发布 |
| 2.6 [前缀缓存](docs/chapters/part-02-engine/06-prefix-caching/README.md) | 完整前缀匹配、末块重算、真实 KV 共享、引用计数、哈希隔离与 LRU 逐出 | ✅ 已发布 |
| 2.7 [HTTP 与流式输出](docs/chapters/part-02-engine/07-http-and-streaming-output/README.md) | HTTP/SSE 基础、异步输出、有界队列、背压、断连取消与错误收尾 | ✅ 已发布 |

来源与阅读入口：[Transformers](https://github.com/huggingface/transformers) · [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) · [mini-sglang](https://github.com/sgl-project/mini-sglang) · [架构设计](https://docs.vllm.ai/en/stable/design/arch_overview/)。

</details>

<details>
<summary>Part 3 · 走进真实 vLLM（5 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 3.1 [vLLM 中一次请求的旅程](docs/chapters/part-03-vllm/01-a-request-s-journey-through-vllm/README.md) | 固定 v0.8.5 请求路径；输入、进程/线程/任务、消息结构、模型迭代、输出合并与取消回收 | ✅ 已发布 |
| 3.2 [vLLM 调度与 KV 管理](docs/chapters/part-03-vllm/02-scheduling-and-kv-management-in-vllm/README.md) | 固定 v0.8.5；token 缺口与预算、混合调度、块分配、前缀引用、队首阻塞、抢占重算与执行反馈 | ✅ 已发布 |
| 3.3 [模型执行与注意力后端](docs/chapters/part-03-vllm/03-model-execution-and-attention-backends/README.md) | 固定 v0.8.5；模型加载、权重方向与融合 QKV、输入打包、RoPE/GQA、注意力元数据、后端与候选过滤 | ✅ 已发布 |
| 3.4 [V1 与 ModelRunner 演进](docs/chapters/part-03-vllm/04-v1-and-modelrunner-evolution/README.md) | V0/V1 与 MRV1/MRV2；稳定槽位、增量写入、拷贝寿命、GPU 元数据、采样数学与图模式分派 | ✅ 已发布 |
| 3.5 [配置与能力的解析流程](docs/chapters/part-03-vllm/05-resolving-configuration-and-capabilities/README.md) | CLI/SDK 到 EngineArgs；None 与 False、V1 默认/强制规则、配置来源、预算约束与平台/运行时验证 | ✅ 已发布 |

3.1—3.5 已完成固定版本源码阅读、CPU 实验与练习。3.4 比较 v0.8.5 与 v0.17.1，其余主线固定 v0.8.5；状态、张量与配置实验不代表 GPU 执行通过。

来源与阅读入口：[架构设计](https://docs.vllm.ai/en/stable/design/arch_overview/) · [Model Runner V2](https://docs.vllm.ai/en/stable/design/model_runner_v2/) · [Hugging Face 集成](https://docs.vllm.ai/en/stable/design/huggingface_integration/) · [vLLM Features 与兼容性入口](https://docs.vllm.ai/en/stable/features/) · [OpenAI-compatible Server](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/)。

</details>

<details>
<summary>Part 4 · CUDA 与 MACA 单卡基线（3 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 4.1 [CUDA 路径与 A100 基线](docs/chapters/part-04-backends/01-the-cuda-path-and-a100-baseline/README.md) | 上游 vLLM、CUDA/PyTorch、显存规格、eager 起步、离线/在线 | ✅ 已发布 |
| 4.2 [MACA 路径与 C500 基线](docs/chapters/part-04-backends/02-the-maca-path-and-c500-baseline/README.md) | vLLM-MetaX、MACA、mcoplib、官方镜像、版本关系 | ✅ 已发布 |
| 4.3 [两个平台上的同一个实验](docs/chapters/part-04-backends/03-the-same-experiment-on-two-platforms/README.md) | 同权重/输入/采样/负载、dtype、后端差异、误差容限 | ✅ 已发布 |

来源与阅读入口：[GPU 安装与设备条件](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) · [vLLM-MetaX](https://github.com/MetaX-MACA/vLLM-metax) · [MetaX 安装](https://vllm-metax.readthedocs.io/en/stable/getting_started/installation/maca.html) · [MetaX Quickstart](https://vllm-metax.readthedocs.io/en/stable/getting_started/quickstart.html)。

</details>

<details>
<summary>Part 5 · KV Cache、Prefix Cache 与长上下文（9 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 5.1 [PagedAttention 与缓存布局](docs/chapters/part-05-kv-cache/01-pagedattention-and-cache-layouts/README.md) | 页大小、block table、slot mapping、NHD/HND 与新布局、碎片 | ✅ 已发布 |
| 5.2 [Automatic Prefix Caching](docs/chapters/part-05-kv-cache/02-automatic-prefix-caching/README.md) | APC 完整块匹配、未命中后缀计算、prefill 节省、最后 token/logits 边界；Radix 对照 | ✅ 已发布 |
| 5.3 [缓存键与共享隔离](docs/chapters/part-05-kv-cache/03-cache-keys-and-sharing-isolation/README.md) | 链式哈希、token/多模态/LoRA 标识、cache salt、哈希算法 | ✅ 已发布 |
| 5.4 [缓存生命周期与路由](docs/chapters/part-05-kv-cache/04-cache-lifecycle-and-routing/README.md) | 引用计数、LRU、逐出、抢占重算、reset、KV events、亲和路由 | ✅ 已发布 |
| 5.5 [混合模型缓存管理](docs/chapters/part-05-kv-cache/05-cache-management-for-hybrid-models/README.md) | Full/SWA/SSM 分组、Hybrid KV Cache Manager、页对齐、共享层 | ✅ 已发布 |
| 5.6 [Mamba 与线性模型状态缓存](docs/chapters/part-05-kv-cache/06-state-caching-for-mamba-and-linear-models/README.md) | Mamba1/2、GDN、卷积/SSM 状态、检查点、ReplaySSM/RecoverSSM | ✅ 已发布 |
| 5.7 [KV Offloading 与分层缓存](docs/chapters/part-05-kv-cache/07-kv-offloading-and-tiered-caching/README.md) | 原生/LMCache、GPU↔CPU、异步换入换出、存储与连接器；对象/字节命中与远端读取成本，衔接13.5/13.8 | ✅ 已发布 |
| 5.8 [上下文扩展与 KV Sharing](docs/chapters/part-05-kv-cache/08-context-extension-and-kv-sharing/README.md) | RoPE scaling/YaRN、模型长度、滑窗、跨层 KV sharing/fast prefill | ✅ 已发布 |
| 5.9 [IndexCache 与稀疏索引缓存](docs/chapters/part-05-kv-cache/09-indexcache-and-sparse-index-caching/README.md) | DSA top-k 索引跨层复用、复用频率、稀疏注意力精度 | ✅ 已发布 |

来源与阅读入口：[Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) · [Prefix Caching 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [缓存配置与 dtype 清单](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) · [Hybrid KV Cache Manager](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/) · [KV Offloading](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/) · [Context Extension](https://docs.vllm.ai/en/stable/features/context_extension/) · [IndexCache](https://docs.vllm.ai/en/stable/features/index_cache/)。

</details>

<details>
<summary>Part 6 · 调度、批处理与重叠执行（6 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 6.1 [连续批处理与调度策略](docs/chapters/part-06-scheduling/01-continuous-batching-and-scheduling-policies/README.md) | FCFS、priority、等待/运行队列、公平性、抢占与饥饿 | ✅ 已发布 |
| 6.2 [Chunked Prefill](docs/chapters/part-06-scheduling/02-chunked-prefill/README.md) | 分块预填充、混合 prefill/decode、长请求阈值、部分 prefill 预算 | ✅ 已发布 |
| 6.3 [Token 预算与显存预算](docs/chapters/part-06-scheduling/03-token-and-gpu-memory-budgets/README.md) | max_num_seqs、max_num_batched_tokens、版本中的 scheduled-token 上限、max_model_len、KV/encoder/推测预算 | ✅ 已发布 |
| 6.4 [异步调度与输出处理](docs/chapters/part-06-scheduling/04-async-scheduling-and-output-processing/README.md) | CPU/GPU overlap、输入准备、采样反馈、异步输出、取消边界 | ✅ 已发布 |
| 6.5 [DBO 与 TBO 对照](docs/chapters/part-06-scheduling/05-comparing-dbo-and-tbo/README.md) | vLLM Dual Batch Overlap、ubatch、计算/通信重叠；SGLang TBO/SBO 对照 | ✅ 已发布 |
| 6.6 [调度功能组合与演进](docs/chapters/part-06-scheduling/06-scheduling-combinations-and-evolution/README.md) | async scheduling × spec decode × graphs × PP/LoRA；旧 multi-step/best-of；混部与PD同预算对照，批处理/排队对阶段容量的影响 | ✅ 已发布 |

来源与阅读入口：[Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/) · [调度配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) · [Dual Batch Overlap](https://docs.vllm.ai/en/stable/design/dbo/) · [SGLang EP：TBO/SBO](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/expert_parallelism.mdx)。

</details>

<details>
<summary>Part 7 · Attention 与高性能算子（7 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 7.1 [FlashAttention 原理](docs/chapters/part-07-attention/01-flashattention-principles/README.md) | IO-aware tiling、online softmax、SRAM 复用、精确注意力 | ✅ 已发布 |
| 7.2 [FlashAttention 版本与接入](docs/chapters/part-07-attention/02-flashattention-versions-and-integration/README.md) | FA1/FA2/FA3/FA4、varlen、prefill/decode、设备与 dtype 条件 | ✅ 已发布 |
| 7.3 [注意力后端选择](docs/chapters/part-07-attention/03-selecting-an-attention-backend/README.md) | FlashInfer、Triton、SDPA/FlexAttention、CPU/ROCm/XPU、自动选择 | ✅ 已发布 |
| 7.4 [MLA 与稀疏 Attention](docs/chapters/part-07-attention/04-mla-and-sparse-attention/README.md) | FlashMLA、CUTLASS MLA、FlashInfer MLA、DSA/MSA、模型专用后端 | ✅ 已发布 |
| 7.5 [Decode 与共享前缀注意力](docs/chapters/part-07-attention/05-decode-and-shared-prefix-attention/README.md) | 分区归约、split-K、变长/分页、cascade attention、共享前缀 | ✅ 已发布 |
| 7.6 [线性层与融合算子](docs/chapters/part-07-attention/06-linear-layers-and-fused-kernels/README.md) | Triton vector add→reduction/Softmax→Matmul→Attention；GEMM/GEMV、RMSNorm、RoPE、SwiGLU、CUDA/CUTLASS/CuTeDSL | ✅ 已发布 |
| 7.7 [Kernel 选择与调优](docs/chapters/part-07-attention/07-kernel-selection-and-tuning/README.md) | Marlin、Machete、DeepGEMM、Humming、FlashInfer、b12x、autotune/JIT | ✅ 已发布 |

来源与阅读入口：[Attention 后端注册表](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/registry.py) · [Attention Backend 支持矩阵](https://docs.vllm.ai/en/stable/design/attention_backends/) · [FlashAttention 官方实现与版本](https://github.com/Dao-AILab/flash-attention) · [Linear/MoE Kernel 配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/kernel.py) · [CustomOp](https://docs.vllm.ai/en/stable/design/custom_op/) · [Triton Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)。

</details>

<details>
<summary>Part 8 · 编译、CUDA Graph 与执行优化（7 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 8.1 [torch.compile 集成](docs/chapters/part-08-compilation/01-torch-compile-integration/README.md) | Dynamo/FX/Inductor 与 Triton TTIR/TTGIR/目标代码；guards、断图、动态 shape、piecewise compile | ✅ 已发布 |
| 8.2 [CUDA Graph 执行模式](docs/chapters/part-08-compilation/02-cuda-graph-execution-modes/README.md) | NONE/PIECEWISE/FULL/FULL_DECODE_ONLY/FULL_AND_PIECEWISE | ✅ 已发布 |
| 8.3 [形状特化与编译缓存](docs/chapters/part-08-compilation/03-shape-specialization-and-compilation-caches/README.md) | capture sizes、padding、warmup、缓存键、recompile、启动成本 | ✅ 已发布 |
| 8.4 [计算融合 Pass](docs/chapters/part-08-compilation/04-compute-fusion-passes/README.md) | Norm+Quant、Act+Quant、Attention+Quant、QK Norm+RoPE、RoPE+KV | ✅ 已发布 |
| 8.5 [通信融合与 Async TP](docs/chapters/part-08-compilation/05-communication-fusion-and-async-tp/README.md) | GEMM/collective overlap、all-reduce+RMSNorm、SP、对称内存 | ✅ 已发布 |
| 8.6 [优化级别、CustomOp 与 vLLM IR](docs/chapters/part-08-compilation/06-optimization-levels-customop-and-vllm-ir/README.md) | 优化预设、pass 优先级、算子 dispatch/lowering、平台覆盖 | ✅ 已发布 |
| 8.7 [多模态图与编译排错](docs/chapters/part-08-compilation/07-multimodal-graphs-and-compilation-debugging/README.md) | ViT CUDA Graph、encoder compile、动态输入、回退、DBO/Spec 组合 | ✅ 已发布 |

来源与阅读入口：[torch.compile 集成](https://docs.vllm.ai/en/stable/design/torch_compile/) · [编译模式与融合 Pass](https://github.com/vllm-project/vllm/blob/main/vllm/config/compilation.py) · [CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) · [Optimization Levels](https://docs.vllm.ai/en/stable/design/optimization_levels/) · [vLLM IR](https://docs.vllm.ai/en/stable/design/vllm_ir/) · [ViT CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs_multimodal/)。

</details>

<details>
<summary>Part 9 · 量化算法、格式、算子与推理系统（14 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 9.1 [量化系统全景与术语分层](docs/chapters/part-09-quantization/01-quantization-system-overview/README.md) | 算法/方案/表示/格式/布局/算子分层；含 zero-point 的 Q/DQ/RQ、repack 区别、Linear 手算与模型 Passport | ✅ 已发布 |
| 9.2 [数值表示、量化公式与张量契约](docs/chapters/part-09-quantization/02-numerical-representations-and-tensor-contracts/README.md) | INT2/3/4/8 与 E4M3FN/E5M2/E2M1；MX/NV 块缩放；含 zero-point 的分组 Q/DQ、非方阵/尾组/scale 精度；effective bpw | ✅ 已发布 |
| 9.3 [Calibration、Observer 与误差测量](docs/chapters/part-09-quantization/03-calibration-observers-and-error-measurement/README.md) | Calibration Protocol、有效 token/mask 与独立评测；MinMax/EMA/Histogram/Percentile/MSE 搜索；权重/层/block/任务误差与输入主干 | ✅ 已发布 |
| 9.4 [量化算法与误差控制](docs/chapters/part-09-quantization/04-quantization-algorithms-and-error-control/README.md) | RTN/裁剪/舍入目标；GPTQ 的 Hessian、补偿、Cholesky、damping 与分组；AWQ 启发式缩放、rotation、FakeQuant/STE 与 PTQ/QAT | ✅ 已发布 |
| 9.5 [Activation Quantization 与混合精度策略](docs/chapters/part-09-quantization/05-activation-quantization-and-mixed-precision/README.md) | 静态/动态激活 scale、per-token/per-block、outlier 与变换；层/通道/专家敏感度；W4A16→INT8 W8A8→条件化 FP8/W4A8/FP4 | ✅ 已发布 |
| 9.6 [量化框架、导出流程与生态](docs/chapters/part-09-quantization/06-quantization-frameworks-and-export/README.md) | MQBench/PPQ、LightCompress、AutoRound、LLM Compressor、ModelOpt；算法/导出格式解耦；两条独立生产路径 | ✅ 已发布 |
| 9.7 [Checkpoint Format 与 Quantized Weight ABI](docs/chapters/part-09-quantization/07-checkpoint-formats-and-quantized-weight-abi/README.md) | GPTQ/AWQ/compressed-tensors/GGUF；qweight/qzeros/scales/g_idx；shape/dtype/axis/stride；容器、磁盘契约与执行契约 | ✅ 已发布 |
| 9.8 [位打包、序列化与 Repack](docs/chapters/part-09-quantization/08-bit-packing-serialization-and-repack/README.md) | INT4 byte/word packing；INT3/5/6/7 bit-stream/padding/block-word；序列化/读取；repack/逆变换；字节序、奇数尾部与非对齐 | ✅ 已发布 |
| 9.9 [Weight-only GEMV / GEMM 与调优](docs/chapters/part-09-quantization/09-weight-only-gemv-gemm-and-tuning/README.md) | W4A16/W8A16、显式/融合 DQ、实际乘法类型；prefill/decode shape sweep；tiling/scale/L2/共享内存/流水线/寄存器/split-K/autotune | ✅ 已发布 |
| 9.10 [激活量化、低精度 GEMM 与融合](docs/chapters/part-09-quantization/10-activation-quantization-low-precision-gemm-and-fusion/README.md) | INT8 W8A8 优先；FP8/W4A8/FP4 条件化路径；statistics/Q/GEMM/scale/DQ/epilogue 分项计时；Norm/Act+Quant 等融合 | ✅ 已发布 |
| 9.11 [KV Cache 量化与 Attention 协同](docs/chapters/part-09-quantization/11-kv-cache-quantization-and-attention/README.md) | 动态状态、写入 Q/读取 DQ、scale 生命周期；per-tensor/head/token；FP8/INT8/INT4/FP4；KIVI/KVQuant/MiKV；长上下文质量；KV量化后的线上字节/QDQ成本与PD布局契约，衔接13.5/13.9 | ✅ 已发布 |
| 9.12 [MoE、并行切分与量化](docs/chapters/part-09-quantization/12-moe-parallel-sharding-and-quantization/README.md) | TP qweight/scale/zp/g_idx 切分与 group boundary；fused QKV；专家敏感度/负载；Router/Dispatch/Grouped GEMM/Combine；EP | ✅ 已发布 |
| 9.13 [量化路径接入 vLLM](docs/chapters/part-09-quantization/13-integrating-quantization-into-vllm/README.md) | quantization_config/QuantizationConfig/get_quant_method/create_weights/load/process_weights_after_loading/apply；repack/dispatch/回退；固定源码追踪 | ✅ 已发布 |
| 9.14 [从算子收益到端到端推理加速](docs/chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/README.md) | 数值、模型质量、Kernel、模型和服务五层验收；阶段加速、启动摊销、权重/KV 内存、联合 SLO、P/D 容量配比 | ✅ 已发布 |

14 节正文均已发布。待补验收包括 9.6 的 LightCompress 完整 CUDA 导出，以及 9.9—9.14 的 A100/C500 和相关多卡实验。9.14 的合成 CPU 实验已验证，各节的验收范围见 [Part 9 目录](docs/chapters/part-09-quantization/README.md)。

每节维护 Quantized Model Passport，记录算法、数值契约、checkpoint、repack、kernel 与运行时证据。CPU 小矩阵 → 少量层 → Qwen3-8B；CNN/MQBench 为经典支线。见 [Part 9 v1.0 总设计](docs/chapters/part-09-quantization/design.md)。

来源与阅读入口：[量化与硬件矩阵](https://docs.vllm.ai/en/stable/features/quantization/) · [vLLM 量化方法与配置接口](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/base_config.py) · [Linear/MoE Kernel 配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/kernel.py) · [Triton 矩阵乘教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) · [Marlin 量化内核实现](https://github.com/IST-DASLab/marlin) · [Quantized KV Cache](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/) · [量化方法注册表](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/__init__.py) · [Online Quantization](https://docs.vllm.ai/en/stable/features/quantization/online/) · [LLM Compressor](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/)。

</details>

<details>
<summary>Part 10 · Speculative Decoding 推测解码（9 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 10.1 [Draft、Verify 与拒绝采样](docs/chapters/part-10-speculation/01-drafting-verification-and-rejection-sampling/README.md) | 因果验证的 K+1 行、p/q 接受率、正残差、首次拒绝、bonus、停止边界与分布保持 | ✅ 已发布 |
| 10.2 [N-gram 与 Suffix](docs/chapters/part-10-speculation/02-n-gram-and-suffix-methods/README.md) | prompt lookup、最长和最近匹配、Suffix 分支频次、自适应深度、ngram/ngram_gpu 与 GPU corpus | ✅ 已发布 |
| 10.3 [独立 Draft Model](docs/chapters/part-10-speculation/03-separate-draft-models/README.md) | token ID 对齐、独立权重与 KV、draft TP、逐位置接受、K 的时延与容量折中 | ✅ 已发布 |
| 10.4 [EAGLE 与 EAGLE3](docs/chapters/part-10-speculation/04-eagle-and-eagle3/README.md) | 移位 token 与目标特征、多层融合、training-time test、树掩码、vLLM 链式草稿及 checkpoint 配对 | ✅ 已发布 |
| 10.5 [MTP 与模型原生多 token 预测](docs/chapters/part-10-speculation/05-mtp-and-native-multi-token-prediction/README.md) | DeepSeek-V3 的移位监督与共享权重、Qwen3.5 的模块复用、逐位置接受率与混合模型状态回滚 | ✅ 已发布 |
| 10.6 [其他草稿与并行提案](docs/chapters/part-10-speculation/06-other-draft-methods-and-parallel-proposals/README.md) | MLP speculator、Medusa、PARD、DFlash 与 DSpark 的位置依赖，Markov 修正、speculators 格式与自定义提案 | ✅ 已发布 |
| 10.7 [动态推测与自适应验证](docs/chapters/part-10-speculation/07-dynamic-speculation-and-adaptive-verification/README.md) | 按批大小调节草稿长度、前缀存活概率、跨请求分配验证预算、图填充成本与排队尾延迟 | ✅ 已发布 |
| 10.8 [推测的缓存与执行组合](docs/chapters/part-10-speculation/08-speculation-caching-and-execution-combinations/README.md) | 拒绝后的 KV 回退、前缀复用、CUDA Graph 槽位映射、异步取消与抢占，LoRA、量化、多模态与 CP 组合 | ✅ 已发布 |
| 10.9 [接受率与真实收益](docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/README.md) | 逐请求和逐位置接受率、草稿与验证成本、加速临界点、输出吞吐与联合 SLO 达标吞吐 | ✅ 已发布 |

来源与阅读入口：[Speculative Decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/) · [推测方法与模型类型](https://github.com/vllm-project/vllm/blob/main/vllm/config/speculative.py) · [EAGLE](https://docs.vllm.ai/en/stable/features/speculative_decoding/eagle/) · [MTP](https://docs.vllm.ai/en/stable/features/speculative_decoding/mtp/) · [Dynamic Speculative Decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/dynamic_speculative_decoding/) · [Adaptive Verification](https://docs.vllm.ai/en/stable/features/speculative_decoding/adaptive_verification/)。

</details>

<details>
<summary>Part 11 · 并行切分与分布式执行（10 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 11.1 [并行维度与通信基础](docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/README.md) | TP/PP/DP/EP/CP/PCP/DCP/SP 的切分轴、rank 与通信组、All-Reduce、All-Gather、Reduce-Scatter、All-to-All 和环形通信量 | ✅ 已发布 |
| 11.2 [Tensor Parallelism](docs/chapters/part-11-parallelism/02-tensor-parallelism/README.md) | 列并行与行并行、SwiGLU 分片、词表补齐、GQA 头复制与环形归约字节 | ✅ 已发布 |
| 11.3 [Pipeline Parallelism](docs/chapters/part-11-parallelism/03-pipeline-parallelism/README.md) | PP 层切分、阶段交接、不均匀分层、微批时间线、气泡与自回归依赖 | ✅ 已发布 |
| 11.4 [Data Parallelism](docs/chapters/part-11-parallelism/04-data-parallelism/README.md) | DP 副本路由、排队与吞吐、内部/外部/混合负载均衡、稠密模型与 MoE | ✅ 已发布 |
| 11.5 [Context Parallelism 概念](docs/chapters/part-11-parallelism/05-context-parallelism-concepts/README.md) | 长序列 Q/KV 分布、因果掩码、All-Gather 与 Ring、分块 Softmax 合并、CP/SP/分块预填充 | ✅ 已发布 |
| 11.6 [Prefill Context Parallelism](docs/chapters/part-11-parallelism/06-prefill-context-parallelism/README.md) | PCP 位置切分、TP 与 PCP 进程组、缓存交错与块表、模型和执行器支持边界 | ✅ 已发布 |
| 11.7 [Decode Context Parallelism](docs/chapters/part-11-parallelism/07-decode-context-parallelism/README.md) | DCP 重用进程组、GQA 与 MLA 缓存分片、LSE 合并、ag_rs 与 a2a、Q 投影复制 | ✅ 已发布 |
| 11.8 [Sequence Parallelism 与 Async TP](docs/chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/README.md) | SP 激活分行、TP 归约拆分、历史编译融合与 Async TP、MoE 分行路径 | ✅ 已发布 |
| 11.9 [组合并行与拓扑规划](docs/chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/README.md) | TP×PP×DP×PCP、DCP/EP 组复用、NVLink/PCIe/RDMA/NUMA、P/D 卡数与节点容量 | ✅ 已发布 |
| 11.10 [分布式启动与排错](docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/README.md) | mp、Ray 与 external_launcher、资源和进程组核对、超时、NCCL/P2P 与故障定位 | ✅ 已发布 |

来源与阅读入口：[Parallelism and Scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/) · [并行配置与度数校验](https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py) · [Context Parallel Deployment](https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/) · [Data Parallel Deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/) · [Expert Parallel Deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/) · [编译模式与融合 Pass](https://github.com/vllm-project/vllm/blob/main/vllm/config/compilation.py)。

</details>

<details>
<summary>Part 12 · MoE 与通信优化（6 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 12.1 [MoE 计算链路](docs/chapters/part-12-moe/01-the-moe-computation-path/README.md) | Router、top-k、shared/routed experts、dispatch、专家计算、combine | ✅ 已发布 |
| 12.2 [Expert Parallelism](docs/chapters/part-12-moe/02-expert-parallelism/README.md) | EP、专家切分、Attention DP/TP 与专家组、placement、冗余专家 | ✅ 已发布 |
| 12.3 [Fused MoE Kernel](docs/chapters/part-12-moe/03-fused-moe-kernels/README.md) | Modular Kernel、prepare/finalize、量化布局、batched/mega MoE | ✅ 已发布 |
| 12.4 [All-to-All 后端](docs/chapters/part-12-moe/04-all-to-all-backends/README.md) | allgather/reducescatter、DeepEP、MoRI、NIXL EP、FlashInfer NVLink | ✅ 已发布 |
| 12.5 [EPLB 与弹性专家并行](docs/chapters/part-12-moe/05-eplb-and-elastic-expert-parallelism/README.md) | EPLB、重排/冗余、异步均衡、Elastic EP、扩缩容与故障恢复 | ✅ 已发布 |
| 12.6 [MoE 重叠与综合调优](docs/chapters/part-12-moe/06-moe-overlap-and-combined-tuning/README.md) | DBO、shared expert overlap、通信融合、量化、分离式部署组合 | ✅ 已发布 |

来源与阅读入口：[Expert Parallel Deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/) · [并行配置与度数校验](https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py) · [Fused MoE Modular Kernel](https://docs.vllm.ai/en/stable/design/fused_moe_modular_kernel/) · [MoE Kernel Features](https://docs.vllm.ai/en/stable/design/moe_kernel_features/) · [Linear/MoE Kernel 配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/kernel.py) · [Dual Batch Overlap](https://docs.vllm.ai/en/stable/design/dbo/)。

</details>

<details>
<summary>Part 13 · 分布式推理工程：PD 分离、KV 系统与集群调度（12 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 13.1 [PD 分离的收益、代价与适用边界](docs/chapters/part-13-disaggregation/01-prefill-decode-disaggregation/README.md) | 混部/Chunked Prefill/PD同预算对照；KV成本与首token归属；逐请求TTFT/TPOT/最大ITL联合SLO；6组合成轨迹审计与适用边界 | ✅ 已发布 |
| 13.2 [P-only / D-only 测量与负载协议](docs/chapters/part-13-disaggregation/02-isolated-measurement-and-workload-protocol/README.md) | P输出1token与fake D边界；有效KV/首query位置证据；首token归属与D工作量；计划/发送/完成及排空窗口；并发门限回放与8组协议审计 | ✅ 已发布 |
| 13.3 [性能曲线、SLO 查表与不确定性](docs/chapters/part-13-disaggregation/03-performance-surfaces-and-slo-lookup/README.md) | 长度/并发/速率性能表；可选 scan 与绝对速率 sweep；固定 q_ref；分位数与联合 SLO；重复测量；插值边界与不可行点；Roofline解释与实测拟合/留出残差；Dynamo Profiler 的测量/估算来源与适用范围 | ✅ 已发布 |
| 13.4 [P/D 配比、卡数与集群容量规划](docs/chapters/part-13-disaggregation/04-pd-ratios-and-capacity-planning/README.md) | req/s 与 token/s 换算；SLO 合格 qP/qD；目标流量与容量余量；整数实例数；TP/PP/EP/CP 资源组；网络/显存/成本约束；离线容量建议与在线 Planner 的分工及 GPU 预算 | 📋 |
| 13.5 [KV 字节预算、传输成本与关键路径](docs/chapters/part-13-disaggregation/05-kv-volume-and-transfer-critical-path/README.md) | MHA/GQA 与模型专用状态；逻辑/分片/线上字节；KV dtype 与 scale；注册/打包/网络/重排；分层流水与重叠；网络争用 | 📋 |
| 13.6 [vLLM KV Connector 协议与生命周期](docs/chapters/part-13-disaggregation/06-the-kv-connector-protocol/README.md) | scheduler/worker 职责；metadata 与物理 block 映射；异步存取/完成通知；可读状态；引用持有与释放；KV events | 🧩 |
| 13.7 [Mooncake：Transfer Engine、Store 与 KV 调度](docs/chapters/part-13-disaggregation/07-mooncake-transfer-engine-and-store/README.md) | 论文架构与开源组件边界；Segment/Buffer/BatchTransfer；内存注册与异步完成；RDMA/TCP 与拓扑；Store 元数据/副本/回收；重算或传输 | 📋 |
| 13.8 [连接器生态与分层 KV 存储](docs/chapters/part-13-disaggregation/08-connectors-and-tiered-storage/README.md) | NIXL/Mooncake/LMCache/MoRIIO/FlexKV/HF3FS 分层职责；HBM/DRAM/SSD；缓存准入/驱逐/预取；对象/字节命中；网络热点与缓存污染；Dynamo KVBM 与 NIXL 的层次及版本能力矩阵 | 📋 |
| 13.9 [异构并行、KV 重分片与拓扑放置](docs/chapters/part-13-disaggregation/09-heterogeneous-parallelism-and-transfer-compatibility/README.md) | P/D 不同 TP/PP/PCP/DCP；GQA 分片或复制；模型/adapter/tokenizer 身份；block/layout/dtype 契约；重排与跨厂商边界 | 🧩 |
| 13.10 [集群控制面：Dynamo、llm-d 与弹性调度](docs/chapters/part-13-disaggregation/10-routing-queues-and-elasticity/README.md) | 请求级路由与资源池控制的时间尺度；Dynamo Frontend/Router/Profiler/Planner/Operator；llm-d Gateway/EPP/InferencePool；Production Stack 对照；缓存收益与传输/排队成本；准入/背压/公平；扩缩容预热/滞回/排空；Little定律边界与trace replay | 📋 |
| 13.11 [Encoder 分离与 E/P/D 资源规划](docs/chapters/part-13-disaggregation/11-encoder-disaggregation-and-caching/README.md) | 多模态 encoder 与 renderer 边界；EC transfer/embedding cache；图像/音频负载；E/P/D 依赖与缓存身份；三阶段容量 | 📋 |
| 13.12 [生产运维、故障恢复与端到端验收](docs/chapters/part-13-disaggregation/12-distributed-serving-lifecycles/README.md) | push/pull 生命周期与失败回收；同请求跨组件 trace 与 SLO 告警；超时/重试/取消与输出去重边界；缓存事件滞后与网络故障；滚动升级/排空/回滚；联合 SLO/goodput 与单位合格请求成本；预测残差与 N-1 容量 | 🧩 |

来源与阅读入口：[Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/) · [Disaggregated Encoder](https://docs.vllm.ai/en/stable/features/disagg_encoder/) · [KV Connector 注册表](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/factory.py) · [NIXL 兼容性矩阵](https://docs.vllm.ai/en/stable/features/nixl_connector_compatibility/) · [KV Offloading](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/) · [DistServe — SLO-aware PD resource allocation](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [Mooncake — KVCache-centric serving architecture](https://www.usenix.org/conference/fast25/presentation/qin) · [Mooncake Transfer Engine](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/index.html) · [vLLM MooncakeConnector](https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/) · [NVIDIA Dynamo 架构](https://docs.nvidia.com/dynamo/dev/knowledge-base/concepts/architecture) · [NVIDIA Dynamo Profiler](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/profiler/overview) · [NVIDIA Dynamo Planner 设计](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/planner/planner-design) · [NVIDIA Dynamo KVBM 配置与存储层级](https://docs.nvidia.com/dynamo/dev/reference/components/kvbm-configuration) · [llm-d 架构](https://llm-d.ai/docs/architecture) · [vLLM Production Stack](https://github.com/vllm-project/production-stack)。

</details>

<details>
<summary>Part 14 · 模型类型、多模态与适配器（7 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 14.1 [模型注册与执行任务](docs/chapters/part-14-model-types/01-model-registration-and-execution-tasks/README.md) | generative/pooling、runner/task、原生实现/Transformers backend、encoder-decoder | 🧩 |
| 14.2 [文本生成与评分](docs/chapters/part-14-model-types/02-text-generation-and-scoring/README.md) | 生成、logprobs/prompt logprobs、score、generative scoring、beam search 版本差异 | 📋 |
| 14.3 [Pooling 全任务](docs/chapters/part-14-model-types/03-pooling-tasks/README.md) | Embedding、token embedding、分类/token classification、reward、rerank/score | 📋 |
| 14.4 [多模态输入管线](docs/chapters/part-14-model-types/04-the-multimodal-input-pipeline/README.md) | 图像/视频/音频、processor cache、输入预算、placeholder、MM embeddings | 📋 |
| 14.5 [多模态执行优化](docs/chapters/part-14-model-types/05-multimodal-execution-optimization/README.md) | encoder batching/DP、ViT attention/FP8、encoder compile/graphs、EC cache | 📋 |
| 14.6 [LoRA 与多租户适配](docs/chapters/part-14-model-types/06-lora-and-multi-tenant-adaptation/README.md) | Multi-LoRA、混合 batch、动态装卸、CPU 缓存、resolver、默认多模态 LoRA | 📋 |
| 14.7 [Prompt Embeddings 与特殊架构](docs/chapters/part-14-model-types/07-prompt-embeddings-and-specialized-architectures/README.md) | prompt embeds、custom I/O、MLA/混合 SSM、离散扩散 dLLM canvas/denoising、Omni 扩展边界 | 📋 |

来源与阅读入口：[模型支持与任务](https://docs.vllm.ai/en/stable/models/supported_models/) · [Pooling Models](https://docs.vllm.ai/en/stable/models/pooling_models/) · [Multimodal Inputs](https://docs.vllm.ai/en/stable/features/multimodal_inputs/) · [LoRA Adapters](https://docs.vllm.ai/en/stable/features/lora/) · [Prompt Embedding Inputs](https://docs.vllm.ai/en/stable/features/prompt_embeds/) · [ViT CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs_multimodal/) · [离散扩散语言模型配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/diffusion.py)。

</details>

<details>
<summary>Part 15 · 服务接口与生成能力（7 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 15.1 [离线与在线入口](docs/chapters/part-15-serving/01-offline-and-online-entry-points/README.md) | LLM/AsyncLLM、chat/complete/serve/run-batch、OpenAI Batch、流式 SSE | 🧩 |
| 15.2 [API 能力地图](docs/chapters/part-15-serving/02-api-feature-map/README.md) | Completions/Chat/Responses、Embeddings/Score/Rerank、音频/实时接口、tokenize/detokenize | 📋 |
| 15.3 [Structured Outputs](docs/chapters/part-15-serving/03-structured-outputs/README.md) | JSON Schema、regex、choice、grammar、structural tag、XGrammar/Guidance | 📋 |
| 15.4 [Tool Calling](docs/chapters/part-15-serving/04-tool-calling/README.md) | tool_choice、自动/指定/required、parallel tools、parser、chat template | 📋 |
| 15.5 [Reasoning 与 Interleaved Thinking](docs/chapters/part-15-serving/05-reasoning-and-interleaved-thinking/README.md) | reasoning parser、内容分离、思考预算、工具轮次与交错推理 | 📋 |
| 15.6 [自定义采样与处理器](docs/chapters/part-15-serving/06-custom-sampling-and-processors/README.md) | Custom Logits Processors、logit bias、允许/禁止 token、custom arguments/I/O | 📋 |
| 15.7 [服务治理与扩展](docs/chapters/part-15-serving/07-serving-operations-and-scaling/README.md) | 前端进程扩展、限流/背压、取消、健康检查、指标、集成框架 | 🧩 |

来源与阅读入口：[OpenAI-compatible Server](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/) · [Structured Outputs](https://docs.vllm.ai/en/stable/features/structured_outputs/) · [Tool Calling](https://docs.vllm.ai/en/stable/features/tool_calling/) · [Reasoning Outputs](https://docs.vllm.ai/en/stable/features/reasoning_outputs/) · [Interleaved Thinking](https://docs.vllm.ai/en/stable/features/interleaved_thinking/) · [Custom Logits Processors](https://docs.vllm.ai/en/stable/features/custom_logitsprocs/)。

</details>

<details>
<summary>Part 16 · 权重加载、内存与 RL 推理生命周期（6 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 16.1 [模型解析与权重加载](docs/chapters/part-16-weight-loading/01-model-resolution-and-weight-loading/README.md) | 本地/Hugging Face/ModelScope、revision、safetensors、sharded state、lazy loading | 🧩 |
| 16.2 [高效加载与启动](docs/chapters/part-16-weight-loading/02-efficient-loading-and-startup/README.md) | fastsafetensors、Run:ai Streamer、Tensorizer、InstantTensor、加载并发、JIT warmup | 📋 |
| 16.3 [权重 Offload 与内存预算](docs/chapters/part-16-weight-loading/03-weight-offloading-and-memory-budgets/README.md) | CPU weight offload、prefetch/UVA 路径、KV offload、pinned memory、图内存 | 📋 |
| 16.4 [Sleep、Wake 与 Pause/Resume](docs/chapters/part-16-weight-loading/04-sleep-wake-and-pause-resume/README.md) | sleep levels、权重/KV 释放、wake tags、暂停恢复、缓存重置 | 📋 |
| 16.5 [权重更新与传输](docs/chapters/part-16-weight-loading/05-weight-updates-and-transfer/README.md) | Weight Transfer、IPC/NCCL/Sharded RDT、逐层 reload、版本一致性 | 📋 |
| 16.6 [强化学习推理集成](docs/chapters/part-16-weight-loading/06-reinforcement-learning-inference-integration/README.md) | RLHF/async rollout、训练-推理交替、distribution replay、routed experts、TRL | 📋 |

来源与阅读入口：[Model Resolution](https://docs.vllm.ai/en/stable/configuration/model_resolution/) · [Conserving Memory](https://docs.vllm.ai/en/stable/configuration/conserving_memory/) · [Sleep Mode](https://docs.vllm.ai/en/stable/features/sleep_mode/) · [Weight Transfer](https://docs.vllm.ai/en/stable/training/weight_transfer/) · [Async Reinforcement Learning](https://docs.vllm.ai/en/stable/training/async_rl/) · [Layerwise Reloading](https://docs.vllm.ai/en/stable/training/layerwise/)。

</details>

<details>
<summary>Part 17 · 评测、性能分析与优化方法（6 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 17.1 [基准测试工具与负载](docs/chapters/part-17-profiling/01-benchmark-tools-and-workloads/README.md) | bench latency/throughput/serve/startup/mm-processor、trace replay、合成/真实数据；配置/实际到达/完成速率，供压窗口与测量充分性 | 🧩 |
| 17.2 [延迟目标与参数搜索](docs/chapters/part-17-profiling/02-latency-targets-and-parameter-searches/README.md) | SLO/Goodput、并发、输入输出分布、sweep、Pareto、冷/热缓存；P/D单阶段性能表与联合SLO，scan可选，sweep拐点加密 | 🧩 |
| 17.3 [Profiling 全链路](docs/chapters/part-17-profiling/03-profiling-across-the-stack/README.md) | PyTorch Profiler、Nsight/厂商工具、CPU/GPU timeline；语义/shape/dtype 对齐、次数与单次耗时、关键路径 | 🧩 |
| 17.4 [观测与请求级指标](docs/chapters/part-17-profiling/04-observability-and-per-request-metrics/README.md) | Prometheus/Grafana、OpenTelemetry、KV/调度/Spec/MoE 指标、per-request metrics | 📋 |
| 17.5 [质量、复现与 Batch Invariance](docs/chapters/part-17-profiling/05-quality-reproducibility-and-batch-invariance/README.md) | 数值容差、模型质量、长上下文、seed、批次不变性、确定性代价 | 📋 |
| 17.6 [系统消融与综合项目](docs/chapters/part-17-profiling/06-system-ablations-and-capstone-projects/README.md) | APC×Chunked Prefill×Graphs×Quant×Spec、双平台成本、容量规划；P/D容量预测残差、等卡数/等成本消融，衔接13.12 | 🧩 |

来源与阅读入口：[Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/) · [Parameter Sweeps](https://docs.vllm.ai/en/stable/benchmarking/sweeps/) · [Profiling vLLM](https://docs.vllm.ai/en/stable/contributing/profiling/) · [Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/) · [Per-Request Metrics](https://docs.vllm.ai/en/stable/features/per_request_metrics/) · [Batch Invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/)。

</details>

<details>
<summary>Part 18 · 平台扩展、部署生态与开源贡献（5 节）</summary>

| 章节 | 主要内容 | 正文状态 |
| --- | --- | --- |
| 18.1 [平台与插件机制](docs/chapters/part-18-deployment/01-platforms-and-plugins/README.md) | out-of-tree platform、模型/算子/量化/LoRA/I/O 插件、能力检测 | 📋 |
| 18.2 [C500 适配专题](docs/chapters/part-18-deployment/02-adapting-to-c500/README.md) | MACA/mcoplib、Attention/量化/图执行能力、配置迁移、数值和性能排查 | 📋 |
| 18.3 [其他硬件与框架对照](docs/chapters/part-18-deployment/03-other-hardware-and-framework-comparisons/README.md) | ROCm/XPU/CPU/TPU/其他插件，SGLang、TensorRT-LLM、llama.cpp、vLLM-Omni 边界 | 📋 |
| 18.4 [部署与周边生态](docs/chapters/part-18-deployment/04-deployment-and-the-surrounding-ecosystem/README.md) | Docker/Kubernetes/Helm/Ray/Nginx 与应用接入；镜像/驱动/设备插件/网络依赖与版本固定；Production Stack 部署入口；Dynamo/llm-d 控制面与生产运维主讲见13.10/13.12 | 📋 |
| 18.5 [从问题到贡献与版本维护](docs/chapters/part-18-deployment/05-from-an-issue-to-a-contribution-and-version-maintenance/README.md) | 单元/集成/性能检查、最小复现、PR、废弃迁移、功能台账更新 | 📋 |

来源与阅读入口：[Plugin System](https://docs.vllm.ai/en/stable/design/plugin_system/) · [CustomOp](https://docs.vllm.ai/en/stable/design/custom_op/) · [vLLM-MetaX](https://github.com/MetaX-MACA/vLLM-metax) · [MetaX 模型列表](https://vllm-metax.readthedocs.io/en/stable/models/supported_models.html) · [Kubernetes 部署](https://docs.vllm.ai/en/stable/deployment/k8s/) · [vLLM Features 与兼容性入口](https://docs.vllm.ai/en/stable/features/) · [SGLang Hyperparameter Tuning](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning)。

</details>

<!-- END course-outline -->

## 特性与优化地图

课程按 **2026-09-15 查阅的 vLLM 官方功能文档、设计说明与源码注册表**扩展。详细的术语、设备条件、组合实验和注册项见[完整特性地图](docs/references/feature-map.md)；[14 组、233 个注册/配置命名条目](metadata/upstream/features.json)用于后续检查遗漏，其中包含别名、模型映射与占位项。

### 重点覆盖

| 专题 | 已纳入的内容 |
| --- | --- |
| 量化 | 算法统一比较、W/A/KV 策略与混合精度；手写 Q/DQ、INT4 打包、weight-only GEMV/GEMM、低精度矩阵乘、融合/流水线/访存优化、KV/专家量化、vLLM 算子接入与端到端消融 |
| 缓存 | Paged KV、APC/Prefix Cache、哈希/盐/隔离、逐出/reset、KV events、prefix match 粒度、Hybrid/SWA/Mamba/GDN、检查点、KV sharing、KV offload、IndexCache |
| Attention 与算子 | FlashAttention 1/2/3/4、FlashInfer、Triton、SDPA/FlexAttention、FlashMLA/CUTLASS MLA、稀疏/分页/变长/cascade attention、GEMM/GEMV、融合算子与 autotune |
| 调度与重叠 | Continuous Batching、FCFS/priority、Chunked Prefill、token/显存预算、抢占、async scheduling、DBO、TBO/SBO 对照、shared expert overlap、Async TP |
| 编译与图执行 | torch.compile、动态 shape、特化、编译缓存、JIT warmup、所有 CUDA Graph 模式、计算/通信融合 Pass、优化级别、CustomOp、vLLM IR、ViT graphs |
| 推测解码 | Draft Model、N-gram/GPU N-gram、Suffix、EAGLE/EAGLE3、MTP、MLP/Medusa/PARD、DFlash/DSpark、自定义 proposer、动态推测、自适应验证、接受率与回滚 |
| 并行切分 | **TP、PP、DP、EP、CP、PCP、DCP、SP**；进程组、张量布局、组合度数、collectives、拓扑、mp/Ray/多机排错 |
| MoE | Router/top-k、专家 placement、dispatch/combine、Fused/Modular/Mega MoE、DeepEP/MoRI/NIXL、EPLB、Elastic EP、负载均衡与通信重叠 |
| 分离式部署 | PD、KV Connector、NIXL/Mooncake/LMCache/FlexKV/HF3FS、异构并行映射、分层缓存、Encoder/EC 分离、租约/通知/失败恢复 |
| 模型与服务 | 离散扩散 dLLM、多模态、Pooling/Embedding/分类/Reward/Rerank、LoRA、Prompt Embeddings、Structured Outputs、Tool Calling、Reasoning/Interleaved Thinking、Batch/流式/音频接口 |
| 生命周期与运维 | 高效权重加载、weight offload、Sleep/Wake、Pause/Resume、权重传输/reload、RL rollout、bench/sweep、SLO/Goodput、profiling、监控、Batch Invariance、平台插件 |

### 并行术语速查

| 名称 | 切分对象 | 需要记住的区别 |
| --- | --- | --- |
| TP | 一层内的张量/权重 | 与 head、MLP、词表和 collective 对应 |
| PP | 模型层/阶段 | 要分析流水线气泡与负载 |
| DP | 请求/副本 | dense 与 MoE 的组关系不同 |
| EP | MoE 专家 | token 路由与 All-to-All；不机械增加一个独立乘数 |
| CP | 上下文维度 | 本课程写全称 Context Parallelism |
| PCP | prefill 序列计算 | 本次源码会扩展进程维度；是否能运行仍看模型和后端 |
| DCP | decode 上下文 KV | 复用进程组，不额外乘一次 GPU 数 |
| SP | 部分中间激活的序列维度 | 配合 TP/编译及 MoE 路径，不等同于 PCP/DCP |

**Chunked Prefill 也曾被缩写为 CP，但它属于调度策略，单卡即可学习。** PCP/DCP 的合法度数、Q/KV 分布与模型限制见[并行策略详解](docs/references/feature-map.md)和[上游并行配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py)。

**TBO 已纳入对照专题，vLLM 侧使用官方名称 DBO（Dual Batch Overlap）。** 课程分别讲 DBO、异步调度、Async TP，以及 SGLang 的 TBO/SBO，避免混用参数。[vLLM DBO 设计](https://docs.vllm.ai/en/stable/design/dbo/)

### 学习范围与实验范围

- 单卡 A100/C500：先做模型基线，再逐项验证缓存、调度、Attention、编译、量化、推测和服务能力。
- 多卡/多机：TP/PP/DP/EP/PCP/DCP/SP/DBO 与分离式部署都有正式章节、推导和实验设计；真实通信性能需要额外设备。
- 硬件/模型专用功能：FP8/FP4、特定 FlashAttention 代际、稀疏模型与专用 kernel 全部收录，并注明支持条件。
- 功能组合：单独设计 APC×Chunked Prefill、Quant×KV dtype、Graph×Spec、EP×DBO、PD×并行映射等消融实验。

各节目录标明正文和验收进度。量化篇 14 节正文已完成，A100/C500 的硬件支持与性能按实际运行栈分别记录。 [量化篇目录](docs/chapters/part-09-quantization/README.md)


## 框架阅读地图

学习 vLLM 时，也可以借助其他项目理解不同层次的设计。下表给出课程计划采用的阅读视角；具体代码以各项目的固定版本为准。

| 项目 | 在课程中的角色 | 带着什么问题阅读 |
| --- | --- | --- |
| [Transformers](https://github.com/huggingface/transformers) | 模型定义、权重加载与生成的参考 | 模型怎样定义和加载？生成循环怎样调用前向计算？ |
| [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) | 精简 vLLM 风格实现的阅读材料 | 缓存、调度、模型执行怎样组合成一个小型引擎？ |
| [mini-sglang](https://github.com/sgl-project/mini-sglang) | 模块化教学实现的阅读材料 | 分块 prefill、前缀缓存和调度如何协作？ |
| [vLLM](https://github.com/vllm-project/vllm) | 核心源码与正式服务实验 | PagedAttention、连续批处理与模型执行怎样落地？ |
| [SGLang](https://github.com/sgl-project/sglang) | 缓存与运行时设计的比较阅读 | RadixAttention 如何组织前缀复用？与 vLLM 的缓存管理如何对应？ |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 本地推理与资源受限场景的扩展阅读 | C/C++ 执行、量化与 CPU/GPU 协同怎样影响部署选择？ |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA 平台优化的扩展阅读 | 运行时与专用算子如何配合？性能结论依赖哪些硬件条件？ |
| [vLLM-MetaX](https://github.com/MetaX-MACA/vLLM-metax) | MACA 路径的正式插件与源码 | 平台插件、适配算子和软件版本如何协同？ |

学生先按课程完成自己的小实现，再按章节阅读对应项目；工程师可以围绕同一个问题比较实现。**框架介绍和阅读材料的覆盖范围，与本工程已经实测的平台范围分别记录。**

## 双后端实践如何组织

公共课程和实验口径共用，运行环境按后端分别管理：

| 路径 | 正式运行栈 | 首批验证目标 | 当前状态 |
| --- | --- | --- | --- |
| NVIDIA CUDA | 上游 vLLM 与对应 CUDA/PyTorch 环境 | 单卡 A100 | 配置模板已有，待实测 |
| 沐曦 MACA | vLLM + vLLM-MetaX + 配套 MACA/算子库 | 单卡 C500 | 配置模板已有，待实测 |

模型、输入、dtype、采样参数和负载方法尽量统一；驱动、镜像、注意力后端与实际版本分别记录。先在每个平台建立正确性和性能基线，再分析两套系统的差异。[环境说明](docs/platforms/README.md) · [实验记录规范](docs/engineering/experiments.md)

教学引擎先完成可检查的参考实现，再逐步接入优化算子。当前的 CPU 数学实验与逻辑块模拟，是后续 PyTorch 和 GPU 实现的起点。

## 当前进度

**[第 11 篇 · 并行切分与分布式执行](docs/chapters/part-11-parallelism/README.md) 已发布 10/10 节。** 从矩阵分片学到集群拓扑，最后用[四个 CPU 进程](docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/gloo.md)核对通信。多卡与多机性能待实测。

第一篇已补充讲解、图解和短示例，重点加强 1.4—1.6；见[学习入口](docs/chapters/part-01-inference/README.md#后半篇怎样分段学习)。

当前代码版本：**v0.1.0.dev0**。

| 已有成果 | 验证或阅读入口 |
| --- | --- |
| 工程设计、课程分层和迭代验收标准 | [工程设计](docs/engineering/architecture.md)、[开发路线](docs/engineering/roadmap.md) |
| 19 篇、135 章大纲与特性/优化索引 | [详细目录](docs/chapters/README.md)、[特性地图](docs/references/feature-map.md)、[目录检查入口](scripts/docs/course.py) |
| Part 1 全六节：正文、CPU 代码、参数命令、练习答案与统一运行 | [整篇学习入口](docs/chapters/part-01-inference/README.md)、[运行器](scripts/experiments/part01.py)、[验证记录](reports/README.md) |
| 2.1 最小 PyTorch 模型：逐层对齐、7 个案例、6 组练习 | [正文与实验](docs/chapters/part-02-engine/01-pytorch-model/README.md)、[运行记录](docs/chapters/part-02-engine/01-pytorch-model/results/baseline/summary.json) |
| 2.2 真实权重加载：4 张原创图、3 个真实输入、8 组练习 | [正文与实验](docs/chapters/part-02-engine/02-loading-real-model-weights/README.md)、[运行记录](docs/chapters/part-02-engine/02-loading-real-model-weights/results/README.md) |
| 2.3 请求生命周期：4 张原创图、11 个基础案例、8 组练习 | [正文与实验](docs/chapters/part-02-engine/03-request-and-cache-lifecycles/README.md)、[运行记录](docs/chapters/part-02-engine/03-request-and-cache-lifecycles/results/README.md) |
| 2.4 迭代调度：4 张原创图、6 组双策略回放、8 组练习 | [正文与实验](docs/chapters/part-02-engine/04-from-static-to-continuous-batching/README.md)、[运行记录](docs/chapters/part-02-engine/04-from-static-to-continuous-batching/results/README.md) |
| 2.5 张量分页：4 张原创图、11 个 CPU 案例、8 组练习 | [正文与实验](docs/chapters/part-02-engine/05-paged-caching/README.md)、[运行记录](docs/chapters/part-02-engine/05-paged-caching/results/README.md) |
| 2.6 前缀共享：5 张中文原创图、12 个 CPU 案例、12 组练习 | [正文与实验](docs/chapters/part-02-engine/06-prefix-caching/README.md)、[运行记录](docs/chapters/part-02-engine/06-prefix-caching/results/README.md) |
| 2.7 HTTP 与流式输出：6 张中文原创图、14 个基础案例与 1 个前缀后端案例、14 组练习 | [正文与实验](docs/chapters/part-02-engine/07-http-and-streaming-output/README.md)、[运行记录](docs/chapters/part-02-engine/07-http-and-streaming-output/results/README.md) |
| 3.1 请求旅程：固定 v0.8.5、5 张中文图、源码核验与 12 组练习 | [正文与实验](docs/chapters/part-03-vllm/01-a-request-s-journey-through-vllm/README.md)、[源码记录](docs/chapters/part-03-vllm/01-a-request-s-journey-through-vllm/results/README.md) |
| 3.2 调度与 KV：6 张中文图、10 个计数案例、固定源码核验与 14 组练习 | [正文与实验](docs/chapters/part-03-vllm/02-scheduling-and-kv-management-in-vllm/README.md)、[运行记录](docs/chapters/part-03-vllm/02-scheduling-and-kv-management-in-vllm/results/README.md) |
| 3.3 模型执行：7 张中文图、12 个 CPU 案例、27 个固定源码函数与 16 组练习 | [正文与实验](docs/chapters/part-03-vllm/03-model-execution-and-attention-backends/README.md)、[运行记录](docs/chapters/part-03-vllm/03-model-execution-and-attention-backends/results/README.md) |
| 3.4 Runner 演进: 6 张中文图、10 个 CPU 案例与 14 组练习 | [正文与记录](docs/chapters/part-03-vllm/04-v1-and-modelrunner-evolution/README.md) |
| 3.5 配置解析: 6 张中文图、12 个 CPU 案例与 14 组练习 | [正文与记录](docs/chapters/part-03-vllm/05-resolving-configuration-and-capabilities/README.md) |
| Part 9 量化篇：14/14 节正文、CPU 实验、固定源码追踪与双平台验收手册 | [本篇目录](docs/chapters/part-09-quantization/README.md)、[vLLM 接入](docs/chapters/part-09-quantization/13-integrating-quantization-into-vllm/README.md)、[端到端验收](docs/chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/README.md) |
| Part 10 推测解码篇 · 9/9 节正文、CPU 实验与 vLLM 源码导读 | [本篇目录](docs/chapters/part-10-speculation/README.md)、[接受率与真实收益](docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/README.md)、[单卡对照](docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/gpu-lab.md) |
| 11.1 并行维度与通信基础 · 进程组推导、通信量计算和 CPU 多进程实验 | [正文](docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/README.md)、[集合通信手算](docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/collectives.md)、[Gloo 实验](docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/distributed-lab.md)、[源码导读](docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/source-walk.md) |
| 11.2 张量并行 · 两层 MLP 的通信边界与 KV 复制 | [正文](docs/chapters/part-11-parallelism/02-tensor-parallelism/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/02-tensor-parallelism/lab.md)、[源码导读](docs/chapters/part-11-parallelism/02-tensor-parallelism/source-walk.md)、[练习](docs/chapters/part-11-parallelism/02-tensor-parallelism/exercises.md) |
| 11.3 流水线并行 · 从 12 层模型的微批时间线找出瓶颈阶段 | [正文](docs/chapters/part-11-parallelism/03-pipeline-parallelism/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/03-pipeline-parallelism/lab.md)、[源码导读](docs/chapters/part-11-parallelism/03-pipeline-parallelism/source-walk.md)、[练习](docs/chapters/part-11-parallelism/03-pipeline-parallelism/exercises.md) |
| 11.4 数据并行 · 对照副本忙时、排队与整批吞吐 | [正文](docs/chapters/part-11-parallelism/04-data-parallelism/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/04-data-parallelism/lab.md)、[源码导读](docs/chapters/part-11-parallelism/04-data-parallelism/source-walk.md)、[练习](docs/chapters/part-11-parallelism/04-data-parallelism/exercises.md) |
| 11.5 上下文并行 · 用六个位置检验分块注意力的合并公式 | [正文](docs/chapters/part-11-parallelism/05-context-parallelism-concepts/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/05-context-parallelism-concepts/lab.md)、[源码导读](docs/chapters/part-11-parallelism/05-context-parallelism-concepts/source-walk.md)、[练习](docs/chapters/part-11-parallelism/05-context-parallelism-concepts/exercises.md) |
| 11.6 预填充上下文并行 · 把长提示词的位置映射到进程组和 KV 槽位 | [正文](docs/chapters/part-11-parallelism/06-prefill-context-parallelism/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/06-prefill-context-parallelism/lab.md)、[源码导读](docs/chapters/part-11-parallelism/06-prefill-context-parallelism/source-walk.md)、[练习](docs/chapters/part-11-parallelism/06-prefill-context-parallelism/exercises.md) |
| 11.7 解码上下文并行 · 沿一个查询头对照两种归约路径和完整注意力 | [正文](docs/chapters/part-11-parallelism/07-decode-context-parallelism/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/07-decode-context-parallelism/lab.md)、[源码导读](docs/chapters/part-11-parallelism/07-decode-context-parallelism/source-walk.md)、[练习](docs/chapters/part-11-parallelism/07-decode-context-parallelism/exercises.md) |
| 11.8 序列并行与 Async TP · 追踪激活行与通信顺序，核对不同版本的融合条件 | [正文](docs/chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/lab.md)、[源码导读](docs/chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/source-walk.md)、[练习](docs/chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/exercises.md) |
| 11.9 组合并行与拓扑规划 · 解释角色隔离时 14 张卡为何要用三台八卡机 | [正文](docs/chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/lab.md)、[源码导读](docs/chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/source-walk.md)、[练习](docs/chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/exercises.md) |
| 11.10 分布式启动与排错 · 用四个进程的事件记录排查分布式启动与通信故障 | [正文](docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/README.md)、[CPU 实验](docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/lab.md)、[源码导读](docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/source-walk.md)、[练习](docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/exercises.md) |
| 因果 Attention、KV Cache 与贪心生成 | [参考代码](zero2vllm/reference/attention.py)、[引导实验](docs/chapters/part-01-inference/03-kv-cache/lab.md) |
| 独立的逻辑块分配与回收模拟 | [块管理代码](zero2vllm/reference/blocks.py)；尚未接入 Attention |
| 环境采集、A100/C500 配置检查 | [环境工具与配置说明](docs/platforms/README.md) |
| CPU 数学参考与本地检查结果 | [验证记录](reports/README.md)、[KV 实验](docs/chapters/part-01-inference/03-kv-cache/results/initial-baseline.json)、[INT4 实验](docs/chapters/part-09-quantization/08-bit-packing-serialization-and-repack/results/int4-reference.json) |
| 7 篇专题导读：概念、手算与实验设计 | [专题导读](docs/references/topic-guides.md)、[公开参考资料](docs/references/README.md) |
| 三条学习路线、章节分工与目录同步检查 | [学习路线](docs/chapters/learning-paths.md)、[维护方法](CONTRIBUTING.md)、[框架审查记录](reports/history/course-design/framework-review.md) |

**双平台验收。** 先在 Part 4 分别建立 A100/CUDA 和 C500/MACA 的小模型基线，再按 9.14 采集量化正确性、模型质量和服务结果。 [Part 4](docs/chapters/part-04-backends/README.md) · [9.14 实机手册](docs/chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/gpu-lab.md)

## 项目结构

```text
zero2vllm/
├── docs/
│   ├── chapters/                 19 篇、135 节
│   │   └── part-02-engine/
│   │       └── 01-pytorch-model/
│   │           ├── README.md     正文
│   │           ├── lab.md        实验命令
│   │           ├── exercises.md  练习答案
│   │           ├── examples/     本节示例
│   │           └── results/      已验证结果
│   ├── platforms/                平台说明
│   ├── engineering/              架构与实验规范
│   ├── references/               参考资料入口
│   ├── maintenance/              维护说明和写作模板
│   └── assets/                   共享图片
├── metadata/
│   ├── course/parts/             按篇拆分的中文课程数据
│   ├── translations/en/parts/    对应英文大纲
│   └── upstream/                 功能清单
├── zero2vllm/                    共享 Python 实现
├── tests/{reference,modeling,integration,maintenance}/
├── scripts/{docs,experiments,environment}/
├── configs/{platforms,templates}/
├── reports/{quality,platforms,history}/
└── .local/{runs,checks,archive}/  本地区，不上传
```

完整目录约定和后续填充方法见[目录管理](docs/maintenance/repository-layout.md)。

代码沿单一源码树演进，后续通过阶段标签对应课程进度。具体模块职责见[工程设计](docs/engineering/architecture.md)。

## 常见问题

**没有 GPU，能学到哪一步？**

现在即可完成 Part 1、2.1 PyTorch、2.2 真实权重加载、2.3 请求生命周期、2.4 调度回放、2.5 张量分页、2.6 前缀共享、2.7 HTTP 流式服务、CPU KV Cache、INT4 打包和 Linear 实验，阅读 7 篇导读，修改逻辑块模拟，并完成调度、切分、通信预算的手算。GPU 内核与实际服务性能需要对应设备验证。

**需要先掌握 CUDA，或同时拥有 A100 和 C500 吗？**

可以先从 Python 和基础实验开始。GPU 实践选择一条路径即可，底层编程知识在后端和优化章节中按需补充。

**“手写 mini-vLLM”与当前代码是什么关系？**

它是课程的阶段目标。目前已完成数学参考和部分缓存逻辑，2.1 已交付最小 PyTorch Decoder，2.2 已完成真实权重加载与参考对齐，2.3 已实现同步请求管理和取消回收，2.4 已加入静态/连续准入与三种预算检查，2.5 已连接 CPU 物理块池、KV 张量与 Attention，2.6 已加入跨请求完整前缀共享、引用计数与逐出，2.7 已接入本机 HTTP、SSE、背压和断连取消；真实模型增量 KV、张量批执行与 GPU 服务继续逐节推进。

**多卡专题需要我现在就有多张卡吗？**

可以先完成张量切分、进程组和通信成本的 CPU 推导/模拟，再阅读源码。真正的通信、DBO、EP 与多机性能需要相应设备；单卡结果不能代替这部分验证。

**这里的“完整”如何维护？**

以查阅日期对应的官方公开功能和配置为覆盖目标，保留注册表清单和章节映射。模型、后端、插件和组合持续变化，更新时同时记录新增、废弃及平台条件，不把一个大纲描述成永久完整的支持矩阵。

**课程会跟随所有框架的最新版本吗？**

当前导读注明查阅来源与适用范围。进入完整源码实验和 GPU 验收时再锁定 tag/commit、插件和环境版本；新版本通过独立验证后更新。其他框架也保留各自的版本和实验条件。

## 参与贡献

可以从一个小问题开始：

- 改进概念解释、公式推导或练习。
- 补充正确性测试，复现并修复缓存和调度问题。
- 提交 A100/C500 的实际环境与实验记录。
- 整理框架源码阅读笔记、性能分析或环境排查过程。

章节采用统一的“基础内容 + 动手实验 + 工程进阶”结构。提交内容应注明运行条件和真实状态；代码改动附相关检查，性能结论附原始数据。

[贡献说明](CONTRIBUTING.md) · [章节模板](docs/maintenance/templates/lesson.md) · [实验记录规范](docs/engineering/experiments.md) · [维护者上传说明](docs/maintenance/publishing.md)

## 参考与致谢

课程组织方式受到 [Datawhale zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang) 的启发：让基础理解、逐步实现和真实源码阅读形成连续的学习过程。感谢 vLLM、SGLang、nano-vllm、mini-sglang、Transformers、llama.cpp、TensorRT-LLM 与 MetaX 社区提供的公开源码和技术资料。

本项目的设计与当前代码独立编写。各参考项目的角色与来源见上方阅读地图及[参考资料](docs/references/README.md)。

---

If this project helps you, please give it a Star ⭐!

## 📄 License

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

This work is licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/).

---

<div align="center">

帮助更多人系统学习大模型推理引擎

Made with ❤️ by zero2vllm

</div>
