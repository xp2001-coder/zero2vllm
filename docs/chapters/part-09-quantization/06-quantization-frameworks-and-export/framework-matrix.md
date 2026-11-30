# 9.6 框架对照表

[正文](README.md) · [实验手册](lab.md)

这张表用来找阅读入口和安排实验。设备、版本、checkpoint 架构及具体数值格式共同决定一条路线能否运行。使用其中一条路线前，把本次实际采用的版本和配置记进 [Passport](../templates/model-passport.md)。

## 生产和导出

| 工具 | 读代码时找什么 | 本课如何用它 |
| --- | --- | --- |
| MQBench | Observer、FakeQuant、图准备、backend config 与生产转换 | 用一个 CNN 层或图看统计、插入量化节点和后端部署之间的边界。 [项目入口](https://github.com/ModelTC/MQBench) |
| PPQ | 图、Dispatcher、Quantizer、优化 pass、Exporter | 追同一个算子在不同目标平台如何指定量化策略及导出。 [项目入口](https://github.com/OpenPPL/ppq) |
| LightCompress（LLMC） | YAML 中模型与校准、`quant.method`、部署与保存分支 | 比较 fake、transformed 与真实打包结果，逐个确认目标端。 [配置指南](https://github.com/ModelTC/LightCompress/blob/main/docs/en/source/configs.md) |
| LLM Compressor | `oneshot`、recipe、Modifier 的 targets/ignore 和保存函数 | 用相同模型对比生产策略，检查 compressed-tensors 配置及磁盘张量。 [压缩方案](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/guides/compression_schemes/) |
| AutoRound | 算法参数、scheme、`quantize_and_save` 的 format | 研究舍入优化与多种 exporter 的接口分离。导出组合按该版本表核对。 [算法与格式](https://github.com/intel/auto-round) |
| ModelOpt | 量化配置、校准 forward、checkpoint export | 从目标运行时要求回推量化配置，看统一 HF checkpoint 与特定部署路径。 [量化指南](https://nvidia.github.io/Model-Optimizer/guides/1_quantization.html) |
| GPTQModel | QuantizeConfig、校准、保存格式与加载后端 | 区分 GPTQ 算法、该工具的保存选项和目标加载器。 [项目入口](https://github.com/ModelCloud/GPTQModel) |
| compressed-tensors | compression config、压缩算法类、张量保存与恢复 | 核对产物细节。也可与生产工具分开升级，复现时两者版本都要记。 [格式与实现](https://github.com/vllm-project/compressed-tensors) |

当结果来自经典 CNN 支线，先按算子图、部署转换和任务精度验证。LLM 支线重点核对哪些 Linear 或专家被量化、checkpoint 的权重布局和 vLLM 的加载路径。两条路线都可以用 CPU 小张量验证数值契约。

## 同一行填完一条路线

量化在什么设备上做、产物在什么设备上执行，是两个独立的字段。下面用具体配方或文档示例填写矩阵，设备一栏标出各自的验证范围。

| Producer / 算法 | Scheme | 导出格式 | 消费端 | 设备与证据 |
| --- | --- | --- | --- | --- |
| LightCompress / AWQ | 对称 W4A16 G128 | 压缩配置声明 `pack-quantized` | 配方目标是 vLLM | 已执行配置写入。完整 Linux CUDA 导出与加载待跑。 [固定配方](https://github.com/ModelTC/LightCompress/blob/86f564ddb1d6548b228c67a10509a4ed7264345c/configs/quantization/backend/vllm/awq_w4a16.yml) |
| LLM Compressor / GPTQ | 非对称 W4A16 G128 | compressed-tensors / `pack-quantized` | vLLM 是本课要验证的目标 | 已核对公开 Qwen3-8B 的 recipe、配置和分片头。生产设备和目标 kernel 需另留证据。 [公开观测记录](evidence/redhat-qwen3-8b.json) |
| LLM Compressor / QuantizationModifier | W8A8，权重静态 channel，激活动态 token | compressed-tensors / `int-quantized` | 先做 safetensors 预检，再选运行后端 | 已在 Windows CPU 导出单层 Llama，vLLM 加载待验收。 [CPU 导出记录](evidence/llmcompressor-cpu.json) |
| AutoRound / 舍入优化 | W4A16 | 例如 `auto_gptq` | GPTQ 兼容 loader | 上游列出此导出组合，消费端仍需核对版本、模型和设备。 [支持的组合](https://github.com/intel/auto-round#supported-schemes) |
| PPQ / 图级 PTQ | 以目标平台规定的量化策略为准 | 对应后端的 ONNX 导出路线 | ONNX Runtime 或 TensorRT，各自对应一条文档示例 | 按目标平台设置策略与验证设备。 [PPQ 部署示例](https://github.com/OpenPPL/ppq#量化部署教程) |

## 加载和执行

| 引擎 | 读文档或源码时找什么 | 验收证据 |
| --- | --- | --- |
| vLLM | quantization 配置分派、权重加载、后处理及实际算子选择 | 在固定版本下保留启动日志、实际 backend、输出对照、TTFT/TPOT。 [v0.34.0 量化入口](https://docs.vllm.ai/en/v0.34.0/features/quantization/) |
| SGLang | 指定 checkpoint 格式、量化方式与 MoE/Linear 的后端 | 对照每种 dtype 与设备支持，单独保存启动与性能记录。 [量化指南](https://docs.sglang.io/docs/advanced_features/quantization) |
| TensorRT-LLM | 模型、硬件、数值方案及部署后端的组合 | 核对 ModelOpt 或其他受支持产物的接口，分别记录配置与执行。 [量化指南](https://nvidia.github.io/TensorRT-LLM/features/quantization.html) |
| llama.cpp | GGUF 转换、量化工具、运行时加载和 offload | 记录具体 GGUF tensor 类型、CPU/GPU 放置与测得的内存。 [项目入口](https://github.com/ggml-org/llama.cpp) |
| FastLLM | 模型格式、加载和各设备执行实现 | 核对目标分支的格式与量化支持，保留独立对照。 [项目入口](https://github.com/ztxz16/fastllm) |

比如同一份 checkpoint 用不同推理引擎，可以研究加载与运行路径差异。若更换的是生产算法，则应固定目标后端和其他量化契约，避免把不同 kernel 的表现误归因给校准算法。跨 A100 和 C500 时，格式支持、加载结果和实际执行证据按平台分开写。
