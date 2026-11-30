# 9.6 量化框架、导出流程与生态

[本篇目录](../README.md) · [上一节 9.5](../05-activation-quantization-and-mixed-precision/README.md) · [框架对照表](framework-matrix.md) · [实验手册](lab.md) · [两条生产路线](producer-runs.md) · [练习与答案](exercises.md) · [下一节 9.7](../07-checkpoint-formats-and-quantized-weight-abi/README.md)

你收到一个目录，名字是 `Qwen3-8B-W4A16`。运行前至少要确定四件事：哪些层被量化，scale 和 zero-point 的粒度，磁盘上存的张量，以及目标后端能否按同一契约读取。这一节从量化流程追到磁盘，再用一个真实发布的 checkpoint 核对配置、分片索引与权重文件头。实验从 CPU 标准库开始。

前置是 [9.1 模型 Passport](../01-quantization-system-overview/README.md)、[9.2 数值表示与张量契约](../02-numerical-representations-and-tensor-contracts/README.md)、[9.3 校准协议](../03-calibration-observers-and-error-measurement/README.md) 和 [9.5 混合精度策略](../05-activation-quantization-and-mixed-precision/README.md)。这一节关注生产、导出和交付。逐位解包、实际 repack 和 GPU 验收分别由 9.7、9.8、9.13 承接。

## 1. 从算法到加载，四个问题各有答案

| 层次 | 存在哪个地方 | 应该问什么 |
| --- | --- | --- |
| 生产工具与算法 | 工具版本、运行命令、recipe、校准记录 | 什么代码把原始权重变成了量化参数？用了哪份数据？ |
| 量化方案 | 应用到层或算子的数值契约 | W 是 INT4 还是 FP4？沿哪个轴分组？激活何时生成 scale？ |
| 磁盘格式 | 配置、索引、张量文件及配套规范 | 参数怎么序列化？哪些张量是整数打包容器？ |
| 执行路径 | loader、runner 日志、算子对照 | 目标版本接收什么布局？是否 repack？最后跑了哪个 kernel？ |

```mermaid
flowchart LR
    A["输入模型与校准数据"] --> B["生产框架 · recipe"]
    B --> C["算法求 code / scale / zero-point"]
    C --> D["导出器写配置和分片"]
    D --> E["推理引擎解析格式与加载"]
    E --> F["准备计算布局 · 选择算子"]
    classDef input fill:#ecf5ff,stroke:#4283b1,color:#14314a;
    classDef producer fill:#fff2de,stroke:#cc913d,color:#563715;
    classDef runtime fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    class A input;
    class B,C,D producer;
    class E,F runtime;
```

以 AutoRound 为例，算法配置与输出格式各有入口。官方实现列出了 `auto_gptq`、`auto_awq`、`llm_compressor` 等 exporter，并分别约束 scheme。因此看到 GPTQ 兼容格式，只能说它通过某种 GPTQ 契约序列化，实际优化算法还要查 producer 的 recipe。即便两个文件都使用 safetensors，仍需区分内部的打包规范。safetensors 的文件头告诉你张量名字、容器 dtype、shape 和数据范围。它没有规定某列对应哪个输入通道，也没有规定每个 4 bit 槽的位序。 [AutoRound 的算法与导出入口](https://github.com/intel/auto-round#model-quantization-cpuintel-gpugaudicuda) · [safetensors 文件规范与布局](https://github.com/huggingface/safetensors#format)

## 2. 两条模型生产路线

### 2.1 LightCompress：从算法配置选到输出后端

ModelTC 的 LightCompress 沿用了 `llmc` 包名。它用 YAML 固定模型、校准、算法、量化 scheme 与保存路线。阅读时先找 `quant.method`，再看权重位数、对称性、分组和是否打包，最后看 `save`。下面三种结果分别回答不同问题：

| 路线 | 输出在后续用来做什么 |
| --- | --- |
| `save_trans` | 保存变换后的浮点权重，供另一条量化路径接着处理 |
| `save_fake` | 保存用于模拟低精度误差的结果，便于算法与质量对照 |
| `save_vllm` | 走 vLLM 对应的真量化导出分支，同时变更保存配置 |

本节源码对照固定 LightCompress 提交 `86f564ddb1d6548b228c67a10509a4ed7264345c`。选该版本的 AWQ W4A16 配方，权重是 INT4、对称、沿输入通道每 128 项成组，并开启打包。整数的 vLLM 导出分支会写 `compression_config`，其中含 `quant_method=compressed-tensors`、`format=pack-quantized` 和权重的 group 契约。仓库仍有面向其他消费端的保存路线，其张量命名和布局需独立核验。 [LightCompress 配置说明](https://github.com/ModelTC/LightCompress/blob/main/docs/en/source/configs.md) · [固定 AWQ 配方](https://github.com/ModelTC/LightCompress/blob/86f564ddb1d6548b228c67a10509a4ed7264345c/configs/quantization/backend/vllm/awq_w4a16.yml) · [固定导出代码](https://github.com/ModelTC/LightCompress/blob/86f564ddb1d6548b228c67a10509a4ed7264345c/llmc/utils/export_vllm.py)

### 2.2 LLM Compressor：从 modifier 到 compressed-tensors

LLM Compressor 用 recipe 管理 modifier。以 GPTQ 生产权重为例，校准 token 先经过被量化的模块，modifier 收集估计所需数据、更新权重和量化参数，随后由保存路径将量化对象序列化。Targets 与 ignore 定义覆盖范围。比如用 `Linear` 作为目标，同时忽略 `lm_head`，应该在实际结果里确认哪些 Linear 出现打包张量，输出头仍保存为什么类型。相同的 W4A16 方案也可以通过其他权重量化算法生产。

保存时继续核对 compressed-tensors 中的 format。比如保存函数支持在磁盘压缩和 dense 形式之间切换。执行成功的日志只能证明方法返回，确认已打包还需要配置与权重文件的证据。在小模型上可以先保存真实文件再逐项检查，然后再迁移到固定 revision 的 Qwen3-8B。 [LLM Compressor 的 scheme 指南](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/guides/compression_schemes/) · [保存实现](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/api/llmcompressor/transformers/compression/compressed_tensors_utils/) · [compressed-tensors 项目](https://github.com/vllm-project/compressed-tensors)

本节在 CPU 上完整导出了一个单层 Llama 的 W8A8 checkpoint。七个目标 Linear 的权重从 F32 变为 I8，各增加一份权重 scale，忽略的 `lm_head` 保持 F32。输出为 `int-quantized`，可与下文 W4A16 的 `pack-quantized` 对照。LightCompress 部分已执行配置写入并检查公开产物，完整 CUDA `save_vllm` 仍待验收。 [生产命令和输出对照](producer-runs.md) · [观测记录](evidence/README.md)

### 2.3 发布说明和 tensor 证据不一致时怎么办

用 `RedHatAI/Qwen3-8B-quantized.w4a16` 的固定 revision `32527053243a382bc56e941c964fc516a5014d39` 做一份实物阅读。作者记录了 LLM Compressor 与 GPTQ。模型卡正文写的是 group size 64，但这个 revision 对应的 `config.json` 和 `recipe.yaml` 都记录了 128。不要只抄文件名和介绍。继续检查该分片的张量，再记录冲突。

| 对象 | 本节观测 | 能回答的问题 |
| --- | --- | --- |
| `config.json` | `quant_method=compressed-tensors`、`format=pack-quantized`、非对称 INT4、G128 | 文件宣称的量化契约 |
| `recipe.yaml` | GPTQModifier、按组 G128、`lm_head` 忽略 | 生产 recipe 的直接记录 |
| `model.safetensors.index.json` | 层 0 的 `q_proj` 四个相关张量都在第 1 片 | 应到哪个文件定位这些名字 |
| 第 1 片的 safetensors 文件头 | `weight_packed` I32 `[4096,512]`，`weight_scale` BF16 `[4096,32]` | 真实磁盘容器类型与形状 |
| 同一个文件头 | `weight_zero_point` I32 `[512,32]`，`weight_shape` I64 `[2]` | zero-point 和形状元数据的存储线索 |

对 $K=4096$ 的投影，如果一个 32 bit word 装入八个 INT4 code，权重的打包轴大小为 $4096/8=512$。在按 K 分组、每组一个 scale 的这个约定里，G128 对应 $4096/128=32$ 组。文件头里观察到的维度与配置互相支持。若照正文的 G64 推演，该位置会有 64 组。请在 Passport 保留归档版本和冲突记录。文件头没有给出 `weight_shape` 这个张量内的两个数，也没有证明位序或输出正确性。 [固定模型卡](https://huggingface.co/RedHatAI/Qwen3-8B-quantized.w4a16/blob/32527053243a382bc56e941c964fc516a5014d39/README.md) · [固定配置](https://huggingface.co/RedHatAI/Qwen3-8B-quantized.w4a16/blob/32527053243a382bc56e941c964fc516a5014d39/config.json) · [固定 recipe](https://huggingface.co/RedHatAI/Qwen3-8B-quantized.w4a16/blob/32527053243a382bc56e941c964fc516a5014d39/recipe.yaml) · [只读观测记录](evidence/redhat-qwen3-8b.json)

## 3. 框架应该怎么选

如果要研究 calibration、Observer、图中哪些算子需要共享 scale，可沿 MQBench、PPQ 学习。它们的产物常围绕图、fake quant 与目标后端交付。要产出 LLM 权重，可从 LightCompress、LLM Compressor、AutoRound、ModelOpt、GPTQModel 中选择，先确认模型适配和目标格式的交集。把「算法研究」、「模型导出」和「实际执行」分开设置验收。

LightCompress 和 LLM Compressor 在这里各自读取原始 checkpoint、计算量化参数、导出供引擎加载的文件。如果手上已经有量化产物，需要换格式，先判断能否只转换存储布局。比如一组无符号 INT4 的 code 为 `[1,9]`，组 scale 是 0.125，zero-point 是 8。首项放低四位时字节是 `0x91`，首项放高四位时字节是 `0x19`。用各自位序读回的逻辑 code 一致，反量化都得到 `[-0.875,0.125]`。换格式时还要验证完整分组、排列与 scale 精度，再用同一组输入对照 Linear 输出。若目标的分组或数值范围无法等价表示，可能需要重新量化，此时应追加误差验收。

比如想解释两个 W4A16 模型谁更准确，先匹配原始模型、权重位宽、分组、数值范围、校准语料和评测协议。若同时改变了导出方式、修改了哪些模块、或者切换了引擎，就要拆成多轮对照。想比较 A100 与 C500，可以先使用一份通过数值核验的 checkpoint，再按各自插件选可用 kernel。支持矩阵只能用于选候选，启动日志和 profiling 才能确认执行。 [框架对照表](framework-matrix.md)

## 4. 把导出过程留成可复查的记录

每次导出用一份 [Passport](../templates/model-passport.md) 记录下面四类证据。

1. 保存输入模型与 tokenizer 的来源和 revision，记录校准文本、模板、token budget 及训练/评估划分。
2. 保存工具、依赖、设备、命令与本次使用的 recipe。记录 targets、ignore 和实际访问到的层。
3. 保存输出配置、分片索引和相关张量的清单。用文件摘要标识对应产物，避免把不同轮次的 config 和 shard 混用。
4. 用参考路径核对解包值、scale 和 Linear 输出。另用目标平台做小流量 smoke、数值对照与性能测量。

```mermaid
flowchart TB
    A["生产记录 · 模型与校准版本"] --> B["保存配置 · 声明的格式与层范围"]
    B --> C["分片索引和文件头 · 实际张量"]
    C --> D["数值核验 · 解包值和输出"]
    D --> E["运行证据 · 加载 / 后端 / 性能"]
    classDef source fill:#ecf5ff,stroke:#4283b1,color:#14314a;
    classDef disk fill:#fff2de,stroke:#cc913d,color:#563715;
    classDef run fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    class A source;
    class B,C disk;
    class D,E run;
```

vLLM v0.34.0 的 `get_quant_config` 依次查模型顶层的 `quantization_config`、文本子配置中的同名字段，再回退到顶层的 `compression_config`。这个顺序有助于理解为什么不能凭一个键名判断另一个框架的输出必然不兼容。实际加载还需要模型能被识别，配置被映射到对应量化类，张量名字和布局匹配，平台存在支持的实现。同一个目录中若出现两个量化段，先保留两份证据，查目标版本采用了哪一份。 [vLLM v0.34.0 模型加载源码](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/model_loader/weight_utils.py)

## 5. 怎样定位第一处失败

| 现象 | 首先核对 | 后续证据 |
| --- | --- | --- |
| 只有浮点 `.weight`，输出目录起名 INT4 | 是否走了 fake/transform 保存，或保存函数是否启用了磁盘压缩 | 查保存分支、`format` 和当前模块的张量 |
| 有 `weight_packed`，启动说不识别方案 | quant 配置键、量化类分派、模型结构与版本 | 运行时配置解析日志 |
| 加载成功，输出和浮点对照不符 | 原始层形状、轴、scale、zero-point、组序和位序 | 选一个非方阵 Linear 做解包与 Q/DQ 对照 |
| 数值对齐，服务吞吐没有改善 | 是否回退、repack 与中间写回、负载是否合理 | 设备上的算子 trace 和相同质量预算的服务数据 |

本节的 CPU 预检只读配置、索引和 safetensors 文件头。先用 [实验手册](lab.md) 跑正常样本与不匹配案例，确认自己能准确指出哪一层证据缺失。再用 [9.7](../07-checkpoint-formats-and-quantized-weight-abi/README.md) 的 ABI 对照追位布局和 loader 数据契约。
