# 从 Qwen3-8B-AWQ 追到 Marlin CUDA Kernel

[9.13 正文](README.md) · [CPU 实验](lab.md) · [实机实验](gpu-lab.md)

这条路线固定上游 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）和模型 `Qwen/Qwen3-8B-AWQ`（`4da05a8edb55c6046cce958586c33b61da07bb79`）。对照条件为单卡、TP=1、FP16、常规非 batch-invariant 推理。表中的设备路径来自源码，实机核对以 [GPU 实验](gpu-lab.md) 捕获的观测为准。 [vLLM 发布标签](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) · [模型固定配置](https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/4da05a8edb55c6046cce958586c33b61da07bb79/config.json)

在 Linux 的课程仓库根目录运行以下命令可获得只读源码副本。也可以直接跟随下文的行号。

```bash
mkdir -p .local/src
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git .local/src/vllm-v0.34.0
git -C .local/src/vllm-v0.34.0 rev-parse HEAD
rg -n 'def (_verify_quantization|get_quant_config|choose_mp_linear_kernel|process_weights_after_loading|apply_gptq_marlin_linear)\(' .local/src/vllm-v0.34.0/vllm
```

## 1. 模型配置解析与层方法的选择

从 `ModelConfig._verify_quantization()` 开始。它读取架构配置中的量化声明，考虑用户请求和按顺序运行的 `override_quantization_method()` 钩子，为后续构建确定统一的方法名，并校验平台是否支持该方法。对本例可在 `AutoAWQConfig` 的钩子里核对 `awq` 如何归入 `auto_awq`。模型这一层仍看不到每个局部 Linear 的具体张量形状。 [模型选择逻辑](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/model.py#L1307-L1392) · [AWQ override](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L245-L260)

接着跟到 `VllmConfig._get_quantization_config()`，看 `get_quant_config()` 怎样得到注册类的实例。先查 HF 主配置，再看嵌套的 `text_config` 或 `compression_config`。指定方法的配置也可能从类定义的 sidecar 文件获得。构建配置时检查设备 capability 和激活 dtype 并更新量化配置，层构建时还会补充局部条件。实验记录同时保留用户请求值、HF 字段值、解析后的类和代码版本。 [配置对象构建](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/vllm.py#L818-L849) · [配置来源与实例化](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/model_loader/weight_utils.py#L191-L340)

在 `LinearBase` 的初始化里，解析器才把实际的层对象、prefix、量化配置关联起来。给同一个模型对照三个不同层，例如 `model.layers.0.self_attn.qkv_proj`、`model.layers.0.mlp.down_proj`、`lm_head`。检查融合名、skip 规则和 LM Head 的量化开关后，才能为每层记录所用的 `quant_method`。自动回退到 AWQ 传统方法与跳过量化、使用普通 Linear 是两种不同情况。 [LinearBase](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py#L260-L278) · [量化解析钩子](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/base_config.py#L284-L332) · [AWQ 的每层判断](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L261-L310)

## 2. 创建权重时选好后端，同时保留装载格式

`AutoAWQMarlinLinearMethod.create_weights()` 的调用发生在 checkpoint 流式读取之前。别只抄类名里的 Marlin。函数会将全局及局部 `(K,N)`、weight scalar type、激活 dtype、group size、zero-points 等组成 `MPLinearLayerConfig`，交给 `choose_mp_linear_kernel()`。注册参数时用的仍是 **AWQ 装载格式**。把 `packed_dim`、`packed_factor`、`input_dim`、`output_dim` 一同记录，后续切片依赖它们。 [AWQ 参数与 Kernel 初始化](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L390-L460)

选择器按当前平台的候选顺序检查。上游 CUDA 路线中，A100 是 SM80，优先列表里依赖 SM90 的 Cutlass W4A8 和 Machete 不满足该设备条件。Marlin 还要检查权重量化类型、激活位宽、分组和 TP 局部 K。在这一版，普通 tile 对齐通过后处理 padding 解决，跨 rank 的组切割走兼容性拒绝。候选顺序也可能受运行选项影响，请从实际进程中取得选中类。 [CUDA 候选表](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/__init__.py#L520-L546) · [选择器与拒绝原因](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/__init__.py#L849-L912) · [Marlin 条件](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L26-L68)

排查 `--linear-backend` 时，保留以下三层的结果。

| 层次 | 检查内容 |
| --- | --- |
| 选项解释 | 该名字是否映射到这一族 Kernel 类。有映射但这个层族没有对应类时，源码会告警并保留原列表 |
| 候选资格 | 对保留的候选执行禁用名单、device capability 和 `can_implement()` 检查。列表里有候选但全不合格时，查看聚合失败原因 |
| 实际执行 | 已选类与已编译的设备实例还要通过扩展和数据检查。运行时抛出的缺符号、stride 或 CUDA launch 错误应单独保留 |

某个架构上的 Python 资格和 wheel 中可用的编译产物分别核对。 [候选过滤](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/__init__.py#L401-L431) · [CMake 架构与文件](https://github.com/vllm-project/vllm/blob/v0.34.0/CMakeLists.txt#L651-L697)

## 3. Loader 将磁盘权重写进已注册的参数

在 `BaseModelLoader.load_model()` 比较 `initialize_model()`、`self.load_weights()`、`process_weights_after_loading()` 的真实顺序。`DefaultModelLoader` 把 safetensors 等格式的权重迭代器交给模型的 `load_weights()`，后者确定哪些名字进入哪些参数。这个版本默认只对返回已装载名字的非量化模型做严格缺名检查。量化工程记录应另外核对课中追踪的参数，保留源张量和目标形状。 [加载阶段总入口](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/model_loader/base_loader.py#L68-L118) · [默认 loader 的完整性检查](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/model_loader/default_loader.py#L491-L523)

Qwen3 的 `Qwen3ForCausalLM.load_weights()` 通过 `AutoWeightsLoader` 使用模型映射。Qwen3Model 继承 Qwen2Model。沿 `WeightsMapper` 看 `q_proj/k_proj/v_proj` 怎样变为 `qkv_proj`，以及张量的 `shard_id` 怎样跟着走。再沿 `weight_loader_v2()` 看参数类型决定的装载函数。对 fused QKV，先用逻辑上的 head 偏移和每 rank 分配确定切片，再将 packed 轴上的 offset/size 换成 word 单位。 [Qwen3 映射和入口](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py#L254-L331) · [Qwen2 映射基类](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen2.py#L312-L322) · [张量元数据转交](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/utils.py#L124-L163) · [QKV 分片装载](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py#L1264-L1287) · [参数切片](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/parameter.py#L152-L173)

以 `model.layers.0.self_attn.k_proj` 为例写一行断点记录。

| 字段 | TP1 推导值 |
| --- | --- |
| checkpoint 名 | `model.layers.0.self_attn.k_proj.qweight` |
| 目标参数及 shard | `model.layers.0.self_attn.qkv_proj.qweight`，`k` |
| 载入前 K 投影形状 | `[4096,128]` 个 INT32，逻辑 `[4096,1024]` |
| 融合参数形状和写入位置 | `[4096,768]`，沿输出 word 轴写 `[512,640)` |
| scale 写入位置 | `[32,6144]`，沿逻辑输出轴写 `[4096,5120)` |

源张量形状已用固定 revision 的 safetensors 文件头核对，Q 为 `[4096,512]` 个 INT32，K、V 各为 `[4096,128]`，三者的 scales 均为 BF16。融合张量及其目标范围是上表按源码推导的 TP1 结果，实机应再核对目标 tensor 的 dtype 与形状。TP 大于 1 时同时检查 KV head 复制。 [公开文件头记录](evidence/qwen3-awq-header.json) · [QKV 本地 head 偏移](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py#L1108-L1147)

## 4. 加载后，由已选后端接管布局

模型加载工具遍历模块并调用量化方法的 `process_weights_after_loading()`。这个阶段可能发生参数替换，也可能分配暂存或工作缓冲。请在调用前后分别记录 name、shape、stride、dtype、device 和布局语义。加载中途的 `[K,N/8]` 可以与 checkpoint 核对，替换后的张量要用 Kernel 的消费契约核对。 [遍历量化层的后处理入口](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/model_loader/utils.py#L129-L186)

第一段在 `auto_awq.py` 内完成。对 qweight 解包、撤掉 AWQ 位槽排列，再沿 K 重新打包。对 qzeros 解包后也撤掉排列，转置逻辑矩阵并在 N 上打包，得到 `[N/8,G]`。对本例融合层，qweight 的 `[4096,768]` 变为 `[512,6144]`，qzeros 的 `[32,768]` 变为 `[768,32]`，scales 暂时还是 `[32,6144]`。K 和 N 的容量没有改变。 [AWQ 转换源码](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L70-L160)

第二段在 `MarlinLinearKernel.process_weights_after_loading()`。先计算组兼容的 padded K/N，再把输入轴打包权重交给 `_C::gptq_marlin_repack`。在同一次后处理中，scales、zero-points 和 bias 也要各自排列。这个 operator 名来自它消费的中间布局，模型的磁盘配置仍是 AWQ。 [Marlin 权重预处理](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L73-L142) · [扩展中的 Repack](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/gptq_marlin_repack.cu#L198-L261)

读 padding 时，可以手算 `K=96, N=48, group_size=32`。两组 tile 约束中，按 `N=64,K=128` 准备需要 8192 个逻辑位置，按 `N=128,K=128` 则要 16384 个。此例选择前者，并令输入的额外 K 位置为零，返回时裁掉额外 N 列。若全局 K=384、TP2 使局部 K=192，而 G128 的组跨 rank，就算把局部 K 补到 256，也无法从 padding 重新获得需要的组和切片映射。 [padded K/N 计算](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L201-L230) · [Marlin 的 TP 拒绝条件](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L48-L68)

## 5. 每次前向调用 Python 算子与 CUDA 执行实例

建议在 GPU trace 中把这四个深度分开标注。

1. 层方法 `AutoAWQMarlinLinearMethod.apply()` 调用 `self.kernel.apply_weights()`。同一个对象沿用加载后的参数。 [层方法入口](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L463-L485)
2. `apply_gptq_marlin_linear()` 将激活展平为 `[M,K]`、补齐 K，调用 `torch.ops.vllm.marlin_gemm` 后裁去 N 的 padding 并恢复输出形状。运行时的 $M$ 来自这次前向，不能用初始服务的请求 batch 数代替。 [Python 入口](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L635-L677)
3. Python 的 `_marlin_gemm` wrapper 处理缓冲并调用 `torch.ops._C.marlin_gemm`。成功导入类只说明 Python 层可见，真正调用还依赖该扩展内已注册的 CUDA 实现。 [wrapper 与注册](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L371-L454) · [CUDA 注册](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/marlin.cu#L654-L672)
4. `marlin.cu` 核对设备、stride、对齐和尺寸，再选模板实例与启动配置。查 `get_marlin_kernel`、`determine_exec_config` 和 launch。用 profiler 的 CPU op 与 device event 关联证明真的发出了 Kernel，并把当时的 $M,K,N$、激活 dtype 和预处理后的权重布局记进同一条记录。 [输入验证](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/marlin.cu#L407-L494) · [模板选择](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/marlin.cu#L182-L237) · [执行配置与 Kernel launch](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/marlin.cu#L274-L396)

最后看模板内部。一条 W4A16 路径从打包的 INT4 取码，按权重类型、零点和 scale 准备 MMA 消费的片段，再执行矩阵乘累加。关注指令级数据类型时，记录实际 fragment 的类型与模板实例。 [模板类型生成](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/generate_kernels.py#L53-L77) · [Marlin 解包、scale 和 MMA](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/marlin_template.h#L984-L1022)

### 上游 AWQ 的另一条路径

固定版本的 `AutoAWQLinearMethod.apply()` 仍消费原 AWQ 布局。当展平的 $M$ 达到 256，或者开启 batch-invariant，走 `awq_dequantize` 加 Matmul，常规小 $M$ 调用 `awq_gemm`。其中 `VLLM_USE_TRITON_AWQ` 切换这两个算子 wrapper 内的实现。它作用于已经进入这条 AWQ 执行路径的调用。 [AWQ apply 分支](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L817-L840) · [AWQ extension/Triton wrapper](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/_custom_ops.py#L481-L524)

## 6. 对照同为 W4A16 的其他两条路径

### AutoGPTQ

同样采用 INT4 和分组 scale 时，AutoGPTQ 先解释 GPTQ 的 packing 轴、对称类型和模型层配置，再创建参数并选择 MP 后端。在这版 dense 路径中，对称 INT4 用 `uint4b8` 表达固定 bias，`zero_points=False` 指后端不消费每组动态的 zero-point buffer。仍可在 checkpoint 和加载链路中看见 `qzeros`，选定方法的执行不等于器件读取了它。 [AutoGPTQ 层方法](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_gptq.py#L316-L464)

版本边界需要单独核对。分组 GPTQ 的 `desc_act=True` 在 `v0.34.0` 会被配置拒绝，`group_size=-1` 为可规范化的例外。默认 mapper 过滤 `.g_idx`。遇到旧产物，回到该旧版本自己的配置、ABI 和加载源码，或者采用经核验的转换。只改 JSON 并不会重建已经打包的权重。 [desc_act 检查](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/gptq_utils.py#L20-L46) · [GPTQ mapper](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/base_config.py#L243-L248)

### vLLM-MetaX 的 C500 路径

固定插件提交声明 platform 和 general 插件入口。运行时平台由插件发现，量化 registry 让 `MacaAutoAWQConfig` 从 `awq` 和 `auto_awq` 进入 MetaX 层方法。因为类名也可能是 `AutoAWQLinearMethod`，检查 `type(method).__module__` 才能区分来源。 [入口声明](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/pyproject.toml#L42-L47) · [平台与插件注册](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/__init__.py#L13-L36) · [AWQ 注册](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/registry/quant_config/auto_awq.py#L32-L51)

在固定插件源码上，`group_size % 32 == 0` 的 AWQ 分支用 `mx_ops.awq_to_gptq_4bit` 准备权重，执行边界经过 `torch.ops.vllm._apply_awq` 后调用 `mx_ops.awq_gemm`。其 native wrapper 进入 MACA 扩展，BF16 还可能走 FP32 输出临时缓冲。若设置 `VLLM_USE_TRITON_AWQ`，转换 wrapper 直接返回原权重，GEMM wrapper 使用 Triton。另一分组分支走显式 DQ 和 Matmul。这里的算子名字和上游相似，需要把 MACA、插件、`mcoplib`、开关及实测设备事件一起归档。 [MetaX 装载与分派](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/registry/quant_config/auto_awq.py#L75-L172) · [native/Triton wrapper](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/_custom_ops.py#L55-L77)

### 迁移到其他 runtime 时保留哪些证据

SGLang 的量化方法与 TensorRT-LLM 的模型加载入口也要从各自版本的配置和流程确认。FastLLM 和 llama.cpp 可作为其他 checkpoint 及设备布局的对照。迁移记录最少保留模型产物 revision、层名、物理权重、加载转换、执行配置和 profiler 证据。按这六项核对同一个模型，跨系统的结论才有共同参照。 [SGLang 量化入口](https://docs.sglang.io/docs/advanced_features/quantization#offline-quantization) · [TensorRT-LLM 量化文档](https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html#running-pre-quantized-models) · [FastLLM 源码](https://github.com/ztxz16/fastllm) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp)

下一步用 [CPU 实验](lab.md) 把这些职责拆成能逐步校验的阶段，再在 [实机实验](gpu-lab.md) 把当前机器的实际路径补进 [Runtime Trace](runtime-trace.md)。
