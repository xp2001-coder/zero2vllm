# 9.13 量化路径接入 vLLM

[本篇目录](../README.md) · [上一节 9.12](../12-moe-parallel-sharding-and-quantization/README.md) · [下一节 9.14](../14-from-kernel-gains-to-end-to-end-acceleration/README.md)

你拿到一个 `Qwen3-8B-AWQ` checkpoint，把它交给 vLLM。同样是 W4A16、G128，为什么 A100 和 C500 可以读取相同的文件，却需要不同的权重布局和设备算子？要解释这件事，需要沿着**同一个 Linear**，逐段记录配置的解释、权重的去向和执行时的调用。

本节用上游 **vLLM v0.34.0** 的 AWQ → Marlin 路径为主线，以 AutoGPTQ 和 vLLM-MetaX v0.29.0 作对照。CPU 实验读取自建 safetensors 的真实字节，检查加载和 Repack 前后的数值。单卡 A100/C500 提供可复现的验证步骤，设备执行、时延和模型质量待实测。 [上游固定版本](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) · [MetaX 固定版本](https://github.com/MetaX-MACA/vLLM-metax/tree/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8)

| 你要完成什么 | 从哪里开始 |
| --- | --- |
| 学会从 checkpoint 定位 vLLM 的权重和算子 | 本页 → [逐段读源码](source-walk.md) |
| 在普通电脑上拆开每一步，验证位槽、零点和分派条件 | [CPU 实验](lab.md) |
| 用真卡把层名、后端类型和实际 Kernel 关联起来 | [A100 / C500 实机实验](gpu-lab.md) |
| 用自己的日志完成交付 | [Runtime Trace 记录表](runtime-trace.md) · [练习与答案](exercises.md) |

先熟悉 [9.7 的 checkpoint ABI](../07-checkpoint-formats-and-quantized-weight-abi/README.md)、[9.8 的 Repack](../08-bit-packing-serialization-and-repack/README.md) 和 [9.9 的 W4A16 计算](../09-weight-only-gemv-gemm-and-tuning/README.md)。需要做 TP 时，先复算 [9.12 的切分契约](../12-moe-parallel-sharding-and-quantization/README.md)。

## 一次加载，多次执行

![上游 vLLM v0.34.0 的 AWQ Linear 链路。构建时解析配置、选择层方法和候选后端，读取 checkpoint 后依次转换通用格式和 Kernel 布局。每次前向传入当前激活并执行。](assets/runtime-dispatch.svg)

### 1. 配置决定运行时如何读这个产物

Qwen3-8B-AWQ 的发布配置给出 `quant_method=awq`、`bits=4`、`group_size=128`、`zero_point=true`、`version=gemm`。这些字段描述 checkpoint 的契约。配置中的 `backend=autoawq` 是产物元数据，运行时会另行解析 `--quantization` 和 `--linear-backend`。把 `--quantization` 改成 GPTQ 会要求另一套解释规则，磁盘上的字节仍保持原样。模型配置的 `torch_dtype` 为 FP16，发布权重里 `down_proj.scales` 的磁盘 dtype 实为 BF16。分别记录配置 dtype、文件头 dtype 和加载后 dtype。 [Qwen3-8B-AWQ 发布配置](https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/4da05a8edb55c6046cce958586c33b61da07bb79/config.json) · [文件头实查](gpu-lab.md) · [vLLM 方法名解析](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/model.py#L1307-L1392)

按三个粒度分别写下结论。

| 粒度 | 问题 | AWQ → Marlin 示例 |
| --- | --- | --- |
| 模型配置 | 用什么规则解释字段和权重名？ | `AutoAWQConfig` |
| 层方法 | 当前 Linear 怎样分配参数、加载和预处理？ | `AutoAWQMarlinLinearMethod` |
| 层后端及设备执行 | 哪个类准备权重并提交算子？设备实际启动哪个函数？ | `MarlinLinearKernel` → `marlin_gemm` → 实机 trace 中的模板实例 |

### 2. 构建模型时，先分配参数并选路

Linear 知道自己的**全局形状**和**当前 rank 的局部形状**，才可让 `get_quant_method()` 决定跳过某层、走 AWQ 路线或交给其他层方法。对本节的 `AutoAWQMarlinLinearMethod`，`create_weights()` 已构造 `MPLinearLayerConfig` 并调用 `choose_mp_linear_kernel()`，随后注册待装载的 AWQ 参数。候选类依次检查平台、算力、类型、group 等条件。此时可以解释为什么选择某个类，还要等权重装完才能准备它所需的布局。 [Linear 初始化](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py#L485-L505) · [AWQ 层方法](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L390-L485) · [候选筛选](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/__init__.py#L849-L912)

### 3. 加载时，核对磁盘名、融合段和物理槽位

以第 0 层 Attention 投影为例，Qwen3-8B 的输入宽 `K=4096`，每个 head 宽 128。Q 有 32 个 heads，K 和 V 各有 8 个。单卡融合后的 `qkv_proj` 逻辑宽度为 `N=4096+1024+1024=6144`。checkpoint 分别保存 Q、K、V 投影。模型加载器把三组磁盘名映射到同一个融合参数，通过 shard ID 指明该写哪一段。 [模型配置](https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/4da05a8edb55c6046cce958586c33b61da07bb79/config.json) · [Qwen3 融合映射](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py#L250-L270)

向融合参数装入 `k_proj.qweight` 时，K 投影的逻辑输出区间是 `[4096,5120)`。AWQ 沿输出轴打包，每个 INT32 存八个码，因此 word 区间是 `[512,640)`。同一段的 `scales` 沿输出轴仍用逻辑列 `[4096,5120)`，`qzeros` 的输出轴则用 word。三者指向同一批输出通道，切片的单位各有约定。 [QKV shard loader](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py#L1264-L1287) · [Packed 参数的槽位调整](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/parameter.py#L152-L173)

| 单卡融合参数 | 装载形状 | K 投影写入的区间 |
| --- | --- | --- |
| `qweight` | `[4096,768]` | 输出 word `[512,640)` |
| `qzeros` | `[32,768]` | 输出 word `[512,640)` |
| `scales` | `[32,6144]` | 输出通道 `[4096,5120)` |

### 4. 加载后，转换两次布局

第一层转换将 AWQ 的 qweight 从输出轴打包 `[K,N/8]` 改成输入轴打包 `[K/8,N]`，恢复常规 nibble 顺序。qzeros 单独转成 `[N/8,G]`，其中 `G=K/group_size`。第二层转换由已选的后端完成。Marlin 计算 padded K/N，调用 `gptq_marlin_repack` 准备权重，同时排列 scale、zero-point 与 bias。第一层产物是通用中间格式，第二层产物才供 Marlin 使用。 [AWQ 格式转换](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L88-L160) · [Marlin 加载后处理](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L70-L142)

用数学意义检验这个转换。令 $g=\lfloor k/128\rfloor$，先从旧布局解码出 $q_{k,n},s_{g,n},z_{g,n}$，再从新布局恢复同一个三元组。Linear 的输出遵循

$$
Y_{m,n} = b_n + \sum_{k=0}^{K-1} X_{m,k}\,s_{g,n}(q_{k,n}-z_{g,n}).
$$

如果 $q=13,z=10,s=1/8$，此项权重为 $3/8$。把 AWQ 的直接零点误读成旧 GPTQ 加一约定，恢复出的零点变为 11，权重变为 $1/4$。代码能成功读出 INT32、张量形状也吻合，但输入在该位置为 2 时，输出已经差了 $1/4$。先用单点输入定位这种差错，再用稠密输入检验所有组。 [量化张量契约](../02-numerical-representations-and-tensor-contracts/README.md)

### 5. 每个前向，执行当前形状并留下证据

`LinearMethod.apply()` 把当前激活交给已选后端。Marlin 的 Python 入口会将前导维展平为当前 $M$，补齐输入 K，调用注册算子并裁去额外输出列。C++ 仍会按当前形状及数据类型选择实际模板实例。因此初始化时的日志回答“选了哪个类”，设备 profiler 才能说明这个 batch 启动了什么。启动阶段的 Repack 时间、一次 Layer 的 Kernel 时间、整次请求的 TTFT/TPOT 分开记录。 [Marlin 执行入口](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L635-L677)

## 换掉一个条件，链路会怎样变

| 变更 | 第一个值得检查的地方 |
| --- | --- |
| 只修改 `--linear-backend` | 候选列表是否被过滤，目标类能否满足形状和设备条件 |
| 把 FP16 改成 BF16 | 模型配置的 dtype 检查、层方法的 dtype 检查、编译实例和设备实际执行 |
| 把 GPTQ 旧模型的 `desc_act` 设为 true | 分组 GPTQ 在该固定版本的配置检查，权重加载尚未修复任何布局 |
| 单卡正常，TP 后局部 K=192、G128 | 组边界被切开，tile padding 只能补齐形状 |
| 从 A100 换到 C500 | 安装栈、插件注册、层方法类、设备库和 profiler 都重新记录 |
| 权重文件正常，服务输出异常 | 先对单层 dequant 参考，再排查融合偏移、Repack、dtype，最后排查采样与请求端 |

## 完成标准

读者先跑 CPU 实验，说明两个磁盘格式怎样各自还原出预期的 Linear 输出，并能通过失败案例定位到**配置、选路、加载或执行布局**。工程验收再补齐 Layer、Model、Offline、Online 四级证据。能从一个真实层的 checkpoint 张量名追到当前 worker 的 CPU 算子事件和设备 Kernel，并说明哪一步已经实测。 [实验记录表](runtime-trace.md)

把结论写回 [模型 Passport](../templates/model-passport.md)。现在给 `Qwen3-8B-W4A16-G128` 加上格式、融合后的局部形状、通用转换、后端私有布局、选路条件和实际 Kernel。 [9.14 从算子到服务收益](../14-from-kernel-gains-to-end-to-end-acceleration/README.md)
