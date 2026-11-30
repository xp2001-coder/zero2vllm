# 9.7 Checkpoint Format 与 Quantized Weight ABI

[本篇目录](../README.md) · [上一节 9.6](../06-quantization-frameworks-and-export/README.md) · [实验手册](lab.md) · [练习与答案](exercises.md) · [下一节 9.8](../08-bit-packing-serialization-and-repack/README.md)

你手上有两个 Qwen2.5-7B-Instruct W4A16 G128 checkpoint。层 0 的 `k_proj` 在两边都叫 `qweight`，dtype 都是 I32，一个 shape 是 `[448,512]`，另一个是 `[3584,64]`。把它们交给相同的解包代码，会在哪一步出错？这一节先用非方阵小矩阵手算，再对照真实文件和 vLLM 源码。读完应能写下具体到轴、位槽、分组和零点编码的权重契约，并用一个 CPU Linear 检验它。

前置是 [9.2 分组与数值表示](../02-numerical-representations-and-tensor-contracts/README.md) 和 [9.6 checkpoint 预检](../06-quantization-frameworks-and-export/README.md)。本节的两份真实 checkpoint 只读取公开配置、索引和文件头。解包和输出对照在可控的教学权重上执行。

## 1. 容器、磁盘契约和执行布局

safetensors 定义文件头、dtype、shape 和 payload 范围。例如 `I32[448,512]` 确定了一个张量占多少字节，也能按规范推出文件视图的连续行主序。含有多个 INT4 槽的 I32 仍要另查契约，才能确定每一位对应哪个输入或输出通道。常说的 `.bin` 则只是文件后缀，具体序列化方式由保存工具决定。

这里把决定量化权重如何被消费的约定称为 **Quantized Weight ABI**。一份可复查的记录包含：

| 契约 | 需要记录的内容 |
| --- | --- |
| 物理布局 | name、shape、dtype、轴、word 宽度、槽位顺序、字节序与尾部规则 |
| 数学解释 | code 的有符号性、scale 与 zero-point 的粒度和编码、分组映射、bias |
| 加载与执行 | loader 识别的版本、分片时切哪些轴、加载后重排、算子要求的布局或 stride |

文件头没有独立的任意 stride 字段。比如 shape 为 `[4,16]` 的 I32 连续文件视图，word 元素的 stride 是 `[16,1]`。转置 view、设备参数或重排后权重的 stride 要从对应对象或实现获取。应分开记录文件中的物理 word stride、逻辑 INT4 坐标和 kernel 实际读取布局。 [safetensors 格式规范](https://github.com/huggingface/safetensors#format)

## 2. 同一矩阵为何能写成两种 shape

沿用 PyTorch Linear 的权重记法 $W[N,K]$。$n$ 为输出通道，$k$ 为输入通道，$y[m,n]=\sum_k X[m,k]\widehat W[n,k]+b[n]$。为说明两个 on-disk 格式，先把逻辑码转成 $D[k,n]=q[n,k]$。这一节取 $K=32,N=16,G=8$，四个连续输入组。32 位 word 可存 8 个 4 bit code，示例的 K、N 均可以被 8 整除。

![GPTQ 和 AWQ GEMM 沿不同轴把八个 INT4 code 写入 I32](assets/packing-axes.svg)

| 张量 | GPTQ 风格 | AWQ GEMM 风格 | 下标含义 |
| --- | --- | --- | --- |
| `qweight` | I32 `[K/8,N]` → `[4,16]` | I32 `[K,N/8]` → `[32,2]` | GPTQ 沿 K 聚在一个 word，AWQ GEMM 沿 N 聚在一个 word |
| `qzeros` | I32 `[K/G,N/8]` → `[4,2]` | I32 `[K/G,N/8]` → `[4,2]` | 每组、每输出一个逻辑零点，按 N 打包。两者仍要各查槽位和零点编码 |
| `scales` | 浮点 `[K/G,N]` → `[4,16]` | 浮点 `[K/G,N]` → `[4,16]` | 行为组，列为输出。dtype 以相应发布文件为准 |
| `g_idx` | I32 `[K]` → `[32]` | 本节所读 AutoAWQ GEMM 使用隐式连续组 | 记录每个输入的 group ID |
| `bias` | 可选，浮点 `[N]` | 可选，浮点 `[N]` | 按输出通道在累加后相加 |

这里的 GPTQ 示例取 AutoGPTQ v0.7.1 INT4 buffer 定义，AWQ 取 AutoAWQ v0.2.9 GEMM。小矩阵用来讲清坐标。实际 producer 和 kernel 有自己的维度对齐、支持位宽与尾部规则，应从对应实现取得。不能用同名张量和同一公式替代这些前提。 [AutoGPTQ buffer 与 pack](https://github.com/AutoGPTQ/AutoGPTQ/blob/v0.7.1/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L47-L71) · [AutoAWQ GEMM buffer](https://github.com/casper-hansen/AutoAWQ/blob/v0.2.9/awq/modules/linear/gemm.py#L114-L144)

### 手算一个 word

把最右的十六进制位叫低位槽 0。读槽函数是 $\operatorname{nib}(w,i)=(w\operatorname{\,shr\,}4i)\mathbin{\&}15$。以逻辑顺序的码 `[0,1,2,3,4,5,6,7]` 为例：

| 项目 | GPTQ 的连续槽 | AutoAWQ GEMM 的交错槽 |
| --- | --- | --- |
| 槽 0 到槽 7 的 code | `0 1 2 3 4 5 6 7` | `0 2 4 6 1 3 5 7` |
| word 的十六进制写法 | `0x76543210` | `0x75316420` |
| 小端文件字节 | `10 32 54 76` | `20 64 31 75` |
| 逻辑偏移 0 到 7 各取哪个槽 | `0 1 2 3 4 5 6 7` | `0 4 1 5 2 6 3 7` |

放到实验的同一个 $W$ 上，GPTQ 第一列的输入 `k=0..7` 形成非交错 word，AWQ 第一行的输出 `n=0..7` 形成交错 word。两个 `qweight[0,0]` 的逻辑来源就已有区别。遍历一个坐标 $(k,n)$ 时，GPTQ 查 `qweight[k//8,n]` 的 `k%8` 槽。AWQ GEMM 查 `qweight[k,n//8]`，槽位来自上表的逆置换 `[0,4,1,5,2,6,3,7][n%8]`。比如 `k=9,n=2`，GPTQ 查 `[1,2]` 的槽 1，AWQ 查 `[9,0]` 的槽 1。两边这个逻辑码都是 11。 [AutoAWQ 写入 qweight 和 qzeros](https://github.com/casper-hansen/AutoAWQ/blob/v0.2.9/awq/modules/linear/gemm.py#L197-L229) · [读取与解交错](https://github.com/casper-hansen/AutoAWQ/blob/v0.2.9/awq/utils/packing_utils.py#L4-L39)

若最高槽是 8 到 15，word 作为有符号 I32 显示时可能为负。例如 `0xfedcba98` 是 I32 的 `-19088744`，小端字节仍是 `98 ba dc fe`，八个 4 bit 槽仍可取回 `[8,9,…,15]`。不同环节分别指定字节序、槽次序、打包轴和 code 的数值解释。

## 3. 零点如何存、分组如何选

读出 $q$ 后，用对应组的参数做反量化。

$$
\widehat W[n,k]=s[g(k),n]\big(q[n,k]-z[g(k),n]\big)
$$

![从逻辑坐标读取打包码、分组、scale 和零点](assets/decode-contract.svg)

**zero-point 的编码**。在 AutoGPTQ v0.7.1 的 legacy CUDA 模块中，写入前先做 $z-1$，读取槽后加回一。GPTQModel v5.8.0 的 v2 参考路径用于说明直接存槽值的约定，AutoAWQ GEMM 也直接读取零点，但使用 AWQ 的槽位置。例如实际 $z=8$，legacy 写槽 7，direct 写槽 8。若把 legacy 的槽 7 当作 $z=7$，相同 $q$、相同 $s$ 下读出的权重会比正确结果多 $s$。反过来，将 direct 当作 legacy，会少 $s$。因为偏差取决于 group 和输出，同样的错误进入 Linear 后会随输入求和，不能指望通过一个固定 bias 抵消。旧 writer 在减一后的位运算还有边界历史，实验的 legacy profile 只接受数学零点 1 到 15，遇到无法按该教学契约解释的值会报错。 [AutoGPTQ 写入](https://github.com/AutoGPTQ/AutoGPTQ/blob/v0.7.1/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L153-L166) · [AutoGPTQ 读取](https://github.com/AutoGPTQ/AutoGPTQ/blob/v0.7.1/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L240-L294) · [GPTQModel v1/v2 转换](https://github.com/ModelCloud/GPTQModel/blob/v5.8.0/gptqmodel/utils/model.py#L487-L575) · [GPTQModel v2 参考](https://github.com/ModelCloud/GPTQModel/blob/v5.8.0/gptqmodel/nn_modules/qlinear/torch.py#L384-L405)

**分组映射**。连续分组时 $g(k)=\lfloor k/G\rfloor$，例如 $G=8$ 时，输入 0 到 7 查第 0 组。带显式分组映射的 GPTQ 路径用 `g_idx[k]`。它是一列组号，允许项重复，和长度为 K 的排列向量承担不同职责。AutoGPTQ 的动态 act-order 可以在排列后的列上分组，再将权重与组号恢复到原本的输入顺序。这时相邻输入的 `g_idx` 仍可能不同。静态分组的 act-order 在求参时也可以排序，同时维持原有的分组契约。因此 `desc_act`、是否存在 `g_idx`、`g_idx` 的实际内容需要分别核对。 [AutoGPTQ v0.7.1 分组与逆排列](https://github.com/AutoGPTQ/AutoGPTQ/blob/v0.7.1/auto_gptq/quantization/gptq.py#L155-L178)

在教学 fixture 的 $(n,k)=(0,1)$，$q=1$。用连续组查看第 0 组，$s=1/16,z=4$，权重为 $-3/16$。把映射换成 `g_idx[k]=k%4`，同一个 code 查第 1 组，$s=2/16,z=5$，得到 $-1/2$。用 one-hot 输入 $x[1]=1$、其余为 0，可以直接观察输出改变量 $-5/16$。这个对照在权重 word 保持完全一致时依然能发现错组。

## 4. 同一个 Qwen 非方阵投影的两份实物

选 Qwen 官方发布的 Qwen2.5-7B-Instruct GPTQ-Int4 和 AWQ。固定各自发布 revision，用分片索引找到层 0 的 `model.layers.0.self_attn.k_proj`，只读 safetensors 的 8 字节长度与完整头。原模型这层 $K=3584$、$N=4\times128=512$。$G=128$ 对应 28 组，INT4 对应每个 I32 八槽。下表形状由文件头直接观察，再用这些公式交叉检查。

| 字段 | GPTQ-Int4 | AWQ |
| --- | --- | --- |
| 发布配置 | `quant_method=gptq`、4 bit、G128、`desc_act=false`、`sym=true` | `quant_method=awq`、4 bit、G128、`version=gemm`、`zero_point=true` |
| `qweight` | I32 `[448,512]` | I32 `[3584,64]` |
| `qzeros` | I32 `[28,64]` | I32 `[28,64]` |
| `scales` | F16 `[28,512]` | F16 `[28,512]` |
| `g_idx` | I32 `[3584]` | 该层文件头没有同名张量 |
| `bias` | F16 `[512]` | F16 `[512]` |

两份 `qweight` 都是 917,504 B，因为 $448\times512=3584\times64$。计入本层的 `qzeros`、`scales` 和可见 `g_idx`，将 bias 与文件头排除在外，分别是 4.21875 与 4.15625 bpw。该比较描述发布文件中的字节构成。两份模型的量化契约不同，精度与加载速度还要单独做对照。

检查这两份产物时保留未知字段。GPTQ 的配置没有显式 `checkpoint_format`，其中的 `exllama_config.version` 属于 ExLlama 配置。位槽、零点的真实取值以及 `g_idx` 数据仍要以对应 producer 源码或 payload 验证。用 CPU 样张练习解码时，记录每一个约定的来源。处理真实产物时，逐项确认自己的解码器采用了该产物相应的约定。 [固定发布与有界读取记录](evidence/real-checkpoints.json) · [实验手册中的复查命令](lab.md)

## 5. 另两种常见格式与 vLLM 的转换入口

**compressed-tensors** 使用格式声明选择具体序列化。例如 [9.6 的真实 W4A16 产物](../06-quantization-frameworks-and-export/evidence/redhat-qwen3-8b.json) 的 `pack-quantized` 保存 `weight_packed`、`weight_scale`、`weight_shape` 和非对称量化的 `weight_zero_point`。该产物的 I32 权重是 `[4096,512]`，和上面两个格式各有自己的轴。另一个 `int-quantized` 的 INT8 产物可以直接有 I8 的 `.weight`。选择检查器时必须读取 format 与该层的配置。 [compressed-tensors 实现与说明](https://github.com/vllm-project/compressed-tensors)

**GGUF** 在张量记录中给出维度、GGML 类型和数据偏移。举例，llama.cpp 的 `Q4_0` 每 32 项用一份半精度 scale 和 16 个码字节，两个半区的对应元素共享一个字节。这个 block 把 scale 与 code 放在一处，按实现可算 $18\times8/32=4.5$ bit/weight。它有自己的分块解码，和这里的 `qweight/qzeros/scales` 文件组织不同。 [GGUF 格式说明](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [Q4_0 block](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) · [Q4_0 反量化](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c)

**磁盘格式到执行布局**。在 vLLM v0.34.0 的 AWQ Marlin 路径，loader 先按 AWQ 的形状接收原始产物，加载后把沿 N 打包且交错的 qweight 转换成沿 K 打包的标准顺序，随后交给 kernel 继续后处理。查看算子输入时，要沿着权重创建、加载、后处理、调用的顺序追踪名字和形状。磁盘里是 AWQ GEMM 格式，GPU 上最终读到的 word 可能已换轴并重排。相同的磁盘格式还可以接入其他后端，执行契约取决于运行时版本和平台。 [vLLM v0.34.0 AWQ 加载后转换](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L422-L485)

GPTQ 的运行时能力也随版本变化。vLLM v0.30.0 移除了加载器对 GPTQ 分组动态 act-order 的支持。v0.34.0 的校验器拒绝组量化下的 `desc_act=True`，而 `group_size=-1` 的单组情况会归一化为关闭。CPU 实验演示的是文件中显式 `g_idx` 能表达的契约。打算在 A100 或 C500 上加载时，另外查各自软件栈所选版本和入口。 [vLLM v0.30.0 变更说明](https://github.com/vllm-project/vllm/releases/tag/v0.30.0#breaking-changes--deprecations) · [v0.34.0 GPTQ 校验器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/gptq_utils.py#L20-L46)

## 6. 验收

1. 从一个非方阵 Linear 写出逻辑轴、分组、各物理张量的形状和 word 坐标。
2. 用黄金 word 和 one-hot 输入分别卡住位槽、zero-point 与 `g_idx`。仅比较 shape 会漏掉后两类错误。
3. 用 [实验手册](lab.md) 核对一份真实发布物，提交其 [Passport](../templates/model-passport.md)。把由发布配置声明、由文件头直接观察、须由源码或运行证明的字段分别注明。
4. 到 [9.8](../08-bit-packing-serialization-and-repack/README.md) 再把这些规则变成字节级转换，验证换布局之后保留同一逻辑矩阵。
