# 9.10 激活量化、低精度 GEMM 与融合

[本篇目录](../README.md) · [上一节 9.9](../09-weight-only-gemv-gemm-and-tuning/README.md) · [实验手册](lab.md) · [分项报告](gemm-report.md) · [练习与答案](exercises.md) · [下一节 9.11](../11-kv-cache-quantization-and-attention/README.md)

在 9.9 的 W4A16 路径里，低比特码只来自模型权重。这一节让当前请求的激活也进入低精度矩阵乘。每次前向要决定激活 scale，生成 A8 码，完成整数或浮点低精度乘加，再按乘法两侧的 scale 恢复输出量纲。**scale 依赖哪个轴，决定了可以在哪里乘它。** 本节先用 INT8 W8A8 推导，再看 FP8、W4A8、FP4 的条件和融合边界。

前置是 [9.5 激活量化策略](../05-activation-quantization-and-mixed-precision/README.md) 和 [9.9 三基线](../09-weight-only-gemv-gemm-and-tuning/README.md)。矩阵采用 $A[M,K]$、$W[K,N]$、$Y[M,N]$，scale 表示反量化时相乘的数。

## 1. 把一次动态激活量化拆开

以对称窄范围 INT8 为例，常用动态 per-token 契约如下：

$$
a_m=\max_k|A_{mk}|,\qquad
s_A[m]=\frac{a_m}{127},\qquad
q_A[m,k]=\operatorname{clip}_{[-127,127]}\left(\operatorname{RNE}\left(A_{mk}/s_A[m]\right)\right).
$$

一个 token 的 scale 依赖它的整行 K。amax、求 scale 与转换 code 可以在一个量化 kernel 内完成，逻辑上的先后关系仍在。全零行单独处理。课程样例写 scale 1 和全零 code，使恢复值为零。vLLM v0.34.0 的一个对称动态 CUDA 实现写 scale 0，在求倒数时为零行走零分支。两个约定恢复同样的零输出，导出和单测应明确自己采用哪一个。 [vLLM v0.34.0 对称动态量化源码](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/w8a8/int8/scaled_quant.cu#L142-L178)

| 激活策略 | scale 形状示例 | 运行时工作 |
| --- | --- | --- |
| 静态 per-tensor | 标量 | 使用校准时固定的 scale，当前输入仍要做转换与裁剪 |
| 动态 per-token | $[M,1]$ | 每行做一次 K 归约。不同 token 的尺度可以独立变化 |
| 动态 per-token / K-block | $[M,\lceil K/G_A\rceil]$ | 每个 token 的每块分别取范围。GEMM 需要保留各块对应的缩放位置 |

静态和动态比较时，固定权重方案、输入和舍入，单独记录超出可表示范围的元素。有元素正好落在最大码不等同于裁剪。GPU 样例基于 FP16 激活，scale 与转换的中间计算用 FP32。CPU 参考沿用 9.5 的统计和量化规则。

## 2. 什么时候可以整段累加，最后再乘 scale

对于激活每行一个 scale、权重每输出列一个 scale，有：

$$
P_{mn}=\sum_k q_A[m,k]q_W[k,n],\qquad
Y_{mn}=s_A[m]\,s_W[n]\,P_{mn}+b_n .
$$

$P$ 由有符号 INT8 乘法与 INT32 累加得到。scale 在 K 上保持不变，可以提到整段点积之后。随后转到 FP32 执行 scale、bias 等 epilogue，最后 cast 到输出 dtype。若下一层契约直接需要量化 Y，还可以明确定义 $q_Y=\operatorname{clip}(\operatorname{RNE}(Y/s_Y)+z_Y)$。固定输出 scale 可以放到局部 epilogue，动态 per-token 输出 scale 需要横跨 N 的完整输出行做归约。

例如只看激活非对称且权重对称，去除激活零点需要从点积减去 $z_A[m]\sum_k q_W[k,n]$。两边均为非对称且零点在当前段恒定时，有四项：

$$
\sum_k(q_A-z_A)(q_W-z_W)
=\sum_k q_Aq_W-z_A\sum_k q_W-z_W\sum_k q_A+L\,z_Az_W.
$$

$L$ 是这个归约段实际计入的元素数。若 kernel 用 padding，点积、边际和以及 $L$ 必须遵循同一套掩码或填充值契约。Bias 在所有缩放项求和后加一次。ReLU 等非线性也在完整输出上执行。 [vLLM v0.34.0 CUTLASS epilogue 与零点校正](https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/csrc/quantization/w8a8/cutlass/Epilogues.md)

### scale 沿 K 变化时，先缩放部分和

若有 K-block scale，找出激活和权重分组的**共同分段**，使每段内部的 scale 乘积恒定。令第 $j$ 段包括的 K 坐标集合为 $I_j$，则：

$$
P^{(j)}_{mn}=\sum_{k\in I_j}q_A[m,k]q_W[k,n],\qquad
Y_{mn}=\sum_j s_A^{(j)}[m]\,s_W^{(j)}[n]\,P^{(j)}_{mn}+b_n .
$$

例如 $K=7$ 时，A 的块长 3，W 的块长 4。A 的区间在 3、6 切换，W 在 4 切换，共同分段为 $[0,3),[3,4),[4,6),[6,7)$。CPU 实验把这些边界、整数部分和和缩放后的输出都写入报告。

![各 K 组先分别缩放，才能恢复正确的点积](assets/k-partial-scaling.svg)

图中的手算来自一个 $K=5,G_W=2$ 的构造。激活原值是 `[127,0,-127,0,0]`，权重列是 `[127,0,254,0,0]`。对称 A8 的 scale 为 1，权重的前两组 scale 为 1、2。两个原始部分和恰好相反，先相加会得到 0，正确重建值是 $16129-2\times16129=-16129$。这不是浮点容差能解决的误差，根因是把 K 上的 scale 提错了位置。

**累加器有范围。** 对 $[-127,127]$ 内的码，长度 $L$ 的最坏同号和是 $L\cdot127^2$。用有符号 INT32 时，保守上界为 $\lfloor(2^{31}-1)/127^2\rfloor=133144$ 项。允许 $-128$ 后应按更大的绝对值重算。整数部分和即使未溢出，转 FP32 时也可能在超过 $2^{24}$ 后舍入。CPU 用 Python 整数保存精确部分和，另外报告此上界。设备上还要查实际指令和转换点。 [Triton 3.3.1 INT8 dot 语义](https://github.com/triton-lang/triton/blob/v3.3.1/python/triton/language/semantic.py#L1388-L1441) · [NVIDIA PTX mma 类型](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma)

## 3. 四个不同的融合边界

![共享动态量化后，对照独立输出缩放与 GEMM epilogue 融合](assets/w8a8-epilogue.svg)

| 边界 | 可以消掉的中间量 | 实现上要保留的依赖 |
| --- | --- | --- |
| Norm + Quant | 归一化后的 A16 activation 张量 | 先由整行获得归一化统计。带 $\gamma$ 时，量化的 amax 要覆盖实际乘过 $\gamma$ 的值和规定的舍入 |
| Act + Quant | 例如 SiLU 门控乘法的 A16 输出 | 量化范围来自 $u\odot\operatorname{SiLU}(v)$ 的真实输出，可在同一行上合并统计和写码 |
| Quant + GEMM | 完整的 A8 中间张量，或部分写回 | 动态 per-token 量化必须获得整行 K 的范围。跨 CTA 时需共享预计算 scale、重复归约或保留中间码，不能用每个 tile 的局部 amax 冒充整行统计 |
| GEMM + DQ / epilogue | 点积写出的 INT32 $[M,N]$ | 在同一个输出 tile 内完成 scale、bias 和 cast。若 K 上存在不同 scale，仍要先处理各段 |

CPU 的 token-local 调度先量化一行，再消费这一行，逻辑上的激活码暂存由 $MK$ 项降到 $K$ 项。它验证的是调度前后 scale、部分和和输出一致。CUDA 示例对照另一条边界。两条 GPU 路径均保留输入量化与 A8 码，一条独立写 INT32 再缩放，另一条在 GEMM 内完成输出 epilogue。以 $M=128,N=4096$ 为例，减少一个 $[M,N]$ INT32 张量的写和读，对应 $8MN=4$ MiB 的逻辑访问。是否节省同样多的 HBM 读写，要看实际缓存和 profiler。

vLLM v0.34.0 的两个编译 pass 是独立例子。RMSNorm 模式按 epsilon、dtype 和目标算子注册若干 FP8 路径，以及有条件的 Add+RMSNorm+NVFP4。SiLU×mul 的 Act+Quant 模式也依赖指定 FP8 或 NVFP4 算子。因此做端到端核验时，保存实际 matcher 命中的记录和图中 kernel 名。 [RMSNorm 量化融合注册](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/compilation/passes/fusion/rms_quant_fusion.py#L721-L785) · [Act 量化融合 pass](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/compilation/passes/fusion/act_quant_fusion.py)

## 4. W8A8 的两条平台阅读路径

**上游 vLLM v0.34.0。** 阅读 compressed-tensors 的 W8A8 INT8 scheme、kernel 分派和 `CutlassInt8ScaledMMLinearKernel.apply_weights`。这里激活预置 scale 缺省时走动态 per-token `scaled_int8_quant`，产生 INT8 码和 FP32 scale。后续走 `cutlass_scaled_mm` 或带激活零点的变体。常规 INT8 路径的参数契约主要是激活行、权重列或 tensor 尺度。本节的 K-block INT8 用来验证代数，实际后端要按各自的 scale shape、对齐与回退条件匹配。 [W8A8 scheme](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py) · [实际调用](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/scaled_mm/cutlass.py#L107-L137) · [scaled MM wrapper](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/_custom_ops.py#L688-L758)

**vLLM-MetaX v0.29.0。** 与 9.9 相同的固定提交有单独注册的 INT8 `MctlassScaledMMLinearKernel`。它调用共享的激活量化，再将码、scale、bias、可选零点交给 MetaX scaled MM 路径。包装层下可追到已安装组件中的 `mctlassEx.ScaledGEMM`。在 C500 上，应记录注册成功、实际安装库、输入布局、scale shape 和最终 kernel。源码中也能找到 FP8 block adapter，其注册在该提交里被注释。源码证据可以缩小排查范围，实际分派仍由构建与运行决定。 [MetaX INT8 注册与调用](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/registry/linear_kernels/int8.py#L27-L71) · [MetaX scaled GEMM 包装](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/model_executor/layers/quantization/_python_api_ops.py#L342-L388) · [FP8 adapter](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/registry/linear_kernels/fp8.py#L23-L43)

## 5. 从 INT8 扩展到 FP8、W4A8、FP4

| 路线 | 数值契约要看什么 | 实测之前要确认什么 |
| --- | --- | --- |
| INT8 W8A8 | 有符号码、scale、可选零点、INT32 太大时的处理 | Tensor 指令类型、累加与输出 dtype，输入 Q 和输出 epilogue 的代价 |
| FP8 W8A8 | E4M3 / E5M2、有限范围、舍入和饱和。block FP8 的 scale 可能跨 K 变化 | 目标卡能否执行 FP8 乘法，使用哪种 FP8 模式、块规模和 kernel |
| W4A8 | 4 bit 权重与 A8 各有 ABI，权重可能解包到 INT8 或转换到计算所需的片段 | 明确实际 MMA、输入 A8 的格式和时延，保留格式与 backend 证据 |
| FP4 W4A4 类 | E2M1 数据与块尺度绑定。典型 NVFP4 按 16 项用 E4M3 块尺度并加全局尺度，MXFP4 按 32 项用 E8M0 | 两侧的块对齐、轮转、scale 布局、设备和后端是否有原生 microscaling 支持 |

FP8 的量化操作是转换到浮点格式的有限数值集合，公式和 INT8 等间距整数网格不同。FP4 checkpoint 也可由较宽的计算 dtype 消费。A100 的主实验选 INT8，vLLM 在缺少原生 FP8 的设备上有 FP8 权重、A16 计算的路线。固定版本的 vLLM 文档将 Marlin 的 16 位激活与支持 8 位激活的 Humming 路线分别描述，能否选中仍需核对硬件、原始布局和配置。Blackwell NVFP4 另有原生支持及配套条件。 [vLLM v0.34.0 量化平台表](https://docs.vllm.ai/en/v0.34.0/features/quantization/#supported-hardware) · [vLLM FP8 权重路径](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/scaled_mm/marlin.py#L29-L96) · [NVIDIA NVFP4 / MXFP4 对照](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

## 6. 怎样测分项与融合收益

先固定原始 A16、单独的量化参数和正确性门槛。单独保留 A16 基线、INT8 分离路径总时间、输出端融合路径总时间。分离路径中再记录 Q、INT8 dot、独立 scale/bias/cast。若 Q 自身已包含 amax，就按实际边界记一个阶段。独立 stage 的 event 测量与整条链的缓存、调度和 launch 顺序不同，整条链应直接计时。融合 kernel 内无法独立测到的步骤，用 profiler 的带宽、计算活跃度、寄存器与 kernel 边界解释。

本节 CPU 跑通了 **12 组**数值对照，包含沿 K 跨组和尾部处理、静态与动态范围及 bias/ReLU。可选 A100 示例提供 W8A8 原始、分离和融合路径，以及明确的 GPU 计时协议。A100 和 C500 的实际性能留待目标卡验收。 [实验手册](lab.md) · [低精度 GEMM 分项报告](gemm-report.md)
