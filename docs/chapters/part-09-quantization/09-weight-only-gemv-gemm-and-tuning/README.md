# 9.9 Weight-only GEMV / GEMM 与调优

[本篇目录](../README.md) · [上一节 9.8](../08-bit-packing-serialization-and-repack/README.md) · [CPU 与 GPU 实验手册](lab.md) · [调优报告](kernel-report.md) · [练习与答案](exercises.md) · [下一节 9.10](../10-activation-quantization-low-precision-gemm-and-fusion/README.md)

解码时，投影层处理的激活行数 $M$ 可能只有 1。一个 $4096\times4096$ 的 FP16 权重矩阵有 32 MiB，而这一行激活只有 8 KiB。此时把权重改成低比特存储，可能明显减少读权重的成本。到了同时处理几百行激活的 prefill，同一片权重会被更多行复用，解包、scale、GEMM 利用率和调度就可能改变哪条路径更快。本节先从可复算的 CPU 参考出发，再设计单卡 A100 和 C500 的独立验收。

前置是 [9.2 数值契约](../02-numerical-representations-and-tensor-contracts/README.md)、[9.7 权重 ABI](../07-checkpoint-formats-and-quantized-weight-abi/README.md) 与 [9.8 Repack](../08-bit-packing-serialization-and-repack/README.md)。上下文中的「同一量化权重」意味着 code、scale、zero-point、分组和作用到的逻辑坐标都一致。

## 1. 先写清楚算子在乘什么

本节用 $X[M,K]$、$W[K,N]$、$Y[M,N]$。$M$ 是实际送到这个 Linear 的激活行数，$K$ 是输入维，$N$ 是输出维。无 bias 时：

$$
Y_{m,n}=\sum_{k=0}^{K-1}X_{m,k}\widehat W_{k,n},
\qquad
\widehat W_{k,n}=\operatorname{cast}_{A16}\big(s_{g(k),n}(q_{k,n}-z_{g(k),n})\big)
$$

沿 K 每 $G$ 个权重一组时，$g(k)=\lfloor k/G\rfloor$。最后不满一组时，统计和读取只覆盖实际输入，量化参数仍要给这个尾组留一行。W4A16 和 W8A16 中的 4/8 描述权重存储位宽，A16 表示此例激活用 FP16 或 BF16。乘之前解包成 $q$，做整数差 $q-z$，乘 scale，再转成乘法侧需要的片段。本节 CUDA 教学路径的乘法两端均为 FP16，片段进入 `tl.dot`，FP32 累加，最后写 FP16。CPU 把操作数舍入到 A16，按 K 顺序用 Python float64 累加，以便逐元素查错。 [Triton dot 操作数与累加器](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)

| 项目 | W4A16 示例 | W8A16 示例 |
| --- | --- | --- |
| 权重 code | 4 bit。可按约定用无符号加非零 $z$，也可用补码有符号码 | 8 bit。可用同一套坐标的有符号、无符号仿射格式 |
| 量化元数据 | group size、scale dtype、zero-point、轴和布局 | 仍要记录这些字段。8 bit code 能单独占一字节，scale 读取和数值还原仍在 |
| 计算 | 解包或读取后还原为乘法所需的权重片段 | 路径同样取决于执行后端。先查实际 kernel 和乘法类型 |

例如 $q=11,z=8,s=0.25$，恢复的权重是 $0.75$，激活 $X=2$ 贡献 $1.5$。若对同一 4 bit 位型做补码解释会得到 $-5$。正确性要同时核对位型、数值范围和零点。vLLM 的 WNA16 实现也将位宽、zero-point 和 kernel 分派作为不同字段处理。 [vLLM v0.34.0 WNA16 方案](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py)

## 2. 三条基线，分两种误差

![显式反量化把稠密权重写回，融合路径在 tile 内解包和缩放](assets/explicit-and-fused-dq.svg)

| 路线 | 操作 | 用来回答什么 |
| --- | --- | --- |
| A · 原始密集 A16 | 原始 $W$ 转 A16，计算 $XW$ | 量化前的数值与性能基线 |
| B · 每次显式 DQ + GEMM | 依约定恢复完整 $\widehat W$，应用普通 GEMM | 同一量化数据的独立正确性参考，另可统计 DQ 和 GEMM 成本 |
| C · 融合解包、DQ + GEMV/GEMM | 仅在当前计算片段加载低比特权重，解包缩放后直接乘加 | 检验低比特存储、局部数据复用与减少写回的实现效果 |

比较 B 和 A 得到这个 fixture 的**量化输出差异**，可能来自范围误差、舍入与 scale 精度。比较 C 和 B 得到**实现差异**，CPU 约束同一计算顺序可查到逐元素一致。GPU 上不同的 K 分块、FMA 或 split-K 归约顺序允许有很小的浮点差异，但应报告容差、最大绝对误差和相对误差，并对尾组、全零组、非零零点和有符号码做诊断输入。单个随机 fixture 只能证明该实验的数值路径。

若另测「加载时解一次，永远保存 A16 权重」，应增加一条常驻 DQ 基线。它去掉了每次 DQ，保留了完整 A16 权重的内存和访问成本。显式每次反量化是一种合理的端到端算子对照，也要说明计时是否包含 scratch 分配、预先执行的 repack 以及暖机 JIT。

## 3. M 变大，理想运算强度为什么上升

把一次乘加记 2 FLOP，主矩阵乘是 $2MKN$ FLOP。在一个简化下界模型中，假设从所分析的存储层只读一次权重和量化元数据、只读一次激活、只写一次输出。A16 激活与输出都取 2 B，权重流量为 $B_W$：

$$
B_{\rm ideal}=B_W + 2MK + 2MN,\qquad
I_{\rm ideal}=\frac{2MKN}{B_{\rm ideal}}
$$

对 $K=N=4096,G=128$，设各组每输出用一份 FP16 scale 和单独的 U8 zero-point。W4 的 packed weight 为 8 MiB，W8 为 16 MiB，加同样的 0.25 MiB scale 和 0.125 MiB zero-point。若用别的零点格式或隐式零点，需按对应 ABI 重算。

| A16 输入与输出 | 密集 A16 | W8A16 | W4A16 |
| --- | ---: | ---: | ---: |
| $B_W$ | 32 MiB | 16.375 MiB | 8.375 MiB |
| M=1 的 $I_{\rm ideal}$ | 1.00 FLOP/B | 1.95 FLOP/B | 3.81 FLOP/B |
| M=16 的 $I_{\rm ideal}$ | 15.88 FLOP/B | 30.80 FLOP/B | 59.36 FLOP/B |
| M=64 的 $I_{\rm ideal}$ | 62.06 FLOP/B | 117.87 FLOP/B | 218.45 FLOP/B |

![K 和 N 固定时，三种格式的理想运算强度随激活行数上升](assets/arithmetic-intensity.svg)

给定峰值算力 $P$ 与带宽 $B$，理想时间下界可写成 $\max(F/P,\;B_{\rm ideal}/B)$。实际 kernel 还要处理重复搬运、取 scale、位运算、并发、同步、指令吞吐和布局转换。显式路径物化并消费一个 $[K,N]$ 的 A16 暂存，按算子接口有 $2KN$ 字节写加 $2KN$ 字节读，部分访问可能命中缓存。暖缓存基准里，小矩阵甚至可以留在 L2。权重字节比、理想 FLOP/B 和实测延迟各回答一个问题。 [NVIDIA 矩阵乘与运算强度说明](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

## 4. 分开测小 M 和大 M，再回到模型

$M=1$ 时可视作 GEMV。一个以 $T_M=16$、$T_N=64$ 输出 tile 为单位的简单 GEMM，若 $N=4096$，不切 K 时只有 $1\times64$ 个主 tile。小 M 下可以比较更窄的 N tile、专用向量路径或 split-K，检查并行度有无提高，同时记录多一次中间写入或归约的成本。$M$ 增大后，同一权重片段能服务更多激活行，更适合用较大的输出 tile 摊销解包和访存。

真实引擎的 $M$ 来自展平后的活跃 token 行。连续批处理的 decode、投机验证的多 token 与 chunked prefill 都能改变这个值。不要用请求 batch 数代替 $M$，也不要把某个 $M$ 当作通用阶段边界。建议至少取 $M=1,4,16,64,256$，每个 M 保留独立结果。

使用同一个固定模型配置选择若干 $(K,N)$。从 Qwen3-8B 配置可算出下表，形状采用本节 $W[K,N]$ 记法。若引擎做了 QKV 等合并，直接记录 profiler 中的实际调用形状。 [Qwen3-8B 固定配置](https://huggingface.co/Qwen/Qwen3-8B/blob/e8bbd8252970581ea5b08b6a5b3e668adaf3161a/config.json)

| 投影 | $K,N$ |
| --- | --- |
| Q 或 O | 4096, 4096 |
| K 或 V | 4096, 1024 |
| Gate 或 Up | 4096, 12288 |
| Down | 12288, 4096 |

## 5. 用源码确认正在跑哪条路径

**上游 vLLM v0.34.0**。当配置和形状满足条件时，选择阶段可以走 AutoAWQ Marlin，并在后续分派具体算子。若实际落在 `AutoAWQLinearMethod.apply`，展平的 $M\geq256$ 或开启 batch-invariant 时会调用显式 `awq_dequantize` 加 `torch.matmul`，其他情况调用 `awq_gemm`。256 是这一个方法的启发式。验证这个分支时可专门测 255、256、257，前提是日志确认运行的确实是该方法。 [选择方法的条件](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L268-L310) · [该方法的实际分支](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L817-L840)

**vLLM-MetaX v0.29.0**。固定提交的 AWQ 实现按 `group_size % 32` 分派。整除时加载后调用 `awq_to_gptq_4bit` 转权重，再调用 `mx_ops.awq_gemm`。其 BF16 路径还会准备 FP32 输出临时缓冲。其余情况执行显式 DQ 加矩阵乘。源码中出现的 256 条件未参与这个分支。给 C500 填报告时，把真实使用的 MACA、PyTorch、vLLM-MetaX 和 `mcoplib` 版本一并记下。对照其发布版依赖、实际日志和 profiling，再确认设备执行的算子。 [MetaX AWQ 实现](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/registry/quant_config/auto_awq.py#L82-L172) · [发布依赖](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html#2-versions-and-images)

Marlin 的源实现展示了更具体的优化方向，例如低比特权重片段的交错布局、解包与 Tensor Core 指令调度，以及并行因子。课程的 Triton 示例先复现最基本的融合路径，9.8 追过的 Marlin 专用重排和论文数据可作为后续对照。 [Marlin 源码](https://github.com/IST-DASLab/marlin) · [Marlin 论文](https://arxiv.org/abs/2408.11743)

## 6. 一次只改一个因素

先确认数值，再采集性能数据。每轮固定量化权重、输入、环境和计时协议，说明改动预期影响哪个压力点。

| 假设或改动 | 先观察 | 容易忽略的代价 |
| --- | --- | --- |
| 改 $T_M,T_N,T_K$ | CTA 数、尾部屏蔽比例、每 tile 的权重复用 | 更大的输出 tile 用更多累加器，小 M 下空行更多 |
| 复用组 scale，调整 K tile 与 G 的相对关系 | scale / zero-point load、跨组索引、缓存命中 | 跨组仍需更新参数；去掉检查会破坏尾组或非整除设置 |
| 调整 CTA 顺序与 L2 locality | L2 和 DRAM 读字节、同一权重被相邻工作块复用的程度 | 局部复用可能把瓶颈转到调度或并行度 |
| 改共享内存 staging 与 pipeline stages | 等数据的间隔、共享内存、barrier 与访存 stall | 双缓冲占用资源，stage 增加也可能降低可驻留 CTA |
| 调 `num_warps`、累加器形状与寄存器压力 | 每线程寄存器数、spill、实际 occupancy、计算利用率 | occupancy 只是一个信号，带宽和指令效率仍须核对 |
| 增加 split-K 或专用 GEMV | 小 M 的并行度、额外 launch、workspace 和归约 | 加法顺序变化，需要重做数值核验，并计入所有阶段 |
| 对代表性形状 autotune | 固定候选和 correctness gate，保存所选配置与失败项 | 新形状或平台可能须重新搜索，冷编译与热执行应分别报告 |

先用 [实验手册](lab.md) 跑 CPU 的三基线与 32 组形状/精度组合，再按平台收集 [调优报告](kernel-report.md)。本节已验证 CPU 数学路径，提供可用于 CUDA 验收的教学样例。A100、C500 的实际时延、profile 和加速区间等待上卡。9.10 接着讨论激活量化插到 GEMM 前后时的分项开销。 [Triton tiled matmul 与 L2 调度](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
