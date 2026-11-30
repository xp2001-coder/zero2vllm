# 9.12 MoE、并行切分与量化

[本篇目录](../README.md) · [上一节 9.11](../11-kv-cache-quantization-and-attention/README.md) · [实验手册](lab.md) · [切分契约与 MoE 报告](parallel-report.md) · [练习与答案](exercises.md) · [下一节 9.13](../13-integrating-quantization-into-vllm/README.md)

一个量化专家可以分布在多个设备上，也可以完整放在某个专家 rank。前者要确保同一个权重码始终查到原来的 scale 和 zero-point，后者要确保每条 token 路由找到对应专家，并带着自己的权重回到原位置。这一节用两个可手算的 CPU 案例说明：**切分后数值可以一致，但打包空间、传输量和每个 rank 的工作量会变化。**

前置是 [9.7 权重 ABI](../07-checkpoint-formats-and-quantized-weight-abi/README.md)、[9.8 Repack](../08-bit-packing-serialization-and-repack/README.md) 和 [9.9 Weight-only Linear](../09-weight-only-gemv-gemm-and-tuning/README.md)。本节用逻辑权重 $W[K,N]$ 表示输入维 K、输出维 N。对应框架张量的物理轴要按格式确认。

## 1. TP 怎么切量化 Linear

设 $X[M,K]$。同一份已量化权重的反量化公式为 $\widehat W_{k,n}=s_{g(k),n}\left(q_{k,n}-z_{g(k),n}\right)$。TP 要保留每个逻辑坐标的这个契约。

| 切法 | 本地计算与重组 | 权重参数如何跟 |
| --- | --- | --- |
| Column Parallel，切输出 N | 各 rank 读取对应输入 X，计算自己的输出列，后续按需要拼接或继续按列分布 | 取相同输出列的 q、scale、zero-point、bias。若 qweight 或 qzeros 沿 N 打包，切到 word 中间时要重新组织整数槽 |
| Row Parallel，切输入 K | 对应切 X 的列和 W 的输入行，本地得到输出部分和，跨 rank 求和 | 跟踪 K 轴的 group 边界或映射。bias 和依赖完整输出的 epilogue 放在归约后应用一次 |

![列并行的 word 边界与行并行的分组边界](assets/quantized-tp-cuts.svg)

### 切到 pack word 中间

CPU 样张是 `W[7,13]`、G3，采用非对称 INT4，按 N 每 8 个码打入一个 U32 word。切点 N=5、9 产生宽度 5、4、4 的三个子矩阵。rank 1 拿到全局输出 5 到 8。在输入行 0，该子段的码是 `[10,12,14,0]`，按低槽优先重打包为 `0x00000eca`。该 rank 的全局量化组 1 使用 `scales=[3,4,5,2]/16` 和 `zero_points=[14,0,2,4]`。只搬 qweight 会丢掉这组列对应的数值解释。

原矩阵每个 K 行占 2 word，共 56 B code。切在 N=8 时，两个子行合计还是 2 word。切在 5、9 时，每个子行都各自对齐，共 3 word，所以子矩阵 code 合计 84 B。两种切法的逻辑码可以完全一致，padding 引入了不同的物理字节数。这个结果适用于本节示例布局。其他格式的 pack 轴、对齐、尾部与 qzeros 布局各有约定。

### 切到量化组中间

G3 的源组为 $[0,3),[3,6),[6,7)$。切在 K=3、6 可保留原组和最后一行尾组。切在 K=4 时，右侧 shard 的本地 K=0、1 是全局 4、5，仍属源组 1。本地 K=2 是全局 6，已属源组 2。若把右侧前三行按本地 `k//3` 重建成一个组，scale 和零点索引就错了。比如该样张 $(k,n)=(6,0)$ 用原参数恢复为 $(6-5)\times3/16=0.1875$。错用源组 1 得 $(6-4)\times2/16=0.25$。

可以选对齐的 K 切点，或者让后端接受原分组跨度、保留跨切点参数并记录本地到全局的映射。某些格式也可以填充或复制到完整分组，前提是让额外 lane 对点积没有贡献。重新量化会改变码或参数，应单列数值验收。CPU 参考实现接受源组对齐切点并允许最后的原始尾组，K=4 会明确报错。 [CPU 切分实现](../../../../zero2vllm/quantization/tensor_parallel.py) · [vLLM v0.34.0 参数轴与打包偏移](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/parameter.py)

有 `g_idx` 时，应从本地输入索引查回全局输入坐标，再取它对应的参数组。若将量化参数压成局部表，`g_idx` 与 scale、zero-point 的行号要一起重映射。某些历史路径通过保留全局参数表避免这一转换。v0.34.0 AutoGPTQ 对分组的 `desc_act=True` 有明确限制，验证加载器时要区分格式能表达什么、当前后端接受什么。 [历史 v0.29.0 的 GPTQ 加载](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/model_executor/layers/quantization/auto_gptq.py#L344-L445) · [v0.34.0 GPTQ 校验](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/gptq_utils.py#L23-L50)

## 2. Fused QKV 与专家 gate/up 要先切各自的投影

融合张量的逻辑内容经常有多段。以 Qwen3-30B-A3B 为例，$H=2048$，32 个 query heads、4 个 KV heads，head dim 128。逻辑 Q/K/V 的 N 分别为 4096、512、512。TP4 时，每个 rank 的局部 Q/K/V 宽度为 1024、128、128。先按 Q、K、V 各自的 head 分配和输出轴取数据，再在本地融合成这个顺序。把全局 `[Q|K|V]` 平均切成四段，会切出缺少 K/V 的 rank。当 TP 超过 KV heads 且满足整除要求，还要检查 K/V 的 head 复制。参数的 scale 切分或复制跟随同一个 head 映射。 [Qwen3-30B-A3B 固定配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) · [vLLM v0.34.0 QKV 分片](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py#L1000-L1056)

同理，MoE 的 gate 和 up 各自沿中间维 I 切，再把本地两段合成 `w13`。两路在同一个局部 I 上做 $\operatorname{SiLU}(\mathrm{gate})\odot\mathrm{up}$，然后进入 down 的局部 K 段 `w2`，归约对应的输出部分和。需要同步审查各投影的量化组、槽位和 scale。融合的 Q、K、V 或 gate/up 可以保留不同的尺度值，但要让实际 kernel 能表达它们的方案、位宽、粒度和布局。不同方案能否放进同一调用取决于实现。若兼容性检查失败，可以分开执行，或明确转换数值契约后重新验证。 [vLLM v0.34.0 专家权重切分](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/routed_experts.py#L570-L652) · [compressed-tensors MoE 选择条件](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe.py#L27-L64)

## 3. MoE 怎样从 token 路由到专家，再合并回去

对 token $t$，设 top-k 选出的逻辑专家为 $e_{t,i}$，路由权重为 $a_{t,i}$。以带门控的专家 FFN 为例：

$$
f_e(x) = \big(\operatorname{SiLU}(xW_{e,\mathrm{gate}})\odot xW_{e,\mathrm{up}}\big)W_{e,\mathrm{down}},
\qquad
y_t=\sum_i a_{t,i}\,f_{e_{t,i}}(x_t).
$$

用 `(token_id, route_slot, expert_id, weight)` 记录路由，才能在按专家排序、跨 rank 发送和 regroup 后恢复正确位置。CPU 练习用单个专家 Linear 替代完整 FFN，固定 top-k 列表，只验证 dispatch、分组计算和归并。真实模型有不同的打分、归一化、分组与 shared expert 约定。也要记录路由权重乘在哪一步。通过非线性前后的移动会改变计算。

![固定 top-k 路由下的两种专家放置](assets/ep-routing-and-placement.svg)

在 CPU 样张中，5 token 各有 2 条路由，专家行数分别为 4、4、2、0。按 expert 排成子矩阵时，三个有输入的专家各自做一组计算，空专家本轮跳过。若按每组 $T_M=4$ 的 tile 对齐，要处理 12 行的几何容量，其中有效 10 行。短批次可能有更多尾部。GPU 的 grouped GEMM 会用批量专家参数、索引和 padding 组织这些工作，具体 kernel 可能跳过某些空槽。

EP 决定逻辑专家放在哪个 rank。上图两种放置的专家数均为每 rank 两个，负载却不同。A 有 4 条跨 rank 路由，rank 负载为 4、6。B 将跨 rank 路由降到 2 条，负载变为 8、2。两种放置返回相同输出。设备的临界路径取决于最慢 rank、传输调度和重叠，不能仅凭跨 rank 条数排序。 [EP 实验与路由矩阵](lab.md) · [vLLM 模块化 Fused MoE](https://docs.vllm.ai/en/v0.34.0/design/fused_moe_modular_kernel/) · [专家对齐与排序](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/moe_align_block_size.py)

## 4. 专家热度、数值敏感度与通信是不同的指标

热专家处理的行数更多，可能占用更多计算时间。量化误差还取决于权重的范围、输入分布、激活与路由权重。固定路由后，按相同预算逐个提升专家精度，比较完整输出对浮点参考的误差。本节的受控样张故意放大专家 2 的权重范围。它只有 2 行，在每次只把一位专家从 W4 升到 W8 的对照中，升级它获得的改善最大。空专家在这份数据上的误差贡献为零，换一组 token 后可能会命中。结论需要在不同语料、路由模式和保留数据上复查。

部署时将精度、量化粒度、体积和对应 kernel 放在同一份报告里。异精度专家可能要分批进入不同 kernel，影响合批与 padding。比如 vLLM v0.34.0 的 compressed-tensors MoE scheme 选择会对专家投影使用共同的配置约束。课堂的任意 W4/W8 混合可验证数学，不应据此推断该版某个单 kernel 接受这种布局。 [vLLM compressed-tensors MoE 选择](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe.py#L27-L64)

W4A16 减少的是常驻专家权重及计算读取的权重字节。EP 交换的是激活、路由元数据和专家结果，使用自己的 dtype 和布局。假设每条跨 rank 路由单独传一份 $H$ 维 A16 输入、再单独返回一份 $H$ 维 A16 输出，来回为 $4H$ B，另加 token/expert ID、权重及协议开销。实际 all-to-all 可能按目标 rank 合并同一 token、引入 padding 或为传输单独量化激活。用 trace 测线上字节、同行开销与重叠，记录输入和返回各自的 dtype。CPU 报告只算逻辑路由和简单 payload。

## 5. 用一个真实 MoE 的形状检查分片

Qwen3-8B 是前面使用的稠密主线，本节另选 **Qwen3-30B-A3B** 做结构计算。固定配置有 48 层，H=2048，每层 128 个 routed experts，专家 I=768，top-8 并重归一化。逻辑 gate/up 形状各为 `[2048,768]`，down 为 `[768,2048]`。仅计算三份专家投影，参数量是 $48\times128\times3\times2048\times768=28{,}991{,}029{,}248$。BF16 权重约 54 GiB，W4 的裸 code 约 13.5 GiB。G128、FP16 scale、隐式零点时还要加 432 MiB scale，此外另有 Attention、其他权重、KV Cache、运行时工作区和具体格式对齐。每 token 只选 8 个专家，说的是当步计算。实际权重驻留按设备放置和已加载的专家算。 [固定模型配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) · [vLLM Qwen3 MoE 实现](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3_moe.py)

- **上游 vLLM v0.34.0。** 读 compressed-tensors MoE WNA16，在所查路径中，物理权重为 `[E,N,Kpack]`，scales 为 `[E,N,Kgroups]`，非对称 qzeros 在 N 上打包。静态分组路径检查 hidden size 和局部 I 的分组整除。比如 G128 且仍由专家内部做 TP 时，I=768 以 TP4 切成 192，没有通过该约束。TP2 的 384 能被 128 整除，通过这项算术检查后还要核对 shape 和 kernel。配置、checkpoint、加载后的 repack 与算子消费布局分别记录。 [WNA16 buffer 与分组检查](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_wna16.py) · [Triton 专家执行](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/experts/triton_moe.py)
- **同版并行配置。** 常见 PCP=1 的部署说明用 TP×DP 描述 EP 规模。固定源码中专家并行配置还会折入 PCP。启用且满足条件时，扁平化组用作 EP，专家内部 TP 为 1。Attention 和 expert 的切分角色要各自确认。切忌只用模型启动命令的 TP 数直接套上面的 I 切分。应记录实际 expert TP、EP ranks、PCP 配置以及全局到本地 expert ID。 [EP 部署说明](https://docs.vllm.ai/en/v0.34.0/serving/expert_parallel_deployment/) · [MoE 并行配置源码](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/config.py)
- **C500 / vLLM-MetaX v0.29.0。** 固定插件提交上的 Triton WNA16 路径包含 K-first 到 N-first 的 repack，并单独调整 scale 和打包零点。Grouped W4A16 分支会依赖配置、BF16 激活与库选择 MCTlass 或 Triton WNA16。核验时固定实际安装版本、形状、量化方案、dtype 与执行日志。在 C500 上不能把 CUDA Marlin 的 weight layout 和 dispatch 直接套上去。 [MetaX 重排](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/model_executor/layers/fused_moe/oracle/int_wna16.py#L293-L360) · [MetaX grouped kernel 分派](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/model_executor/layers/fused_moe/fused_moe.py#L1241-L1314)

## 6. 把验证分成三层

CPU 先核对未切分与拆分输出，验证边界报错、固定路由与加权归并。单卡 A100/C500 再核对实际加载的专家权重、选中的 grouped kernel、设备数值与时延。单卡可通过局部专家负载和 tile 行数解释效率。真正的 TP/EP all-to-all、all-reduce、拓扑和跨 rank 负载需要多卡数据。可直接按 [实验手册](lab.md) 复现 CPU，然后用 [切分契约与 MoE 报告](parallel-report.md) 保存你所用的版本、形状与证据。
