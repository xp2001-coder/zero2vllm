# 12.3 源码导读 · p5 在两轮矩阵乘法里各读哪一行？

[正文](README.md) · [CPU 实验](lab.md) · [练习](exercises.md)

以下链接统一固定在 [vLLM v0.34.0 的提交 62d4bc3](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。建议并排打开 [Modular Kernel 设计说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/fused_moe_modular_kernel.md)和[专家内核功能表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/moe_kernel_features.md)。功能表适合找类名，判断某个组合能否执行时再看代码中的兼容性检查。

主线从已选出路由的四行输入开始，沿本地 `MoEPrepareAndFinalizeNoDPEPModular` 和 `TritonExperts` 阅读。假设不启用 LoRA、额外的 GEMM 2 回调、已排序中间激活或延迟归并，权重放在设备上。正文用两列数据演示索引关系。真实设备的维度、量化类型、分块参数必须满足对应内核的限制。

## 1. 从参数辨认入口

[FusedMoEKernel 的构造](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1758-L1791)先看两端的类型。准备与收尾对象、专家计算对象都属于模块化类型，才得到 `FusedMoEKernelModularImpl`。两者都属于整体式类型时，得到 `FusedMoEKernelMonolithicImpl`。混用会抛出异常。继续找两种 `apply` 的差别。

- [模块化入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1551-L1614)直接收 `topk_ids` 和 `topk_weights`。先分配输出，再得到准备好的输入、scale、专家计数等元数据，以及可能更新过的路由。主例中路由已经是两张 `[4,2]` 的表。
- [整体式入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1676-L1743)接收 `router_logits`，再把相应的分组、缩放和其他路由参数交给专家实现。若想单独计量 top-k，先确认执行图中是否存在这一段独立事件。路由 logits 的生成与从 logits 中选专家可以在不同位置发生。

在[兼容性检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L640-L693)里逐项看设备、激活、量化组合、并行配置、路由方式、形状和布局。特别注意 `cls.activation_format().is_superset(activation_format)` 的方向。左边是专家能读什么，右边是准备阶段实际交付什么。以下关系来自[三种布局的枚举及判定](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L90-L151)。

| 准备阶段交付 | 专家声明 Standard | 专家声明 PaddedStandard | 专家声明 BatchedExperts |
| --- | --- | --- | --- |
| Standard | 可读 | 可读 | 不匹配 |
| PaddedStandard | 不匹配 | 可读 | 不匹配 |
| BatchedExperts | 不匹配 | 不匹配 | 可读 |

表格只回答布局这一项。`PaddedStandard` 的行数可以是接收上界。无效行的全部 `topk_ids` 槽位标为 −1，行内数据可能未经初始化。这个 −1 和正文章节里用于计算块对齐的路由号 8 属于不同数组，不能用同一个判断筛选。

## 2. prepare 交出哪些张量？

沿 [`_prepare` 包装层](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1296-L1381) 的同步分支读到 [`no_dp_ep.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py#L41-L84)。这里交付 `Standard`。`apply_router_weight_on_input` 为真时要求 k=1，主例 k=2，取假。接下来的 [`_quantize_input`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py#L14-L38) 可能按配置处理量化，也可能把处理留给后续内核。不能从变量名 `a1q` 推出实际 dtype。

本地实现的最后三项返回 `None`。包装层发现没有替代的路由 ID 和权重时，会继续沿用调用方的两张表。换成跨卡派发，接收端可能已经拿到了来自其他进程的行。这时要从返回值追踪新表，原表的第 t 行可能不再对应收到的第 t 行。

查看 [`_fused_experts` 的工作区申请](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1383-L1427)。当这一进程根本没有收到行且 `M_full == 0` 时，可以直接返回空结果。若准备阶段分配的是定容缓冲，张量非空也可能所有专家计数为零。后面会看到另一处检查。

## 3. 索引数组的预留空间

[`TritonExperts` 的布局声明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L143-L155)为 `PaddedStandard`，可消费前述 `Standard`。进入 [`apply` 中的对齐调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L398-L434)，看三个返回值 `sorted_token_ids`、`expert_ids` 和 `num_tokens_post_padded`。

1. 先读 [`_prepare_expert_assignment`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/fused_moe.py#L1670-L1717)。一种稀疏小批量分支允许 `sorted_token_ids=None`。其条件包含 $T k \times 4\le E$。主例左边为 32，右边为 4，进入按块对齐的分支。即使换成 64 个专家，也要继续检查 `expert_map`、权重是否在主机、量化分块等条件。
2. 在 [`moe_align_block_size` 的参数说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/moe_align_block_size.py#L67-L110) 分清三个空间。`topk_ids` 存专家号，`sorted_token_ids` 存路由号，`expert_ids` 存每个计算块要用的专家号。若存在 EP 映射，还要区分全局和本地专家。某些路径会在对齐时直接过滤不属于本卡的任务。
3. 找到[分配索引与调用底层算子](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/moe_align_block_size.py#L137-L165)的地方。用 T=4、k=2、E=4、B=2 代入，预留 12 个路由号、6 个块的专家号，另有一个单元素张量记录实际对齐长度。真实分布使前 10 格、5 个块参与本次任务。示例按原路由号升序排列同一专家的任务以便讲解，测试其他实现时应核对归属与覆盖，避免依赖组内稳定排序。

## 4. 两次调用，为什么 k 变成 1？

对照 [`TritonExperts.workspace_shapes`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L278-L293) 和[中间张量视图](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L383-L390)。普通 SwiGLU 的第一轮输出宽度 N=2I，激活后宽度为 I，原始输入宽度 K=H。`intermediate_cache1` 与 `intermediate_cache3` 可以先后使用同一个 `workspace2`。它们的存活时间不重叠，按三张视图的体积相加会重复计算。

| 对照点 | [GEMM 1](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L526-L548) | [GEMM 2](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L686-L709) |
| --- | --- | --- |
| 激活与 scale | `hidden_states` 和 `input_scale` | `qintermediate_cache2` 和 `a2q_scale` |
| 权重与 scale | `w1` 和 `w1_scale` | `w2` 和 `w2_scale` |
| 路由权重 | 传入 `None`，不乘 | 主例由 GEMM 2 乘入 |
| 传给行寻址的 top-k | `top_k_num`，即 2 | 1 |

现在打开 [Triton 内核取行号和掩码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/fused_moe.py#L405-L442)、[读激活与 scale](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/fused_moe.py#L465-L515)以及[加权和写回](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/fused_moe.py#L618-L643)。沿普通未排序中间激活路径走一遍。

- 排好的位置 `offs_token_id=2` 从索引表读出 `offs_token=5`。5 小于 8，路由有效。该块从 `expert_ids` 找到 E0。
- GEMM 1 用 `5 // 2` 取原激活行 2。若输入采用相应的逐行量化分支，也要从同一源行取 scale。普通写回使用路由位置 5。
- GEMM 2 用 `5 // 1` 读中间行 5，乘法所用的路由权重也是摊平表中的第 5 项。最后由 [`moe_sum` 路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L758-L782) 把属于同一 token 的两项相加。

若看到 `C_is_sorted=True` 或 `A_is_sorted=True`，要回到[启用条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L459-L484)。这条专用路径让中间张量按排序后的物理行存放，读取 scale 的方式也要一起看。不要把上面普通路径的 `5 // 1` 套给所有实现。

## 5. 两处可能导致精度异常的分支

**无效行参与了动态量化。** 读[激活与第二轮输入量化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L610-L670)。某些 FP8 分块配置可将 SiLU、乘法和按块量化放进同一调用。普通分支若按整个张量求动态 scale，会根据 `topk_ids.view(-1) >= 0` 屏蔽无效路由。逐行方法下一个坏行只影响自己，全张量极值却会影响其他真实行。

**路由权重乘了两次。** [`TritonExperts` 的收尾策略](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L235-L248)返回 `TopKWeightAndReduceNoOP`。顺着 [`_finalize`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1506-L1516) 和[本地 finalize](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py#L86-L103)看，正常路径已经完成加权归约，不能再照公式重做一遍。若实际返回 [`UnfinalizedMoEOutput`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1643-L1663)，后续消费者会接管相关工作，必须继续追到消费者。

## 6. 从定容实现到 MegaMoE

先看 [`BatchedTritonExperts` 的格式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/fused_batched_moe.py#L956-L962) 和[有效计数来源](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/fused_batched_moe.py#L1077-L1086)。进入[内核检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/experts/fused_batched_moe.py#L347-L370)，程序按专家读取 `expert_num_tokens`，若为零直接退出。即使专家非空，块的 M 起点超出有效行数也会退出。图中 E1 的有效计数为 1，B=2 时第二个块就能退出，首块仍需处理尾部。

再对照 [`KernelConfig.moe_backend`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/kernel.py#L317-L346) 的几个名字。`batched_triton` 指定定容专家布局。某些 FlashInfer MoE-EP 后端自己处理分发与汇总，因此[绑定通信配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/kernel.py#L194-L228)时会检查外部 all-to-all 选择。若一段通信已经在融合调用中，就不应再给它单独增加一次外部通信时间。

最后读一个具体的 `deep_gemm_mega_moe` 例子。[设备和维度检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py#L184-L201)要求 SM100 家族，隐藏与中间维度均为 128 的倍数。[`forward` 前半段](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py#L732-L780)仍接收选好的 top-k 权重和 ID，检查输入行数能否放入对称缓冲区。[后半段](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py#L787-L846)按格式准备激活、缩放信息与专家编号，调用对应的 DeepGEMM 实现，并在需要时额外执行共享专家。这个例子同时说明两点。MegaMoE 可能保留外部的 top-k，入口之外也仍有准备开销。不能从后端名推出它会在 A100 或 C500 上执行。

**读完自查**　写出一个断点清单，依次记录准备前后路由表的形状、真实与预留行数、两次 GEMM 的 scale 地址、哪一步乘权重，以及最终输出是否已归约。把这些信息和[实验中的数值反例](lab.md)对应起来，再讨论某个后端的速度。
