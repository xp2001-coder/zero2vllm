# 12.4 源码导读 · 在配置、通信管理器和专家内核之间核对一次交换

[正文](README.md) · [CPU 实验](lab.md) · [练习](exercises.md)

本文核对 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) 的公开源码和同提交文档，查阅于 2026-12-19。建议先把纸分成四栏，写下用户请求的名字、解析后的名字、实际创建的管理器、专家前后执行的操作。旧参数会被改写，同一管理器也能收发不同张量。

## 1. 命令行能解析，就一定能进入该分支吗？

从 [候选字符串](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L45-L61)到[默认值与说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L229-L248)，再读[命令行选项过滤](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L1171-L1176)和[配置中的回退](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L575-L581)。用下面四个例子复核。这里说的“进入管理器”都假设实际配置启用了相应通信，且依赖完整。

| 传入的名字 | v0.34.0 会怎样处理 | 排查时看哪里 |
| --- | --- | --- |
| `naive`、`pplx` | 旧实现已经移除。配置发出警告并把值改成 `allgather_reducescatter` | 查警告与 [AgRsAll2AllManager 分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L213-L219)。只看候选字符串会误以为仍有两套旧实现 |
| `flashinfer_all2allv` | 保留临时别名，指向 `flashinfer_nvlink_two_sided` 的实现 | [两种名字进入同一分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L274-L288) |
| `mori_high_throughput`、`mori_low_latency` | 已弃用，仍有 EPv1 分支。迁移到 `mori` 时要重新确认版本和跨机模式 | [MoRI 管理器选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L232-L251)与[部署文档](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/expert_parallel_deployment.md#L111-L121) |
| `passthrough` | 从 CLI 可选项中剔除。特定 MoE 后端接管派发和汇总时，框架内部使用占位管理器 | [占位实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L43-L54)和[部署表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/expert_parallel_deployment.md#L33-L45)。外层没有 All-to-All 调用也可能发生了数据交换 |

继续检查三个不同的问题。

1. **当前进程组会创建管理器吗？** [ParallelConfig.use_all2all](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L879-L885) 检查 DP、MoE 分行和含 PCP 的 EP 配置。[通信器基类](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/base_device_communicator.py#L241-L251)还核对组名。[CUDA 通信器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L213-L306)完成分派后记录管理器类名。查找 `Using ... all2all manager.` 附近的日志，避免把 All-Reduce 的后端日志当成这一项。
2. **当前层能走专用 EP 内核吗？** [层的并行配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/config.py#L1235-L1284)先计算 `use_ep` 与组大小。[use_all2all_kernels](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/config.py#L1065-L1081) 还要求 DP 大于 1、PCP 大于 1 或该层采用分行，三者至少满足一个。设 TP=2、DP=PCP=1，开 EP 且该层没有分行。专家可以分布在两张卡上，这个属性仍为假。
3. **专家看到哪种输入？** [activation_format](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/config.py#L1467-L1484) 按条件依次返回 `BatchedExperts`、`PaddedStandard` 或 `Standard`。先检查 DeepEP LL、NIXL EP 和 `batched_triton`，再看 DeepEP V2。即使仅改通信参数，也要回到 [12.3](../03-fused-moe-kernels/README.md) 检查专家内核能否接收这种布局。

## 2. 沿默认路径追一行

假设 DP=2、TP=PCP=1，开启 EP，两个来源各有两行。我们沿 [maybe_make_prepare_finalize 的 AG/RS 分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/all2all_utils.py#L451-L456)读新接口，留意 `allow_new_interface` 条件。这里出现的 `naive_dp_ep` 是准备和汇总代码的函数名，不能据此推断 CLI 旧后端 `naive` 恢复了。

**先查通信组。** 打开 [AgRsAll2AllManager](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L57-L87)。启用序列并行时取 EP 组。这个例子没有分行，DP 大于 1，PCP 为 1，取 DP 组。若同时开 EP、DP 和多路 PCP，未分行的分支会检查 TP 是否为 1 并使用 EP 组。再看 `_get_sizes`。DP 大于 1 时从前向上下文的 DP 元数据取分块长度，并检查列表长度。DP 为 1 时直接按组大小重复本地长度。

**再查派发内容。** [模块化 prepare](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py#L173-L246) 组合激活、top-k 权重和专家编号，需要时还传尺度与每行的 LoRA 映射。在 [dispatch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L118-L151) 中跟进 `tensors_to_gather`，确认第 0 维与 `sizes`。另一路[单体 prepare](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py#L319-L349) 交给 [dispatch_router_logits](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L89-L116) 的却是激活和路由 logits。假设 E=256、k=2、logits 与权重均为 FP32、编号为 int32，单看路由信息，前者每行 16 B，后者每行 1024 B。必须先确认执行的是哪条路径，才能从张量形状估算通信量。

**最后查权重和输出位置。** [模块化 finalize](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py#L248-L284) 先根据 `weight_and_reduce_impl` 处理本地贡献。若此前已经完成加权与归约，可复用专家输出。随后 [combine_into_output](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L183-L199) 按各来源长度写入对应输出。[单体 finalize](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py#L351-L358) 则调用 [combine](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L153-L163)。两条路径都能用正文第 1 行验证。rank 1 的该行贡献应为零，rank 0 最后拿到 3，且必须位于自己的第 2 个槽位。

读到 [对称缓冲区申请](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L165-L181) 时再改 `sizes`。若它是 `[1,3]`，即便总长仍为 4，这里也会返回 `None`。该分配优化有等长要求，不能据此断言变长收发不可用。

## 3. DeepEP 换一种模式，权重在哪儿乘？

以默认 top-2、权重没有预先乘在输入上的情形为例。HT 指高吞吐，LL 指低延迟。分别打开 [prepare/finalize 的构造分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/all2all_utils.py#L239-L284)和两个实现。

| 检查点 | HT | LL |
| --- | --- | --- |
| 建立缓冲 | [HT 管理器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L263-L288)区分机内和跨机，为跨机路径配置 RDMA 缓冲等参数 | [LL 管理器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L329-L354)按每个 DP 成员的 token 上限、隐藏维度、EP 规模、专家数计算缓冲需求 |
| 准备输入 | [布局与 dispatch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ht.py#L149-L190)分别产生每个 rank 和每个专家的计数，传入 `is_token_in_rank`。带尺度时激活和尺度共同传入 | [low_latency_dispatch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py#L286-L335)先映射物理专家编号，返回专家输入、有效数量、句柄和接收回调。检查当前量化路径对尺度的限制 |
| 合成输出 | [HT 的 _finalize](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ht.py#L379-L411)在非空输出上调用加权归约实现，检查 BF16，再把 `topk_weights=None` 传给 `combine` | [LL 的 _finalize](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py#L393-L421)要求委托给汇总内核，向 `low_latency_combine` 传入专家编号、权重和句柄 |

第 2 行的 E2 输出是 9。如果已经在本地乘过 0.75，又让回传内核乘一次，这一项会从 6.75 变成 5.0625。检查顺序先看 `apply_router_weight_on_input`，再看专家内部与 `weight_and_reduce_impl`，最后看汇总传参。也要区分 HT 里“没有收到任何 token”和“当前 rank 没有本地输入”。前者导致专家输出为空，后者仍可能收到其他成员派来的活。

`deepep_v2` 有[独立构造路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/all2all_utils.py#L285-L314)，使用补齐布局，FP8 派发条件也和 LL 不同。按[此版本 CUDA 13+ 的安装提示](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/expert_parallel_deployment.md#L15-L21)核对 NCCL 最低版本 2.30.4，以及低于 2.31 时构建和运行版本一致的要求。不能把 LL 的测量结果直接贴到 V2 上。

## 4. 还有哪些后端会改变实验条件？

- **MoRI。** [版本选择与日志](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1313-L1324)可确认实际使用 EPv1 还是 EPv2。[条件检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1386-L1411)涉及架构、互联域、算子、模型精度等。按[同版说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/expert_parallel_deployment.md#L111-L121)，EPv1 跨机自动选择依据每个 rank 的 token 预算。短请求碰巧只生成一个 token，不能据此推断已经选中低延迟内核。
- **NIXL EP。** [缓冲初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L437-L503)在启用弹性 EP 时按最大 DP 规模推导最大 EP 数量，再计算 RDMA 缓冲需求。初始连接只覆盖当前成员。[NIXL EP 分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/all2all_utils.py#L458-L490)把容量与实际路由表分开处理。这里交换每层专家激活，和[分离式服务的 NixlConnector](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/expert_parallel_deployment.md#L288-L299) 传递请求 KV 的生命周期不同，也要与 EPLB 迁移专家权重区分。
- **FlashInfer NVLink。** [双边管理器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L684-L734)按 token 上限、top-k、专家数和隐藏维度查找通信对象。[单边管理器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/all2all.py#L769-L810)检查再次初始化时的 top-k 与专家数。[单边派发布局](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/all2all_utils.py#L56-L106)还检查量化格式。例如 DeepSeek 分块 FP8 路径要求隐藏宽度能被 128 整除。另看[双边空批处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_nvlink_two_sided.py#L136-L147)，它补一行并设无效专家编号和零权重。CPU 实验的零输入表示零个有效行，线上缓冲却未必为空。
- **MoonEP 与微批。** [MoonEP 限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L2016-L2063)包括未量化 BF16、线性放置、关闭 EPLB，并在使用 All-to-All 时禁用 CUDA Graph。切换它可能同时改变图模式。[微批检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L2090-L2114)又列出按平台区分的允许列表。把两次运行都标成“开 DBO”前，先核对配置是否真的通过。

## 5. 做一次可复核的判断

拿到“两个后端耗时完全一样”的记录，依次补全请求值与回退告警、管理器类型、层的 `use_all2all_kernels`、`activation_format`、派发参数与汇总参数。若前四项都相同，去查实际调用和张量。若调用不同，再把两个方向的字节、等待、图模式和专家耗时逐项对齐。以上是源码阅读与验证步骤，没有在 A100、C500 或多机上执行这些上游内核。
