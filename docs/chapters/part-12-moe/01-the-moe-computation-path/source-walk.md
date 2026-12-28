# 12.1 源码导读 · 沿 Qwen3-MoE 找回两个槽位

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

固定 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。阅读时把同一行的三个量分栏记录，分别是 H 维隐藏状态、E 维分数、k 个专家编号与权重。教学样例中 H 和 E 恰好相等，调试真实模型时尤其不要只看外形。

## 1. 找到三个不同的 gate

[Qwen3MoeSparseMoeBlock 构造函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L165-L217) 先给 `GateLinear` 输入模型隐藏维和专家数。接着按 `shared_expert_intermediate_size` 决定是否创建共享分支，右侧的 `shared_expert_gate` 只投影到一维。下面的 `FusedMoEFactory` 接收 `gate`、`shared_experts`、`top_k` 和 `renormalize`。在配置里找 `num_experts_per_tok` 与 `norm_topk_prob` 就能回答每行选多少位、选完是否再次归一化。

回到 [Qwen3MoeMLP.forward](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L107-L130)。`gate_up_proj` 的两部分经 `SiluAndMul` 合成，再走 `down_proj`。可选的 `expert_gate` 对这个输出逐行乘 sigmoid 标量。教学例把整条共享支路简化成 $x/2$，实际共享专家仍会执行自己的 MLP。具体 checkpoint 若没有共享分支，就不该增加这笔权重和计算。

## 2. 一个容易误读的实参

[模型 forward](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L219-L241) 把 `hidden_states` 同时传给同名参数和 `router_logits`。仅看此处可能以为路由器直接对 H 个特征排序。追到 [MoE Runner 的 gate 分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L951-L978)，当 Runner 持有 gate 时，这里才重新计算路由分数，有合并投影与普通投影两条路。之后还能看到 `_maybe_dispatch`，再进入量化方法。对比 [Qwen2-MoE](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen2_moe.py#L171-L192)，后者在模型层就显式调用 gate。

若打开了 [11.8 的 TP 分行](../../part-11-parallelism/08-sequence-parallelism-and-async-tp/README.md)，记录这里的局部 T，不能把它和恢复后的整批 T 混为一谈。

## 3. 什么时候能看到 topk_ids？

在 [Runner 的两条执行路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L625-L666) 画出分叉。整体式内核接收预处理过的 logits，选择可以发生在内核内部。模块化路径显式调用 `select_experts`，再把权重和编号交给 `forward_modular`。因此缺少单独的 top-k 事件不能证明路由被跳过。

先按[路由工厂的选择顺序](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/router/router_factory.py#L62-L100)排除特殊路由，确认落到 [FusedTopKRouter](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/router/router_factory.py#L230-L275) 才看 [fused_topk](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py#L160-L208)。它核对行数，为 `topk_weights` 分配 float32，为编号选择指定类型或默认 int32，额外准备 `token_expert_indices`。softmax 分支继续传递 `renormalize`。本节的 `packed_to_flat` 是为手算设计的稳定排序，不要求与设备内部索引逐字节相等。

## 4. 权重何时乘，分支何时相加？

在 [TopKWeightAndReduceContiguous](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py#L78-L118) 找出决定是否乘权重的条件。若权重已经在输入端处理，输出端不能再乘。沿 k 归约后，每个 token 恢复一行。这里还有其他归约实现，换后端应重新核对责任归属。最后回到 [Runner 的归约、缩放与相加](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L767-L810)，共享输出存在时与路由输出相加。检查数值偏差时要把归约和缩放的位置一并记下。

**阅读验收**　给一份只有模型配置的报告，能确认 k 与共享分支的条件。要确定设备上是否调用独立 top-k、分派发生在选路之前还是之后，还要补齐量化方法、Runner、通信后端和实际调用记录。
