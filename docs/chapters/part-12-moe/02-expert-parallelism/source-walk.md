# 12.2 源码导读 · 进程组、专家映射和有效配置

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

固定 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。下面先计算四个进程的分组，再定位一个专家。实验的两进程布局用于最后的查表练习。把这两张进程表分开画。

## 1. EP 成员从哪里来？

[parallel_state 的 rank 布局](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2155-L2186) 按 ExternalDP、DP、PP、PCP、TP 排列。打开 [EP 组创建位置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2334-L2373)，沿 `transpose(1,2)` 把 PP 移到 DP 前面，再将末三维合在一起。设外部维度为 1，DP=2、PP=2、PCP=1、TP=2，八个全局编号按顺序排列。第一阶段会拿到 {0,1,4,5}，第二阶段拿到 {2,3,6,7}。全局 5 在第一阶段是组内 3。

注意创建通信组与本层选择专家切分是两个判断。上面一段会依据模型信息决定是否创建组。继续读 [FusedMoEParallelConfig.make](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/config.py#L1235-L1284)，这里还判断并行度乘积和 `enable_expert_parallel`。关闭 EP 时该路径用展平后的 TP，专家层 ep_size 为 1。开启时把展平结果交给 ep_size、ep_rank，专家内部的 tp_size 变为 1。Attention 的 TP 配置不会因此改写。可用[实际展平公式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/config.py#L1138-L1152)核对上一段的组内 3。

## 2. 权重怎么落到本地槽？

从 [ExpertMapManager 初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/expert_map_manager.py#L219-L252) 开始，依次检查策略选择、专家映射和路由表。先看[基础映射函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/expert_map_manager.py#L55-L99)的多成员、无额外融合共享专家情况。设 E=7、R=3，整数商为 2，余数为 1，前三位的本地专家数为 3、2、2。连续分配时 rank r 的起点为 $2r+\min(r,1)$。这是映射函数能表达的情况，某些模型或后端还有整除条件。

固定 E=4、R=2，看 r1。连续放置时[按全局编号查本地编号](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/expert_map_manager.py#L298-L313)得到 `[-1,-1,0,1]`。本节 `local_to_logical[1]` 为 `[2,3]`，查找方向恰好相反。不能直接用 Python 的负索引处理 -1，那会悄悄选中最后一位专家。遇到冗余副本时，先分清逻辑专家、物理编号和本地槽，再做这一步。

## 3. 为什么设了 round_robin 却得到连续分配？

[第一层检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/expert_map_manager.py#L116-L149) 要求多专家组、没有冗余专家且未开 EPLB。使用专用 all-to-all 内核时还要满足[路由表条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/config.py#L1090-L1101)。[管理器二次检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/expert_map_manager.py#L411-L432) 还会处理 EP=1 等情况。随后[构建轮转路由表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/expert_map_manager.py#L454-L500)时才会看到取余求归属。用请求值、日志中的有效值、每位成员实际持有的编号三者交叉验证。实验刻意允许直接比较两种数学布局，不替设备做支持性判断。

## 4. 谁负责去掉 TP 副本？

[ParallelConfig.use_sequence_parallel_moe](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L859-L885) 检查后端、EP 开关以及 TP 和 DP 的大小。[Qwen3-MoE 的 forward](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L219-L241) 会按条件切行，返回时收集并裁掉填充。假设一个副本原来有三行，TP=2，分行后两位各有两个槽，其中一槽为填充。统计路由量时同时保留有效行和真正执行的行。不要在未知填充策略时用业务 token 总数反推每层内核的 M。
