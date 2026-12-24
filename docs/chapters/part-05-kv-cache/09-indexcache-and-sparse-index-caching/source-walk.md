# 5.9 源码导读 · 找出哪个层真正创建了 indexer

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 用文档定位配置，再看模型分支

[功能说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/index_cache.md#L13-L54) 给出 `use_index_cache`、`index_topk_freq` 和 `index_topk_pattern`。要特别留意[模型构造分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_v2.py#L1140-L1193)直接按 V3.2 判定、频率、模式和偏移计算 `_skip_topk`。这里没有单独用 `use_index_cache` 作为判断条件。做关闭对照时显式恢复频率 1 并移除模式，核对实际创建的 indexer，不能只凭一个布尔值推断执行次数。

模式只在下标范围内读取，缺省偏移是 2。教学脚本主动要求完整八位且首层有生产者。再看 [MTP 构造例外](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_v2.py#L1226-L1234)，不能把主干静态跳过规则直接用于草稿首步。加载权重时还要识别[哪些层确实有 indexer](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_v2.py#L1638-L1646)。

## 2. 索引缓冲与 KV 缓存的关系

[模型初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_v2.py#L1433-L1457) 为逻辑 top-k 编号分配 int32 张量，形状涉及最大批内 token 数和每行 k。再读 [SparseMLAIndexGroup](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/mla/index_group.py#L26-L65)，把逻辑位置、物理位置、有效计数和就绪事件分开。一个逻辑编号不能直接当成任意层的物理地址。

[组构建器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/mla/index_group.py#L344-L398) 在新的生产层出现时建立组，后续层依次注册。物理工作区和事件还会增加空间及同步开销。实验只维护来源编号，不模拟设备流、补齐和物理转换。

## 3. 对照实验计数

在 `schedule` 下断点观察余数，再在 `evaluate` 看何时更新 source。`attend` 同时接收本层排名与选中的编号，是区分“沿用集合”和“沿用旧输出”的关键。课堂可以查看全部 fresh 行，因为排序已预先给定，`score_entries` 只核算模拟策略实际需要的选择。
