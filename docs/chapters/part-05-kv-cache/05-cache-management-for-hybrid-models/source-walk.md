# 5.5 源码导读 · 分配规则和命中协调在哪里相遇

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 先看规格，再看页

[混合缓存设计](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/hybrid_kv_cache_manager.md#L43-L126) 从玩具模型过渡到规则层数和不规则层数。将文中按组的 page_size 与单层内容区分开。接着看[不同宽度与 KV sharing](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/hybrid_kv_cache_manager.md#L127-L159)，追问何处为共享层另配物理内存。共享层可直接使用目标层分配，不能再计一份。

[MambaSpec](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/kv_cache_interface.py#L1121-L1166) 先把每个状态的元素数乘类型宽度，按状态对齐，再核对页填充。若有两个各 17 字节的状态且内部按 16 对齐，它们先各占 32，共 64。仅把总数 34 对齐会得到错误的 48。

## 2. 将可保留内容与当前读取范围分开

[SlidingWindowManager.get_num_skipped_tokens](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L1153-L1188) 的示例用 W=4、已计算 7，结果可以跳过 4 个。观察 `extra_retained_tokens` 在公式中的符号。多保留几个位置可服务后续重放，当次查询的窗口未必扩大。对比 [MambaManager 的查找](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L1475-L1553)，留意边界与状态对应关系。

## 3. 检查协调器何时再做一轮

[HybridKVCacheCoordinator.find_longest_cache_hit](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_coordinator.py#L806-L942) 从上限开始，遍历不同类型，检查是否需要再次缩小。Full 组为何可沿用第一次结果？原来已有的连续前缀裁短仍可用。再圈出简单两组和推测分支。课堂 `joint_hit` 不做特殊优化，用显式集合表达各组是否可恢复，单测以集合交集验证结果。
