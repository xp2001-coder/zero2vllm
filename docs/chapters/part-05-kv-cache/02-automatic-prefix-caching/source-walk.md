# 5.2 源码导读 · 先找命中上限，再找停止条件

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 哪些输出必须重算

[Request 的命中上限](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/request.py#L352-L377) 在 `num_tokens - 1`、请求上限、调用者给的边界里取有效最小值。继续读同一段的 `get_prefix_cache_hit_limit`，区分跳过读缓存、请求提示评分和没有显式限制。若第一行评分起点为 0，能跳过的前缀也为 0。

[KVCacheManager.get_computed_blocks](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_manager.py#L288-L350) 在查表前检查开关，再把上限交给协调器。三个返回值中，第三项服务于稀疏保留组的共享前缀边界，不能把它加到已命中的 token 数上。启用事件且请求全量汇报时，复用也能触发事件。

## 2. 找到第一个缺口

沿[单组协调器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_coordinator.py#L582-L600)进入 [FullAttentionManager](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L748-L844)。先在纸上把 DCP 设为 1，关闭 fine_grained 和 EAGLE。循环的 `islice` 最多检查 `max_length // block_size` 项，第一次取不到块就退出。回到实验，`matched` 是为了看清边界额外做的完整候选计数，引擎可能根本不会遍历最后那一项。

## 3. 哪些条件推翻整块假设

读 [prefix_match_unit](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/cache.py#L204-L215) 与 [partial_hash_hits_enabled](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L758-L797)。后者检查 align 模式的 Mamba 组、哈希粒度和其它可缓存组的管理器能力。若生效，再看 [Phase 2](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L807-L844) 如何从长到短探测第一个未完整命中的物理块。更密的键不能替代缺失的状态检查点。

实验的 `Archive.request` 没有实现组协调、并行、子块、评分与事件。修改匹配公式之前，应先说明要模拟上述哪一种配置。
