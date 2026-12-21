# 5.1 源码导读 · 从位置张量跟到布局描述符

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 跟住批内行号

从 [BlockTables.compute_slot_mappings](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/block_table.py#L229-L260) 记录输入位置、批内起点、请求映射、每组块大小与输出形状。进入 [Triton 内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/block_table.py#L334-L414)，先沿 CP_SIZE=1、启用映射、真实请求的路径手算位置 6。`block_indices` 选表项，`block_offsets` 保留余数。找出最后写 PAD_ID 的条件。

再看 CP_SIZE 大于 1 的分支。虚拟块、交错划分与设备本地位置在查表前处理。把全局位置直接代入课堂公式会在哪一步出错？对照内核里 `local_positions` 与 `is_local`，只有本地拥有的行才有可写槽。

## 2. 跟住一个写入

看 [FlashAttentionImpl.do_kv_cache_update](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1465-L1500)。留意前置返回条件与传入底层写入算子的参数。注释解释了 key/value 有补齐而 slot_mapping 长度不同的情况。读取侧再找 [forward](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L1216-L1330) 的块表与序列长度。写入位置的个数不足以恢复历史跨度。

## 3. 对照字节步长

[KVCacheLayout](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/kv_cache_layout.py#L11-L58) 定义六种轴顺序。对 LBNHC 判断 `is_block_compact` 与 `is_block_contiguous`，分别为真、假。前者问整页是否占一段空间，后者检查更具体的 H、N、C 次序。

进入 [compute_layout_strides](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/kv_cache_interface.py#L383-L419) 观察反向累乘、页填充和 fixed_strides 覆盖。接着看[视图构造与块拆分](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/kv_cache_interface.py#L421-L486)及 [KVCacheTensor](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/kv_cache_interface.py#L1510-L1531) 中层与块偏移的单位。课堂函数 `strides` 仅处理无填充连续存储。比较两种实现时，先把真实底层的令牌内容折成字节数，再核对页跨度。
