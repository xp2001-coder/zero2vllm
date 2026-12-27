# 8.3 源码导读 · 形状特化与编译缓存

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/shape_cache.py)

**从外层目录到一次查找。** 先读固定版本的 [编译缓存设计](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/torch_compile.md#L10-L37)。到 [CompilerManager.initialize_cache](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/backends.py#L180-L234) 看 rank 和 prefix 如何出现在目录组织中。找到 `parse_key`，按顺序抄下范围、图编号和编译器名称。外层目录已经携带了其他上下文，不能把内层三元组理解成唯一的全局键。

**跟一次命中与一次失效。** 沿 [load 与 compile](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/backends.py#L243-L334) 追踪已有句柄、过期记录与重新编译。另查 [源文件变化校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/compilation/decorators.py#L264-L321)。这里是不同层次的检查，实验只显式选了源码标签、dtype、布局和形状。

**分清范围与桶。** 比较 [post_init_cudagraph_sizes](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L1295-L1320) 和 [get_compile_ranges](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L1686)。设想一个可接受 1～8 的动态代码段配两张容量 4、8 的图。统计图数量，能否反推出编译次数？回到 `shape_cache.process`，把两个桶的 `shape` 键合并，保留 `captures` 不动，观察哪项成本下降。
