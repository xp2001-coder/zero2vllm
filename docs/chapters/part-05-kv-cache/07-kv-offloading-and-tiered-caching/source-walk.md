# 5.7 源码导读 · 查到目录项之后还要等什么

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 从配置找实际连接器

从[缓存配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/cache.py#L407-L416) 看单位和开关，再对照[连接器解析](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1075-L1106)。native 分支根据环境变量选择具体实现，并把容量折算为字节。lmcache 分支选择 MP 连接器，注释说明实际容量由独立服务管理。把引擎解析后的配置和外部服务配置分栏保存。

[原生用法](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/kv_offloading_usage.md#L3-L23) 给出后端范围、单层与二级路径。[chunk 与参数表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/kv_offloading_usage.md#L54-L118) 指出 `block_size` 和 `blocks_per_chunk` 是两种替代写法。检查 `cpu_bytes_to_use` 的汇总范围、`offload_prompt_only` 与同步加载预算。更换 TP 前还要检查[规范布局](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/kv_offloading_usage.md#L120-L156)的转换条件。

## 2. 从可加载长度追到执行

[调度端查询](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py#L171-L219) 在匹配前调用 `_max_loadable_tokens`。某些组不由该连接器换入时，本地缺失的组会限制最终加载长度。查到多少、分配多少、最终用上多少需要分开记录。

[工作端回调](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py#L126-L160) 中 `start_load_kv` 启动传输，层级回调有空实现。`wait_for_save` 准备写出任务，实际启动可以延后。沿 `get_finished` 和失败接收列表追踪最终结果，只看函数名会误判完成时刻。

## 3. 撤销一次读取

对比[请求加载上限](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/kv_offloading_usage.md#L25-L53)与[请求写出上限](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/kv_offloading_usage.md#L453-L462)。设置读取上限为 0 的目的是关闭该次外部加载，原有本地前缀仍可能命中。实验的 cold 连本机主层也不读取，未模拟已有 GPU 热块；差异需要在实机对照时控制。
