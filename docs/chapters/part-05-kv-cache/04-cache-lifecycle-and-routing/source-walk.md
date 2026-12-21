# 5.4 源码导读 · 块何时重新进入空闲队列

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 申请与释放的两端

从 [BlockPool.get_new_blocks](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/block_pool.py#L681-L724) 追到[撤销旧键与 touch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/block_pool.py#L751-L796)。关注计数为零时从空闲队列移出的顺序，再检查 `is_block_writable` 的三个条件。把“唯一持有者”与“有无哈希”分别列为两列。

[单类型管理器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L576-L604) 先移除请求账目，再逆序归还。到 [free_blocks](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/block_pool.py#L798-L839) 看哪些块进入队首，哪些追加到尾部。课堂所有块都已缓存，因此只保留普通尾部追加分支。

## 2. 抢占和清理有不同的返回条件

[Scheduler._preempt_request](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1853-L1909) 清理请求资源、重置已计算进度并处理异步返回。留意 running 列表的修改由谁执行。对比[块池 reset](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/block_pool.py#L861-L901)，计数检查中的 1 来自保留的 null block，课堂池没有这个哨兵。

## 3. 事件送到哪里

阅读[事件类型](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/kv_events.py#L42-L151)与[调度器发布批次](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2680-L2712)，再找[复用时的全量汇报](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_manager.py#L331-L340)。试着说明重复收到某个存储事件为何不能简单把引用计数加一。实验中路由只读完成时刻，不订阅总线，`hit_at_arrival` 是调度输入，不能冒充引擎最终命中指标。
