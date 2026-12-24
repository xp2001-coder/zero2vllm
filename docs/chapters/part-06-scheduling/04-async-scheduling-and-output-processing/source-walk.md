# 6.4 源码导读 · 从占位符追到最终交付

[正文](README.md) · [实验](lab.md) · [本节实现](../../../../zero2vllm/reference/feedback_pipeline.py)

以下 vLLM 链接固定在 v0.34.0（`62d4bc3`），核对日期 2026-12-19。

## 1. 谁让多轮同时在途

读 [最大并发批次计算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L559-L572)。PP 大小为 1 时，异步路径可有两批。PP 大于 1 时还需为流水线计数，不能写死两批。[引擎队列建立](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L222-L255) 根据容量选择 step 函数。沿 [普通 step](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L718-L742) 看执行、取得采样结果、处理取消、更新状态的顺序。调用参数里出现 `non_block=True` 不足以证明有跨轮重叠。

看 [AsyncScheduler 的调度后更新](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/async_scheduler.py#L18-L45)。中间预填块被跳过，其他请求会记录待定输出数量。草稿 ID 暂用占位，实际值在 worker 更新。结构化输出的待决标志和 PP 下一次可调度步数也在这里设置。占位符不是能交付的 token。

## 2. Future 被谁等到

[批队列提交](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L782-L819) 先调度，再提交执行。无需等待结构化输出时可发出采样。队列还有空间且满足条件会提前返回。随后 [弹出较早结果](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L827-L846)，先确认错误、处理取消，再把结果交给 scheduler。

当语法状态依赖上一步结果，读 [延后采样](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L849-L871)。检查生成 bitmask 前要补齐哪些 ID。这条路径可以延迟采样而保留已经提交的执行。教学 barrier 则在整个 G 前等待，便于给同步代价画出清楚的对照。

## 3. 为什么设备完成后用户仍在等

转到 [OutputProcessor 取得请求状态](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/output_processor.py#L759-L778)。已取消且没有状态的请求会被跳过。继续追踪 [反分词、停止串与投递](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/output_processor.py#L822-L886)，再回看 [增量输出分组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/output_processor.py#L383-L407)。一份引擎结果可能没有立即产生新的用户文本。

[取消请求处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/output_processor.py#L602-L664) 还需要处理外部 ID、内部 ID、父子请求和最终通知。实验没有实现这个映射，`cancel` 代表一个明确的本地截止点。设备工作仍在执行时，要分开记录取消接收时间、结果被忽略的时间和资源释放时间。
