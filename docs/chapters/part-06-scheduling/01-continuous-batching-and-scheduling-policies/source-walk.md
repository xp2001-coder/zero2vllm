# 6.1 源码导读 · 一次抢占要撤回哪些账

[正文](README.md) · [实验](lab.md) · [本节实现](../../../../zero2vllm/reference/batch_fairness.py)

以下 vLLM 链接固定在 v0.34.0（`62d4bc3`），核对日期 2026-12-19。

## 1. 从等待队列追到运行集合

对读 [FCFSRequestQueue](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/request_queue.py#L75-L105) 的双端队列和 [PriorityRequestQueue](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/request_queue.py#L131-L171) 的堆。FCFS 的 prepend 可以把被换出的请求放回前端。优先队列重新入堆仍要比较优先级和到达时刻。用两个不同优先级的请求手算一次 prepend，便能看出“恢复必定排首位”的错误。

接着看 [运行集合遍历](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L807-L865) 和 [等待请求准入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1066-L1119)。留意 `preempted_reqs` 对后半段的门控、等待流式输入占用的位置，以及没有普通运行槽时允许发起异步 KV 加载的分支。教学模型只保留普通请求。

## 2. 从块分配失败倒读

[分配与选择受害者](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L927-L963) 先尝试分配。失败时 priority 分支取 `(priority, arrival_time)` 最大者，另一分支从运行列表末尾选取。还要检查块能否被释放。把“高优请求来了”误当作这段的入口会预测出错误的抢占次数。

[撤销本轮已做的调度](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L966-L1014) 涉及已调度列表、token 预算、块映射、草稿及编码器工作。假设甲已经占了 4 个 token，调度乙时甲被选为受害者。若只删除运行记录，没有退回这 4 个 token，本轮账面会虚少 4 个位置。查看自身被抢占后的索引处理，判断后面的请求还能否得到机会。

## 3. 区分用户已见输出与设备进度

在 [_preempt_request](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1853-L1897) 标出释放块、释放 encoder cache、状态转移、已算位置归零、清理草稿、在途标记与重新入队。已算进度归零并不撤回已经送达用户的 token。在途结果有普通与丢弃两类处理，还要结合 [update_from_output](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2352-L2411) 判断。

回到 `replay`，对照 `emitted` 与 `replay_left`。前者只追加，后者在换出时重设。教学实验没有模拟真实块共享、异步回包与抢占时的预算回滚，不能把实验重算轮数映射成一次上游调用的耗时。
