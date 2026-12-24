# 6.3 源码导读 · 逐行追踪两次扣款

[正文](README.md) · [实验](lab.md) · [本节实现](../../../../zero2vllm/reference/admission_budget.py)

以下 vLLM 链接固定在 v0.34.0（`62d4bc3`），核对日期 2026-12-19。

## 1. 先找配置落点

读 [SchedulerConfig](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/scheduler.py#L47-L75)，给 `max_num_seqs` 与 `max_num_active_seqs` 分别标注运行器、准入。再去 [Scheduler 构造函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L128-L145) 找后者与 scheduled 上限为空时的回退值。[推测配置补全](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L2263-L2294) 在特定条件下设置默认值、检查并发出警告。没有依据把所有推测方法的 scheduled 上限统一改写为某个减法公式。

## 2. 标记两行不同的减法

在 [schedule 开头](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L733-L746) 分别圈出 `token_budget`、`input_budget`、`draft_slots` 和 `encoder_compute_budget`。到 [运行路径裁剪](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L855-L901)，先看已有草稿和输出占位怎样影响需求，再看模型位置边界、对齐与编码器。对照 [成功后的扣减](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1013-L1030)，额外草稿输入只从第二本账扣。

沿等待路径找 [请求预算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1343-L1397) 和 [成功后的扣减](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1632-L1638)。在草稿预留为 2 的纸面例子里，P 进入时 token 余额 4094，input 余额 4090，候选为 4088。把这四个数标在对应的语句旁。

## 3. 为什么有预算还会推迟

[分配前的预留与 allocate_slots](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1463-L1518) 还传入命中、lookahead、encoder、完整输入适配和保留块信息。注意异步加载时 lookahead 的条件变化。教学函数把池简化成独占页，用一次性成功或失败表示，不模拟调度器的回收分支。

最后回到 [调度后断言](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1704-L1712)。两个余额都要非负，本轮有工作的请求数可以小于运行集合大小。给真实轨迹做校验时，别把这条不等式写成相等。
