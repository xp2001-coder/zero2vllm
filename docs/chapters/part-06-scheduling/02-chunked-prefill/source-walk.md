# 6.2 源码导读 · 长请求阈值什么时候会失效

[正文](README.md) · [实验](lab.md) · [本节实现](../../../../zero2vllm/reference/prefill_sweep.py)

以下 vLLM 链接固定在 v0.34.0（`62d4bc3`），核对日期 2026-12-19。

## 1. 参数定义与开关

先读 [阈值字段说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/scheduler.py#L90-L102) 和 [分块开关的初始化说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/scheduler.py#L146-L152)。注意引擎可以在创建配置时决定开关。检查 [配置校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/scheduler.py#L359-L403)，关闭分块同时让 batch 预算小于最大序列长度会触发校验。用阈值 0 作为“关闭分块”的对照就选错了变量。

## 2. 计算有效上限

对照 [调度开始时的预算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L733-L746) 与 [竞争者计数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L770-L785)。先确认分块已启用，并且运行与等待计数之和大于 1。随后只有阈值为正且开启 adaptive 才抬高上限。代入 32、4、3，实验的 `effective_cap(32,4,3,True)` 返回 10。若只剩一位，上游以 0 表达不设阈值，实验直接返回预算 32，效果等价。

[运行请求](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L855-L879) 先按目标位置与已计算位置的差得到候选，再交给阈值、token 预算、输入预留、模型长度和对齐规则。继续看 [预填末端的 lookahead](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L695-L715)，若切分点太靠近末尾，可能缩小当前块以保留下轮必要输入。只看全局预算还原不出实际块长。

## 3. 等待请求能否只做一半

[等待路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1382-L1405) 也应用阈值。普通请求关闭分块且本次放不下时会中断这一段调度。开启后才可以按当前余额推进。再读 [等待请求的块分配](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1463-L1514)，获得 token 额度后仍要看 KV。

逐项对比 [SchedulerConfig](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/scheduler.py#L47-L103)。每步输入预算、活动槽和长请求阈值各有不同单位。教学参数 `partial` 只控制 `active[:partial]`，没有向 vLLM 转发。另一个易混淆的量是 [API 排队 token 上限](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/scheduler.py#L117-L144)，未完成提示在前端可能仍按完整长度计入，即使引擎内已经算了一大半。
