# 6.6 源码导读 · 哪一步拒绝，哪一步改写

[正文](README.md) · [实验](lab.md) · [本节实现](../../../../zero2vllm/reference/schedule_matrix.py)

以下 vLLM 链接固定在 v0.34.0（`62d4bc3`），核对日期 2026-12-19。

## 1. 从显式到自动

[异步配置入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L1837-L1846) 接收用户请求。[执行器和平台分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1587-L1637) 区分强制开启与自动决定。读清 pooling 的默认选择、执行器能力以及 ROCm DeepEP 特定 DBO 组合的分支。本实验只复现前两类。随后还有 [平台更新与后续校验顺序](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1979-L2011)，启动参数不能代替最终配置。

对照 [并发批次数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L559-L567) 和 [异步调度器的下一步资格](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/async_scheduler.py#L10-L45)。把 PP=2 分别代入异步开启和关闭，先得到并发批次数，再单独检查请求反馈依赖。

## 2. 跨两处追踪图模式

先看 [静态图平台的模式调整](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1862-L1922)，pooling、encoder-decoder、特定 KV connector 和 eager 会沿不同条件改变图模式。再看 [推测选项说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L633-L635) 与 [自适应验证的限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3271-L3314)。例如请求 FULL 又设置 eager，后续校验看到的是 NONE。

LoRA 的检查与每 token 映射边界相关，PP 的检查与阶段间裁剪形状相关。解码图列表为空也有单独判断。教学矩阵只判断是否具备完整图模式，不探测捕获尺寸。完整组合还需查 [方法特定参数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1394-L1416)。

## 3. 历史对照单独标版本

下列历史链接固定到 **v0.6.6**。在 [旧 multi-step 入口](https://github.com/vllm-project/vllm/blob/v0.6.6/vllm/engine/arg_utils.py#L689-L702) 看每次调度允许的前向次数和输出时机，再读 [旧组合限制](https://github.com/vllm-project/vllm/blob/v0.6.6/vllm/engine/arg_utils.py#L1153-L1166)。这个版本的 multi-step 与推测组合有明确冲突。回到 [v0.34.0 调度配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/scheduler.py#L220-L269) 与 [CLI 注册](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L1828-L1846)，当前没有同名的 `--num-scheduler-steps` 注册，异步调度另有入口。

旧版 [best_of 定义](https://github.com/vllm-project/vllm/blob/v0.6.6/vllm/sampling_params.py#L97-L104) 和 [候选数改写](https://github.com/vllm-project/vllm/blob/v0.6.6/vllm/sampling_params.py#L285-L299) 区分候选与返回数。当前 [SamplingParams.n](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/sampling_params.py#L285-L295) 与 [贪心限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/sampling_params.py#L773-L777) 约束实际返回数量，没有同名的 best_of 字段。迁移时测试多候选的评分与返回协议，不要只检查命令能否启动。

## 4. 运行规则与容量假设分开归档

`audit` 里的判断可回到上面具体的配置分支。`replay` 使用独立的合成时长，不从源代码推断任何设备时间。检查代码时从 `stages` 看每组卡数，再从 `heappop` 读每阶段最早空闲的 worker，最后核对 `ready - arrival`。两套证据解决不同问题。
