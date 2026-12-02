# 10.1 源码导读 · vLLM 的验证行、采样与提交

[正文](README.md) · [CPU 实验](lab.md)

沿用 [9.13](../../part-09-quantization/13-integrating-quantization-into-vllm/README.md) 的上游 vLLM `v0.34.0`，固定提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。本页读的是这版的 GPU Model Runner V2 与 standard rejection sampler。其他推测模式的近似或验证策略各有契约。此处的证据来自源码，设备执行另验。 [固定版推测解码文档](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/) · [采样模式配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L610-L617)

可直接打开下文的固定行号，也可在课程仓库根目录保留一份只读副本。需要 Git 和 `rg`。

```bash
mkdir -p .local/src
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git .local/src/vllm-v0.34.0
git -C .local/src/vllm-v0.34.0 rev-parse HEAD
rg -n 'cu_num_logits|def rejection_sample|draft_sample_method|num_rejected' .local/src/vllm-v0.34.0/vllm/v1
```

## 1. 从调度的草稿长度得到 logits 行

先看 runner 对每个请求如何组织输出行。对普通生成中的请求，若调度了 $K$ 个草稿 token，验证要用 $K+1$ 行 next-token logits。来自不同请求的行拼在一起，用 `cu_num_logits` 定位每个请求的起止。对应的输入准备会将最新的已采样 token 和草稿 token 放到 query 位置，再计算应该取哪些 logits。分清**已提交 token、待计算 token、草稿 token 和 logits 行**，这些数在同个调度步里可能不同。 [组装 logits 范围](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1481-L1511) · [准备输入与 logits 索引](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L415-L472)

以同一个 batch 中两个普通生成请求为例，假设第一条有两个草稿，第二条无草稿且各需要结果。第一条占三行，第二条占一行，累积行边界为 `[0,3,4]`。检查第一条第一行验证的是草稿第一个 token，而第三行是其 bonus 候选。第二条的单行属于第二条的当前前缀。

收集相应 hidden states 后，runner 计算 logits，按需应用 grammar mask。有草稿时进入 rejection sampler，还会传入可用的草稿 logits 缓冲。无草稿的普通路径使用正常的采样入口。混合 batch 仍需按请求边界解释各行。 [runner 采样入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1729-L1761)

## 2. 看目标与草稿各自的采样契约

先保存目标 Greedy 或随机采样设置，再保存草稿如何提议。`draft_sample_method` 的默认 greedy 说明模型怎样提出草稿。目标请求即使使用随机采样，也可以验证一个确定提议。probabilistic 方式在适用的 drafter 中用概率采样并保留草稿 logits。 [草稿采样配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L682-L688) · [drafter 概率缓存](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L245-L250) · [草稿采样分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L590-L629)

目标 rejection sampler 先应用目标采样参数，再调用验证。温度、概率过滤和惩罚等逻辑在目标采样链路可继续追踪。把 `p_i` 理解为采样契约，检查相同前缀、token ID 和实际生效的处理顺序。 [提前应用采样参数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L260-L304) · [采样参数处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/sampler.py#L223-L273)

## 3. 从 Greedy、随机比较追到恢复采样

| 路径 | 读什么 | 和正文对照 |
| --- | --- | --- |
| 目标 Greedy | 目标 argmax 与候选 ID 的相等检查 | 首次不同即用目标值结束草稿验证 |
| 标准随机验证 | 用 log 概率做比较，首次失败后终止草稿前缀 | 比较等价于 $u < p(x)/q(x)$，当比值不小于 1 时必接受 |
| 恢复采样 | 根据可用的草稿信息计算正残差 | 有完整草稿 logits 时做正残差，无 logits 的该分支按 one-hot 解释 |
| 全接受 | 序末目标 logits | 以最后一行提供 bonus |

随机路径的关键等价式是 $\log p(x)>\log u+\log q(x)$。实现可以在 log-domain 做稳定的差值与采样，课堂用直接概率是为了手算。核对 Kernel 中被比较的是**同一位置的提议 token**，然后核对输出中存了多少个位置。 [Greedy 比较](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L598-L635) · [标准随机判断](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L710-L752) · [恢复与 bonus](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L878-L889) · [残差构造](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L942-L1001)

### 确定提议为什么也能保持分布

给定前缀，一个确定的 proposer 提议 $z$，其有效 $q$ 是 $\delta_z$。接受时给 $z$ 的质量刚好是 $p(z)$。拒绝时使用排除 $z$ 后的目标分布，总概率为 $1-p(z)$，所有其他 token 的输出质量恰好回到各自的 $p$。在这版对应的无 draft logits 分支，可分别看到 $\log q(z)=0$（即 $q(z)=1$）与恢复时屏蔽 $z$。如果草稿实际按一个非退化的 $q$ 随机抽取，验收时要核对实现是否也保留并使用了相应的概率，避免把两种恢复契约混用。 [无 logits 的有效 $q$](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L172-L203) · [恢复采样实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L942-L1001)

## 4. 从输出填充区得到有效 token

验证器给出宽度为 `max_spec_steps + 1` 的缓冲和每请求的 `num_sampled`。读取每请求的有效段，再顺序应用 EOS、停止条件和输出上限。缓冲宽度代表容量。全接受时有空间存 bonus，实际提交仍受停止条件限制。 [采样结果](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L1346-L1351) · [scheduler 逐 token 处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2879-L2905)

沿调度端核对三个阶段：

1. 看调度预算和模型长度怎样限制准备的草稿数，再看实际取了哪一段候选。 [调度预算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L855-L873) · [实际草稿截取](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1025-L1041)
2. 看验证后怎样从 `num_rejected` 等计数扣回不再有效的前缀长度。 [调度状态回退](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2392-L2414) · [runner 的 computed token 边界](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L597-L633)
3. 假设草稿 A、B，输出 A、C，画出哪些位置已经有可用 KV。C 是这次采样输出，等它进入下一次目标计算才产生对应 KV。逻辑计数回退的证据应与物理 block 的保留、回收及并发引用分开记录。

## 阅读记录

从固定源码填下面这张小表。每个值注明是手算、源码推断还是实际运行所得。

| 观测项 | 示例 |
| --- | --- |
| 每请求 query 与 logits 的范围 | 有两个草稿的普通请求占 $K+1=3$ 行 |
| 目标采样模式与草稿提议方式 | 目标随机，草稿为 greedy one-hot |
| 验证结果 | 第一项接受，第二项拒绝，恢复采样一次 |
| `num_sampled` 与最终提交 | 读取有效段，再按请求的 EOS/预算截断 |
| 已算前缀 | 使用提交路径的有效 KV，记录未接受的草稿位置 |

源码查完后，用 [CPU 实验](lab.md) 对照分布。真实设备上的草稿耗时、验证耗时、接受率与服务效果分别留证。 [vLLM 对正确性保证范围的说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/speculative_decoding/README.md#L218-L254)
