# 推测解码与服务闭环：接受了什么，提交了什么

对应 10.1、10.8—10.9、15.1、15.7。前置知识为自回归采样、KV Cache 和请求生命周期。10.1 已提供 CPU 参考实现、分布验证和固定源码阅读。 [10.1 正文](01-drafting-verification-and-rejection-sampling/README.md)

10.2 用 N-gram、Suffix 对照重复与开放续写。10.3 用独立 draft 对照不同 K 在逐位置接受、评分行数和显存预算上的差异。两节均有可复算 CPU 实验和单卡实测步骤。 [10.2 正文](02-n-gram-and-suffix-methods/README.md) · [10.3 正文](03-separate-draft-models/README.md) · [本篇目录](README.md)

## 1. 一轮做三件事

草稿阶段提出若干候选，目标模型验证，接受机制决定可以提交哪些 token。加速的可能性来自一次验证推进多个有效 token；草稿计算、额外 KV 和拒绝后的工作也要计入。

必须区分贪心一致性与随机采样的分布保持。对于经典的自回归草稿拒绝采样，目标分布 p、草稿分布 q，在相同上下文下，候选 x 以 `min(1,p(x)/q(x))` 的概率接受；拒绝时从归一化的正部 `max(p−q,0)` 中补偿采样。q 为零的 token 不会被该草稿分布抽到。

**手算**：p=`[0.6,0.4]`，q=`[0.8,0.2]`。第一个 token 的接受概率 0.75，第二个为 1；拒绝概率为 0.2，补偿分布全部落在第二个 token。因此最终分布为 `[0.6,0.4]`。

树状、自适应和其他提案不必都直接套用这套流程，需核对对应算法。原理来源：[Speculative Decoding 论文](https://proceedings.mlr.press/v202/leviathan23a.html)；具体方法与支持条件查[vLLM 推测解码](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。

## 2. 候选树需要自己的可见性规则

多个候选分支共享前缀，但兄弟分支不能互相泄漏。tree mask 要让每个候选只看到原始历史和自己的祖先。验证可以并行组织，提交仍需选定有效路径。

用 10.4 的五节点例子练习。列出 C 能读哪些候选的 KV，画出祖先掩码，再用同一个 Greedy 目标比较链与树分别推进几个 token。 [10.4 树验证](04-eagle-and-eagle3/README.md#3-树验证怎样得到正确的条件分布) · [CPU 实验](04-eagle-and-eagle3/lab.md)

## 3. KV 预留、计算、提交和回收

假设草稿提出 a/b/c 三个 token，目标接受 a，在 b 处拒绝并补采样 z。逻辑输出可以推进到 a/z；验证已经计算的 b/c 分支 KV 不能作为有效前缀继续用，z 的 KV 则通常需要后续计算。

目标侧和草稿侧状态分开维护；追加长度、已计算长度、可提交长度和预留容量不是一个计数。普通全部接受路径还可能多得到目标模型的 bonus token，要单独说明它是否计入接受率。

与图执行、异步调度、APC 或混合模型组合时，检查未接受分支、在途输出及状态回滚。不能因为最终文本“看起来合理”就判定缓存正确。

[10.5 的 MTP 实验](05-mtp-and-native-multi-token-prediction/lab.md)让同一条请求分别从接受位置和最后一行状态继续生成。两条路径本轮都交付 `[0, 4]`，处理完纠正 token `4` 后，下一项才出现差异。排查混合模型时，把每一轮结束时的有效前缀和下一轮首个预测一起记下来。

[10.8 的回退实验](08-speculation-caching-and-execution-combinations/lab.md)让目标模型先写入 10 个位置，验收后其中 8 个有效，真实序列则有 9 项。把纠正项从位置 8 错写到位置 10，下一项就从 7 变成了 0。继续检查[两个请求的槽位归属](08-speculation-caching-and-execution-combinations/examples/trace_slots.py)和[取消后的重试](08-speculation-caching-and-execution-combinations/gpu-lab.md)。

## 4. 接受率高为什么仍可能慢

[10.6 的并行草稿实验](06-other-draft-methods-and-parallel-proposals/lab.md)固定输出预算为 4 个 token。给相邻位置加同一组偏置，交替任务需要的目标评分行数从 7 降到 4，重复任务却从 6 增至 7。先按负载分别算工作量，再把草稿端增加的串行计算纳入计时。

[10.7 的合成队列实验](07-dynamic-speculation-and-adaptive-verification/lab.md)固定 128 条请求，每条生成 32 个 token。在 60 QPS 下提高验证门槛，目标计算的行数减少了 293 行，草稿却多起草了 2,245 项。把下表的「提出」和「送验」分别计数，再解释为什么这次 P95 反而上升。

| 观察项 | 回答的问题 |
| --- | --- |
| 接受草稿数 / 提出草稿数 | 候选有多少被采用 |
| 每轮接受草稿数 | 一次验证平均推进了多少草稿位置 |
| 有效输出 token 数 | 是否加上补偿/bonus，并扣除停止边界 |
| 草稿 + 验证 + 状态维护时间 | 为推进这些 token 支付多少成本 |
| TTFT/TPOT/Goodput | 最终用户体验是否改善 |

[10.9 的七轮验证](09-acceptance-rates-and-actual-gains/lab.md)固定交付 24 项，接受 17 个候选。每项起草从 2 ms 增加到 8 ms，合成耗时从 144 ms 增至 264 ms，超过 240 ms 的无推测基线。用[源码导读](09-acceptance-rates-and-actual-gains/source-walk.md)核对每个位置的分母，再按[单卡手册](09-acceptance-rates-and-actual-gains/gpu-lab.md)比较相同到达率下的达标请求数。

## 5. 把算法放回服务生命周期

设计以下场景，每项保存请求 ID、有效输出、停止原因和资源变化：

- 输出预算小于最大草稿长度，不能越过用户限制返回额外 token。
- EOS/停止条件落在接受前缀内部；后续 token 不应被直接作为内容提交。
- 客户端在草稿或验证中途取消；回收时考虑在途计算。
- 流式 chunk 合并多个 token，不能据 chunk 数统计接受 token。
- 同一模型在不同并发下运行，随机输出不要求逐字相同；贪心比较和分布/质量比较分别设计。

SGLang 的 TokenizerManager/DetokenizerManager 与 vLLM 的引擎/输出处理对象各有职责，类名不混用。逐项检查服务接口和错误处理，不能只做离线单请求的 token 比较。

## 6. 验收

**学生**：复算二词表的目标分布，画候选树的 mask 与 a/z 的 KV 提交过程。

**工程师**可提交[一份带对照的实验报告](09-acceptance-rates-and-actual-gains/ablation.md)。固定模型、采样、版本和到达率，分别记录逐位置接受率、交付量、草稿与验证开销、取消和停止行为、联合达标吞吐。没有设备数据时注明待测。
