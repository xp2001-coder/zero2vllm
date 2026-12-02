# 10.3 独立 Draft Model

[本篇目录](../README.md) · [上一节 10.2](../02-n-gram-and-suffix-methods/README.md) · [下一节 10.4](../04-eagle-and-eagle3/README.md)

你在单卡上已经跑通 Qwen3-8B。现在再放一个 Qwen3-0.6B，请它每轮先猜四个 token，再让 8B 一起验证这四个位置。小模型要自回归地跑四步，大模型还要额外评分，并且两套权重和 KV Cache 都占显存。它能加速的条件是什么？本节先核对两模型能否交换 token ID，再算清它们每轮各做了多少工作。

| 读者要做的事 | 入口 |
| --- | --- |
| 手算提交路径、显存和 decode 盈亏平衡 | 本页 · [练习与答案](exercises.md) |
| 扫描草稿长度，核对拒绝位置和 Greedy 输出 | [CPU 实验](lab.md) · [可复算结果](results/README.md) |
| 从推测配置跟到独立模型权重、KV 和验证调用 | [vLLM v0.34.0 固定源码](source-walk.md) |
| 检查两个 tokenizer，做单卡正确性与性能对照 | [A100 / C500 实验手册](gpu-lab.md) |

## 1. 两个模型怎样一起推进同一个请求

设已提交历史为 $h$，本轮草稿 $d_1,d_2,d_3$ 由小模型依次生成。第三步的输入包含前两步的草稿。目标模型可以在同一个因果前向中评分 $h$、$h d_1$、$h d_1 d_2$、$h d_1 d_2 d_3$ 四个条件分布，前三行用于验证，最后一行可以在全部接受后产生 bonus。实际前向输入、已存在的 KV、评分行和物理 kernel 中的工作量要分别核对。 [10.1 验证行对齐](../01-drafting-verification-and-rejection-sampling/README.md)

假设草稿提出 `A B C`，目标接受 `A`，随后在 `B` 处拒绝并用 `Z` 补偿。本轮提交 `A Z`。下一轮两侧的有效条件前缀都必须是 $h$ 加 `A Z`。各自的 KV 由各自的权重生成。丢弃的投机槽可留在设备缓冲中供后续覆盖，但必须从有效索引和逻辑长度中排除。`Z` 已经提交给请求，它的 KV 仍可能需要在后续前向中补算。

![目标和草稿分别维护权重与 KV。草稿提议 A、B、C，目标接受 A、拒绝 B 并补 Z，两侧都沿 A、Z 继续。](assets/draft-target-flow.svg)

Greedy 下，逐个比较候选与同一前缀上的目标 argmax。随机采样下，如果 draft 从 $q$ 抽出候选，经典无损验证要使用同一前缀上的 $p$ 和 $q$。固定版本中，如果 `draft_sample_method` 选 Greedy，有效提议分布是该候选 ID 上的点质量。开启概率型 draft 后，需要保留相应的 $q$ 供验证。两种模式所需暂存和抽样成本可以不同。 [vLLM v0.34.0 配置](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/) · [Speculative Decoding 论文](https://proceedings.mlr.press/v202/leviathan23a.html)

## 2. 词表对齐先检查语义

如果目标的 ID `41` 是 `" yes"`，草稿把同一个 ID 解释成 `" no"`，将 `41` 直接从草稿传给目标就改变了它在前缀中的含义。模型头可以同时输出 50,000 维，仍然存在这个问题。`config.json` 的 `vocab_size` 还可能包含 tokenizer 未使用的填充槽。确认形状以后，继续核对实际映射。

| 核对项 | 怎样做 |
| --- | --- |
| 完整 token → ID 映射 | 固定双方模型和 tokenizer revision，逐项比较 `get_vocab()`，包含 added tokens |
| 特殊 ID 与停止约定 | 分别核对 tokenizer 与模型配置中 BOS、EOS、PAD，确认目标生成配置和停止标记 |
| 编码与前缀 | 对中文、英文、代码缩进、空格、emoji 等检查编码 ID。使用目标侧渲染 chat prompt，baseline 与推测组复用实际输入 ID |
| 模型配置 | 记录可用上下文、dtype、权重格式、目标和草稿的并行配置。更换模型 revision 后重复检查 |

本节用官方示例中同家族的 **Qwen3-8B + Qwen3-0.6B** 作为实验对。同系列只是选型起点。某些蒸馏、微调或重新导出的版本会添加 token、修改提示格式或改变生成配置。先运行[预检与单卡实验](gpu-lab.md)，再讨论草稿接受率。即使词表完全一致，两模型在代码、模板化输出和开放续写上的行为仍可能不同，应按工作负载分别测。 [vLLM 独立草稿示例](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/draft_model/)

## 3. Draft TP 和显存预算

单卡实验把 target TP 和 draft TP 都设为 1，两个模型放在同一张卡上，独立维护权重、KV 和临时缓冲。多卡时先检查所选运行时与具体 proposer 是否支持组合。配置层允许某个值只说明它通过了该层校验。还要检查执行入口、各 rank 放置、通信和 KV 局部形状。Draft 算得短，集体通信在它的步时中可能占更高比例。 [固定源码](source-walk.md)

对本节的标准 decoder-only GQA，单卡 KV payload 可先按下面的估算。$L$ 是层数，$H_{\mathrm{KV}}$ 是 KV head 数，$D$ 是每个 head 的维度，$b$ 是一个元素的字节数。

$$
B_\mathrm{KV/token}=2\,L\,H_\mathrm{KV}\,D\,b.
$$

第一个 2 来自 K 和 V。用 BF16、8 个 KV head 和维度 128 作例子，36 层 target 需要 **144 KiB/token**，28 层 draft 需要 **112 KiB/token**。若两侧都存了 4,096 个位置，单请求的逻辑 KV payload 分别是 576 MiB 和 448 MiB，加起来 **1 GiB**。按页取整时还要看每侧实际计入的 prompt、输出和 lookahead。这里 draft 的参数不足 target 的一成，但 KV 字节数接近八成。 [Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) · [Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json)

做部署预算还要计两份权重、量化元数据（若有）、激活与验证 logits、图或 kernel workspace、加载峰值和 allocator 余量。报告中分别记录每请求占用的 KV 页和引擎预先保留的 KV 池容量，避免重复计数。能在同一卡启动的配置也可能挤掉可并发的 KV 页，让排队时间增加。 [CPU 显存账本](lab.md#4-算权重与-kv)

## 4. 最合适的 K 要看接受位置和轮次成本

令 $L_\mathrm{acc}$ 为本轮连续接受的草稿长度，$S_i=\Pr(L_\mathrm{acc}\geq i)$。在草稿足长、总能产生一次补偿或 bonus 且没有停止截断的情况下，每轮提交的 token 数 $B$ 满足

$$
\mathbb E[B] = 1 + \sum_{i=1}^K S_i.
$$

对每个位置，记录 `accepted / proposed` 看从一开始能走多远，另记 `accepted / reached` 诊断已经通过前面位置的草稿还有多可靠。若每轮都提议到该位置，第一个比例正好估计 $S_i$。如果最后几轮受长度截断，各位置的分母会不同。EOS、最大输出长度或请求取消可能截掉补偿或 bonus，此时用实际提交数统计每轮推进。

用 $D(K)$ 表示草稿成本，$V(K)$ 表示目标验证成本，$R(K)$ 表示状态维护等其他成本。对一个串行近似，持续 decode 有机会加速的条件是

$$
\frac{D(K)+V(K)+R(K)}{\mathbb E[B]} < T_0,
$$

其中 $T_0$ 是相同目标、相同负载的 baseline 每输出 token 时间。若有重叠，比较端到端墙钟和关键路径。首 token 前的两侧 prefill、队列及调度要单独观察。

假设 $T_0=10$ ms，$K=4$ 时平均推进 3 token，本轮费用 24 ms，约 8 ms/token。把 $K$ 加到 8，平均推进只增加到 3.2，费用到了 34 ms，约 10.6 ms/token。第 5–8 个位置接受机会少，草稿却已经付出了这几步的成本。CPU 实验还能看到同一草稿在不同 $K$ 下改变轮次起点，因而接受率也会随轨迹变化。GPU 上按负载分层测 baseline、多个 $K$、TTFT、生成耗时和吞吐后，再选实际设置。 [可复算 K 扫描](lab.md)

本节的 CPU 扫描验证了 Greedy 提交路径和成本计算。GPU 手册独立列出 A100 上游版本与 C500 发行版的前置检查，实机结果待补。下一节换成利用 target 特征生成草稿的 EAGLE 路径。 [10.4 EAGLE 与 EAGLE3](../04-eagle-and-eagle3/README.md)
