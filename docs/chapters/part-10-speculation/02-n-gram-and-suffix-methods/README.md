# 10.2 N-gram 与 Suffix

[本篇目录](../README.md) · [上一节 10.1](../01-drafting-verification-and-rejection-sampling/README.md) · [下一节 10.3](../03-separate-draft-models/README.md)

假设模型在整理一批结构相同的记录。当前输出又出现了一个熟悉的字段名，前面已有完整记录。能否把之前紧跟该字段名的 token 拿来当草稿？N-gram 和 Suffix 都从已知上下文检索候选，无需额外加载草稿模型。两者选择候选的规则不同，最后仍由目标模型验证。 [10.1 验证与拒绝采样](../01-drafting-verification-and-rejection-sampling/README.md)

| 读者要做的事 | 入口 |
| --- | --- |
| 手算查找窗口、重叠、候选路径和提前停止 | 本页 · [练习与答案](exercises.md) |
| 用相同输入复算重复和开放续写的命中与接受 | [CPU 实验](lab.md) |
| 核对 vLLM v0.34.0 的 `ngram`、`ngram_gpu` 和 `suffix` | [固定源码](source-walk.md) |
| 在单卡上做可复核的 Greedy 与计数对照 | [单卡实验手册](gpu-lab.md) |

## 1. 从末尾 token 往前找

令 $H=(h_0,\ldots,h_{L-1})$ 为当前请求的**已知 token**，包含 prompt 和已提交输出。用 $H[L-n:L]$ 作为查询片段。候选起点 $i$ 要满足

$$
H[i:i+n]=H[L-n:L],\qquad 0\le i\le L-n-1.
$$

最后一项让匹配后至少还有一个已知 token。若选择位置 $i$，最多提议 $k$ 个 token，取

$$
H[i+n:\min(i+n+k,L)].
$$

`prompt_lookup_min` 和 `prompt_lookup_max` 控制用几个 token 做匹配，`num_speculative_tokens` 控制最多提议或预留几个验证位置。这是两个不同的长度。更长的查询可以排除一些歧义，也可能找不到历史，以至于回退到短查询。最大的草稿长度还要受剩余输出预算限制。 [vLLM N-gram 配置](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/n_gram/)

实现要明确同长度匹配的选择规则。本节固定的 vLLM 版本优先选匹配长度最大的窗口，同长度取最靠右、也就是最近的起点。CPU 实验用相同的优先级直接遍历作对照。重叠本身可以成立。例如历史 `A A A A`、$n=2$，查询在 `[2,4)`，最近可用历史窗口在 `[1,3)`。它只提供下标 3 的一个 A，不能再从末尾继续循环复制。 [固定源码](source-walk.md)

## 2. 同一个后缀，可能有多条续写

用下列 token 历史手算。最后两个 token 是当前查询 `A B`，$n=2,k=3$。末尾的 `A B` 之后没有已知 token。以前三处同样的 `A B` 作对照。

```text
A B C D   A B X Y   A B X Z   A B
0         4         8         12
```

| 历史窗口起点 | 接下来的三个 token |
| ---: | --- |
| 0 | C D A |
| 4 | X Y A |
| 8 | X Z A |

**N-gram 选一条出现过的续写。** 最近一处起点是 8，提议 `X Z A`。如果选最早一处，会得到完全不同的 `C D A`。查到了 `A B` 只意味着存在历史证据，目标模型仍可能在第一个位置拒绝。

**频次版 Suffix 参考把匹配后的续写看成一棵树。** 第一层 X 的支持数为 2，C 为 1，选 X。第二层只在此前走到 X 的两条路径上计数，此时 Y 和 Z 各有 1 票。如果要求每步至少 2 票且可信比例达到 $2/3$，提议停在 `X`。已选第一步会收缩后续候选集合，不能把不同历史分支的下一步拼成一条从未出现的续写。

这个例子要分清三个量：匹配长度仍为 2，第一步 X 的经验支持比例为 $2/3$，提议长度只有 1。经验支持比例用来选路或限深。即便 X 在历史中只占 $2/3$，只要 proposer 是确定的，10.1 验证契约中的有效 $q$ 就是对 X 的 one-hot。随机目标的接受概率此时是 $p(X)$。 [10.1 确定提议的恢复采样](../01-drafting-verification-and-rejection-sampling/source-walk.md)

![相同后缀 A B 对应三条历史续写。N-gram 选最近一条 X Z A。频次版 Suffix 先选得到两票的 X，走到 Y 与 Z 分歧时停止。](assets/lookup-branches.svg)

## 3. 自适应发生在哪一步

一种节约验证成本的方法是先预测有多大把握，再给予较短的草稿。本节 CPU 参考在每层用最小支持数和支持比例限制**实际提议深度**。可观察同一匹配下，阈值降低时草稿怎样变长，验证真正接受的前缀会不会同时变长。论文中的 SuffixDecoding 还研究带频次的候选树、按匹配长度定深度及跨请求检索。 [SuffixDecoding 论文 §3](https://arxiv.org/html/2411.04975#S3)

vLLM v0.34.0 的实现还要区分**草稿缓冲宽度**和**被调度验证的位置数**：

- `ngram` 和 `ngram_gpu` 在这一版的 GPU Runner V2 解析到同一个 GPU proposer，按最长匹配及最近起点选择历史续写。
- `suffix` 也在 GPU 上运行。它有请求内的最长匹配，并可多查一个已完成请求响应的 GPU corpus。公共历史需与请求内历史分开记录。
- 固定宽度的草稿缓冲可能填入重复的最新 token。启用 adaptive verification 后，运行时可用观测到的分位置接受率估计该验证几个位置。设置项和能力取决于固定版本和平台。这个步骤与 CPU 教学阈值处于不同位置。

尤其不要把旧版本 Suffix 的 CPU 树、`suffix_decoding_min_token_prob` 或 `suffix_decoding_max_spec_factor` 直接套到 v0.34.0。查的是当前安装包的配置、注册和执行对象。 [vLLM v0.34.0 Suffix 文档](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/suffix/) · [固定源码导读](source-walk.md)

## 4. 区分命中、接受与推进

比较方法时，用同一组 prompt、同一目标、同样的 Greedy 规则和输出预算。CPU 实验控制两种目标续写：一种反复出现已有单元，另一种起点相同但持续生成新 token。两类对照使用相同的初始历史。没有有效草稿的轮次照常走一次目标采样。

| 指标 | 计算 | 回答的问题 |
| --- | --- | --- |
| 查找命中率 | 产生有效查找提议的轮数 / 发起查找的轮数 | 多久能找到可用候选？填充槽本身不算查找命中 |
| 草稿接受率 | 验证后接受的草稿数 / 提议的草稿数 | 找到的候选有多少真的可以提交？补偿与 bonus 单独计 |
| 有效推进 | 提交 token 数 / 全部目标轮数 | 包含无提议轮次和停止边界，平均每轮推进多少？ |
| 端到端收益 | 相同负载的时延或吞吐对照 | 查找、验证、回滚和批处理总成本是否值得？ |

没有草稿时，接受率分母为零，在报告里保留未定义。提议存在但首个 token 被拒绝时，后续候选也无法提交。只统计看起来匹配的 suffix，不足以推断验证会通过。 [CPU 对照](lab.md) · [10.9 接受率与真实收益](../09-acceptance-rates-and-actual-gains/README.md)

## 5. 对应什么工程问题

prompt lookup 能利用单个请求前面已有的模板、程序结构或重复文本。开放续写即使共享开头，也可能在第一次分叉处立刻失配。更大的跨请求 corpus 可以增加历史来源，同时会改变开销、运行可复现性和隔离边界。启用 v0.34.0 的共享 corpus 前检查实际配置。它与 Prefix Cache、缓存盐和 LoRA 隔离不是同一套查找契约。 [官方 corpus 说明](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/suffix/#how-it-works)

这节可验收 CPU 参考的匹配、并列规则、长度边界与 Greedy 输出一致性。A100 与 C500 的后端可用性和性能需要独立记录。下一节将把草稿来源换成独立模型，重新检查词表、放置和成本。 [10.3 独立 Draft Model](../03-separate-draft-models/README.md)
