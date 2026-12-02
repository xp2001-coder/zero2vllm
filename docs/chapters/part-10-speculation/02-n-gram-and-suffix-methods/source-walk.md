# 10.2 源码导读 · GPU N-gram 与 Suffix

[正文](README.md) · [CPU 对照](lab.md) · [单卡实验手册](gpu-lab.md)

上游固定 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`），沿用 [10.1 的 GPU Runner V2](../01-drafting-verification-and-rejection-sampling/source-walk.md)。本节以源码核对方法注册、查找、填充和验证深度。设备结果由单卡实验采集。

如已按 10.1 克隆源码，可从课程仓库根目录运行。

```bash
git -C .local/src/vllm-v0.34.0 rev-parse HEAD
rg -n 'class Ngram.*Config|def _ngram_scan_kernel|class Suffix.*Speculator|enable_adaptive_verification' \
  .local/src/vllm-v0.34.0/vllm/v1/worker/gpu/spec_decode
```

## 1. 配置名和实际类

先看方法注册表，再沿各 config 的构造函数追实例。在这个提交中，`ngram` 和 `ngram_gpu` 解析到同一个 `NgramGPUSpeculator`。两个名字来自不同注册项，当前的 proposer 都使用 GPU 上的 Triton 查找。它们适合做固定版本的配置入口一致性检查。 [方法注册表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L270-L284) · [两种 N-gram 配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/ngram/config.py#L10-L44)

在旧上游 `v0.29.0` 的 CPU N-gram 路径里，反向 KMP 查找用原序列中更早的匹配打破并列。用 `A B C A B D A B`、`n=2, k=2` 对照：旧 CPU 路径取 `C A`，本节固定的 GPU 查找取 `D A`。两者都应通过同一目标的最终验证。若在 C500 发行版上测到不同的草稿，先从其绑定的上游版本和插件分派查起。 [v0.29.0 CPU 查找](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/v1/spec_decode/ngram_proposer.py#L189-L270) · [v0.34.0 GPU 查找](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L38-L79)

## 2. N-gram 的并行查找和整理

Runner 在处理完本轮验证和采样后调用 `propose()`，草稿供下一调度步使用。查找因此以本轮已提交最新 token 更新后的历史为输入。阅读时对齐 `postprocess` 和写回草稿的顺序，以及调度给出的实际宽度。 [创建 proposer](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/__init__.py#L16-L46) · [runner 调用时机](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2188-L2245)

### 扫描候选

`_ngram_scan_kernel` 以 batch 行和位置分块组织任务。用 `idx_mapping` 找请求状态中的实际行，从该请求的已知 token 尾部得到查询。候选要求 $i\le\mathrm{seq\_len}-n-1$，确保匹配后还有已知 token。判断 token 是否逐项相等。无本轮有效采样或越过历史的块会返回空分数。 [候选扫描](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L18-L79)

对每个有效匹配，核对它怎样把 $n$ 和起点 $i$ 编码为一个可归约的整数。以 $L$ 表示配置的最大模型长度，分数为 $n(L+1)+i+1$。不同 $n$ 的得分区间相隔 $L+1$，因此取最大值时先比较 $n$，再比较 $i$。无匹配用零表示。这个规则解释了右侧的匹配为何覆盖同长度左侧匹配。 [分数编码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L58-L79)

### 构造定宽草稿

`_ngram_finalize_kernel` 汇总每个块的最佳分数，解码起点和长度，再从已知 token 中拷贝延续。下文两种计数应分别记录。

| 情况 | 实际历史延续 | 定宽草稿缓冲的其余槽 |
| --- | --- | --- |
| 命中，续写长度不够 | 最多拷贝到当前历史末尾 | 用最近采样 token 填充 |
| 没有可用匹配 | 0 个历史提议 | 用最近采样 token 填充 |

例如 `A A A`，$n=2,k=3$，起点 0 只提供下标 2 的一个 A。缓冲区仍可有三枚 A，后两枚来自填充。若调度验证了填充位置，它们仍要经过目标端验证。CPU 教学实现把该事件记录为 1 枚提议，和原始 GPU 槽位计数有不同分母。 [草稿整理与填充](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L82-L136)

## 3. Suffix 的请求内查找和 GPU corpus

固定版本用 `suffix_decoding_max_tree_depth` 限定可比较的最长后缀。请求内查找沿最长后缀、最近匹配获得一条延续。另一路在共享 GPU corpus 中找候选。源码先用最近的 2、4 个 token 缩小候选位置，再核对 token、去重并延伸匹配。延续读取受文档边界约束。对同一已选前缀统计下一 token，不跨不相容的分支拼接。 [corpus 查询与边界](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L65-L106) · [延续投票](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L124-L232)

沿最终选择处确认当前适用的判别条件。corpus 内部的候选链会考虑匹配长度和预计推进量。代码将选中的候选与请求内路径比较，只有选中的 corpus 匹配长度更长时才覆盖本地路径。若匹配深度不足以构造 corpus 查询，仍可使用请求内路径。 [候选比较](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L272-L310)

GPU corpus 按 FIFO 的 token 容量管理。请求完成时，程序摄入已生成响应，源码还会保留最多三个末尾 prompt token 作为匹配上下文。文档边界和 FIFO 驱逐会影响哪些续写可查到。需要独立请求对照时设 `suffix_decoding_corpus_tokens: 0`。如果同时要求固定 seed 的重跑可比，关闭 adaptive verification。共享 corpus 和 APC 的隔离字段分别检查。 [FIFO 写入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L388-L407) · [已完成请求摄入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L587-L605) · [官方隔离说明](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/suffix/#how-it-works)

## 4. 从提议深度到验证深度

课堂频次阈值决定是否继续生成草稿。v0.34.0 的 Suffix 则保留定宽草稿，配置 `enable_adaptive_verification` 后才会给调度器逐位置提供接受估计。估计按草稿来源、匹配长度桶和所在位置累积，使用 $(a+1)/(m+2)$ 平滑，其中 $a$ 是历史接受数，$m$ 是对应观察数。可观测的接受路径只含已接受位置和第一处拒绝，拒绝后的未知位置不能直接记作失败。 [位置接受估计](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L317-L366)

该版本的 adaptive verification 需要 full CUDA graph 和支持变长 decode replay 的 Attention 后端。源码中的 `suffix_decoding_min_token_prob` 和 `suffix_decoding_max_spec_factor` 在这版已不影响 Suffix 的行为。旧实现（例如上游 v0.29.0）通过 ArcticInference 的 CPU suffix cache 提议，可看到把这两个参数传入草稿生成的位置。 [v0.34.0 设备和配置约束](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/suffix/#adaptive-verification) · [v0.29.0 CPU Suffix](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/v1/spec_decode/suffix_decoding.py#L14-L81)

## 5. 复核一个请求的记录

| 字段 | 从哪里对照 |
| --- | --- |
| 请求内 token 数、最长后缀和匹配起点 | N-gram scan 的输入及最大分数 |
| 查找失败、填充位置、有效历史续写数 | finalize 的草稿构造 |
| Suffix 所选来源及深度 | 请求内和 corpus 的候选比较 |
| 真正进入验证的长度与已接受数 | 调度预算、拒绝采样与 EOS 截断 |
| 目标端输出 token 与运行时指标 | 输出记录、`get_metrics()` 或在线指标 |

累积的 draft token 指标记录进入引擎统计的草稿。若要得到严格的 lookup hit，额外观察匹配起点或来源标记。用 [单卡实验手册](gpu-lab.md) 的同输入测试检查正确性和设备计数。 [vLLM 指标定义](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/spec_decode/metrics/)
