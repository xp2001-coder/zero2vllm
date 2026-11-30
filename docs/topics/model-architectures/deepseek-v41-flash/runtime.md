# DeepSeek-V4.1-Flash 源码解读：从 Prefill 写入到 Decode 读取

[架构与字节账本](README.md) · [CPU 状态实验](runtime-lab.md) · [vLLM 的执行与 Attention 后端基础](../../../chapters/part-03-vllm/03-model-execution-and-attention-backends/README.md)

一个请求有 8,192 个 token 的全局前缀缓存命中，又带来 256 个新 token。前缀的滑窗状态已经缺失。此时引擎有哪些数据可以接着用？Decoder 只做一段尾部 Prefill 时，为什么下一步还能检索整段历史？

下面先按技术报告的服务策略画出执行顺序，再用 DeepSeek 的最小实现验证缓存如何读写，最后看 vLLM v0.34.0 怎样为 Decoder 准备回放子批。示例使用**单请求、文本输入、无推测解码**。位置从 0 开始，区间采用左闭右开。 [DeepSeek 技术报告 §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2) · [vLLM v0.34.0 回放实现](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/deepseek_v41/decoder_replay_layers/)

## 1. 先认清请求里各类状态的用途

| 对象 | 写入和读取 | 随生成怎样变化 |
| --- | --- | --- |
| 全局 main KV 与 indexer K | 层 2、8、14、20 按完整压缩组写入，后续层从各自的来源层读取 | 可见历史延长，完整条目逐步增加 |
| SWA KV | 每层由自己的输入生成，供该层局部 Attention 使用 | 语义可见范围由窗口限制，物理存储可能预留回退空间 |
| 未完成的压缩组 | 压缩器暂留构造下一条记录需要的状态 | 凑齐一组才把完整条目发布给注意力与索引器 |
| Top-K 与候选位置 | 某层为当前 query 计算，后续层可在本轮使用 | 下一 query 重新得到自己的选择，不能拿上一 token 的索引当新 token 的结果 |

以前缀长度为 8,192 的请求为例，四个全局来源的已完成条目数分别是 4,096、4,096、4,096 和 8,192。这个列表回答「哪些历史条目已经存在」。要让某个 query 读它们，还需要请求身份、绝对位置和有效长度。经过分页时，引擎再用块表定位物理槽位。尤其要区分 **token 的绝对位置、压缩后的条目号、批次内的行号和缓存的物理槽位**。把其中一个下标误当另一个，会出现读错组或错写其他请求的状态。 [固定版本模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/config.json)

## 2. 跟着一个请求走过 Prefill

```mermaid
flowchart TB
    P["全局命中前缀 · 8192 token"] --> G["加载可复用的全局条目"]
    P --> A["取前缀末尾 128 个位置"]
    A --> E["因果编码器 · 回放旧尾部并处理 256 个新位置"]
    G --> E
    N["新输入 256 token"] --> E
    E --> W["恢复并更新编码器自己的窗口 KV"]
    E --> C["完整新组写入全局 KV"]
    E --> H["选取提示尾段的编码器隐状态"]
    C --> D["解码器 · 处理提示最后 128 个位置"]
    H --> D
    G --> D
    D --> L["最后一个提示位置输出 logits"]
    classDef cache fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    classDef execute fill:#eaf3ff,stroke:#438bd1,color:#17314b;
    class G,C,W cache;
    class E,D,L execute;
```

### 2.1 Encoder 从命中边界继续

窗口缺失时，从 8,064 开始回放。前缀尾部 `[8064, 8192)` 用于恢复编码器窗口状态，已有的全局数据沿用。新输入 `[8192, 8448)` 继续产生窗口状态和新的全局记录。整个教学路径共处理 384 个编码器位置，其中只有 256 个位置属于新输入。把整个批次的输入行数计作新 token 数，会高估全局写入量。

用 $p$ 表示命中长度、$n$ 表示处理后的长度，压缩比 $m$ 的来源新增完整条目数为

$$
\left\lfloor\frac{n}{m}\right\rfloor -
\left\lfloor\frac{p}{m}\right\rfloor.
$$

这里 $p=8192$、$n=8448$。三个 $m=2$ 来源各增加 128 条，$m=1$ 来源增加 256 条。一共写入 640 对新的 main KV 与 indexer K，已有 20,480 对保持可读。公式按完整组计数。若组跨边界，真实实现还须保存或重建未满组的输入状态。例如从长度 5 接着处理一个位置时，压缩比 2 的来源会完成上一轮留下的一组。

### 2.2 Decoder 保留尾段，但全局历史仍然可见

位置 `[8320, 8448)` 的编码器输出进入 Decoder 的窗口准备。层 20 的全局 KV 投影和窗口回放各有自己的覆盖范围：新输入中的 256 个位置都要对应到全局记录，Decoder 窗口路径只处理尾部 128 个位置。尾部压缩或裁剪后，如果全局有效长度也被改成 128，长上下文的检索就被意外截断了。

第一个输出 token 从提示末尾位置 8,447 的 logits 中采样。等生成的 token 喂回模型，它才成为位置 8,448 的输入。这个边界在统计上很重要：Prefill 返回一个新 token，缓存长度无需在同一时刻加一。 [技术报告 §2.2 与 §3.2](https://arxiv.org/html/2609.19969v1#S2.SS2)

### 2.3 回放为什么是近似恢复

先看一个两层的玩具反例。每层算当前位置和前一位置的平均值，窗口宽度为 2。输入依次是 `[2, 4, 8, 16]`。

| 执行方式 | 第一层位置 2 | 第一层位置 3 | 第二层位置 3 |
| --- | ---: | ---: | ---: |
| 从位置 0 开始完整计算 | $(4+8)/2=6$ | $(8+16)/2=12$ | $(6+12)/2=9$ |
| 仅回放位置 2、3 | $8$ | $(8+16)/2=12$ | $(8+12)/2=10$ |

第二层读取的虽然都是最后两个位置，位置 2 的上一层值已经不同。真实模型还有全局路径，玩具例子仅用来说明逐层局部依赖。报告的回放把窗口左端截在回放起点，每层均以此构造可见范围。工程比较应同时测质量和延迟，质量样本要覆盖「命中边界不同、后缀很短」的输入。 [技术报告 §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)

## 3. Decode 的一步怎样更新缓存

现在送入位置 8,448 的 token，使用这个位置的隐状态做本轮计算。

| 观测项 | 处理位置 8,448 之后 | 再处理位置 8,449 之后 |
| --- | ---: | ---: |
| 逻辑已处理 token | 8,449 | 8,450 |
| 层 2、8、14 的完整记录数，各自计 | 4,224 | 4,225 |
| 层 20 的完整记录数 | 8,449 | 8,450 |
| 本层滑窗的可见区间，包含当前位置 | `[8321, 8449)` | `[8322, 8450)` |

压缩比 2 的三个来源第一步均只凑到半组，第二步才各新增一条。两个步骤都要更新本层窗口状态。Decoder 的层 20 会为本轮 query 构造全局选择和候选池，层 24 等 Reindex 层在候选域内重新选位置，随后由 Reuse 层消费。一个查询的候选池与一整条请求的全局有效长度是不同层次的数据。换成 DSpark 后，还要区分本轮写入、已接受 token 与可见状态的提交边界。 [技术报告 §2.3、§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS3)

## 4. 第一遍源码阅读：DeepSeek 最小实现

打开初版 checkpoint 中固定 revision 的 `inference/model.py` 与 `inference/generate.py`。生成脚本提供从整段提示到逐步追加的运行顺序，模型代码便于定位压缩、索引和跨层共享。这份最小实现的 Prefill 经过完整层栈。第 2 节的有界回放是报告描述的服务策略，下一节再从 vLLM 追调度批次。 [模型源码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/model.py) · [生成源码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/generate.py)

| 阅读位置 | 在纸上记下什么 |
| --- | --- |
| `Compressor` | 输入位置、压缩比、未完成组和已写入条目各用什么下标。找单 token 路径凑齐一组再写入的判断 |
| `Indexer` | 多头 query 如何对共享 key 打分，因果上限和候选掩码在打分前后何时应用。参考路径会先生成索引分数再掩码，候选范围本身无法说明某 kernel 少做了多少乘加 |
| `Attention` | 本层窗口 KV 从哪里来，main KV 与 Top-K 来自哪个层，各自的选择如何送给稀疏 Attention |
| `SharedAttentionRuntime` | 哪些对象跨层共用，哪些由当前 forward 更新。检查层 20 和层 24 的 global KV 相同出处，Top-K 则分别由两层生成 |

读源码时可先挑层 20、24、25，每层画三条连线：**全局状态从哪里来、本轮索引从哪里来、窗口状态从哪里来**。先验证这三条线，再去数 tensor 大小或查 CUDA kernel。

有两个下标可以直接对照。Decode 时，`Attention._window_kv` 在环形缓存的 `start_pos % window` 槽写入本层窗口条目。在压缩比 2 的全局分支，`Compressor.forward` 按位置判断完整组是否就绪，未完成的组先留在局部状态中。以位置 8,449 为例，它写窗口的槽 1，也让全局第 4,224 组凑齐（组内绝对位置 8,448 和 8,449）。这里的全局组号与窗口槽号来自两个存储对象。 [固定版本模型源码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/model.py)

读到参考实现的 `fp4_act_quant` 时，也要检查 `inplace` 分支：它把经过量化与反量化的值写回原类型张量。它适合追踪数值路径。要算真实存储，需要看部署后端怎样打包数据和 scale。 [固定版本参考 kernel](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/kernel.py)

## 5. 第二遍源码阅读：vLLM 怎样调度 Decoder 回放

按 vLLM v0.34.0 的 NVIDIA 路径，可以从这四个位置读起。

| 顺序 | 源码入口 | 核对的动作 |
| ---: | --- | --- |
| 1 | `DeepseekV41ModelState._prepare_replay_batch` | 从每个请求本轮实际调度的 query 行中收集保留行，建立子批的 slot mapping 和 Attention metadata |
| 2 | `DecoderReplayLayers.__call__` | 走回放路径时，先对原活动批次调用 `write_batch_kv`。最后一个全局来源是层 20，由该层 `write_kv` 转入 `forward_kv` |
| 3 | `DeepseekV4Attention.forward_kv` | 写层 20 的 SWA KV、压缩 main KV 与 indexer K。这次只写缓存，稀疏选择与主 Attention 由后续 forward 执行 |
| 4 | `DecoderReplayLayers._run` | 根据子批行号 gather，以子批的 forward context 执行回放层，然后 scatter 到原批次。未保留行在输出中占位 |

[子批准备](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/nvidia/model_state.py#L472-L622) · [层 20 作为回放起点](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/nvidia/model.py#L840-L879) · [KV 写入方法](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/attention.py#L717-L774) · [回放入口与 gather / scatter](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/deepseek_v41/decoder_replay_layers/)

前缀命中时，Encoder 的起点在更早的调度环节确定。可从 `Scheduler._mark_prefix_replay` 追 `replay_start`，再看 worker 怎样为回放位置屏蔽已有全局缓存的写入，并在 SWA metadata 中设置读取下界。目标端若同时加载了所需窗口状态，调度器可以跳过该次前缀窗口重建。 [前缀回放起点](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L3331-L3348) · [写入掩码与回放 metadata](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/nvidia/model_state.py#L355-L416)

用缩小的例子训练一下阅读习惯。两个请求同批，A 占 4 行 `[0,4)`，B 占 3 行 `[4,7)`。若该轮都走尾段回放且每请求各保留 2 行，则子批行号是 `[2,3,5,6]`。写入覆盖原来的 7 个活动行，回放的输入只有 4 行。即使子批中 B 的第一个元素排在第 2 行，也要用 B 自己的逻辑位置、序列长度和块表。先对整批做一次「保留最后两行」，会让 A 丢掉整个尾段。

还有一处容易读漏。第一回放层已经对全批写了窗口 KV，它的 SWA metadata 可以保留该请求原先的回放起点。后续层只处理保留行，metadata 使用缩短后的起点。这说明「子批有几行」与「各层合法可读的窗口从哪里开始」需要分别检查。另外，需要返回提示 logprobs 的请求可能保留全部调度行。阅读图执行分支时，再核对 `uses_replay_batch` 和 `graph_uses_replay_batch`。FULL 图和较小的 PIECEWISE 图可在完整批次上执行，较大的 PIECEWISE 图才可能切到回放子批。压测记录应带上图模式、活动行数和实际回放行数。 [回放 metadata](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/nvidia/model_state.py#L575-L598) · [整请求保留行的判定](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/nvidia/model_state.py#L270-L281) · [图执行分支](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/deepseek_v41/decoder_replay_layers/)

同一个模型还能落到不同缓存后端。v0.34.0 的普通稀疏 MLA 基类列出 `fp8_ds_mla`，而 `FLASHMLA_MEGA_ATTN_DSV41` 额外支持 `nvfp4_ds_mla`，对应 FP8 SWA 与压缩的 FP4 全局 main KV，要求 SM100 系列能力。看到模块名或 checkpoint 的专家精度时，继续检查实际选中的 backend、缓存 dtype 和分配器报告，才能套用对应的容量账本。 [vLLM v0.34.0 稀疏 MLA 后端](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/deepseek_v41/sparse_mla/)

## 6. 做一次可核验的运行时对照

先用 [CPU 状态实验](runtime-lab.md) 核对条目数、回放区间和两步 Decode，再在支持该模型的环境按同一输入采集以下信息。表里的观察量是实验设计，各后端的采集入口随版本而定。

| 问题 | 记录什么 | 用什么对照 |
| --- | --- | --- |
| 省了多少输入行 | 前缀命中数、未命中后缀、Encoder 回放行、Decoder 回放行、图模式 | 同一提示的冷执行和全局命中但 SWA 缺失 |
| 全局记录按什么粒度增长 | 源层、压缩比、逻辑长度、已完成条目、实际字节与页数 | 跨过一个完整压缩组的两个追加步骤 |
| 稀疏选择在哪里花时间 | Full 扫描长度、后续候选长度、最终 Top-K、索引与主 Attention 的 kernel 时间 | 同样输出长度，改变输入上下文 |
| P→D 接管读到了什么 | 目标进程已有的全局页、补传字节、滑窗状态来源、回放耗时 | 使用相同请求比较传状态与回放的成本 |

做 P/D 对照时特别留意本模型的两种历史分支。把 [13.2 的全注意力单 query 练习](../../../chapters/part-13-disaggregation/02-isolated-measurement-and-workload-protocol/README.md)中的 `S+1` 换成对应证据：各来源的逻辑已完成条目、本层窗口、选中的历史位置和当前请求的有效长度。CPU 实验覆盖这些计数与区间，真实传输、吞吐和质量需要实机采集。
