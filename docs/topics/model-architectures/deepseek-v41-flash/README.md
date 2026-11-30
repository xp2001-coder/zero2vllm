# DeepSeek-V4.1-Flash 的推理架构

[模型架构解读](../README.md) · [CPU 实验与练习](lab.md)

读完架构后，可以跟一个请求走过前缀命中、SWA 回放和两步 Decode，再对照 vLLM 的回放子批。 [源码解读](runtime.md) · [CPU 状态实验](runtime-lab.md)

残差混合、条件记忆、视觉输入与推测解码各有独立的开销。想复算查表载荷、视觉位置与验证收益，可进入配套解读和练习。 [残差、记忆、视觉与生成](components.md) · [计算练习与答案](components-lab.md)

同一个输入 token 到了 DeepSeek-V4.1-Flash，可能经过 40 层，也可能只走完下半段的主要计算。判断它的开销，需要知道 token 位于提示的什么位置、哪些历史状态已经存在，以及目前处在 Prefill 还是 Decode。本篇追踪三件事：提示如何变成下一步能用的状态、不同层如何读取同一份历史、一个缓存条目最终占几个字节。

以下以初版 `deepseek-ai/DeepSeek-V4.1-Flash` 的公开配置与技术报告 v1 为准。配置中语言主干为 40 层、宽度 5120，最大位置数为 1,048,576。报告给出 552B 主干参数和另计的 196B Engram 参数，按 Prefill 和 Decode 分别给出 8B、16B 的每 token 激活参数口径。模型接收图文输入并自回归输出文本。后续的 `-1017` 是同系列的独立 checkpoint，查实现时应同时记录模型仓库 ID 与 revision。 [官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/config.json) · [技术报告](https://arxiv.org/html/2609.19969v1) · [1017 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)

## 1. CED 怎样改变 Prefill

普通 decoder-only Transformer 在处理整段提示时，每层都要先得到自己的隐状态，再写入历史 KV。DeepSeek-V4.1-Flash 把语言主干前 20 层作为因果编码器，后 20 层作为解码器。这里的**因果编码器**沿用从左到右的可见性，后面的输出位置仍然只能读取因果可见的历史。

记层 0–19 的输出为 $H_{20}$。解码器各层所需的**全局 KV**来自层 20 的 Full 路径，它从 $H_{20}$ 投影出共享状态。另一方面，解码器每一层的**窗口 KV**依靠本层状态计算。准备好全局历史之后，还要用提示末尾的一小段准备解码器自己的局部状态，最后一个提示位置经解码器得到预测首个输出的 logits。 [报告 §2.2](https://arxiv.org/html/2609.19969v1#S2.SS2) · [报告 §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)

```mermaid
flowchart TB
    P["完整提示"] --> E["因果编码器 · 层 0–19"]
    E --> H["编码器末端隐状态"]
    H --> G["层 20 投影 · 解码器共享全局 KV"]
    H --> T["取提示尾段的编码器输出"]
    T --> D["尾段经过层 20–39 · 生成逐层窗口 KV"]
    G --> D
    D --> L["最后一个提示位置的 logits"]
    classDef enc fill:#eaf3ff,stroke:#438bd1,color:#17314b;
    classDef state fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    classDef dec fill:#fff1e2,stroke:#d99140,color:#563715;
    class P,E,H enc;
    class G state;
    class T,D,L dec;
```

拿一个 8,192 token 的冷提示手算。以一次「某层处理一个 token」为计数单位，逐层跑完整提示是 $40\times8192=327{,}680$ 次。按报告的有界回放示意，主体计算是 $20\times8192+20\times128=166{,}400$ 次。若提示只有 64 token，第二项应使用 $20\times64$。这个计数把每层当成同样贵，适合看长提示上省掉了多少解码器层的访问。全局投影、索引、专家通信和实际 kernel 的耗时需要另行计量。进入常规 Decode 后，每个新增输入位置仍经过前后两段。

CED 划分的是**模型里的层**，P/D 分离划分的是**运行请求阶段的进程和设备**。即使整条路径部署在一个实例里，模型仍可走 CED。多模态部署里的视觉 Encoder 则先把像素变成语言主干可接收的向量。

## 2. CSA2 里到底是谁在写、谁在读

每个带 CSA2 的层有两条输入路径。局部路径看本层的最近 128 个位置。全局路径把因果可见的历史表示成条目，由 indexer 打分挑选，主 Attention 再用本层 main Q 读取选中的 main KV。把两种 Q 分开看很有用：**indexer Q 决定读哪里，main Q 参与正式的注意力计算**。

V4-Flash 的全局路径混用 CSA 与 HCA。到了 V4.1-Flash，全局路径使用 CSA2。序列压缩比例为 $m$ 时，CSA2 按不重叠的 $m$ 个位置构造一个 main KV 条目，再由这个条目投影出 indexer K。编码器全局条目用 $m=2$，解码器用 $m=1$，后者仍然执行稀疏选择。 [报告 §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)

| 层模式 | main KV / indexer K | 本层的全局 Top-K |
| --- | --- | --- |
| Full | 写入一份供本组读取的状态 | 使用自己的 indexer Q 打分和选择 |
| Reindex | 引用最近 Full 层的状态 | 使用自己的 indexer Q 重新选择 |
| Reuse | 引用最近 Full 层的状态 | 引用同一份 KV 上最近一次 Full / Reindex 的选择结果 |

所有三种模式均保留本层 main Q、窗口 KV 和主 Attention。这样，复用选择结果可以省一轮索引，复用历史状态可以减少长期缓存副本。读一份共享缓存的层越多，运行时越需要区分**分配了几份**和**读取了几次**。

以下层号从 0 开始。层 25 与层 21 读同一个层 20 的 main KV，但用的是层 24 重新选出的索引。可以沿着这两个来源追到运行时的共享页与索引缓冲区。 [报告 §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1) · [配置中的缓存与索引来源层](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/config.json)

| 层号 | 组首模式 | 随后各层 | 压缩比 | 全局状态的来源层 |
| --- | --- | --- | ---: | --- |
| 0–1 | 仅窗口注意力 | — | — | — |
| 2–7、8–13、14–19 | Full | 每组 5 层 Reuse | 2 | 各组首层 |
| 20–23 | Full | 3 层 Reuse | 1 | 20 |
| 24–27、28–31、32–35、36–39 | Reindex | 每组 3 层 Reuse | 1 | 20 |

### 第一次扫描、候选池和实际读取

从解码器的一个 query 看，层 20 对所有因果可见的全局条目打分。它一边选自己的 Top-512，一边把分数按 8 个位置一组取最大值，选至多 2,048 组，形成至多 16,384 个候选位置。层 24、28、32、36 重新在这个候选池里打分，各自给正式 Attention 选至多 512 条。第一层的扫描量仍随历史长度增长。后续 Reindex 才有候选规模的固定上限，512 则描述主 Attention 实际选取的全局条目上限。 [报告 §2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2)

```mermaid
flowchart LR
    V["层 20 · 扫描全部可见条目"] --> A["本层 Top-512"]
    V --> B["按块筛选 · 最多 16384 个候选"]
    B --> C["层 24 · 对候选重新打分"]
    C --> T["层 24 的 Top-512"]
    T --> R["层 25–27 · 复用选择"]
    classDef scan fill:#eaf3ff,stroke:#438bd1,color:#17314b;
    classDef pool fill:#fff1e2,stroke:#d99140,color:#563715;
    classDef use fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    class V,C scan;
    class B pool;
    class A,T,R use;
```

比如可见条目从 64K 增到 256K，层 20 的打分位置数增为四倍，而池已满时层 24 的打分上限仍是 16,384。实际注意力仍要遍历它选中的全局条目与本层局部窗口。工程上可以分别测首次全范围扫描、深层打分、Top-K 选择和主 Attention 的时间，避免把瓶颈都归给最后一个算子。

## 3. 复算全局缓存的 890 B/token

先算**一个条目里有效数据的字节数**，再算每新增一个原始 token 平均增加几个条目。main KV 是共享的 512 通道 latent，用一个条目计量。报告通过量化感知训练（QAT）适配 RoPE 之后的量化：数值写成 E2M1，每 16 个通道附一字节 E4M3 scale，省略第二级全局 scale。indexer K 是用于打分的一条 128 通道共享 key，使用 E2M1 与每 32 个元素一个 E8M0 scale 的 MXFP4。配置中的 32 个索引头对应 query 侧。 [报告 §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSSS4) · [OCP MX 规范 §5.2](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/)

| 对象 | 数值 | scale | 合计 |
| --- | ---: | ---: | ---: |
| 一个 main KV 条目 | $512\times4/8=256$ B | $512/16=32$ B | 288 B |
| 一个 indexer K 条目 | $128\times4/8=64$ B | $128/32=4$ B | 68 B |
| 一对全局条目 | 320 B | 36 B | 356 B |

层 2、8、14 各自每两个 token 写一对，层 20 每 token 写一对。按完整压缩组计算：

$$
\left(\frac{3}{2}+1\right)\times(288+68)
= 890\;\text{B/token}.
$$

1,000,000 token 对应约 0.829 GiB 的**全局有效数据**。建议把估算表拆成三列：全局缓存、逐层窗口缓存、运行时额外分配。最后一列记压缩组尾部、分页对齐、索引临时张量、并行复制及 workspace。模型权重、Engram 表和并发请求也要计入显存预算。 [报告全局缓存对比](https://arxiv.org/html/2609.19969v1)

FP4 main KV 的收益首先体现在存储和搬运。读取后需要反量化再进 Attention，是否融合、何时解包、用什么 dtype 累加都由实际后端决定。SWA 在报告中仍采用 FP8。权重文件的 FP4 专家、indexer K 的 MXFP4 和 main KV 的 E2M1 分组是三个不同的对象。想继续做数值验证，可接 [9.2 数值表示、量化公式与张量契约](../../../chapters/part-09-quantization/02-numerical-representations-and-tensor-contracts/README.md)。

## 4. 两种 SWA 有界回放

滑窗的逐层依赖会叠加。想精确找回深层尾部 KV，上一层可能也需要更早的窗口。当系统选择只回放尾部 $W=128$ 个位置时，回放段开头少了一些原本可见的局部历史。若回放从 $s$ 开始，则该段位置 $i$ 的窗口取 $[\max(s,i-W+1),i]$。这是近似恢复，技术报告以任务评测检查它的质量影响。 [报告 §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)

| 路径 | 触发条件 | 产生的状态 |
| --- | --- | --- |
| Encoder SWA 回放 | 命中全局前缀，但缺失该边界的编码器窗口 KV | 回放命中前缀末尾来补窗口状态。已有全局 KV 保留，未命中后缀继续生成新的全局与窗口状态 |
| Decoder SWA 回放 | 提示进入解码器准备 | 把尾部编码器输出送过解码器，建立随后 Decode 需要的逐层窗口状态 |

以命中 8,192 token 的前缀、另有 256 token 新输入为例。编码器窗口状态缺失时，回放可从前缀的第 8,064 个位置开始（从 0 编号），跑完前缀的 128 个尾部位置后再处理新输入。已有前缀的全局页继续可读。新输入第一步能够使用刚重建的局部历史，同时为后续步骤增加全局条目。若请求还启用了 DSpark，运行时可能为回退预留额外槽位。DeepInfer 的 compact 示例保留 140 token，其中包含语义窗口和回退余量。 [报告 §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2) · [DeepInfer 配置说明](https://github.com/deepseek-ai/DeepInfer#feature-details-and-configuration)

报告的部署设计让全局 KV 持久化，编码器窗口 KV 用短期的主机内存池承接，解码器窗口 KV 供当前生成。报告估计同长度下全局有效字节约为 V4-Flash 的四分之一，持久化 KV 约为八分之一。前者来自全局表示缩小，后者还计入减少写入的窗口状态。压测时可分别记录纯冷请求、全局和窗口均命中、仅全局命中时的 TTFT 与回放比例。含后缀续算时，可以在同一提示上比较冷启动和不同命中边界的任务质量。 [报告 §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)

## 5. 主干之外还有哪些推理成本

| 模块 | 一次推理发生什么 | 优先检查 |
| --- | --- | --- |
| DeepSeekMoE | 每层有 1 个共享专家和 384 个可路由专家，每 token 选择 6 个路由专家 | EP 下的 dispatch / combine、专家负载长尾、Grouped GEMM 占用 |
| Engram | 在层 1 和 14 用当前 token 与前序 token 形成 n-gram，哈希取表行，再用当前隐状态控制注入量 | 这是共享的模型参数表。关注表的驻留位置、按行取数与传输重叠 |
| Single-Pass mHC | 四条残差流之间按 token 混合。读入系数提前一块生成，使残差更新和下一次子层输入的构造能在一次遍历中衔接 | 融合前后的激活流量、kernel 边界与精度误差 |
| DeepSeek-ViT | 图像变成 patch 特征，3×3 pixel-unshuffle 压低空间位置数，投影器对齐语言宽度 | 图像 patch 数、进入语言主干的视觉 token 数、视觉特征传给 Prefill 的成本 |
| DSpark | 草稿器并行产生多个位置的基础 logits，轻量 Markov head 加入位置间依赖。调度使用置信度决定 target 验证长度 | 每步验证数、接受长度、回退时的 KV 一致性、最终有效 tok/s |

深度和激活参数数目主要解释算力结构。完整部署还要容纳未激活专家和可查的 Engram 参数，或者明确它们的卸载位置及搬运代价。近百万长度下，决定给一个请求多少空间时，建议把**模型参数表、逐请求状态、临时计算区**分开记账。 [报告 §2.1、§2.4、§4.2.1](https://arxiv.org/html/2609.19969v1)

## 6. 从论文追到运行时

可以先用官方最小实现把数据流走一遍。读 `Compressor` 时找完整压缩组何时写入，读 `Indexer` 时对照索引 Q 和共享 K 的维度，最后在 `Attention` 里看窗口与稀疏索引如何合流。该实现的生成路径是普通自回归，Prefill 遍历完整层栈。报告里的尾段回放和更高效的候选打分路径要到实际引擎确认。比如公开参考实现先计算稠密索引分数，再按候选池掩码。要比较打分开销，应确认目标 kernel 实际读取和计算了多少位置。 [固定版本参考代码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/model.py)

| 从哪里读起 | 要找的证据 |
| --- | --- |
| checkpoint 配置 | `architectures` 为 `DeepseekV41ForCausalLM`。在 `text_config` 对照 `compress_ratios`、`kv_source_layer_ids`、`index_source_layer_ids`。先检查层号与来源，再看有效 KV 的 dtype |
| vLLM 的模型与回放模块 | 从 `DeepseekV41ForCausalLM` 追多模态输入和语言主干，再读 `decoder_replay_layers` 看调度批次如何准备尾段、源层缓存如何传给消费层 |
| vLLM 的部署配方 | 按版本与硬件方案核对 Attention backend、main KV dtype、indexer dtype、Engram 放置和推测验证设置。公开配方中有主 KV 使用 FP8 的配置，此时以所用配置及实际缓存布局核算字节，不套用 FP4 账本 |
| DeepInfer 的公开代码和部署问答 | 离线引擎提供回放、推测与并行路径。生产 E/P/D 另外涉及视觉服务、跨阶段 KV 交接、持久缓存与跨副本调度，使用问答区分可阅读的引擎实现和生产系统设计 |

[官方参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/df42c109f1defefcbfcedbe7d905718a12266e40/inference) · [vLLM v0.32.0 模型入口](https://docs.vllm.ai/en/v0.32.0/api/vllm/models/deepseek_v41/) · [vLLM v0.32.0 回放模块](https://docs.vllm.ai/en/v0.32.0/api/vllm/models/deepseek_v41/decoder_replay_layers/) · [vLLM 部署配方](https://github.com/vllm-project/vllm/blob/main/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml) · [DeepInfer 部署问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)

如果把这个模型带入 [Part 13 分离部署](../../../chapters/part-13-disaggregation/README.md)，先分别测视觉编码、因果编码器主体、解码器尾段准备和持续 Decode。P→D 交接的字节数应以目标端已有的状态、待传的全局页、窗口状态和协议开销来量。比如目标端已持有全局前缀时，可比较「补传局部状态」和「在接收端回放」的尾延迟与质量。前两项先用离线实验厘清计量口径，再去做带并发、拓扑和缓存命中率的端到端测试。

本节验收范围是 CPU 上的层组、字节与打分规模复算。A100 和沐曦 C500 上的整模运行、具体 kernel 和服务性能需要按各自软硬件版本另行采集。 [CPU 实验与练习](lab.md)
