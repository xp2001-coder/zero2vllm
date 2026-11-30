# DeepSeek-V4.1-Flash 的残差、记忆、视觉与生成

[架构总览](README.md) · [Prefill 与 Decode 源码解读](runtime.md) · [计算练习与答案](components-lab.md)

一条图文请求首次进入语言主干之前，图像已经过一遍视觉编码。进入主干后，每层要读写多条残差流，两个指定层还会按 token 组合查记忆表。开始生成后，DSpark 可以一次提议多个后续位置，再由目标模型验证。这四块分别影响不同的成本，单看上一课的全局 KV 容量无法判断它们。

| 模块 | 看哪一条数据路径 | 先记录的量 |
| --- | --- | --- |
| Single-Pass mHC | 四条残差流 → 一条子层输入 → 写回多流 | 每个边界读写的激活元素数 |
| Engram | token ID → 哈希地址 → 表行 → 门控注入 | 表的常驻空间、每次查表载荷、等待时间 |
| DeepSeek-ViT 与多模态 MoE | 图像 patch → 视觉向量 → 语言序列 → 专家 | 视觉位置数、各模态的专家分布 |
| DSpark | 草稿位置 → 验证行 → 接受前缀 → 状态提交 | 提议数、验证数、接受数和实际输出数 |

模型配置仍以初版 `deepseek-ai/DeepSeek-V4.1-Flash` 为准。实现处分别标出参考代码或引擎版本。本节中的手算是教学输入，实际设备的有效带宽、尾延迟和生成质量需要采集。 [DeepSeek 技术报告](https://arxiv.org/html/2609.19969v1) · [固定版本模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/config.json)

## 1. Single-Pass mHC 减少哪一次残差读取

先只看一个 token。普通残差连接保留一个 $d$ 维向量，加上子层输出后交给下一子层。mHC 同时维护 $n$ 条 $d$ 维残差流，把一个 token 的状态记为 $X_\ell\in\mathbb{R}^{n\times d}$。本模型 $n=4$、$d=5120$。每个 Attention 或 MoE 子层仍接收一个 $d$ 维输入。三种系数决定怎样读取与写回：

| 系数 | 形状 | 在做什么 |
| --- | --- | --- |
| $A$ | $1\times n$ | 对四条流加权，混成一个子层输入 |
| $B$ | $n\times n$ | 在残差旁路上混合原有流 |
| $C$ | $n\times1$ | 把子层输出按不同系数加回各条流 |

$B$ 经过 Sinkhorn-Knopp 归一化逼近双随机矩阵，即行和与列和接近 1。它约束的是残差流之间的混合。训练得到的系数会随位置的隐状态变化。这里讨论的块编号沿网络深度递增，和生成时的 token 位置编号是两个坐标。 [mHC 原论文](https://arxiv.org/abs/2512.24880) · [V4.1 技术报告 §2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)

令 $\mathcal F_\ell$ 表示要执行的子层。原始路径先从 $X_\ell$ 预测 $A_\ell,B_\ell,C_\ell$，再用 $A_\ell X_\ell$ 作为子层输入。问题出在 $A_\ell$ 依赖整份状态的归约。处理第一块 hidden tile 时，手里已经有这块残差，但还拿不到最终的 $A_\ell$。等最后一块完成再做输入混合，就要再遍历残差。

V4.1 将**读系数**提前一块。当前子层用已有的 $A_{\ell-1}$ 读当前的 $X_\ell$，同时累计下一块使用的 $A_\ell$ 所需统计量。本块生成的 $B_\ell,C_\ell$ 仍用于本块的残差更新：

$$
X_{\ell+1}=B_\ell X_\ell+C_\ell\,\mathcal F_\ell(A_{\ell-1}X_\ell).
$$

```mermaid
flowchart LR
    A["上一块已给出的读系数"] --> M["混合当前 tile"]
    X["当前四条残差流"] --> M
    X --> S["累计系数所需统计量"]
    M --> F["交给当前子层"]
    S --> N["归约后得到新读系数 · 供下一块"]
    classDef state fill:#eaf3ff,stroke:#438bd1,color:#17314b;
    classDef work fill:#fff1e2,stroke:#d99140,color:#563715;
    classDef result fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    class A,X state;
    class M,S work;
    class F,N result;
```

报告把残差更新、输入混合和系数预测组织到 Mega-mHC kernel 中，还融合输入 pre-norm 与 FP8 转换。按报告对**相邻两块之间的残差变换**的激活读写计数，原多 kernel 路径约为 $(4n+4)d$，保留原读系数依赖的两趟融合约为 $(3n+2)d$，Single-Pass 路径约为 $(2n+2)d$。代入四条流，依次是 $20d$、$14d$、$10d$。做对照时，先数同一边界的读写，再测整层的 kernel 和时延。Attention、专家 GEMM 和跨设备通信有各自的开销。 [V4.1 技术报告 §2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)

这一变化涉及计算图，因为使用的 $A$ 来自更早一个子层。参考代码中的 `Block.forward` 很适合验证这一点：Attention 拿到上一层 FFN 输出的 `pre_mix`，同层 MoE 再使用 Attention 生成的 `attn_pre`，而 `ffn_pre` 会交给下一层。传递发生在同一 token 的网络深度方向。报告的训练采用这种系数依赖，同时仍保留多 kernel 实现。读代码时分别追「哪个子层的系数参与前向」和「运行时融合了几次遍历」。 [固定版本模型源码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/model.py)

## 2. Engram 如何从 token 找到记忆，再把它加到隐状态

把连续四个 token ID 简写成 `[17, 42, 9, 61]`。在最后一个位置，2、3、4 阶的后缀分别是 `[9,61]`、`[42,9,61]` 和 `[17,42,9,61]`。这三组 ID 提供地址输入。实际实现会先做 tokenizer compression，把规范化后落到同类的某些 token ID 映射到相同编号，序列仍保留原来的位置数。随后每阶用 8 个哈希头查询相应的表行。哈希可能碰撞，所以多个头提供不同的查表结果。 [Engram 原论文](https://arxiv.org/abs/2601.07372) · [V4.1 技术报告 §2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)

```mermaid
flowchart LR
    I["当前及前序 token ID"] --> H["构造 2 / 3 / 4 阶后缀并寻址"]
    H --> T["每阶取 8 行 · 拼成记忆向量"]
    T --> K["投影出门控使用的向量"]
    T --> V["投影出要注入的值"]
    X["本层当前隐状态"] --> G["计算门控强度"]
    K --> G
    G --> Y["按门控加入残差流"]
    V --> Y
    classDef keys fill:#eaf3ff,stroke:#438bd1,color:#17314b;
    classDef data fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    classDef apply fill:#fff1e2,stroke:#d99140,color:#563715;
    class I,H,X keys;
    class T,K,V data;
    class G,Y apply;
```

对一个普通文本位置，每模块逻辑上读取 $3\times8=24$ 行。每阶共 2,048 个嵌入元素，每行 256 个，三阶拼接得到 6,144 个元素。记忆向量经过投影后，一支与当前隐状态计算门控，另一支提供可注入的值。查到相同行的两个位置，仍可能因隐状态不同而得到不同的门控强度。四条残差流共用查表结果与 value 投影，按各自状态决定注入量。V4.1 省去了原始 Engram 的短因果卷积。参考实现还会屏蔽图像区段的门控，并阻断 n-gram 跨这个区段回看。 [寻址与掩码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/engram.py) · [投影与门控](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/model.py)

容量和读取量要分开记。报告中的 196B 参数是两个 Engram 模块的权重规模，位于语言层 1、14。它在多个请求之间共享使用。逐请求的历史则仍存放在 Attention KV 中。按 FP8 的数值部分估算，一次位置查一个模块是 6,144 B 的逻辑表行载荷，实际设备会受到 scale、行对齐、去重、传输粒度和并行分片影响。第一层 Engram 较早用到，决定了预取可覆盖的时间较短。 [报告 §2.4.2 与 §3.1.3](https://arxiv.org/html/2609.19969v1)

Prefill 的 token ID 已知，可以批量算地址。Decode 的新 token 确定后，使用它与之前至多三个 token 算本轮地址。**寻址可以先做，注入要等该层的隐状态**，因此有把取数与前面层的计算重叠的机会。DeepSeek 公开部署说明描述了主机内存分片与后台 RDMA。vLLM 的 CPU offload 文档给的是 pinned host memory 和 UVA 的访问路径。vLLM 的 Engram 表也可跨 DP 副本分片，用每步交换地址与结果来减少表的副本。做系统分析时记录表的放置、有效读取量、通信量和未能重叠的等待时间。 [DeepInfer 部署问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) · [vLLM v0.34.0 Engram](https://docs.vllm.ai/en/v0.34.0/features/engram/)

训练时，访问过的表行收到梯度，门控与投影也一起训练。V4.1 在报告中采用动量更新并对嵌入更新做 Sinkhorn 平衡。这里的归一化作用在训练时的参数更新上。第 1 节 mHC 的 Sinkhorn-Knopp 则约束前向混合矩阵，两者应沿各自的张量继续读。 [训练优化与 Engram 基础设施](https://arxiv.org/html/2609.19969v1)

## 3. 一张图在语言主干里占多少位置

DeepSeek-ViT 先将图像分成 patch，用线性投影生成 patch 特征，再在二维网格上建模。2D-RoPE 需要同时区分横纵坐标。图像编码后的网格还要过 $3\times3$ pixel-unshuffle 和两层 MLP 投影，最后把视觉向量安放到语言输入的图像位置。 [V4.1 技术报告 §2.1.1、§4.2.1](https://arxiv.org/html/2609.19969v1)

假设预处理后得到 $12\times9$ 的 patch 网格，ViT 输出每格 1,024 维。重排把每个 $3\times3$ 邻域的九个向量拼到通道上，网格变成 $4\times3$，每格有 9,216 维。位置数从 108 降到 12。两层 MLP 再把每格映射到语言的 5,120 维。重排前后元素总数相等：

$$
12\times 9\times 1024 = 4\times 3\times 9216.
$$

部署时至少记录两个长度：**ViT 处理的 patch 数**和**填入语言主干的视觉位置数**。重排后的实际网格也受补齐影响。固定版本参考实现的 `Aligner.forward` 先把高宽补到 3 的倍数，再按步幅 3 取块。比如 $5\times7$ 的网格会补成 $6\times9$，最后得到 $2\times3$ 个位置。图像边界、行分隔等格式位置也要按实际处理器输出计入 prompt。重排发生在 ViT 主体之后，分析 ViT 时用原 patch 网格，分析语言侧 KV 时用模板处理后的完整序列。 [固定版本视觉参考代码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/vision.py) · [图像嵌入合并](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/model.py)

### 专家选择为何区分图像与文本

本模型每个前馈层有 1 个共享专家和 384 个路由专家，每个 token 选 6 个路由专家。训练为图像和文本分别维护专家校正 bias。路由时先用相应模态的 bias 修正排序，选定专家后，再以原有路由分数计算混合权重。比如两个专家的原分数为 0.50、0.48，假设图像对应的 bias 为 −0.04、+0.02，修正后的排序分数为 0.46、0.50。若这个玩具例子只取一个专家，第二个专家会入选，后续权重的输入仍是它的原分数 0.48。真实模型还按配置处理所选专家的归一化与缩放。 [V4.1 技术报告 §2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)

统计时可以按图像与文本分别画每个专家收到的 token 数。两类输入的峰值若落在不同专家上，总和可能看起来很均匀。训练中的模态 bias 决定模型如何选专家，部署中的 EPLB 则在既定路由下调整物理专家副本与放置。后者要看最忙 rank、专家矩阵批量和通信量。 [DeepInfer 的专家并行负载均衡](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md#expert-parallel-load-balancing)

### 接到 E/P/D 分离部署

这里第一个 E 是视觉编码服务。它的输出经过投影和封装后进入 P，P 构造语言状态并与 D 交接。语言主干里的因果编码器属于 CED，参与文本 Prefill，也参与常规 Decode。对图文请求，应分开测视觉编码排队、视觉特征交接、语言 Prefill、KV 交接和生成。

DeepSeek 部署问答的一个公开案例是 Prefill 使用 EP2–8，而 Decode 使用 EP64–128。前者通常已有较多 prompt token，可在满足显存的较小组内组织计算。后者通过较大的高速互联域分散专家权重和每步访存，并结合 EPLB 处理负载。这里的数字是**一个并行组里的 EP 宽度**。用它规划部署时，还要按业务的图文比例、输入输出长度、缓存命中率和目标 TTFT / TPOT 去测每种实例的容量，再求要配多少实例。 [DeepInfer 部署问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md#inference-system-overview) · [Part 13 分离部署](../../../chapters/part-13-disaggregation/README.md)

## 4. DSpark 从「提议五个」到「验证几个」

V4.1 的 DSpark 草稿器用三个带 128 位置窗口的 Transformer 块，一趟算出五个草稿位置的基础 logits。随后轻量 Markov head 让某个位置的提议依赖前一个草稿 token。大块计算可以并行，轻量头仍保留短程的生成依赖。相较于 V3 在主干预训练时联合训练 MTP，V4.1 在主干预训练之后加入 DSpark，先冻结主干训练草稿器，后训练时继续更新草稿器并隔离其目标传回主干的梯度。 [V4.1 技术报告 §2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3) · [DSpark 论文](https://arxiv.org/abs/2607.05147)

### 为什么高置信的第二个位置也可能等不到提交

把 $p_i$ 定义为「前 $i-1$ 个草稿已接受时，第 $i$ 个也接受」的预测概率。要提交第 $i$ 个草稿，前面的也得连续通过，因此预计前缀存活概率是 $s_i=\prod_{j=1}^{i}p_j$。验证 $k$ 个草稿时，预期接受个数是 $\sum_{i=1}^{k}s_i$。这来自前缀长度的尾和公式，每到一个位置都问一次「至少接受到这里的概率有多大」。目标模型负责实际验收，置信度负责安排验证预算。

比如 A 的前两项条件概率是 0.9、0.8，B 是 0.45、0.9。第二项的存活概率分别是 0.72、0.405。如果只比较草稿的预期收益、且每个验证位置成本相同，一个 3 位置预算会倾向验证 A 的两项与 B 的第一项。实际引擎还要考虑 target 在不同批形状的运行成本，以及保留常规生成所需的行。宽松与拥塞时可以有不同的验证长度。 [DSpark 论文](https://arxiv.org/abs/2607.05147) · [vLLM 自适应验证说明](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/)

### 序列状态怎样向前推进

例如草稿提议 5 个位置，调度只送 3 个给 target 验证。若第 1、2 个接受而第 3 个拒绝，**可提交的草稿前缀只有前 2 个**。第 3 个位置可按目标采样规则产生替代 token，何时写入它的 KV 要看实际 forward 消费到了哪个输入位置。target 在验证时临时计算过的被拒位置，不能留在下一轮的可见历史里。工程上可对照验证前后序列的有效长度、窗口和压缩组尾部状态。看日志时分别记：

| 计数 | 本例 | 对性能的意义 |
| --- | ---: | --- |
| draft 提议位置 | 5 | 草稿端生成的长度 |
| 送验草稿位置 | 3 | target 为草稿分配的验证量，完整输入还可能包含其他必要位置 |
| 接受的草稿前缀 | 2 | 当前轮可沿用的连续草稿 |
| 用户最终新增输出 | 按实际采样与终止规则计 | 计算有效 tok/s 的分子 |

在 vLLM v0.34.0 的 `DSparkDeepseekV4ForCausalLM` 中，可以检查基础 logits、`compute_confidence` 和负责编排草稿采样的代码。草稿相关权重仍使用 `mtp.*` 命名，核对训练方式和算法应看实际类及其调用路径。 [vLLM v0.34.0 DeepSeek V4.1 模型实现](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/deepseek_v41/) · [课程推测解码目录](../../../chapters/part-10-speculation/README.md)

如果要改验证调度策略，还要读论文关于采样正确性的约束。决定是否验证某个位置时，用到的信息会改变这一步的采样条件。论文的精确分析要求在决策时避免利用该位置尚待采样的候选及后续信息。上面的概率手算用于估计收益。是否保持目标模型的采样分布，要结合具体候选生成、截断时机和验收规则验证。 [DSpark 论文 §3.2.2 与附录 A](https://arxiv.org/html/2607.05147v1)

## 5. 把四块放回同一份测量记录

| 对照 | 固定条件 | 用来回答的问题 |
| --- | --- | --- |
| mHC 多次遍历与融合路径 | 相同状态形状、精度及系数依赖 | 残差边界省了多少激活流量，是否减少整层耗时 |
| Engram 设备常驻与允许的主机访问路径 | 相同 checkpoint、token ID 和并行分片记录 | 实际节省多少设备空间，查表等待是否被重叠 |
| 文本与图文请求 | 分别记录原始图像尺寸、预处理 patch 数和语言侧长度 | TTFT 变化来自视觉阶段、语言计算还是专家队列 |
| 普通生成、固定草稿长度与按置信度验证 | 相同工作负载及输出质量目标，分别扫并发 | 验证位置和接受位置怎样变化，最终 tok/s 与尾延迟是否改善 |

读完可以先做四组手算。下一轮读 profiler 时，能对应上每个量来自哪个模块，也能判断哪一步值得单独拆出来测。 [计算练习与答案](components-lab.md)
