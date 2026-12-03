# 10.4 EAGLE 与 EAGLE3

[本篇目录](../README.md) · [上一节 10.3](../03-separate-draft-models/README.md) · [下一节 10.5](../05-mtp-and-native-multi-token-prediction/README.md)

10.3 的独立草稿模型凭 token 历史重新计算自己的表示。EAGLE 的出发点是复用目标模型已经算出的特征，再用一个轻量 drafter 往前猜。EAGLE3 改了草稿网络的训练目标和输入，让它学会在后几步用自己的中间输出继续预测。本节先对齐 token 和特征的下标，再用一棵五节点树说明为什么同一轮可以验证多条路径，以及为什么实验里看到 `K=4` 还不能据此画出树。

| 读者要做的事 | 入口 |
| --- | --- |
| 手算一步错位、融合投影和树验证 | 本页 · [练习与答案](exercises.md) |
| 复算链与树的 Greedy，对照错误的普通因果掩码 | [CPU 实验](lab.md) · [结果](results/README.md) |
| 核对特征采集、草稿权重加载与验证调用 | [固定 vLLM 源码](source-walk.md) |
| 检查 checkpoint 配套并记录单卡对照 | [单卡实验](gpu-lab.md) |

## 1. EAGLE 为什么把 token 向前错一位

将目标模型已经处理 `t₁…tᵢ` 时、紧邻 LM head 前的位置特征记作 $h_i$。由 $h_i$ 得到的 logits 对应下一个 token $t_{i+1}$。目标采样还没发生时，即使已知 $h_i$，$t_{i+1}$ 仍可能有多个候选，写入其中任意一个都会改变新位置上的 $h_{i+1}$。例如同一个前缀接上「是」和接上「否」，随后特征取决于具体选中的 token。论文所称的 second-to-top-layer feature 在这里指 LM head 之前的表示。工程中要看模型的归一化和采集点，不能按名称猜 Transformer 层号。 [EAGLE 论文 §3](https://arxiv.org/html/2401.15077#S3)

草稿的条件中加入**这条路径已经选中的** $t_{i+1}$，通过 embedding $e(t_{i+1})$ 区分不同分支。省略历史中的其他位置，下式给出单位置的对齐：

$$
(h_i,e(t_{i+1}))\ \longrightarrow\ \hat h_{i+1}\
\xrightarrow{\mathrm{LM\ head}}\ q(t_{i+2}).
$$

| 已有数据 | 当前草稿步 | 输出对应的位置 |
| --- | --- | --- |
| 目标处理完前缀，到 $h_i$，下一 token 已选定为 $t_{i+1}$ | 拼接 $h_i$ 与 $e(t_{i+1})$，轻量模块预测 $\hat h_{i+1}$ | 用 $\hat h_{i+1}$ 预测 $t_{i+2}$ |
| 下一步选定候选 $t_{i+2}$ | 用 $\hat h_{i+1}$ 与 $e(t_{i+2})$ 再走一步 | 用 $\hat h_{i+2}$ 预测 $t_{i+3}$ |

原版 drafter 把特征回归和 token 分布的分类损失一起训练。论文使用 Smooth L1 约束 $\hat h_{i+1}$ 靠近目标的 $h_{i+1}$，并用 LM head 上的分类损失约束 $q$。即使词表相同，也不能拿另一个目标模型的特征直接替换。不同模型的特征坐标、归一化和层位置都可能不同。 [EAGLE 论文 §3.1–3.2](https://arxiv.org/html/2401.15077#S3.SS1)

## 2. EAGLE3 怎样在训练中模拟草稿滚动

**特征来源。** 设训练选定三个 target 采集点，同一 token 有低、中、高层三个特征 $h_i^{(l)},h_i^{(m)},h_i^{(h)}$。对于每层宽度为 $D$ 的例子，拼接得到 $3D$ 维，线性投影得到 drafter 需要的融合特征 $g_i$。具体层号、顺序、宽度由 checkpoint 和运行时共同决定。改变采集顺序有时仍能载入权重，但会让投影读错各段。 [EAGLE-3 论文 §3.1](https://arxiv.org/html/2503.01840v2#S3.SS1)

**草稿目标。** 令 drafter 的输出为 $a_{i+1}$。训练用 token 预测损失更新 drafter，解除它必须回归到 $h_{i+1}$ 的约束。$a_{i+1}$ 仍然是一个特征向量，用于产生候选 token，也可以作为后一步输入。这里的「直接预测 token」说的是优化目标。

**训练时展开。** 第一步从真实 $g_i$ 和移位后的 token embedding 开始。后续几步模拟推理时尚未拥有的 target 特征，用 drafter 自己得到的 $a_{i+1}$ 接续训练，并保留各位置正确的因果依赖。这就是论文的 training-time test。它减少训练输入与多步推测输入之间的差异。推理时仍需由 target 验证实际候选。 [EAGLE-3 论文 §3.2](https://arxiv.org/html/2503.01840v2#S3.SS2)

![EAGLE 用目标末端特征与移位 token 预测后续特征。EAGLE3 融合三个目标采集点，草稿向量回馈自身做多步 token 预测。](assets/feature-drafting.svg)

EAGLE-2 改的是**给哪些候选扩分支**。它用随上下文变化的草稿置信度选择扩展路径。EAGLE3 改的是**草稿模型怎样学、从目标读取哪些输入**，可以与相应树策略组合。本节固定的 vLLM v0.34.0 为每个请求生成一条自回归候选链，`num_speculative_tokens` 控制链的长度上限。下面的树用于理解论文的验证方式。 [EAGLE-2 论文](https://aclanthology.org/2024.emnlp-main.422/) · [vLLM 运行时源码](source-walk.md)

## 3. 树验证怎样得到正确的条件分布

设 `H` 是已提交的前缀，长度为 $L$。树有两条首层候选 `A`、`B`，`A` 下有 `C`、`D`，`B` 下有 `E`。把候选按 `A B C D E` 打包。每个查询可以看到共享的 `H`、自己的祖先和自己。位置号按深度计算，以 0 为起点时，同一深度的 `A`、`B` 都在 $L$，其子节点在 $L+1$。批内索引按实际打包位置另算。

![五节点树与候选块 Attention 掩码。E 的可见候选为 B 和 E。目标接受 B、E，再从 E 的输出行得到 F。](assets/tree-verification.svg)

例如 `E` 的查询看到 `H B E`，因此它输出的 logits 对应 $p(\cdot\mid H,B,E)$。把候选序列直接用于普通 causal mask 时，`E` 还会看到 `A C D`，并取得与路径深度不符的位置号。

从根向下做 Greedy 验证。假设前三个目标选择分别来自 $p(\cdot\mid H)$、$p(\cdot\mid H,B)$、$p(\cdot\mid H,B,E)$，得到 `B E F`。`B`、`E` 都在树里，先提交它们。在叶节点获得 `F`，预算允许时作为 bonus 提交。接受数是 2，提交数是 3。未选分支的特征和 KV 不能进入下一轮的有效前缀。`F` 也只有在被目标前向处理后才有对应的目标 KV。

CPU 实验从 `A→C` 这条链出发，对比同一目标在第一次验证时如何推进。链首失败后只提交目标纠正的 `B`。树多评分了三个位置，能够继续走到 `E`。用这组数据可以手算候选覆盖率带来的收益和工作量，还需要用 GPU 墙钟和显存决定是否加速。随机采样的树验收还需要同一父节点下的提议分布、试验顺序和拒绝后的分布调整，详见论文的多轮采样。CPU 练习采用 Greedy。 [可复算实验](lab.md) · [EAGLE 附录 A.2](https://arxiv.org/html/2401.15077#A1.SS2)

## 4. Checkpoint 配对要逐层核对

| 检查项 | 该留下的证据 |
| --- | --- |
| target 家族与变体 | draft 模型卡声明的 base，实际 target ID 和 revision，Base 或 Instruct 对得上 |
| hidden state 契约 | target architecture、层数、采集点顺序、采集前后的 residual/normalization、投影输入宽度 |
| token 与输出契约 | target tokenizer 与特殊 ID。若 draft 采用较小词表，核对 draft ID 映射到 target ID 的权重或缓冲 |
| 执行路径 | vLLM 版本、实际 proposer、Attention backend、采样方式、K、target 和 draft TP |
| 结果与成本 | 先核对同一输入 ID 的 Greedy 输出，再记录逐位置接受数、每轮有效推进、显存与耗时 |

模型名字包含相同的「8B」只能粗略描述参数规模。有些错误会在加载时表现为维度不符，有些会让显存正常分配、输出正常返回，接受率却很低。遇到后者，先检查配对与 tap，再比较不同输入和 K。如果第一个位置接受不错、后面迅速下滑，定位的问题更具体：第二步开始是用什么向量和 token 继续预测？ [单卡配置和验收步骤](gpu-lab.md) · [vLLM 源码导读](source-walk.md)

## 5. 什么时候值得选 EAGLE3

独立 draft 的选择余地取决于词表和验证路径。EAGLE3 节省草稿重复计算的机会来自 target 特征复用，同时需要实际支持的采集点和配套 drafter。比较时固定 target、请求、后端和停止设定，分阶段测 target 验证、草稿、状态更新和排队。低并发下草稿每轮能多推进两个 token 可能降低 TPOT。高并发下，多拿几个验证位置会增加算子工作量、改变批形与可用 KV 容量，端到端结果需要另测。 [10.3 K 的成本折中](../03-separate-draft-models/README.md) · [10.9 接受率与真实收益](../09-acceptance-rates-and-actual-gains/README.md)

本节提供 CPU 树验收、固定 vLLM 源码追踪和单卡复现步骤。A100 和 C500 的实机结果待补。下一节会检查模型原生 MTP 的权重、状态以及与 target block 的关系。 [10.5 MTP](../05-mtp-and-native-multi-token-prediction/README.md)
