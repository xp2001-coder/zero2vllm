# 9.5 Activation Quantization 与混合精度策略

[本篇目录](../README.md) · [上一节 9.4](../04-quantization-algorithms-and-error-control/README.md) · [实验手册](lab.md) · [练习与答案](exercises.md) · [下一节 9.6](../06-quantization-frameworks-and-export/README.md)

同一个 Linear，把权重做成 INT8 之后，还可以把输入激活也转成 INT8。但激活每步变化。校准时看到的范围会在真实请求中变大，同一个 token 的单个大值也会压低其他通道的分辨率。本节先固定一份 INT8 权重，只换激活 scale，逐项看误差来自哪里。再用三层小网络决定在预算内哪些层值得留高精度。

前置是 [9.2 分组与张量契约](../02-numerical-representations-and-tensor-contracts/README.md)、[9.3 校准与误差](../03-calibration-observers-and-error-measurement/README.md) 和 [9.4 等价变换与误差控制](../04-quantization-algorithms-and-error-control/README.md)。实验使用 CPU 和固定矩阵。Qwen3-8B、A100 与沐曦 C500 的真实模型与性能实验需分别采集。

## 1. 先拆开三种精度选择

令 $Y=XW$，其中 $X$ 为 $[M,K]$、$W$ 为 $[K,N]$、$Y$ 为 $[M,N]$。$M$ 是这一批参加 Linear 的 token 行数，$K$ 是归约维度，$N$ 是输出通道数。PyTorch 的 `nn.Linear.weight` 以 $[N,K]$ 存储，读代码要先确认是否转置。

| 决策 | 量化对象 | scale 来自什么 | 运行时要关注什么 |
| --- | --- | --- | --- |
| W4A16 / W8A16 | Linear 权重 | 离线算法或校准估计 | 权重解包、反量化与实际浮点乘法 |
| INT8 W8A8 | 权重和送进该 Linear 的激活 | W 离线，A 可以离线固定或前向时计算 | 激活读写、scale 应用、整数或后端实际累加方式 |
| KV Cache 量化 | Attention 将来要重读的 K/V 状态 | 由模型与缓存格式定义 | KV 写入、缓存读取、长上下文误差 |
| 混合精度 | 不同层、通道、专家可选不同格式 | 由约束、敏感度和后端能力共同决定 | 多种格式怎样加载、调度和验证 |

```mermaid
flowchart LR
    W["离线权重"] --> L["本轮 Linear"]
    A["本轮输入激活"] --> L
    L --> H["注意力投影产生的 K/V"]
    H --> C["追加到 KV Cache"]
    C --> R["后续轮读取历史 K/V"]
    classDef weight fill:#ecf5ff,stroke:#4283b1,color:#14314a;
    classDef act fill:#fff2de,stroke:#cc913d,color:#563715;
    classDef cache fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    class W weight;
    class A,L act;
    class H,C,R cache;
```

同一模型可以用 W4A16 Linear、BF16 的残差流和另一种 KV dtype。即便都写作「8 位」，INT8 与 FP8 的编码、scale 和后端路径仍要分别记录。以一个 Linear 为例，A8 量化经常只作用在输入到 GEMM 的边界，GEMM 的输出还可以是 BF16 或 FP16。

## 2. 静态与动态意味着 scale 何时确定

先约定本实验的对称 INT8：$q\in[-127,127]$、$z=0$、舍入到最近且平局取偶。对一组值 $x$，若选择的绝对阈值是 $a$，则 $s=a/127$。全零组采用 $s=1$，所有 code 为 0。

$$
q=\operatorname{clip}(\operatorname{round}(x/s),-127,127),
\qquad \hat x=sq.
$$

### 2.1 用同一列小数观察范围漂移

假设校准集的最大绝对值为 1，静态 per-tensor 方案固定 $s=1/127$。线上来两行，分别是 `[0.04, 1]` 和 `[0.04, 16]`。

| token 行 | 静态 per-tensor 的 code / 近似输出 | 动态 per-token 的 code / 近似输出 |
| --- | --- | --- |
| `[0.04, 1]` | `[5,127]` → `[0.03937, 1]` | 本行 scale 仍是 $1/127$，同左 |
| `[0.04, 16]` | `[5,127]` → `[0.03937, 1]` | scale 为 $16/127$，`[0,127]` → `[0,16]` |

静态的第二行遇到**范围外输入**，16 被压到 1。动态把 16 放回可表示范围，但量化步长变成约 0.126，0.04 小于半步，被舍入成 0。两种情况都出现 code 127。数极端 code 的比例时，应同时看实际输入超出阈值的数量。动态 absmax 的最大值通常就落在端点。

```mermaid
flowchart TB
    C["校准 token · 汇总范围"] --> S["保存静态 scale"]
    X["运行时激活"] --> A["本次归约绝对最大值"]
    A --> D["生成动态 scale"]
    S --> Q1["用固定阈值编码当前激活"]
    X --> Q1
    D --> Q2["用本次阈值编码当前激活"]
    X --> Q2
    classDef offline fill:#ecf5ff,stroke:#4283b1,color:#14314a;
    classDef live fill:#fff2de,stroke:#cc913d,color:#563715;
    classDef q fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    class C,S offline;
    class X,A,D live;
    class Q1,Q2 q;
```

静态方案省去了线上测范围的归约。选择它时，应保存校准与评估的域、tokenizer、clip 规则和分布外样本。动态 per-token 每行单独归约，其他行的大值不会共享这个 scale。动态 A 的 scale 本身由线上输入产生，模型生产仍可能为权重、SmoothQuant 的变换或层策略使用校准数据。静态/动态说的是时机，per-tensor/per-token/per-block 说的是作用范围。 [LLM Compressor v0.15.0 的格式说明](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/guides/compression_schemes/#int8_w8a8)

### 2.2 激活再按 K 切块会发生什么

令一个 token 为 `[0.04, -0.04, 16, -1]`。整行共用 $16/127$ 时，前两项都近似为 0。沿 $K$ 每 2 项用一个独立 scale，第一组用 $0.04/127$，可表示两个小值。第二组仍用 $16/127$。小组抑制了大值作用的范围，同时要多保存和读取 scale。最后一组不足 $G$ 项时，先说明 observer 查的是有效值还是填充值。如果将这种算法搬到 GPU，还要核对 kernel 的 tile、尾组和 scale 排布。

| 本节方案 | 激活 scale 的逻辑形状 | 权重 scale 的逻辑形状 |
| --- | --- | --- |
| 静态 per-tensor A8 | 一个标量 | $[N]$，固定 per-output W8 |
| 动态 per-token A8 | $[M]$ | 同一份 $[N]$ |
| 动态 token 内 K 分块 A8 | $[M,\lceil K/G\rceil]$ | 同一份 $[N]$ |

这张表的分块策略是教学契约。厂商实现也可能跨多行与多列成块，或者把 scale 打包成特殊布局。比较时要写清分块轴和 scale 的逻辑形状。 [DeepGEMM 的 scale 布局说明](https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md)

## 3. 动手写量化 Linear：整数乘加和反量化顺序

当激活每行一个 scale、权重每输出通道一个 scale，两个因子在整个 $K$ 的归约中都不变。可以先算整数点积 $C$，再在 epilogue，也就是累加完成后的输出处理阶段，乘上对应的 scale。

$$
C_{mn}=\sum_k q^X_{mk}q^W_{kn},\qquad
\hat Y_{mn}=s^X_m C_{mn}s^W_n.
$$

例如某行 code 是 `[3,-2,1]`，两个输出通道的权重 code 分别是 `[2,1,-4]` 和 `[1,-3,2]`。整数点积为 0 和 11。取激活 scale 0.5，权重 scale 分别为 0.125、0.25，得到输出 0 与 1.375。可以同时用逐元素 Q/DQ 后的浮点点积核对数值。整数累加要留出宽度，GPU 的 INT8 MMA 可使用 INT32 累加。上界可用 $K\times127^2$ 粗估，仍要按实现验证累加和拆分。 [NVIDIA Ampere Tensor Core 指令说明](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#improved-tensor-core-operations)

如果 K 的不同组使用不同的激活 scale，应先得到每组整数和 $C_{mgn}$：

$$
C_{mgn}=\sum_{k\in g}q^X_{mk}q^W_{kn},\qquad
\hat Y_{mn}=\sum_g s^X_{mg}s^W_n C_{mgn}.
$$

若 W 也按 K 分组，则 $s^W_n$ 换成与同一组对齐的 $s^W_{gn}$。例如两个整数部分和是 8、−2，对应 scale 乘积是 0.25、1，则浮点结果是 $8\times0.25-2\times1=0$。先把 8 和 −2 加成 6 再取第一组 scale 会得到 1.5。非对称量化还要扣除 zero-point 项，详细推导见 [9.1](../01-quantization-system-overview/README.md)。

写算子时，把「找 amax」「量化写回」「乘加」「scale 与输出 cast」分别测一次。激活量化若先写一整份中间张量，后面 GEMM 还需再读一次。可以尝试与 Norm、激活函数或 GEMM 的输入路径融合。较小的 $M$ 上，各次 launch 和读写占比可能较高。较大的 $M$ 有机会摊销这些成本。具体取舍在 9.10 用形状扫描验证。

## 4. 异常值出现时，先问它在哪个维度

| 现象 | 先做的检查 | 可以比较的策略 |
| --- | --- | --- |
| 线上某批 token 整行幅值普遍偏大 | 评估与校准的 amax 分布、超范围比例 | 动态 scale、重新校准、固定阈值搜索 |
| 很多 token 都在少数输入通道有大幅值 | 每个 K 通道的分位数和最大值、对输出的贡献 | SmoothQuant、旋转、异常通道拆分 |
| 单行局部峰值压小相邻通道 | 小幅值消失的比例、分块后的输出误差 | K 分块、按通道处理 |

对于稳定的大幅输入通道，取正对角矩阵 $D=\operatorname{diag}(d_1,\dots,d_K)$。把 $X$ 的第 $j$ 列除以 $d_j$，同时把 $W$ 的第 $j$ 行乘以 $d_j$。浮点路径中

$$
XW=(XD^{-1})(DW).
$$

例如 $X=[16,0.04]$、$W=[0.1,1]^T$，取 $D=\operatorname{diag}(8,1)$，重写成 $[2,0.04]\cdot[0.8,1]^T$。输出仍为 1.64，激活幅值差缩小，同时第一个权重放大。SmoothQuant 根据校准时的激活通道范围和对应权重范围选 $d_j$，把一部分量化难度转移到权重。计算零通道的 scale 时要定义下界或跳过规则。尝试折叠到前一个 Norm 时，还要核对残差和共享输入的其他消费者。 [SmoothQuant 论文 §4](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf)

```mermaid
flowchart LR
    X["激活 · 沿 K 识别高幅值通道"] --> Q["同通道除以 d"]
    W["权重 · 查对应归约位置"] --> P["同通道乘以 d"]
    Q --> Y["浮点乘积保留"]
    P --> Y
    Q --> A["重新量化激活"]
    P --> B["重新量化权重"]
    A --> T["一起看 Linear 输出误差"]
    B --> T
    classDef data fill:#ecf5ff,stroke:#4283b1,color:#14314a;
    classDef math fill:#fff2de,stroke:#cc913d,color:#563715;
    classDef eval fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    class X,W data;
    class Q,P,A,B math;
    class Y,T eval;
```

在变换后的坐标中，记两侧量化误差为 $\Delta X,\Delta W$，输出扰动包含 $\Delta XW'+X'\Delta W+\Delta X\Delta W$。只报告激活 MSE 下降，会漏掉权重和交叉误差。旋转换的是一组坐标，可参照 [9.4 的 rotation 实验](../04-quantization-algorithms-and-error-control/README.md)。LLM.int8() 则把异常的 K 特征从两侧一起拆出来，用高精度点积补回。它需要 gather 与额外计算，适合跟纯 INT8 分支一起测误差、临时缓冲和实际时延。 [LLM.int8() 论文 §3.2](https://arxiv.org/html/2208.07339#S3.SS2)

## 5. 用同一份候选表解两种精度预算

先问「哪些层一降就受影响」，再问「多个层一起降会怎样」。本节用一个三层 W4/W8/FP16 小网络。敏感度扫描每次只改一层，其余层保持 FP16 权重，误差对照原始 FP32 权重的输出。真正选策略时重跑整个候选网络，隐藏层的 ReLU 会改变扰动传播，误差可能叠加、抵消，甚至翻过激活边界。单层分数适合筛候选，预算决策需要联合评估。

权重有效字节数包含 code 与 scale。本实验 W4/W8 分别按每权重 4/8 bit 计，每个输出通道另存一个 4 B scale。FP16 每权重 2 B。小矩阵 scale 的占比会很高，实际 checkpoint 还需计入布局、档案头及对齐。选择集和留出集独立，选择完以后记录留出输出，相对误差采用 $\mathrm{NMSE}=\sum(\hat Y-Y)^2/\sum Y^2$（参考能量为 0 时要明示约定）。这里的误差是合成网络的输出差，实际语言模型需另外做 PPL 与任务准确率。

![逐层仅置换该层为 W4 时，层 0、1、2 的选择集 NMSE 分别为 0.361%、0.355%、0.784%](assets/weight-sensitivity.svg)

上图中的层 2 对单层 W4 置换更敏感，先保住它是合理的候选。结果表也展示了单层估计的局限：把三个单层 W4 相对 FP16 基线的 NMSE 增量相加，再加回基线，总计约 0.01499。联合 W4 实际跑出约 0.01196。联合枚举使用实际前向输出做决定。 [复现与结果解读](lab.md)

| 条件 | 从同一张候选表挑什么 | 留出集怎么用 |
| --- | --- | --- |
| 固定内存：总 weight payload ≤ $B$ | 从可行策略中选选择集误差最小的 | 检查这套策略换输入后误差如何 |
| 固定质量：选择集 NMSE ≤ $\epsilon$ | 从可行策略中选 weight payload 最小的 | 单独报告留出误差及是否仍满足目标 |

```mermaid
flowchart LR
    L["逐层置换 · 看敏感度"] --> C["枚举联合精度策略"]
    C --> T["同表记录字节与选择集误差"]
    T --> B["内存上限内选最低误差"]
    T --> Q["误差上限内选最小字节"]
    B --> H["固定策略后看留出集"]
    Q --> H
    classDef model fill:#ecf5ff,stroke:#4283b1,color:#14314a;
    classDef budget fill:#fff2de,stroke:#cc913d,color:#563715;
    classDef result fill:#e8f6ee,stroke:#4c9d72,color:#184433;
    class L,C,T model;
    class B,Q budget;
    class H result;
```

扩展到通道时，可以按输出贡献与异常统计挑保护对象，另验选择后是否还能连续打包。扩展到 MoE 时，把路由频率、分 token 的输出误差、稀有专家的样本覆盖同时记录。先做等字节、等数据的对照，再决定不同专家用何种格式。相同的位宽预算还可以研究**更新哪些参数**。SandwichQuant 和 NAP 是 normalization affine 参数适配的延伸阅读，可用来讨论在等参数预算下换子空间是否影响恢复能力。它们的论文评测设定应单独保留。 [HAWQ-V2 混合精度分配](https://proceedings.neurips.cc/paper/2020/hash/d77c703536718b95308130ff2e5cf9ee-Abstract.html) · [SandwichQuant](https://arxiv.org/abs/2608.24173) · [NAP](https://arxiv.org/abs/2608.03919)

## 6. 用什么证据确认线上执行路径

- **先固定格式与方案。** LLM Compressor 的文档分别描述 INT8 静态 per-tensor 和动态 per-token 激活。在 vLLM v0.34.0 的 compressed-tensors 配置分派中，可以查 `_is_static_tensor_w8a8`、`_is_dynamic_token_w8a8` 怎样辨认权重与激活的契约。然后继续查实际选中的 layer/backend 与对应 kernel。 [LLM Compressor v0.15.0](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/guides/compression_schemes/#int8_w8a8) · [vLLM v0.34.0 分派源码](https://docs.vllm.ai/en/v0.34.0/api/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors/)
- **A100 先走可验证的 INT8 W8A8。** 为同一模型保存 W4A16 权重基线和 INT8 W8A8 候选，记录实际计算 dtype、累加、后端与模型质量。vLLM v0.34.0 对受支持的 FP8 checkpoint 给出 Ampere 上的 Marlin W8A16 路线，这时激活仍按 16 位路径处理。W4A8、FP8 与 FP4 再按指定设备和特定后端测试。 [vLLM v0.34.0 INT8 W8A8](https://docs.vllm.ai/en/v0.34.0/features/quantization/llm_compressor/int8_w8a8/) · [vLLM v0.34.0 FP8](https://docs.vllm.ai/en/v0.34.0/features/quantization/llm_compressor/fp8/)
- **C500 单列验证。** 记录 MACA、vLLM 插件和模型版本，核对每个 kernel 是否支持相同组合、是否需要转换或回退。按相同模型、质量条件和负载分别建立平台结果。 [MACA 环境导航](../../../platforms/README.md)

这一课可用 [实验手册](lab.md)复算同 W8 的激活误差、整数部分和及混合精度策略。产物包括输入 fixture、完整候选表和 CPU Passport。下一节用量化框架把这些决策写成可导出的 recipe，再往后验证 checkpoint、repack 和 kernel 读到的契约是否一致。
