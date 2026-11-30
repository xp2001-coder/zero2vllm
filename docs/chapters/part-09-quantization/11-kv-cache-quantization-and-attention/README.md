# 9.11 KV Cache 量化与 Attention 协同

[本篇目录](../README.md) · [上一节 9.10](../10-activation-quantization-low-precision-gemm-and-fusion/README.md) · [实验手册](lab.md) · [KV Cache 报告](kv-report.md) · [练习与答案](exercises.md) · [下一节 9.12](../12-moe-parallel-sharding-and-quantization/README.md)

两个 token 的 K 都量化成 `127`，Attention 还分得清原值 1 和 2 吗？可以，前提是读端先把两个位置的 K scale 各自用到 logit，再做全局 softmax。V 的 scale 则进入概率加权后的输出。这个例子把 KV Cache 量化的两个关键问题串起来：**怎么存下足够的信息，以及 Attention 在哪一步把它用回来。**

阅读前可复习 [1.3 KV Cache 与 GQA](../../part-01-inference/03-kv-cache/README.md) 和 [2.5 分页缓存](../../part-02-engine/05-paged-caching/README.md)。本节以标准 decoder GQA 为例，缓存只追加，CPU 用逻辑页和因果上界模拟可见前缀。

## 1. 写入动态状态时确定量化契约

权重通常在加载前量化，可在一轮部署中重复使用。KV 由 prompt 和新生成 token 动态产生，每层都会追加新的 K、V 向量。在某个 token 位置 $t$，一层的 K、V 各有 $H_{\mathrm{kv}}$ 个维度为 $D$ 的 head。写入时需要为 `slot_mapping[t]` 定位物理页和页内偏移，分别写下两个角色的码与 scale。读端依据本请求的 block table 把逻辑位置映射回物理页，再用有效长度和 mask 决定哪些位置参与 Attention。

![KV 的写入、页中 scale 与 Attention 读取顺序](assets/kv-write-read.svg)

| scale 粒度 | 数据例子 | 生命周期与代价 |
| --- | --- | --- |
| Per-tensor | 每层每个角色一个 $s_K$ 或 $s_V$ | 可离线校准并随模型加载，历史位置使用同一个 scale。动态范围差异大的 head 会共用同一网格 |
| Per-head | 每层每个角色 $[H_{\mathrm{kv}}]$ | 各 head 有独立范围，历史 token 共用该 head 的 scale。需要后端支持向 head 广播 |
| Per-token 或 per-token/head | 每位置一个 scale，或每角色 $[T,H_{\mathrm{kv}}]$ | 一次写入统计这条新向量，scale 随位置保存和回收。更细的粒度会增加 metadata 和读端取 scale 的成本 |
| 按页或跨 token 分组 | 由多个位置共享参数 | 要说明 scale 何时冻结。若后续 token 改变 scale，旧码也须转换，或在冻结前把待量化位置保留在单独的 residual 区 |

CPU 样例采用 per-token/head 的对称 INT8，K 与 V 各自用 $s=\max_j|x_j|/127$，按 ties-to-even 取窄范围码 `[-127,127]`。全零向量写 scale 1 和全零 code。真实算子还要决定 scale dtype、舍入、饱和、页布局、K 的 RoPE 前后位置及偏移规则。跨 backend 交接时，这些都属于 KV 布局契约。

vLLM v0.34.0 的 Triton per-token/head writer 用 slot 算出 block 与 offset，分别统计 K、V，并把 FP32 scale 写在各自的数据段后。INT8 分支采用 scale 下限 `1e-6` 和 ties-away。读端基于实际轴 stride 建立两个 `[blocks, block_size, Hkv]` 的 scale 视图。本节 CPU 使用独立的课堂约定，数值测试重建自己所写的码。 [Triton 写入](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py#L197-L283) · [scale 视图与 stride](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L390-L440)

## 2. K scale 进 logit，V scale 进加权分子

固定一个 query head $h$。连续分组的 GQA 取 $g(h)=\lfloor h/(H_q/H_{\mathrm{kv}})\rfloor$，所以多个 query head 读同一个 KV head 的码与 scale。为简洁起见省略 $g(h)$ 下标。对可见 token 集合 $\mathcal T$，若 K、V 都采用对称 per-token/head scale：

$$
z_t=\frac{s_{K,t}}{\sqrt D}\big(Q_h\cdot q_{K,t}\big),\quad
p_t=\frac{\exp(z_t)}{\sum_{j\in\mathcal T}\exp(z_j)},\quad
o_h=\sum_{t\in\mathcal T}p_t\,s_{V,t}\,q_{V,t}.
$$

$z_t$ 是 logit。K scale 在指数之前使用，直接改变 token 之间的相对概率。V scale 可以乘到当前 V 向量，也可等价地乘到分子里的概率系数。分母仍来自 QK 分数，不能把加了 $s_V$ 的系数拿去重新归一化。若每个 token 的 V scale 不同，也无法在求完全部 PV 后统一乘一次。

取 $D=1,Q=1,K=[1,2],V=[1,3]$。各正值向量都量化成 `127`，K scale 分别是 $1/127,2/127$，所以 logits 是 1、2。两个位置各占一页时，正确输出为 $(1+3e)/(1+e)\approx2.462117$。如果在 softmax 之前漏乘 K scale，两个 logit 一样，输出成了 2。若仍正确算概率，但把 V 的第一项 scale 用给两个位置，就得到 1。 [CPU 反例与复现命令](lab.md)

在固定 Q 的情况下，可将输出误差拆成两项：

$$
O_q-O=(P_q-P)V + P_q(V_q-V).
$$

前项来自 K 量化改变了 Attention 权重，后项来自量化 V 被新概率加权。CPU 实验保留浮点、只量化 K、只量化 V、K/V 都量化四条路径，因此能观察这两种影响。单看 K、V 的重建 MSE 无法推断结果，softmax 对竞争位置的分数差也敏感。

固定源码中，Triton 可把 per-token/head 的 $s_K$ 并入 `score_scale` 计算 QK，再更新 softmax。$s_V$ 乘到当前 tile 的分子系数后才参与 PV。低比特是缓存存储契约，实际 dot 还会按后端的规则转换操作数。 [Triton 读 scale 与 softmax](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L579-L644) · [PV 的缩放位置](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L660-L673)

## 3. 一页一页读，归一化仍覆盖整个前缀

一次查询可能跨多个页。设某一页的最大有效 logit 为 $m_b$，页内指数和为 $\ell_b=\sum_t e^{z_t-m_b}$，输出分子为 $u_b=\sum_t e^{z_t-m_b}\widehat V_t$。历史页累积状态为 $(m,\ell,u)$，合并新页要先换基准：

$$
\begin{aligned}
m'&=\max(m,m_b),\\
\ell'&=e^{m-m'}\ell+e^{m_b-m'}\ell_b,\\
u'&=e^{m-m'}u+e^{m_b-m'}u_b.
\end{aligned}
$$

处理完所有可见页得到 $u'/\ell'$。两个页各算一个 softmax 后直接求平均，会给页分配错误权重。即便两页 token 数相同，也须根据分数最大值与指数和合并。CPU 参考在页内直接使用新的最大值计算指数，代数上等价于上式。 [Online softmax](https://arxiv.org/abs/1805.02867)

![按因果上界截取尾页，用新最大值合并每页的 softmax 统计](assets/paged-softmax.svg)

mask 应在局部最大值之前生效。对因果 query，截止上界不包含未来位置，即使未来 token 已经写入同一物理页。全被屏蔽的 tile 应保留原状态或走显式 skip，避免空分母和 $\exp(-\infty-(-\infty))$。实验对同一份已量化页做「逐页 DQ 并合并」和「重建稠密 K/V 后算 Attention」两条对照，再与原浮点缓存比较，把分页实现误差和量化输出差异分别列出。

Prefill 可以成批写入 KV，Attention 读输入张量、写后的 cache，或由后端分开处理新 token 与历史页。Decode 常以一行或少量 query 对不断变长的历史做读取，节约 KV 流量的价值更容易体现。两阶段都要核实实际路径。分别测 cache 写入、Attention、Q/DQ 是否融合、split-KV 合并及端到端 TTFT / TPOT。

## 4. 先算一个 token，再算一页和一条请求

在均匀标准 GQA、$L$ 层、每层 $H_{\mathrm{kv}}$ 个 head、每 head $D$ 维的例子里，A16 的 K/V 都按 2 字节存。只考虑 KV 数据与 scale，每 token 的字节数为：

$$
B_{\rm A16}=4LH_{\mathrm{kv}}D,\qquad
B_{\rm int8}=LH_{\mathrm{kv}}(2D+8).
$$

后一个 $8$ 是每层每个 head 的两份 FP32 scale。$D=4$ 的教学向量上二者相同，$D=128$ 时开销比例小得多。对每条请求，页长为 $B$ 时分配 $\lceil T/B\rceil B$ 个 slot。乘这个数算分配量，乘有效长度 $T$ 算有效 payload。前缀共享按唯一物理页计费，滑动窗口按实际保留的位置计费。MLA、混合 Attention 层和 TP 下 KV 复制都需逐层、逐设备重算。

用固定 Qwen3-8B 的形状代入 $L=36,H_{\mathrm{kv}}=8,D=128$，A16 是 144 KiB/token，INT8 加 FP32 scales 是 74.25 KiB/token，约 1.94 倍 payload 压缩。页长 16 时，4097 token 占 4112 个 slot。下面假定 2 GiB 全部用于独立等长序列的 KV 页。 [Qwen3-8B 固定配置](https://huggingface.co/Qwen/Qwen3-8B/blob/e8bbd8252970581ea5b08b6a5b3e668adaf3161a/config.json)

| 每条有效 token | 分配 slot | A16 / INT8 每条分配 | A16 / INT8 理论驻留序列 |
| ---: | ---: | --- | ---: |
| 4096 | 4096 | 576 / 297 MiB | 3 / 6 |
| 4097 | 4112 | 578.25 / 298.16 MiB | 3 / 6 |
| 8192 | 8192 | 1152 / 594 MiB | 1 / 3 |

这张表用来核算页容量。真实可服务并发还受分配器、工作区、同步、请求长度分布、回收、抢占、SLO 与调度上限影响。实测时分两轮。先在两者都能驻留的低负载下看读写和时延，再固定总 KV 池、提高负载，观察吞吐、goodput 和 preemption。

## 5. 格式和平台要与 Attention backend 一起读

| 路线 | 主要检查点 |
| --- | --- |
| FP8 KV | E4M3/E5M2，模型内静态、校准 scale 或写入时 per-token/head 量化，确认文件或运行时实际使用的 scale |
| INT8 KV | 对称或带 zero-point，饱和、舍入、K/V 独立范围，确认是压缩读写还是整数点积 |
| INT4 / FP4 KV | 读取者必须理解 bit packing、块尺度、尾部和布局。FP4 使用有限浮点码集，需要独立验证 scale 和指令类型 |

**A100。** 固定上游 vLLM v0.34.0，第一轮用同一 `TRITON_ATTN` 对照 `auto` 与 `int8_per_token_head`，页长 16。Triton 构造器对 CUDA SM89 以下的 `fp8*` KV 有显式限制，不能把 FP8 加到同一个 A100 Triton 表里。FlashInfer Native 是另一个可核验的 FP8 存储候选，应在它自己的 backend 上做 A16/FP8 对照，并确认实际 Q dtype。v0.34.0 已移除旧的 `--calculate-kv-scales`。普通 FP8 per-tensor 可加载模型的静态 K/V scale，未提供时按该路径的默认约定处理。每 token/head 的动态 scale 由写入算子计算。 [后端支持表](https://docs.vllm.ai/en/v0.34.0/design/attention_backends/#standard-attention-mha-mqa-gqa-backends) · [CUDA guard](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L475-L498) · [FP8 校准文档](https://docs.vllm.ai/en/v0.34.0/features/quantization/quantized_kvcache/) · [旧参数移除记录](https://github.com/vllm-project/vllm/pull/49389)

**C500。** vLLM-MetaX v0.29.0 固定提交中，`MacaTritonAttentionBackend` 声明 per-token/head INT8 和 FP8，并调用该版配套的写入路径。其 MACA FlashAttention 的 FA2 路线不接受量化 KV。先固定 MACA 驱动、PyTorch、镜像、vLLM-MetaX 及相关库，确认实际注册及启动日志，再按相同请求与报告口径核验。上游 CLI 的参数与后端名应按目标镜像逐项核对。 [MetaX Triton dtype 与页契约](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/v1/attention/backends/triton_attn.py#L275-L316) · [MetaX 写入路径](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/v1/attention/backends/triton_attn.py#L754-L780) · [MACA FlashAttention 条件](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/v1/attention/backends/fa_utils.py#L28-L55)

## 6. 从读写契约扩展到长上下文质量

| 方法 | 做了什么 | 对本节的启发 |
| --- | --- | --- |
| KIVI | 不对称 2 bit，K 用 per-channel，V 用 per-token，保留近期全精度 residual buffer | K/V 可以选择不同的量化轴，比较时计入近期高精度区和写入转换 |
| KVQuant | 探索 pre-RoPE K 的逐通道量化、敏感度加权的非均匀码本与异常值的稀疏分离 | 审核量化发生的位置、索引与 outlier 数据。Attention 还需要按正确位置应用 RoPE |
| MiKV | 重要 KV 对保留较高精度，其余位置降低精度 | 用重要性与精度共同管理保留的上下文。应核算混合区的访问、切换和实际质量 |

这些论文给出可以针对长上下文测的变量，不表示任何后端已实现它们。先固定同一模型、tokenizer、prompt token ID、生成约定和长度，按长度及证据位置分层报告。合成检索可做故障排查，真实文本的同 tokens teacher-forced NLL/PPL、任务正确率和生成分歧另做测试。 [KIVI](https://arxiv.org/abs/2402.02750) · [KVQuant](https://arxiv.org/abs/2401.18079) · [MiKV](https://arxiv.org/abs/2402.18096)

## 7. 量化 KV 送到另一实例时，还要对齐什么

Prefill/Decode 分离有三个不同的字节口径。驻留占用按设备页算。可用 payload 按有效位置、角色和 scale 算。实际线上字节还取决于 connector 复制整页或有效范围的策略、元数据、协议开销，以及中间是否扩成其他 dtype。

发送方和接收方至少要对齐 layer、KV head 切分/复制、有效长度、token 位置及 RoPE、dtype、K/V 轴、打包、小端表示、scale/zero-point 位置和 backend ABI。若需 DQ/repack/Q，记录它发生在哪端，以及是否替换了原有数值契约。再把转换、排队、DMA/网络、同步放入 TTFT 临界路径。详情见 [13.5 KV 体积与传输临界路径](../../part-13-disaggregation/05-kv-volume-and-transfer-critical-path/README.md) 和 [13.9 异构并行与传输兼容性](../../part-13-disaggregation/09-heterogeneous-parallelism-and-transfer-compatibility/README.md)。

本节已验证 CPU 分页 GQA、因果截止、K/V 分别量化、scale 位置和容量模型。两张卡的写入与 Attention 延迟、服务并发、长上下文模型质量仍待实机验收。 [实验手册](lab.md) · [KV Cache 报告模板](kv-report.md)
