# 量化怎样改变 Prefill / Decode 容量配比

[9.14 正文](README.md) · [CPU 实验](lab.md) · [第 13 篇 分布式推理工程](../../part-13-disaggregation/README.md)

本页把量化方案的阶段收益换算成固定 GPU 预算下的 P/D 副本数。所有容量数字为合成输入。单卡可验证各阶段的算子和显存行为，完整的 P/D 路由、跨节点 KV 和联合 SLO 需要双端实测。

## 先分别画两条曲线

同一种权重格式会遇到不同的执行条件。Prefill 的 Linear 通常处理更多 token，当前批次、prompt 长度、前缀命中和激活量化影响矩阵乘的形状与工作量。Decode 的每轮 shape 由活跃请求决定，长上下文还会增加 KV 读取。在一张卡上有效的 W4A16 kernel 有可能让小 batch Decode 更快，也可能因特定 shape 的分派和 DQ 开销使该段变慢。先用第 9.13 节的方法核对两个阶段实际采用的后端，再将测到的阶段结果送进容量表。 [9.13 量化 Runtime 追踪](../13-integrating-quantization-into-vllm/README.md)

| 变化 | Prefill 要重测 | Decode 要重测 | P/D 交接要检查 |
| --- | --- | --- | --- |
| 只改权重量化 | 输入吞吐、给定 prompt 长度的计算与排队 | 活跃序列数、输出吞吐、TPOT、KV 可用池 | KV dtype 与传输契约。权重 bytes 的变化不直接进入线上 KV 字节 |
| 同时量化激活 | 统计、量化、GEMM、epilogue 的时延与后端 | 动态量化开销是否能在小 M 摊薄 | 两端各自核对激活和 KV 格式，分别记录 |
| 同时量化 KV | 写入成本、可发出的 KV 形状 | 读与 DQ 成本、最大 token 槽位、长上下文质量 | 线上表示、量化 scale、收发双方的分页与重排 |

每个精度、并行布局与缓存策略都应在**同一请求分布**下扫描绝对到达速率。按输入长、输出长、命中状态和并发分别保留拐点、失败率、队列趋势及尾延迟。若放宽并发来利用节省的显存，另做一组容量调优实验，让固定并发的算子对照和增加并发后的系统收益都可解释。DistServe 按 TTFT 和 TPOT 目标共同选择两阶段的资源与放置。vLLM 将分离式 Prefill 作为实验功能，强调可单独调节阶段延迟与控制尾部 ITL。 [DistServe 论文](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [vLLM v0.34.0 分离式 Prefill](https://docs.vllm.ai/en/v0.34.0/features/disagg_prefill/#why-disaggregated-prefilling)

## 从 token/s 统一到请求/s

同一个 workload 中，令 $L_P$ 是一条请求实际由 P 处理的输入 token 数，$L_D$ 是实际由 D 生成的 token 数。如果首 token 已由 P 生成，则 151 个客户端输出 token 对应 150 个 D 步。如果由 D 生成首 token，则 D 的计数还要包含该步。前缀命中使 P 实际处理的 token 数变化，业务请求长度与 KV 的线上 bytes 也应单独记录。在固定分布、计量边界一致的模型中，可先作工作量换算。

$$
p=\frac{U_P}{\mathbb E[L_P]},\qquad
d=\frac{U_D}{\mathbb E[L_D]}
$$

$U_P$ 以 input-token/s/副本计，$U_D$ 以 decode-token/s/副本计，因此 $p,d$ 均为 req/s/副本。$U_D$ 是该副本全部请求的吞吐，单请求的 $1/\mathrm{TPOT}$ 描述请求输出节奏。不同上下文即使有同样的 $\mathbb E[L_D]$，Attention 工作量和并发下的 batch 形状也可能不同。不要用在另一种长度分布下测到的 $U_D$ 来替换。

用代表性混合负载实测时，优先报告阶段实际发送的请求率和逐请求结果。阶段容量的估计值来自多轮扫描中满足阶段 SLO、失败预算和队列稳定要求的负载点。以饱和点或纯算子 tok/s 做初估时列明其来源和范围。正式记录发送窗口、完成观察窗、限流和客户端未发送请求，区分同期事件速率和按同一到达队列追踪的达标比例。 [13.2 阶段测量与工作负载协议](../../part-13-disaggregation/02-isolated-measurement-and-workload-protocol/README.md)

## 八张卡怎样配

假定一个副本只占一张同型号卡、各副本在当前分布下近似线性扩展，暂时忽略传输、主机和故障。设每个请求需 1000 个输入 token 和 150 个 D token，8 张卡均计入预算。下表的 token/s 是给定的合成阶段速率。

| 方案 | P input tok/s/卡 | D decode tok/s/卡 | $p$ (req/s/卡) | $d$ (req/s/卡) |
| --- | ---: | ---: | ---: | ---: |
| 基线 | 3000 | 300 | 3.0 | 2.0 |
| 量化候选 | 5000 | 270 | 5.0 | 1.8 |

设 $n_P$、$n_D$ 是能同时接流量的副本数，$g_P$、$g_D$ 是各自每个副本占用的卡数。对预算 $G$，枚举 $n_P,n_D\ge1$ 的整数解，在 $g_Pn_P+g_Dn_D\le G$ 的条件下比较 $\min(n_P p,n_D d)$。连续均衡给出 $n_P:n_D=d:p$ 的直觉，多卡副本仍要根据实际节点与并行布局取整。副本数比和卡数比是两组数据。

当前例子 $g_P=g_D=1$，把八张卡都用完的结果如下。表内是阶段速率模型下的容量估计，单位均为 req/s。

| P 卡 | D 卡 | 基线 | 量化候选 |
| ---: | ---: | ---: | ---: |
| 1 | 7 | 3 | 5 |
| 2 | 6 | 6 | **10** |
| 3 | 5 | **9** | 9 |
| 4 | 4 | 8 | 7.2 |
| 5 | 3 | 6 | 5.4 |
| 6 | 2 | 4 | 3.6 |
| 7 | 1 | 2 | 1.8 |

从基线 3P+5D 到候选 2P+6D，最优配比移向 Decode。若沿用 3P+5D，候选 P 有 15 req/s，D 只有 9 req/s，系统阶段估计仍是 9 req/s。重配后两阶段分别为 10 和 10.8 req/s，模型给出 10 req/s，但手头已有的阶段数据只够提出这个部署候选。若另有独立的交接上限 9.5 req/s，候选 2P+6D 的估计变为 9.5 req/s。两种上限都可在[实验](lab.md)复算。

从目标倒推时也可以先用 $\lceil\lambda/p\rceil$ 和 $\lceil\lambda/d\rceil$ 获得两个最小副本数，再验单副本卡数、放置和链路。举例，量化候选要在模型中接入 9.25 req/s，至少需 $\lceil9.25/5\rceil=2$ 个 P 和 $\lceil9.25/1.8\rceil=6$ 个 D，占满预算。若需保留故障余量，就把余量写入可用 GPU 预算或目标速率，再求一次。 [13.4 整数配比与卡数规划](../../part-13-disaggregation/04-pd-ratios-and-capacity-planning/README.md)

## 将 KV、网络和主机接回模型

当 KV 保持 FP16/BF16 时，单卡上权重节省的显存可以用于更多 KV 槽位。它不会自动缩小一次 KV 交接。以 Qwen3-8B 的 36 层、8 个 KV heads、head dim 128 为账本，每个 token 的逻辑 KV bytes 为 $36\times2\times8\times128\times2=147456$ B，即 144 KiB。若 2048 token 的 KV 完整跨一个链路发送，逻辑体积是 288 MiB。单纯为说明量级，假设可用带宽 5 GiB/s、线上体积等于逻辑体积，则网络估计约为 17.8 req/s，单请求传这段数据约需 56.25 ms，另外还有启动与排队开销。将 prompt 增至 8192 token，同模型化链路只能支撑约 4.44 req/s。 [Qwen3-8B-AWQ 固定配置](https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/4da05a8edb55c6046cce958586c33b61da07bb79/config.json) · [13.5 KV 字节和传输关键路径](../../part-13-disaggregation/05-kv-volume-and-transfer-critical-path/README.md)

工程记录以**每条瓶颈路径的线上字节**为计量对象。分页对齐、TP 复制、投递给多个接收方、重试、scale 和头部都会让它与逻辑字节不同。缓存命中、局部重用或传输编码也可能降低它。设链路 $\ell$ 在当前并发和拓扑下的有效带宽为 $U_\ell$，且每条 offered 请求平均途经它的流量为 $\mathbb E[B_\ell]$，则这条链路的预算近似为 $U_\ell/\mathbb E[B_\ell]$。只对承载该 workload 的链路计算，把独立方向的容量分别检查。链路全程传输时间和请求上可见的等待是两个指标，只有通过时间线测到的计算重叠才能扣除。

| 约束 | 如何进入估算或验收 |
| --- | --- |
| P、D 计算 | 分别核算各副本和实际并行度，验证副本数与吞吐是否近似线性 |
| HBM 与 KV 槽位 | 按峰值的有效写入和在途量查是否可行。扣掉权重、Workspace、图和暂存，再测 KV 块数与并发。分离式部署需要在各副本独立记账 |
| 链路、接收和转换 | 记录发送、接收、排队、重排、DQ 与首次可读 KV 的时间。TP 或 KV 格式不匹配时先验正确性，转换成本进入阶段或交接数据 |
| CPU 及代理 | 测 tokenization、路由、流式编码、连接池的实际速率和尾部。若主机只有 $h$ req/s，就将它同其他速率约束取最小值 |

这里的内存容量先作为可行性条件，再在可行并发范围内校准阶段速率。把主机、不同方向的网络和 P/D 速率取最小值后，得到当前假设下的规划估计。近饱和时的请求混合、转发拥塞和重试仍需完整链路实验。Mooncake 的论文提供了以 KV 缓存、网卡和主机资源共同分析的实例。 [Mooncake 论文](https://www.usenix.org/conference/fast25/presentation/qin)

## 用联合 SLO 验收

两个阶段各有好看的 P95，并不能推知同一请求两段都达标。用相同的请求 ID 关联首 token 前的排队、交接与后续 token，逐条检查完成状态、TTFT、TPOT 和最大 ITL。按同一时间窗口报告 offered req/s、完成 req/s、合格 req/s 及拒绝、取消、超时、未完成；若 P 端已经发出首 token，交接延迟仍可能落在第一个 ITL 上。 [13.1 联合 SLO 与 Goodput](../../part-13-disaggregation/01-prefill-decode-disaggregation/README.md)

在 8 张卡总预算中比较混部、Chunked Prefill 和 P/D，分别保留 W16A16 与量化候选的阶段或服务数据。先用离线模型挑候选，然后在同一流量轨迹上扫描速率，并复测接近阈值的点。报告最终填写“在此模型版本、数据分布、放置和 SLO 下，实测可承载的 offered req/s 以及相应 Goodput”，再用相同口径与 [13.3 的性能曲线和 SLO 查表](../../part-13-disaggregation/03-performance-surfaces-and-slo-lookup/README.md)衔接。
