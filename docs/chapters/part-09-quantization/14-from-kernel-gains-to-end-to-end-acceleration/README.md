# 9.14 从算子收益到端到端推理加速

[本篇目录](../README.md) · [上一节 9.13](../13-integrating-quantization-into-vllm/README.md) · [下一篇 10.1](../../part-10-speculation/01-drafting-verification-and-rejection-sampling/README.md)

同一个 W4A16 版本，在 microbenchmark 里让某个 Linear 快了 2 倍，为什么上线后 TPOT 只降了一点，有些请求甚至更慢？先问这个 Linear 占每步多久，再问节省的时间落在了模型计算、排队还是更多并发上。最后用相同请求和 SLO 比较有多少请求真正受益。

本节以 [9.13 的 Qwen3-8B-AWQ 运行链](../13-integrating-quantization-into-vllm/README.md) 为起点，沿用 W4A16 G128 场景。CPU 实验提供确定性的核算与合成轨迹分析。A100 和 C500 的设备数据、模型质量与线上效果由各平台实测填写。

| 要做的事 | 材料 |
| --- | --- |
| 手算存储、阶段收益和启动摊销，复算 TTFT、TPOT 和 Goodput | [CPU 实验](lab.md) · [练习与答案](exercises.md) |
| 验证选中的算子，测单卡模型质量、显存和服务表现 | [A100 / C500 实验](gpu-lab.md) · [端到端报告](acceptance-report.md) |
| 将量化前后的 P/D 测量用于集群配比 | [PD 容量配比](pd-capacity.md) · [Part 13](../../part-13-disaggregation/README.md) |

## 1. 把证据连起来

![量化算法产出 checkpoint，加载与 Repack 准备执行布局，Kernel 加速只缩短阶段中的一部分。下方以合成数据比较 prefill 80 到 60 毫秒和 decode 16 到 14 毫秒。](assets/acceleration-chain.svg)

从 [Quantized Model Passport](../templates/model-passport.md) 找到算法、W/A/KV 精度、分组、格式、加载转换、实际 Kernel 和设备。相同位宽的产物可以走不同后端，某个路径在小 M 下的速度也无法代表长 prefill。逐层核验之后才有可解释的端到端数字。

| 层级 | 对照方法 | 实验应保留 |
| --- | --- | --- |
| 数值正确性 | 同一份量化权重，磁盘解码后的高精度参考与目标 Kernel | shape、dtype、误差容限、长尾或失败位置 |
| 模型质量 | 同一模型族对应的浮点与量化 checkpoint，用相同 tokenizer 和实际 token 序列评估 | 数据指纹、token 数、NLL/PPL、固定任务分数 |
| Kernel | 同设备和 shape 下测浮点、显式 DQ、融合路径，分开测 repack | M/K/N、实际设备符号、计时范围、带宽及硬件计数器 |
| 模型 | 分开量 prefill 和 decode，记录不同序列长度、并发及显存 | checkpoint 大小、常驻权重、KV 池、峰值、模型阶段时延 |
| Serving | 以同一到达序列发请求，分别统计低负载与接近饱和时的结果 | offered/completed/failed、TTFT/TPOT/ITL 分位、吞吐、SLO Goodput |

数值正确性与模型质量分别问“算对了这个量化模型吗”和“这个量化模型还达到任务要求吗”。例如同一个 W4 差异过大时，先比较同一份权重的 CPU 解码与设备输出，确认是否错读 scale、zero-point、轴或 padding。正确性通过后，用一份与校准分离的评估集做模型对照。要算整份语料的 PPL，对相同位置的目标 token 累加负对数概率，再除以目标 token 数：

$$
\mathrm{PPL} = \exp\!\left(\frac{\sum_{i=1}^{T} -\log p(x_i\mid x_{<i})}{T}\right).
$$

固定 tokenizer、BOS、文档边界、截断和上下文的处理方式。记录有多少目标 token 成功得到分数，按 token 聚合。多个样本长度不同时，将每篇文档的 PPL 直接取平均会改变统计权重。 [9.3 校准与误差测量](../03-calibration-observers-and-error-measurement/README.md)

## 2. 权重变小，先核对实际去了哪些字节

以单个 `4096 × 4096` Linear 为例，FP16 权重为 32 MiB。W4G128 若按 K 分组，整个矩阵有 $32\times4096$ 组。INT4 码占 8 MiB，FP16 scale 占 0.25 MiB，每组一个 packed INT4 zero-point 占 0.0625 MiB，总计 8.3125 MiB。压缩比约 **3.85×**，有效位宽约 **4.15625 bit/weight**。实际模型还要加未量化层、格式元数据、对齐、padding 和运行时缓冲。 [9.2 有效位宽](../02-numerical-representations-and-tensor-contracts/README.md)

对照时分别记录四个数字：

- **落盘文件**。统计同一套模型的 safetensors 与配套文件，说明合并或去重规则。
- **常驻权重**。记录加载并 Repack 结束的设备张量与相应布局，统计共享存储时避免重复计数。
- **加载峰值**。原布局与新布局、临时转换缓冲可能同时存在。记录启动阶段峰值和稳态值。
- **KV 和其他运行时显存**。区分每个序列占用的实际 KV block、预留的 KV pool，及 workspace、图捕获、分配器保留空间。

Qwen3-8B 的配置给出 36 层、8 个 KV heads、head dim 128。单卡 16-bit K/V 的有效 payload 每 token 为 $2\times36\times8\times128\times2=147456$ B，即 144 KiB。一个 4096-token 上下文约为 576 MiB，尚需计入页尾、scale、索引或分配开销。**W4A16 在权重端改变位宽**。KV 位宽、写读和迁移量要用单独的配置与测量确认。固定 KV 预算先隔离算子影响，再允许权重节省的显存扩展 KV 池，观察增加并发之后的效果。 [Qwen3 配置](https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/4da05a8edb55c6046cce958586c33b61da07bb79/config.json) · [9.11 KV 容量与量化](../11-kv-cache-quantization-and-attention/README.md)

## 3. 权重字节约减四倍，为什么每步只快一点

在可加的阶段预算里，令基线时间为 $T_b$，其中 $T_q$ 可由新 Kernel 加速 $s$ 倍，新路径额外增加 $H$。候选时间和阶段加速比为

$$
T_c=(T_b-T_q)+T_q/s+H,\qquad
S=\frac{1}{(1-f)+f/s+H/T_b},\quad f=T_q/T_b.
$$

在合成实验中，prefill 基线为 80 ms，其中 40 ms 可加速 2 倍，得到 60 ms。decode 步基线为 16 ms，其中只有 4 ms 可加速 2 倍，得到 14 ms。两段速度分别是 **1.33×** 和 **1.14×**，decode 单步时间下降 **12.5%**。如果 decode 额外付出 2 ms 的 launch、DQ 或其他开销，单步收益就全部抵消。

测实际算子的 $s$ 时，对齐激活 dtype、布局、bias、输出、M/K/N 以及 warmup。prefill 的单次 $M$ 可以随 token 数和 chunk 形状变化，decode 的 $M$ 随活跃序列、当前调度批和每步计算令牌数变化。在低并发下，权重流量可能最重要。更长上下文和更高并发可能把瓶颈移到 KV、注意力、调度或通信。端到端时间含队列和同步，重叠段要按 critical path 算，避免将所有 profiler 事件直接相加。 [9.9 形状扫描](../09-weight-only-gemv-gemm-and-tuning/README.md) · [9.10 分项与融合](../10-activation-quantization-low-precision-gemm-and-fusion/README.md)

### 启动代价按 worker 摊销

若 Repack 多花 $\Delta L=4.2$ s，固定长度请求产生 96 个 token，prefill 覆盖首 token，后面有 95 个 decode 步。串行计算例的每请求节省为 $20+95\times2=210$ ms。第 20 个请求处总成本持平，从第 21 个才有净收益。若优化后的稳态时间没有节省，额外启动代价无法靠更多相同请求收回。线上记录进程重启、弹性扩缩和 warmup 的频率。存在批处理时，用实际单位工作量的稳态节省和时间窗口计算。

## 4. 吞吐、尾延迟和 Goodput 一起看

从客户端采集计划到达、实际发送、第一次 token 到达、后续到达、终态和请求 ID。确定 TTFT 的起点是到达还是发送，客户端门限前的等待另行记录。对至少输出两个 token 的成功请求，

$$
\mathrm{TPOT}=(t_{\rm last}-t_{\rm first})/(n_{\rm out}-1),
\qquad \mathrm{ITL}_i=t_i-t_{i-1}.
$$

TPOT 是请求内平均，ITL 会留下个别卡顿。可以对全体 token 间隔统计 ITL 分位，也可以先取每个请求的最大 ITL、再对请求统计分位。两者回答的问题不同，报告应写清聚合口径。传输有多个 token 合并到达时，保留 stream chunk 口径或另用服务端 token 事件。

**Goodput** 使用固定观察窗口，统计完整成功、且同时满足 TTFT/TPOT 等门限的请求数除以秒数。失败、未完成和客户端未发送仍计入 offered cohort 的成功率分母。业务需要卡顿约束时，给 SLO 加上请求内 max ITL，在同一请求上联合判断。单 token 请求的 TPOT 未定义，评估前写明规则。 [1.4 服务指标](../../part-01-inference/04-performance-metrics/README.md) · [13.2 测量合同](../../part-13-disaggregation/02-isolated-measurement-and-workload-protocol/README.md) · [vLLM 固定 CLI](https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/)

在本节的 2 秒轨迹中，两条路线都提交了 8 个请求、完成 7 个。候选的 TPOT P50 从 16 ms 降到 14 ms，请求内最大 ITL 的 P99 却从 18 ms 升到 35 ms。固定联合门限下，Goodput 从 **3 req/s 降到 2 req/s**。对比 [每请求结果](lab.md)，找出两种指标的变化由哪些 ID 造成。

## 5. 把 P/D 的变化带入容量模型

分离式服务需要分别量满足延迟要求的 prefill、decode 本地容量，并记录 KV 传输与迁移。统一 workload 的 prompt 长度、输出长度、prefix 命中和并发组合，把不同单位换算成同一请求负载。预填每卡更快而 decode 每卡容量下降时，新的整数最优配比可能向 D 倾斜。两组容量都升高时，网络、KV 读写、CPU 或共享环节也可能成为上限。 [带算例的 PD 容量配比](pd-capacity.md) · [DistServe 论文](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

## 完成标准

先完成 CPU 复算、解释至少一个端到端反例，再用实际设备写独立报告。报告要给出模型质量门槛、运行时证据、吞吐和尾延迟曲线及对应的负载区间。只要设备 trace 或固定负载缺一项，该设备的结论就维持待验证。最后把算法、格式、重排、实际后端和有效区间写回 Passport。 [端到端报告](acceptance-report.md)
