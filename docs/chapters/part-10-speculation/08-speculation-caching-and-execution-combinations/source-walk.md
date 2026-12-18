# 10.8 源码导读 · 谁把下一次写入位置从 10 改回 8

[本节正文](README.md) · [CPU 实验](lab.md) · [单卡实验](gpu-lab.md) · [上一节的验证预算](../07-dynamic-speculation-and-adaptive-verification/source-walk.md)

在同一条请求上打三个断点。调度器说已经算到长度 10，GPU 采样结束后说有效长度是 8，用户把提示和已生成的 ID 拼起来数出了 9。下一次前向究竟从哪里开始？先把请求停在这三个时刻，再看哪些数会参与下一次读写。

下文固定上游 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) 的 GPU Model Runner V2。先看单卡、普通自回归、全注意力、单条请求、无在途旧结果的纯解码。每条请求有一行基础预测。第 5 节再让两步调度重叠。块长 4、词表和预测结果沿用 CPU 手算，源码链接说明状态怎样变化。实际 [Triton Attention 后端](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/triton_attn.py#L338-L346)要求块长为 16 的倍数。

## 1. 先跟踪请求，再数它占了几页

前缀 `[1, 2, 3, 4, 3, 1]` 的 KV 已算完。目标刚采样出 ID 0，它是位置 6 的锚点，还没作为输入经过目标模型。草稿提出 `[1, 1, 0]`。下表各行里的数字都是长度，位置从 0 开始。

| 字段 | 此刻的值 | 在哪一处读它 |
| --- | ---: | --- |
| `request.num_tokens` | 7 | [请求的真实 ID 序列](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/request.py#L332-L342)，包括锚点 |
| `request.num_tokens_with_spec` | 10 | 在 7 的基础上加上暂存的三个候选 |
| `request.num_computed_tokens` | 6 | [调度器核算本步新增行数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L855-L873)时使用的历史进度 |
| `request.num_output_placeholders` | 0 | 此刻还没有未回收的异步输出占位 |

假设 token 预算和最大长度都够，本步要处理 $10+0-6=4$ 行。沿 [`allocate_slots` 调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L927-L938)进入 KV 管理器。返回以后，调度器把本步可以容纳的候选写入 [`scheduled_spec_decode_tokens`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1025-L1041)，清空请求上那份旧列表。本例排入 $4+6-7-0=3$ 项。要调试这一轮，保留调度输出里的列表，别等下一次起草已结束才去读 `request.spec_token_ids`。

### 为什么目标只算四行，分配器有时要留更多位置

[KV 管理器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_manager.py#L571-L608)先计算目标查询末端 $6+4=10$，再加 [`num_lookahead_tokens`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L600-L614) 并受最大长度限制。这个额外空间给草稿模型写后续位置使用。上面三项已经算进 10，不能把它们当作同一笔预留再加一遍。

假设总长度不触及上限，只有一个普通全注意力缓存组，块长为 4。下表比较几种方法的**分配公式**，统一假设本步已排入三个候选。

| 起草方式 | 额外预留 | 要覆盖的位置数 | 需要的总块数 |
| --- | ---: | ---: | ---: |
| [N-gram](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/ngram/config.py#L11-L18) 继承[默认值](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L110-L113) | 0 | 10 | 3 |
| [EAGLE](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/eagle/config.py#L55-L61)，配置宽度 3 | 3 | 13 | 4 |
| [DFlash 填空布局](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/config.py#L53-L60)，配置宽度 3 | 4 | 14 | 4 |
| [DSpark 锚点采样](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/config.py#L129-L137)，配置宽度 7，本步只排入三项 | 7 | 17 | 5 |

最后一行故意保留了 [10.6 的七位置配置](../06-other-draft-methods-and-parallel-proposals/README.md)。本步送进目标的草稿可以较短，下一块的查询宽度仍由草稿配置决定。若手上已有两块，第一行只需再拿一块，最后一行还需三块。实际追加数由[已有块数和向上取整后的需求](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L393-L412)决定，多缓存组、滑窗和部分命中还各有规则。看到申请了五块，不能据此说目标已经算过 20 个位置。

## 2. 从位置 8 找到一对真实的 K、V

调度输出保留了原来的 6。调度器在 [`_update_after_schedule`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1899-L1919) 中按已排入的四行把自己的 `num_computed_tokens` 提到 10，同时增加四个 `num_in_flight_tokens`。这让主机能够安排后续工作。设备为本轮生成位置时，使用的是另一份状态。

1. 对已运行请求，[`update_requests`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1340-L1359) 更新主机侧数组，追加新块号。注意 `num_computed_tokens_np` 与 `num_computed_tokens.gpu` 两个名字的后缀。
2. [`prepare_inputs`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1568-L1591) 从设备状态得到原长度 6。单条请求的 `query_start_loc=[0, 4]` 给出查询长度 4。[位置内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L376-L390)写出 `positions=[6, 7, 8, 9]` 和 `seq_lens=[10]`，后者包含这次查询本身。
3. [拼装输入的内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L432-L472)从 `last_sampled_tokens` 取出锚点，从 `draft_tokens` 取出候选，得到 `input_ids=[0, 1, 1, 0]`。这一步也说明为什么主机可以先用占位符排长度。
4. [`prepare_attn`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1667-L1685) 分别准备读历史用的块表、写本轮 K/V 用的 `slot_mapping`。前者按请求和逻辑块定位，后者直接给每个输入行一个写入槽号。

CPU 实验让逻辑位置直接对应数组下标。为了看出页表的作用，这里把前三个逻辑块映射到物理块 `[5, 2, 9]`。不分片时，按[槽位映射内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/block_table.py#L375-L414)计算

$$
\operatorname{slot}(p)=4\,\operatorname{blockTable}[\lfloor p/4\rfloor]+(p\bmod 4).
$$

| 输入 | 逻辑位置 | 逻辑块、块内偏移 | 物理块 | 写入槽号 | 该行预测下一项 |
| --- | ---: | --- | ---: | ---: | ---: |
| 锚点 0 | 6 | 1、2 | 2 | 10 | 1 |
| 候选一 1 | 7 | 1、3 | 2 | 11 | 3 |
| 候选二 1 | 8 | 2、0 | 9 | 36 | 5 |
| 候选三 0 | 9 | 2、1 | 9 | 37 | 6 |

物理块可以不连续。若把最后一个物理块换成 12，位置 8 就写到槽 48，预测结果应保持不变。槽号也不是字节地址，还要结合层、KV 头和张量步长才能定位元素。打开 [Triton 后端的缓存写入入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/triton_attn.py#L804-L850)，沿普通非融合路径读下去，[内核先拆出物理块与偏移](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py#L62-L75)，最后[分别写入 K、V](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py#L142-L154)。

**此时第二项还没有被拒绝。** 四行在目标前向中一起计算，槽 36 和 37 都有写入机会。真正的拒绝发生在随后采样时。相反，图填充行没有真实输入，[映射内核会从实际行尾开始填负槽号](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/block_table.py#L357-L366)，写入内核看到负值直接返回。把「确实算过、后来没用上」和「从未获准写入」混为一谈，很容易找错内核。

## 3. 同一轮里，主机和设备怎样各自算回 8

四个预测是 `[1, 3, 5, 6]`。第一个候选通过。第二个候选是 1，目标选择 3。采样器返回 `[1, 3]`，其中只有第一个 ID 来自被接受的草稿。设调度器排入 $S$ 项，设备实际送验 $V$ 项，连续接受 $A$ 项。先看 $S=V=3,\ A=1$。

### 设备更新

在 [`sample` 的分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1744-L1761)中，批内有送验候选时调用验证采样器。[验证结束](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L449-L478)后，[计数内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L523-L542)取本请求的 logits 行数减去采样数。这里 `num_logits=4`，`num_sampled=2`，所以设备侧 `num_rejected=2`。

接着看 [`postprocess_sampled`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1782-L1814) 调用的 [`post_update` 内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L597-L633)。这里有两组不同的写操作。

- 把最后一项 3 写入 `last_sampled_tokens`，把 `[1, 3]` 加入 ID 历史，`total_len` 由 7 变为 9。
- 有效计算长度从原来的 6 增加 `query_len - num_rejected`，即 $6+(4-2)=8$。设备没有先把这个持久计数器写成 10，再改成 8。10 是前向时临时使用的序列长度。

### 调度器更新

主机已经先记了 10。收到结果后，[`update_from_output`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2355-L2410)先从在途行数中扣掉本步的四行，再按请求 ID 找到输出。普通自回归每次有一个目标补出的位置，接受数为 $2-1=1$。以排入的三项为起点，回退 $3-1=2$，得到 $10-2=8$。

这两个 `num_rejected` 恰好都是 2。打开[自适应验证](../07-dynamic-speculation-and-adaptive-verification/README.md)，让设备只保留前两项，两个数就不一样了。[设备重新分配预算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L531-L562)时会改写查询与 logits 的边界，调度器手里的原始列表仍然有三项。

| 同一条请求 | $S$ | $V$ | $A$ | 设备本轮查询行数 | 设备扣除 $V-A$ | 主机回退 $S-A$ | 最终有效长度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 三项全送验 | 3 | 3 | 1 | 4 | 2 | 2 | 8 |
| 最后一项提前裁掉 | 3 | 2 | 1 | 3 | 1 | 2 | 8 |
| 只验第一项，目标补出 3 | 3 | 1 | 1 | 2 | 0 | 2 | 8 |

在最后一行，目标根本没见到错误候选。主机仍要撤销两个多算的进度。排查日志时，最值得比对的是 $6+(1+V)-(V-A)$ 与 $6+(1+S)-(S-A)$ 是否相等。直接断言两端的拒绝计数相等，会把正常裁剪判成错误。

### 下一轮怎样越过旧字节

下一次若只处理新锚点 3，设备端的起点为 8。它写回位置 8 对应的槽，`seq_lens` 变为 9。槽 37 里即使还残留旧 K/V，也落在此次有效范围以外。[Triton Attention 读取时](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/triton_attn.py#L686-L715)同时使用块表、有效序列长度和因果约束。若还带新候选，它们从位置 9 往后写入，旧的候选路径也不会接到新锚点后面。[CPU 实验](lab.md)将「清空无效槽」和「只改有效长度」放在一起验证，两者都预测 7。误从位置 10 续写才会预测 0。

草稿侧也要调整。以 [DSpark 继承的 DFlash 路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L47-L68)为例，Runner 先[更新目标状态，再准备下一批提案](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2345-L2383)。[草稿输入内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L797-L858)依据 `ctx_end - num_rejected` 找到最后一条有效目标特征。四行中只把前两行当作新上下文，后两行的上下文写入槽标为 `PAD_SLOT_ID`。最后有效位置是 7，新查询从 8 开始，首个 ID 是刚才纠正出来的 3。源码里的局部变量叫 `bonus_token`，遇到拒绝时它也会装入纠正项。

## 4. 页还在手里，其他请求能复用多少

先区分两个问题。一条请求自己下一步可以直接读到哪里？另一条请求如果共享同一段前缀，自动前缀缓存（APC）最多允许命中到哪里？前者由有效长度和块表决定，后者还要满足哈希、对齐和命中条件。

以下开启 APC，假设本地只有一个普通全注意力组，哈希粒度和物理块长同为 4，没有哈希前看，也不用为多模块 MTP 保留重算区间。沿前面的例子查两次缓存登记。

**第一次发生在分配时。** [`allocate_slots` 的末尾](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_manager.py#L632-L648)把可登记长度限定在 `min(拟计算末端, request.num_tokens)`。这里是 `min(10, 7) = 7`。即使七个 ID 都已确定，也只能形成一块 `[0, 4)`。第二块如果现在发布，就会把尚未确认的第一个候选当成已知输入。

**第二次发生在结果回来后。** [`append_output_token_ids`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/request.py#L287-L303)追加真实 ID 并更新哈希。[调度器再次登记](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2448-L2471)时，用修正后的 `num_computed_tokens - num_in_flight_tokens`。假设没有后续在途步骤，得到 $8-0=8$。[分组管理器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_coordinator.py#L350-L381)转交给[具体缓存管理器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L504-L545)，它取可登记长度和已有哈希覆盖长度中的较小值，再按块向下取整。本例可以再登记 `[4, 8)`。纠正项 3 已进入 ID 历史，目标尚未计算它的 KV。

用两个新请求做探针，假设均允许读取缓存、首八个 ID 完全一致、没有额外命中限制，相关块也都还在。

| 新请求的提示长度 | [查找长度上限](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/request.py#L352-L356) | 按四个 token 整块能命中多少 |
| ---: | ---: | ---: |
| 8 | 7 | 4 |
| 9 | 8 | 8 |

相同八个 ID，为什么短的反而少命中一块？生成首个新 token 需要最后一行 logits。普通 KV 命中没有直接提供这一行的分数，[引擎要留出末 token 重算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_manager.py#L318-L329)。命中还必须向下对齐，结果可能重算一整块。

### 影响命中边界的几个开关

- **哈希前看。** [EAGLE、EAGLE3 和 MTP](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1761-L1779)的某些草稿状态使用下一项 ID。假设 `[4, 8)` 的草稿 KV 依赖位置 8，两个请求位置 0 到 7 完全相同，位置 8 却一个是 3，另一个是 5。仅比较前八项不足以证明草稿状态相同。满足[配置条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L633-L654)时，[哈希器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L949-L975)等到后续 ID 已知再把它纳入哈希，[调度器便可关闭额外的尾块回退](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L342-L357)。若未启用前看且配置要求丢尾块，则在[查询命中时](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L830-L843)退一个对齐单位。DFlash 和 DSpark 的上下文 KV 只依赖目标隐藏状态，不走这一项依赖下一 ID 的保护逻辑。
- **哈希粒度更细。** 当粒度小于物理块时，全注意力组还可[记录部分提示尾块](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L845-L891)。下一次写入前，[部分命中的共享尾块会转到私有块](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L393-L404)。不能把上表的整块结果照搬过去。
- **同一串 ID，其他输入不同。** 缓存键还可纳入 [LoRA、多模态标识、提示嵌入及 cache salt](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L633-L671)。验证缓存隔离时应改变其中一项并保留相同文本，否则难以判断究竟哪一项阻止了复用。

### 拒绝以后为什么还有第三块

只看第一张分配表的 N-gram 行。本轮需要三块，最终八个有效位置只占两块。[普通管理器的分配路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L405-L412)在已有块数足够时不会为了这次拒绝而缩短块表。位置 8 很快就要由纠正项重写。保留这一块并不授予下一条请求命中它的资格。

请求完成或被抢占时才沿相应路径释放引用。[管理器反向归还块](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/single_type_kv_cache_manager.py#L596-L604)，[块池](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/block_pool.py#L812-L837)只把引用数降到零的块放回可用队列。一个已缓存的块此时仍可能命中，直到被[重新分配并驱逐旧映射](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/block_pool.py#L696-L715)。因此「回退了两行」「释放了一块」「删除了一条前缀记录」分别要查不同的状态。可结合[上游 APC 设计说明](https://docs.vllm.ai/en/v0.34.0/design/prefix_caching/)中的回收例子阅读。

## 5. 第一轮还没回来，第二轮已经排出去了

把前面的例子改成单卡异步调度。假设连续两次都允许调度三个候选，长度和 token 预算仍然充足。先读 [`AsyncScheduler._update_after_schedule`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/async_scheduler.py#L18-L45)。它在基类预记计算进度之后，还会做两件事。

1. 给本步可能返回的输出留位置。基础的一项加上本轮三个候选，`num_output_placeholders` 增加 4。
2. 准备供下一轮调度使用的 `spec_token_ids`。按下一次准许的起草宽度填入三个 `-1`。设备会从真实的采样和草稿缓冲区取 ID。

这两件事中的数字 4 和 3 不能互换。假设在主机读到第一步结果以前，已经把第二步也排出去。沿着同一个请求 ID 观察四个字段。

| 调度器中的时刻 | 已知 ID 长度 | `num_computed_tokens` | `num_in_flight_tokens` | `num_output_placeholders` |
| --- | ---: | ---: | ---: | ---: |
| 第一步排入前 | 7 | 6 | 0 | 0 |
| 第一步排入后 | 7 | 10 | 4 | 4 |
| 第二步排入后，两步结果都未处理 | 7 | 14 | 8 | 8 |
| 收到第一步的 `[1, 3]`，第二步还在途 | 9 | 12 | 4 | 4 |

第二步为什么还能排四行？用第 1 节的式子算，$(7+3)+4-10=4$。第一步回来时，按本步原始排入量从在途计数扣 4。两个没有接受的候选令预记进度从 14 回到 12，同时输出占位从 8 降到 6。随后[处理两个返回 ID](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2879-L2905)，输出占位再从 6 降到 4。此时发布缓存的上限是 $12-4=8$。这一轮的纠正项已经可见，但不能因此替还没返回的第二步确认它的 KV。

这个例子中两个右侧计数恰好相等。分块 prefill 可以调度许多输入行却没有输出，`AsyncScheduler` 对这类步骤会跳过输出占位。核算回包后的 APC 边界时，仍应使用源码里的在途输入数。

## 6. 遇到停止、取消或抢占，谁还能交付结果

### 停止位置在已经采样的序列内部

沿用第一步，让 ID 1 成为停止 token。采样器返回 `[1, 3]`，调度器处理到第一项就[满足停止条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/utils.py#L98-L119)。[追加和裁剪](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2887-L2905)会删掉 3，把刚才算出的进度 8 再扣掉 1。若无后续在途工作，调度器保留的 ID 长度为 8，进度为 7，仍保留末项尚待计算的约定。异步占位按原返回的两项全部结清。这里讨论引擎内部的 ID 序列，客户端是否显示停止符还取决于输出设置。

### 客户端取消

在 [EngineCore 处理回包之前](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L840-L845)，先处理执行期间收到的取消。[`abort_requests`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L610-L615) 把状态设为 `FINISHED_ABORTED`，调度器[从队列移除请求并执行清理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3128-L3168)。即使旧 GPU 结果随后到达，[已删除或已结束的请求会被跳过](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2359-L2385)。这次取消以后，不应再凭同一个批内行号把旧结果交给后来者。

取消还需要判断有没有其他组件正在写这些块。举一个具体分支。若有多个在途批次，且配置了会接收 KV 的连接器，[调度器打开延迟释放](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L187-L199)。旧 GPU 写入与新连接器写入可能不在同一执行顺序中。此时[暂存待归还的块](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3217-L3233)，等到[已处理步号推进](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2318-L2325)并[达到对应的安全边界](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3246-L3259)再归还。单独开启异步调度并不自动满足这个条件。另有[连接器自身请求推迟释放](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3170-L3200)的路径。

CPU 实验里的代次检查用来拒绝过期的主机回调，假定旧写入已经完成。如果 GPU 还在写，仅仅丢弃回包并不能阻止显存被覆盖。

### KV 压力导致抢占，之后还要恢复

[`_preempt_request`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1853-L1897)释放请求对块的引用，清空推测列表，重置计算进度和输出占位，把尚在途的部分记为 `num_stale_output_tokens`，然后将请求送回等待队列。这条请求仍要完成，已确认的 ID 会保留。

- 普通内存压力抢占时，默认仍接收可交付的旧输出。[等待队列](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1123-L1128)会等这部分结果处理完，以免恢复后再次采样同一位置。[回包处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2383-L2410)不会再用旧拒绝数去扣已经重置的进度。
- 若重置前缀缓存时要求同一步恢复，[代码明确选择丢弃旧输出](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3338-L3349)。这些位置会重新采样，不能又把旧输出交出去。
- [Worker 清除旧状态](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1255-L1269)。恢复时调度器[按新请求完整下发](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1619-L1639)，重新确定可复用的块与需要重算的部分。验收时比较连续输出中的每个位置，尤其要查恢复点有没有重复或漏掉一个 token。

## 7. 用上游测试验证推断

下面这些测试都固定到本页所读的提交。先看断言，再反推是哪一步少做了检查。若已有对应 vLLM 源码及测试环境，可在 **vLLM 仓库根目录** 运行列出的测试。它们不属于本课程的纯标准库实验，本页未在设备上执行这些上游用例。

| 要验证的问题 | 对应测试及预期 |
| --- | --- |
| 一步结束前，已经确认的最后整块来得及登记吗 | [完成时的四种结局](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/core/test_scheduler.py#L635-L697)分别检查预填充结束、接受、停止和拒绝。拒绝使块不完整的分支不应命中 |
| 第二轮在途，第一轮返回的 ID 能否算作已缓存 | [连续调度两步再处理第一步](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/core/test_scheduler.py#L700-L737)，探针只能命中已有的两项 |
| 填充请求还能从残留块表得到真实写入地址吗 | [占位请求映射测试](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/worker/test_gpu_block_table.py#L264-L298)把同一行从真实索引换成 `-1`，所有槽都应为 `PAD_SLOT_ID` |
| 两步都在途时取消，什么时候恢复可用块数 | [延迟回收测试](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/core/test_deferred_block_free.py#L195-L216)启用了上述保护，第一步处理完仍持有块，第二步处理完才归还 |
| 如何证明抢占路径真的跑过 | [压力测试](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/core/test_async_scheduler.py#L535-L595)先断言出现过有在途输出的抢占，再逐请求检查返回顺序和位置 |

```bash
python -m pytest -q tests/v1/core/test_scheduler.py::test_finished_spec_request_caches_completed_blocks tests/v1/core/test_scheduler.py::test_async_output_does_not_cache_inflight_tokens
python -m pytest -q tests/v1/core/test_deferred_block_free.py::test_abort_defers_free tests/v1/core/test_async_scheduler.py::test_kv_pressure_preemption_with_inflight_output
```

排错时可以只摘录一条请求的前后两轮。先记本轮开始的有效长度、调度候选数、送验数、接受数和最后一个返回 ID。再核对下一轮第一行的 `positions`、`input_ids` 和对应物理槽号。本例应为位置 8、ID 3、物理块 9 的首槽 36。若这些都对，才继续查读历史时的 `seq_lens`、块表和草稿侧有效上下文。
