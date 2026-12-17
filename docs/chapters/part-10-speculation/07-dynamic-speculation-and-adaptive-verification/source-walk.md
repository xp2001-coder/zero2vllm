# 10.7 源码导读 · 跟一批草稿走过两次调度

[本节正文](README.md) · [预算演算](examples/budget.py) · [CPU 实验](lab.md) · [单卡实验](gpu-lab.md)

假设你在同一轮打了三个断点。调度器给 A、B 各排了 3 个草稿，Runner 记录全批只验证 4 个，最后接受 3 个。再看 `InputBatch`，`num_draft_tokens_per_req.sum()` 明明等于 6，`num_draft_tokens` 却等于 4。哪两个位置被省掉了？只看这几个数，还答不出来。

本页固定 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）的 GPU Model Runner V2。先看动态推测（Dynamic Speculative Decoding）怎样为下一轮定起草长度，再手算自适应验证（Adaptive Verification）如何分配本轮的名额。以下默认单卡、普通自回归、纯解码、标准验证，不触发 EOS、长度截断、语法约束或抢占。例子里的耗时只用来复算分支。

## 1. 同一个 SchedulerOutput，两个时间点

先在 [Scheduler 收集本轮草稿的位置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1012-L1041)停下。对已经在跑的请求，`request.spec_token_ids` 来自之前的一次起草。调度器根据本轮分到的 token 数和已有进度裁掉放不下的尾部，把余下的部分放进 `scheduled_spec_decode_tokens`。异步路径中这些 ID 还可能只是占位符，**长度**已经可用。

接着向下翻到[动态查表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1764-L1769)和[调度结果](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1780-L1803)。这里又产生一个长度 `num_spec_tokens_to_schedule`。它决定验证结束后，这一批请求接下来要起草多少候选。看 [AsyncScheduler._update_after_schedule](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/async_scheduler.py#L18-L41) 最直观，当前输出占位数按前一个字段累加，供下步使用的 `[-1] * K` 按后一个字段创建。

用一份刻意留出两个空档的表验证自己的理解。在安装了对应版本 vLLM 的环境中运行下面的函数即可，无须加载模型。

```python
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

table = build_dynamic_sd_schedule_lookup(
    [[1, 2, 5], [5, 6, 1], [7, 8, 0]],
    vllm_max_batch_size=10,
    vllm_num_speculative_tokens=3,
)
print(table[1:])  # [3, 3, 3, 3, 1, 1, 0, 0, 0, 0]
```

- `num_speculative_tokens_per_batch_size` 的区间两端都包含。规范化时按起点排序，首段必须从 1 开始，区间不能重叠，草稿数允许为 0。[字段定义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L569-L575) · [校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/spec_decode/dynamic/utils.py#L29-L74)
- `num_speculative_tokens=3` 设了上限，表内的 5 会被截到 3。中间缺的 3、4 沿用上一段的值，末尾缺的 9、10 同理。索引 0 留空。[建表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/spec_decode/dynamic/utils.py#L94-L148) · [调度器初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L322-L329)
- 查表用 `len(num_scheduled_tokens)`。一个 key 代表本步调度到的一条请求，混合批也会计入正在处理提示词的请求。客户端 QPS、等待队列长度和本步 token 总数都不能直接代入。

例如上一轮 A、B 两条各起草 3 个，本轮又加入 3 条请求。只要预算足够，A、B 仍可各带 3 个候选进入本轮。调度器查 `table[5]` 得到的 1，会传给**接下来**的 `propose`。某些步骤根本用不上新草稿，Runner 还会通过 `skip_drafts` 把传入值置零。[最后一次覆盖](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2183-L2203) · [传参及写回](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2358-L2404)

### K 从 7 改成 2，草稿计算省了多少

沿着 `propose(num_speculative_tokens=...)` 继续读。两种草稿模型对同一参数的处理不同。

| 路径 | 本次传入 2 | 本次传入 0 |
| --- | --- | --- |
| [EAGLE 的父类](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/eagle/speculator.py#L6-L18) | 第一段产生首个候选，后续串行解码接收本次长度，按需补齐 | 仍有上下文处理，返回前把候选槽置为 `-1`，不再进入多步解码。[分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L235-L270) |
| [10.6 的 DSpark](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L53-L68) | 继承 DFlash 的查询准备逻辑。锚点采样、配置宽度为 7 时仍做 7 行查询，Markov 循环也按配置宽度跑。Runner 随后屏蔽第 3～7 项 | 保留草稿侧上下文 KV 的更新，跳过查询前向。[查询规模](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L485-L495) · [零长度分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L570-L594) · [Markov 循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L312-L340) · [丢弃尾部](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2388-L2402) |

所以用「最终留下的列数」推算草稿模型耗时很容易出错。在并行草稿路径里，即使草稿计算量不变，下一轮的目标验证仍可能减少。把某一步设为 0 后，草稿模型的权重仍驻留，做对照还需单独运行只加载目标模型的实例。

[本版动态推测文档](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/dynamic_speculative_decoding/)列出的已测试方法为 EAGLE、EAGLE3、DFlash。上表对 DSpark 的分析用来设计探索实验，不代表上游已覆盖这一组合。另一个容易错过的分支是 DP 大于 1 时，配置会发出警告并清掉动态表，回到静态长度，以免各 rank 选不同的起草步数。[回退逻辑](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1031-L1048)

## 2. 自适应验证从哪里拿到置信度

下面单独开启 `enable_adaptive_verification`，保持起草宽度固定。先看 [Runner 的入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L738-L751)，它读取实际草稿执行器的开关。虽然[配置注释](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L633-L635)还只写了 DSpark，沿着赋值可以找到三条来源，和[本版使用说明](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/adaptive_verification/)相互印证。

**带训练好置信度头的 DSpark。** 打开 [Qwen3-4B 配套草稿的配置](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/blob/3457dff1417cb84927f6098a5fcb7cee85c934b7/config.json)。`enable_confidence_head` 和 `confidence_head_with_markov` 均为真，`hidden_size=2560`，`markov_rank=256`。本例不启用草稿 top-k 优化。跟一次两请求、每条七个候选的张量变化。

1. 普通 [Markov 采样循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L312-L340)在第 $j$ 步先取得**前一个** token 的嵌入，第一步用锚点。保存这一项后才抽出当前候选，用作下一步的输入。
2. 每个位置将 2560 维隐藏状态与 256 维 Markov 特征拼接，合计 14 行、每行 2816 维。转成 FP32，经带偏置的线性层投到一个标量，再过 sigmoid，最后还原为 `[2, 7]`。[头的参数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dspark.py#L220-L231) · [拼接与投影](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dspark.py#L165-L190) · [概率转换](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dspark.py#L314-L319)
3. `use_confidence_head` 成立后会关闭在线估计器。写入 `draft_token_confidence_probs` 的是各位置的条件接受估计。后续还要从左向右连乘，才能估计前缀通过的概率。[选择来源](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L177-L185) · [写回](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L272-L293)

**依赖草稿 logits 的在线估计。** 模型草稿基类在启用自适应验证时先打开估计器路径。若仍需这一路径，`use_local_argmax_reduction` 会因拿不到完整 logits 被拒绝。[默认选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L236-L243) · [加载检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L318-L330) 估计器从草稿分布中取最大概率 $q_{\max}$，用其对数几率作特征，通过共享斜率和逐位置偏置预测接受概率。即使碰巧抽中了第二名，这个特征仍由整行分布决定。[稳定计算和截断](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L302-L339)

目标结果回来后，`prepare_propose` 先更新统计，再允许新草稿覆盖旧特征。假设验证了 4 项，前 2 项通过，第 3 项失败，训练标签是 `[1, 1, 0, 忽略]`。第四项的验证上下文已经含有错误前缀，把它也当负样本会压低后面位置的预测。没有送验的后缀同样不参与拟合。本版每累计 100 次 `step` 更新一次拟合参数。[调用时机](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L672-L686) · [观测掩码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L42-L68) · [更新周期](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L342-L365) · [重新拟合](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L435-L467)

**Suffix 的历史统计。** 这一路没有草稿 logits。它按来源、匹配长度分桶和位置计数。某一桶观察 8 次、接受 6 次，平滑后给出 $(6+1)/(8+2)=0.7$。有效匹配结束后的填充位得 0。[分桶规则](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L53-L64) · [估计公式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L340-L353)

## 3. 在 CPU 上确定这轮总共验证几个

### 两张成本表的横轴不同

启动时，[`profile_adaptive_verification`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1224-L1234) 收集模拟执行的计时。管理器取已捕获的图尺寸，补充超过捕获范围的若干形状，重复采样，按横轴值分别取中位数。`draft_cost_ms` 按**请求数**索引，仅用完整图回放样本，减少主机发射空隙对起草计时的干扰。`verify_cost_ms` 按**目标模型输入 token 总数**索引，使用目标前向的计时。[采样与归并](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L305-L348)

例如已经捕获了 4 行和 6 行的图，5 行可能补齐到 6 行执行。此时从 4 增至 5 可能很贵，从 5 增至 6 可能几乎免费。建表代码先对样本成本取累积最大值，图覆盖范围内向上找档位，超出范围后再按对应区段插值或外推。默认用于测量的 KV 上下文长度参数为 8192，实际还受最大模型长度等约束。测长上下文时请一并记录这个设置。[成本表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L163-L211) · [环境变量](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/envs.py#L1162-L1167)

### 预算计算用哪一批分数

跟到 [`record_confidences`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L373-L397)。设备上按持久的请求槽位写入新分数，主机端有两个缓冲区轮换。代码先等上一次拷贝就绪，把已完成的那份交给预算计算，再启动新一轮异步拷贝。新请求的槽位要[重置为 1](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L285-L303)，否则上一条请求的置信度可能影响新请求。

因此，读 [`get_num_tokens`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L399-L467) 时要用主机上已就绪的历史估计。Runner 在[整理批次时](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1376-L1424)调用它，实际返回值包括非草稿行。函数中保存的 `_batch_budget` 第三项才是要验证的草稿数 $b$。

| 源码中的量 | 代入[正文的两请求算例](examples/budget.py) |
| --- | --- |
| `scheduled_drafts` | A、B 各有 3 个可供验证的位置。为便于手算，以下只给出这 3 列 |
| `num_non_draft_tokens_total` | 两条请求各要 1 行，共 2 行 |
| `num_sampling_requests` | 两条都能采样，预期输出的起点为 2 |
| `scores` | 历史估计逐行连乘，剔除超出各自长度的项后降序排列，得到 `[.90, .72, .60, .36, .30, .27]` |
| `max_draft_budget` | 本例设 logits 分块空间充足，可试 0 到 6。若单块仅能放 5 行 logits，扣掉两条请求的基础行后至多再验证 3 项 |

对每个 $b$，分子从 2 开始逐项累加 `scores`。分母取 `draft_cost_ms[2] + verify_cost_ms[2+b]`。把毫秒换成秒后，$b=2$ 得 $3.62/0.010=362$ token/s，$b=3$ 降到约 351.67，$b=4$ 又升到约 381.67。本版 `np.argmax` 比完全部可行预算，选出 4，函数返回 $2+4=6$ 行。如果有 40 行尚未结束的分块预填充加入同一批，起草表改查 3，验证表改查 $42+b$，能采样的请求仍只有 2。不能把分子的起点同步改成 42。[上游混合批用例](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/spec_decode/test_adaptive_verification.py#L227-L251) · [logits 上限用例](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/spec_decode/test_adaptive_verification.py#L253-L267)

### 论文里为什么还写了提前停止

[DSpark 论文第 3.2 节](https://arxiv.org/html/2607.05147v1#S3.SS2)的算法 1 用当前分数逐项尝试，吞吐不再增加就停。用上面的耗时，它会在尝试第 3 项时停下，留下 2 项。遇到阶梯成本，局部下降之后仍可能有更好的点。

但也别直接删掉 `break`，把当前块全部分数拿来回看。想想第 2 节的 Markov 特征。第 2 项的预测已经用到第 1 项抽出的 ID。如果根据第 2 项的分数回头决定第 1 项能否送验，随机采样时就可能按抽样结果筛选候选，改变送入拒绝采样器的分布。[论文附录 A](https://arxiv.org/html/2607.05147v1#A1)给出反例。

更适合对照这版 vLLM 的是[论文第 5.2 节](https://arxiv.org/html/2607.05147v1#S5.SS2)。工程实现把总预算和具体分配分开。历史预测用于搜索各个预算，预算确定后才用最新的前缀分数选位置。论文部署案例取两步以前的预测。调试 vLLM 时请跟踪缓冲区和请求索引，不要假定每条请求每步都在同一批里。

## 4. 同样的 4 个名额，GPU 最终给了谁

[`prepare_inputs`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1497-L1552) 先调用 [`compact_batch`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L469-L507)，再调用 [`reallocate_drafts`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L509-L581)。前者在 CPU 上暂时均分预算以构造形状，后者在 GPU 上用当前置信度确定各请求真正占用的行数。设请求顺序为 A、B，忽略图填充。

| 阶段 | A、B 草稿数 | 含锚点的查询行数 | `query_start_loc` 对应边界 |
| --- | --- | --- | --- |
| 调度器给的容量 | 3、3 | 4、4 | `[0, 4, 8]` |
| CPU 均分占位 | 2、2 | 3、3 | `[0, 3, 6]` |
| GPU 分配，分数没变 | 3、1 | 4、2 | `[0, 4, 6]` |
| GPU 分配，另跑一次 `--refresh` | 2、2 | 3、3 | `[0, 3, 6]` |

默认例里第 4 名是 A 的第三项，$0.9\times0.8\times0.5=0.36$，超过 B 的第二项 $0.6\times0.5=0.30$。再试一次 `--refresh`，B 的新分数变成 `[.95, .855, .513]`，A 的前两项与 B 的前两项拿走 4 个名额。这次恰好和 CPU 的均分相同。

设备端的 [Triton 内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L76-L125)只需输出每条请求的长度。它沿位置累乘，用 `-1` 标记超过各条容量的位置。非负浮点分数的位模式可按整数比较，内核二分查找第 $b$ 大的阈值。高于阈值的项全部入选，同分时按批内请求顺序补足剩余名额。例如两条各有 3 个候选，全部分数为 1，预算 4，结果为 `[3, 1]`。前缀分数单调不增，因此每条保留几个就从头取几个。[上游 top-k 对照与平分测试](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/tests/v1/spec_decode/test_adaptive_verification.py#L313-L365)

回到默认例。`capacities` 原地从 `[3, 3]` 改为 `[3, 1]`，GPU 上的 `cu_num_logits` 变成 `[0, 4, 6]`。目标输入实际排列为 `[a, A1, A2, A3, b, B1]`，其中小写 `a`、`b` 是两个锚点。若拿 CPU 占位边界 3 当作第二条请求的起点，A3 就会被错分给 B。[读取设备端边界并填入 token](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L432-L472)

这也解释了为什么启动检查要同时确认后端能容忍 CPU 和设备端长度不一致、能回放变长查询。即使这次只验了 4 项，若配置允许每条最多 7 项，普通解码仍需支持最高 8 行的请求。还要有完整的解码 CUDA 图，关闭 `--enforce-eager`，避免 LoRA 和 PP 大于 1。具体设备的支持情况看[单卡实测步骤](gpu-lab.md)。[管理器检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L598-L638) · [后端能力判断](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/attn_utils.py#L350-L402) · [配置限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3271-L3314)

## 5. 回到开头的三个断点

假设 A 的前两项通过，第 3 项失败，B 的第 1 项通过。A 得到两个接受项加一个纠正项，B 得到一个接受项加一个 bonus。总共提交 5 个 token。B 的第 2、3 项没有送入目标模型。

| 想知道什么 | 应该读哪里 | 本例 |
| --- | --- | --- |
| 调度器排入了多少草稿 | `scheduled_spec_decode_tokens` 中各列表长度之和 | 6 |
| 目标实际验证多少草稿 | [Runner 构造的 InputBatch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1619-L1635) 中的 `num_draft_tokens`。`num_draft_tokens_per_req` 仍保留裁剪前的值 | 4 |
| 哪些请求得到了名额 | 对设备端 `cu_num_logits` 相邻做差，每条扣掉 1 行，按 `req_ids` 对回请求 | A 得 3，B 得 1 |
| 有多少草稿真的被接受 | [Scheduler 处理输出](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2387-L2431)时，每条生成长度扣掉 1，最低为 0 | 2 加 1，共 3 |

本版在上报[聚合统计](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3439-L3456)和逐请求统计时，从调度器排入的草稿长度出发，另扣语法失效项。本例没有这类失效项，于是调度口径的接受率为 $3/6=50\%$，只看实际送验位置则是 $3/4=75\%$。调度器还要回退预留过多的进度，$6-3=3$ 里包括 A 的一次失败和 B 的两个未送验位置。把这三项全当成草稿预测错误，连下一轮的置信度校准也会算错。

最后把预算改为 0。此时 [CPU 会重建基础 logits 边界](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L488-L497)，[采样器走普通路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1744-L1761)。本轮仍可各出一个 token。下一次 `propose` 接收多大的起草长度，要回到开头查看另一个字段 `num_spec_tokens_to_schedule`。
