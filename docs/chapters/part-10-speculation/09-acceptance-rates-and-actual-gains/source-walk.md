# 10.9 源码导读 · 第三个位置到底通过了几次

[本节正文](README.md) · [CPU 实验](lab.md) · [单卡实验](gpu-lab.md) · [10.7 验证预算](../07-dynamic-speculation-and-adaptive-verification/source-walk.md) · [10.8 回退与截停](../08-speculation-caching-and-execution-combinations/source-walk.md)

日志里第三个位置的接受率是 `0.250`。把每条请求的记录展开，发现真正轮到第三个位置接受检验时，它**一次都没有被拒绝**。如果把草稿长度从 3 降到 2，能省掉多少无用计算？又会少交付几个 token？

固定 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)，沿 GPU Model Runner V2 的普通自回归路径追踪。先用贪心解码、逐位置验收，关闭自适应验证，不使用块级验收、延迟判定或合成接受率。下面是手算记录，和[CPU 实验的完整回放](lab.md)分开看。

## 1. 把四条记录送进调度器

每条记录属于一个请求的一次推测验证。假设配置上限为 3，没有无效占位、提前裁剪或旧结果回收。甲和乙可以同批执行，所以四条记录并不能说明 GPU 跑了四次目标前向。

| 请求与步次 | 调度候选 $d$ | 逐位结果 | 通过的草稿 $a$ | 采样器返回的 ID 数 |
| --- | ---: | --- | ---: | ---: |
| 甲 1 | 3 | ✓ ✓ ✓ | 3 | 4，末尾是额外预测 |
| 甲 2 | 2 | ✓ × | 1 | 2，末尾是纠正 |
| 乙 1 | 3 | × · · | 0 | 1，只有纠正 |
| 乙 2 | 1 | ✓ | 1 | 2，末尾是额外预测 |

先跟乙 1。目标模型可以并行算出整行 logits，第二、三项却使用了含错误首项的前缀。即使后两项的 argmax 恰好也等于候选，它们也不能接到纠正后的序列上。表里的 `·` 表示前缀已断。若该位置根本没提议，结果序列到上一项为止。

1. 在 [`_rejection_kernel` 的循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L582-L611)中，`end_idx - start_idx - 1` 给出本请求这次可验证的候选槽数。贪心分支[比较目标 argmax 和候选](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L617-L635)。沿普通路径，[`verifying = accepted`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L745-L759) 让第一次失败之后的项不再增加 `accepted_length`。乙 1 写回 0。
2. [采样器将计数加一](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L1080-L1095)。全过时多出目标模型在整段之后的预测，遇到拒绝时多出纠正词。贪心拒绝时目标 argmax 已经写好，计数仍然加一。乙 1 返回一个 ID，甲 1 返回四个。
3. 在[调度器处理结果](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2392-L2417)处，普通自回归的 [`num_sampled_tokens_per_step` 为 1](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L150-L159)。调度器用 `max(len(generated_token_ids) - 1, 0)` 还原 $a$，把乙 1 记到 0，甲 1 记到 3。目标补的那一个不进 `num_accepted_tokens`。

这就解释了日志中的两个分母。共有 $N=4$ 次推测观测、$D=9$ 个候选、$A=5$ 个接受的草稿。随机挑一个候选，它被接受的比例是 $A/D=5/9$。随机挑一次推测观测，平均接受 $A/N=1.25$ 个草稿，加上目标补的一项才是 `mean_acceptance_length = 2.25`。

### 在哪里会少算或多算一项

沿同一个调度分支做四次单独的改动。每次都从原表重新开始。

| 改动 | 计数如何变化 | 去哪里核对 |
| --- | --- | --- |
| 另加一轮普通解码，目标直接出一个 ID | $N,D,A$ 都不变。输出多一个，全部五轮平均交付 $10/5=2$ 个 ID | [调度器要求非空候选列表，普通生成还要有返回 ID](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2392-L2398) |
| 甲 2 原来排了两个槽，回填时只有一个有效候选，且通过 | 本轮 $d$ 从 2 变 1，$a$ 仍为 1。若原调度列表非空、两槽全用 `-1` 回填且只返回目标词，这一轮仍可记为 $(0,0)$ | [回填与无效槽](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3031-L3048)及[先判断列表长度、再扣无效数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3439-L3456) |
| 开启自适应验证，甲 1 的三个有效候选只准前两个送验，两个全过 | 调度统计仍记 $(3,2)$。实际送验两个，第三个没机会失败 | [设备端重排验证预算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L529-L555)及[请求统计的扣减项](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2418-L2431) |
| 甲 1 已返回四个 ID，第二个 ID 触发停止 | 仍记 $(3,3)$。调度器只保留到第二个 ID，最终交付还应核对客户端收到的内容 | [先统计再调用更新](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2411-L2453)、[逐个追加并裁掉后缀](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2882-L2905)、[停止条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/utils.py#L98-L119) |

因此，`detailed` 里的一个零和普通无草稿轮有不同含义。前者占一条统计记录，后者根本没有这一条。对照 [CPU 回放的 `by_position`](../../../../zero2vllm/reference/speculative_gains.py)，其中 `accepted_per_round` 的分母包括传入的所有轮次，最后为了留出目标输出而令草稿长度为 0 的轮也在内。和日志核对之前，先对齐哪些轮被计入。

## 2. 从一条完成响应倒推两步

服务已配置 `--speculative-config` 时，可在启动命令加 [`--per-request-spec-decode-metrics detailed`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L1712-L1716)。[默认 `none`，也可选 `summary`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/observability.py#L52-L62)。这个开关独立于 `--disable-log-stats`。只跑目标模型的基线要去掉它，否则会在[配置校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1665-L1672)时报错。

查看一次单输出请求。调度器[建请求时分配计数器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L3084-L3091)，[结束时才随输出带走](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2585-L2594)。离线从 `result.outputs[0].spec_decode_metrics` 取对象，确认非空后调用 `to_dict()`。HTTP 服务也从[这个对象取字典](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/generate/base/serving.py#L93-L107)，放到 `metrics.speculative_decoding`。

- [Chat Completions 非流式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/openai/chat_completion/serving.py#L1132-L1145)用 `n=1`。[流式请求](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/openai/chat_completion/serving.py#L894-L924)再设 `"stream_options": {"include_usage": true}`，保存最后一个带 `usage`、`choices=[]` 的数据块。只拼接 `delta.content` 会把指标丢掉。
- [Completions](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/openai/completion/serving.py#L747-L764)还要求单个提示。字段缺失先检查接口、开关、输出条数和最后一个数据块，别给缺失记录补零。

对照 [`observe` 与 `to_dict`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/stats.py#L388-L422)，甲的 `detailed` 字段如下。`summary` 去掉最后两个数组，其他值相同。

```json
{
  "num_spec_tokens": 3,
  "num_spec_steps": 2,
  "num_draft_tokens": 5,
  "num_accepted_draft_tokens": 4,
  "acceptance_histogram": [0, 1, 0, 1],
  "mean_acceptance_length": 3.0,
  "draft_acceptance_rate": 0.8,
  "per_step_drafted": [3, 2],
  "per_step_accepted": [3, 1]
}
```

直方图 $h_j$ 的下标从 0 开始，按**通过了几个草稿**分桶。甲有一次通过一个，一次通过三个，所以 $\sum_j h_j=2$，$\sum_j j h_j=4$。配置上限 `num_spec_tokens` 只决定桶数，不能用 $3\times2$ 替代实际的 5 个候选。乙的直方图为 `[1, 1, 0, 0]`，通过一个，共提出四个。

| 你打算让谁拥有相同的权重 | 计算 | 比例 |
| --- | --- | ---: |
| 每个有候选的请求 | $(4/5+1/4)/2$ | 52.5% |
| 每个有候选的步骤 | $(1+1/2+0+1)/4$ | 62.5% |
| 每个候选 | $(4+1)/(5+4)$ | 55.56% |

若整条请求都没参加验证，`to_dict()` 在 $N=0$ 时给长度 1，在 $D=0$ 时给比例 0。两个数组也可能省略。汇报请求等权率时单列 $D=0$ 的请求数，在有候选的请求上求平均。评估服务延迟时仍保留这些请求。

## 3. 日志中的 0.250 是怎么来的

在 [`SpecDecodingStats.observe_draft`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/spec_decode/metrics.py#L26-L49) 处停住。每观察一个请求的推测步骤，`num_drafts` 加 1。甲 1 让 `num_accepted_tokens_per_pos` 的前三项各加 1，甲 2 只让第一项加 1。等乙也结束后，接受数组为 `[3, 1, 1]`，提议数组 `num_draft_tokens_per_pos` 为 `[4, 3, 2]`。前一个数组每项是**连续通过到这里的次数**，与直方图的关系为 $H_j=\sum_{k\ge j} h_k$，这里 $j$ 从 1 开始。

[日志把这一批统计放进缓冲区](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/loggers.py#L229-L239)，到[打印时](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/spec_decode/metrics.py#L107-L137)逐位置都除以同一个 `num_drafts`。用 $v_i$ 记第 $i$ 次观测实际送验的有效候选数，本例 $v_i=d_i$。再数一遍前缀能走到哪一步。

| 位置 $j$ | 有此项 $v_i\ge j$ | 有此项且 $a_i\ge j-1$ | 通过 $a_i\ge j$ | 日志中的每步比例 | 按送验数 | 按判定机会数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 4 | 3 | 3/4 | 3/4 | 3/4 |
| 2 | 3 | 2 | 1 | 1/4 | 1/3 | 1/2 |
| 3 | 2 | 1 | 1 | 1/4 | 1/2 | 1/1 |

乙 1 虽然送验了第三项，但第一项就失败了。甲 2 和乙 2 没有第三项。四行里只有甲 1 能回答“前两项已通过，再看第三项对不对”。这也是[自适应验证估计器的观测掩码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L42-L68)为何同时检查 `step <= num_accepted` 和 `step < num_admitted`。代码从 0 编号，`step == num_accepted` 正好标记第一个可观察的失败，前提是该项确实送验。

用 Python 3.11 以上版本粘贴运行。四对数来自逐请求 `per_step_drafted` 与 `per_step_accepted` 的同下标配对。本例能直接拿前者当 $v$，因为没有预算裁剪或无效槽。

```python
from fractions import Fraction

steps = [(3, 3), (2, 1), (3, 0), (1, 1)]  # (v, a)
for j in range(1, 4):
    passed = sum(a >= j for v, a in steps)
    sent = sum(v >= j for v, a in steps)
    reached = sum(v >= j and a >= j - 1 for v, a in steps)
    print(j, [str(Fraction(passed, n)) if n else "NA"
              for n in (len(steps), sent, reached)])
```

最后一行输出 `3 ['1/4', '1/2', '1']`。第三项只得到一次判定机会，无法由这一个样本断言它以后也会全对。

**能用相邻两项相除吗？** 第二项的通过次数除以第一项的通过次数是 $1/3$。分母混进了乙 2，它通过了第一项，却没提第二项。把乙的两步改成 `[(3, 1), (1, 0)]` 再运行。乙的 `summary`、两个逐位置计数数组、总候选数、日志中的比例都不变，第二项的条件接受率却从 $1/2$ 降到 $1/3$。仅靠这些汇总值，已经丢失了“短草稿和第一次拒绝发生在同一步吗”这一信息。若启用自适应验证，还需要逐步取得设备实际准入数，连 `per_step_drafted` 也不足以填这张表。

## 4. 把日志和 Prometheus 放到同一个窗口

假设四步都落在一次日志打印区间内，距离上次重置正好 0.2 秒。[日志的单调时钟与累加器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/spec_decode/metrics.py#L67-L95)会给出下面这样的值。这个间隔只用于算术演示。

```text
Mean acceptance length: 2.25
Accepted throughput: 25.00 tokens/s
Drafted throughput: 45.00 tokens/s
Accepted: 5 tokens, Drafted: 9 tokens
Per-position acceptance rate: 0.750, 0.250, 0.250
Avg Draft acceptance rate: 55.6%
```

逐位置三项相加得到 $1.25=A/N$，加 1 就能核对第一行。日志有舍入误差。第二行只数通过的草稿，第三行只数统计到的候选。恰巧本例 $D=N+A=9$，会让人误以为 `Drafted throughput` 是交付速度。把第 1 节那轮普通解码放进同一窗口，以上各行保持原样，交付速度却变成 $10/0.2=50$ token/s。

[`SpecDecodingProm` 注册计数器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/spec_decode/metrics.py#L227-L264)并[累加每批数据](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/spec_decode/metrics.py#L266-L281)。在服务的 `/metrics` 上找以下四项。vLLM 使用 [`model_name` 与 `engine`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/loggers.py#L499-L513)，抓取系统通常还会带上 `job` 和 `instance`。

| 暴露的 Counter | 同一窗口内的增量代表什么 |
| --- | --- |
| `vllm:spec_decode_num_drafts_total` | $N$，推测观测数 |
| `vllm:spec_decode_num_draft_tokens_total` | $D$，调度口径的候选总数 |
| `vllm:spec_decode_num_accepted_tokens_total` | $A$，通过的草稿总数 |
| `vllm:spec_decode_num_accepted_tokens_per_pos_total` | $H_j$，第 3 项用 `position="2"`。这里没有对应的逐位置提议计数器 |

假设一个抓取任务 `job="vllm-fixed"` 下只有同一版本、同一推测配置的实验副本。将任务名替换为自己的标签。先在每条序列上取 [`rate`](https://prometheus.io/docs/prometheus/latest/querying/functions/#rate)，再把各副本的分子、分母分别求和。这样每条序列都能单独处理重启归零。下式返回最近五分钟内的候选接受比例，`> 0` 保留正分母的原值并过滤零分母。

```promql
sum by (job, model_name) (
  rate(vllm:spec_decode_num_accepted_tokens_total{job="vllm-fixed"}[5m])
)
/
(
  sum by (job, model_name) (
    rate(vllm:spec_decode_num_draft_tokens_total{job="vllm-fixed"}[5m])
  ) > 0
)
```

求平均接受长度时，将分母指标换成 `vllm:spec_decode_num_drafts_total`，最后给商加 1。要重建日志的逐位置向量，左侧每个位置要匹配右侧同一总步数，使用 [`group_left` 多对一匹配](https://prometheus.io/docs/prometheus/latest/querying/operators/#many-to-one-and-one-to-many-vector-matches)。

```promql
sum by (job, model_name, position) (
  rate(vllm:spec_decode_num_accepted_tokens_per_pos_total{job="vllm-fixed"}[5m])
)
/ on (job, model_name) group_left()
(
  sum by (job, model_name) (
    rate(vllm:spec_decode_num_drafts_total{job="vllm-fixed"}[5m])
  ) > 0
)
```

### 数字对不上，按什么顺序查

1. **核对是否在数同一批观测。** 甲第一步在窗口前、第二步在窗口内完成。按“窗口内完成的请求”汇总会拿到甲的 $4/5$，计数器只增加 $1/2$ 对应的分子分母。做离线核对时用空闲的独占实例，预热后等请求排空，记下计数器，跑固定请求，再次排空并等到指标更新。期间没有重启才可直接减两次快照。[`increase`](https://prometheus.io/docs/prometheus/latest/querying/functions/#increase) 会按抓取边界外推，可能得到小数。
2. **核对是否重复或等权计了副本。** 若甲、乙分属两个副本或两个不重叠窗口，直接平均百分比又会回到 52.5%。看单个引擎时在两侧保留 `instance, engine`，按位置查询还要在 `on` 中同步保留。多台服务器都可能有 `engine="0"`。同一批数据只选一次，[引擎聚合日志和单引擎日志](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/loggers.py#L1384-L1396)不能再相加。相邻两次滑动五分钟查询也可能覆盖同一步。
3. **核对是否真的有样本。** 没有推测观测时日志会直接返回。若有观测但 $D=0$，日志的草稿率为 `nan`，请求字典可能为 0，以上第一条查询则过滤掉该组。分别标记未采集、无候选和有候选但全拒绝。

回到开头的问题。如果冻结这四次起点，把第三项删掉，会少送验两项，少接受一个草稿。甲 1 的下一轮起点也随之改变，后续很可能无法再按原表运行。要知道省下的时间够不够支付新增步骤，回到[单卡实验](gpu-lab.md)用相同请求、到达时刻和输出要求重新回放，比较实际完成时间和同时满足 TTFT、TPOT 的请求数。
