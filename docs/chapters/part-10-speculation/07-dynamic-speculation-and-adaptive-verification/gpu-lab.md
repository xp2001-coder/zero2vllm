# 10.7 单卡实验 · 计划起草七位，目标实际验证了几位

[本节正文](README.md) · [CPU 实验](lab.md) · [源码导读](source-walk.md) · [测量脚本](examples/measure_adaptive.py)

设一轮里有两个请求，各带来七个候选。从调度器的请求统计中读到 `num_draft_tokens=14`，能说目标验证了十四个候选吗？在自适应验证下，调度器把十四个位置交给执行器，执行器可以只给其中十个位置分配验证计算。要知道省了多少，得在这两处各数一次。

本实验沿用 [10.6 的 Qwen3-4B 与 DSpark block7](../06-other-draft-methods-and-parallel-proposals/gpu-lab.md)，从一次请求扩展到一串定时到达的请求。**已离线核对模型配置、采集逻辑与计数样例。A100、C500 均待实测。** 下文的计数例子用于验算。

## 1. 四组各回答一个问题

| 脚本模式 | 起草规则 | 验证规则 | 要观察的变化 |
| --- | --- | --- | --- |
| `target` | 不加载草稿模型 | 目标独立生成 | 同样输出长度下，各档负载的基线 |
| `fixed` | DSpark，最大 K=7 | 验证排入本步的所有候选 | 推测本身的收益与开销 |
| `adaptive` | 同 `fixed` | 打开 `enable_adaptive_verification` | 相同提案策略下，执行器实际裁掉多少位置 |
| `dynamic` | 依本步调度的请求数选 K | 关闭自适应验证 | K 变化后，草稿查询和下轮验证各节省多少 |

前三组是主对照。第四组是**兼容性探索**。[v0.34.0 的动态推测说明](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/dynamic_speculative_decoding/#limitations)列出已测试的 EAGLE、EAGLE-3 和 DFlash，未列 DSpark。脚本使用 `[[1,4,7],[5,16,3],[17,32,0]]` 作为教学分档，按[本步调度的请求数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1764-L1769)查表。每秒发来 24 个请求，不代表每步恰好调度 24 个请求。若第四组启动失败，保留日志和前三组结果，另记这组未跑通。

## 2. 从 10.6 迁移到完整的解码图

上一节为了看清单轮数据，启用了 eager。本节的[自适应验证](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/adaptive_verification/#requirements-and-limitations)需要通过图回放测步骤成本。四组统一使用 `FULL_DECODE_ONLY`，关闭 eager、前缀缓存和异步调度。单卡 BF16，TP、PP、DP 均为 1，无 LoRA。最大并发 32，模型上下文和每步批量 token 上限均设为 2,048。

这里有两个容易漏掉的条件。

1. **目标 Attention 后端要能执行长度不等的查询。** 通过 [EngineArgs](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L2764-L2774) 传入 `TRITON_ATTN`，配置校验会[把字符串转换为后端枚举](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/attention.py#L278-L291)，它的[图支持级别为 ALWAYS](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/triton_attn.py#L90-L99)，也声明[支持非因果查询](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/triton_attn.py#L348-L356)。如果环境选择了 FA2，应先检查[统一批次的限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L619-L639)。检查启动日志和[执行器的校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L601-L638)，确认后端允许 CPU 和设备的查询边界不同，变长图允许的单请求查询长度至少为 8。
2. **启动时模拟的历史长度要贴近工作负载。** 本例是短提示和 96 个输出，脚本把 `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` 设为 128，替代[默认的 8,192](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/adaptive_verification/#tuning-the-cost-profile)。这只改变启动时用于估计成本的合成上下文。换成长文请求后，需要重新选取这个值、扩大上下文上限并重启进程。

## 3. 单张 A100 上复现

在 Linux 仓库根目录用 Bash，使用安装了上游 vLLM 0.34.0 的 CUDA 环境。先按 [10.6 第 1、2 步](../06-other-draft-methods-and-parallel-proposals/gpu-lab.md)下载两个完整快照。已有快照可直接运行下列命令。脚本复用[上一节的校验函数](../06-other-draft-methods-and-parallel-proposals/examples/run_vllm_dspark.py)检查两份配置和本组要加载的权重分片。`target` 只读取草稿的配置文件。

```bash
set -euo pipefail
TARGET="$PWD/.local/models/qwen3-4b/1cfa9a7208912126459214e8b04321603b3df60c"
DRAFT="$PWD/.local/models/dspark-qwen3-4b/3457dff1417cb84927f6098a5fcb7cee85c934b7"
PROBE=docs/chapters/part-10-speculation/07-dynamic-speculation-and-adaptive-verification/examples/measure_adaptive.py
OUT="$PWD/.local/runs/part-10-speculation/07-adaptive/pilot-01"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
mkdir -p "$OUT"
nvidia-smi > "$OUT/device.txt"
python "$PROBE" --help

N=64
rates=(2 24 96)
for q in "${rates[@]}"; do
  opts=(--target "$TARGET" --draft "$DRAFT" --qps "$q" --requests "$N")
  base="$OUT/target-$q.json"
  python "$PROBE" "${opts[@]}" --mode target --output "$base" \
    2>&1 | tee "$OUT/target-$q.log"
  for mode in fixed adaptive; do
    python "$PROBE" "${opts[@]}" --mode "$mode" --baseline "$base" \
      --output "$OUT/$mode-$q.json" 2>&1 | tee "$OUT/$mode-$q.log"
  done
done
```

三个到达率只用来探路。若 `batch` 总在 1 至 4，请提高到达率。若每组都有明显的队列累积，请往低处补测。保留相同的 `N`、`rates` 和结果目录，再单独试动态 K。

```bash
for q in "${rates[@]}"; do
  python "$PROBE" --target "$TARGET" --draft "$DRAFT" --mode dynamic \
    --qps "$q" --requests "$N" --baseline "$OUT/target-$q.json" \
    --output "$OUT/dynamic-$q.json" 2>&1 | tee "$OUT/dynamic-$q.log"
done
```

固定开关之后，每个进程依次完成以下工作。

- **预热。** 一次放入 32 个请求。抄写题与解释题交替，沿用非思考模板。各组都采用贪心解码、忽略 EOS、固定生成 96 个 token，检查停止原因为 `length`。这种设置便于固定工作量，若越过正常结束位置，后续文本不作质量评估。
- **计时。** 第 `i` 个请求计划在 `t₀ + i/QPS` 到达，从 0 开始计数。脚本在每次 `engine.step()` 前放入已到期的请求。到达计划独立于请求完成时刻。记录每个请求的输出 ID、提交迟到量、首 token 和最后一个 token 的返回时间。
- **诊断。** 三个推测组各按相同计划再跑一遍，只在这一遍记录执行器的两处读数。每步采集主机端标量，不读取设备上的逐请求数组。计时与诊断的实际批次可能不同，只能比较同档负载的整体变化。脚本把两遍的每个输出 ID 序列分别与纯目标组比较，若有不一致，将请求序号写入 `mismatched_requests`，在 `trace_mismatch_ids` 留下诊断时的输出 ID，并以非零状态退出。先定位对应题目和分歧位置，再讨论性能。

## 4. 为什么同一步同时出现 K=0 和验证量大于零

将诊断报告里的 `trace` 按时间顺序打开。每一行先验证上一轮交来的草稿，然后为下一轮准备候选。

| 字段 | 读数位置 | 含义 |
| --- | --- | --- |
| `batch`、`planned_k` | 调度结果与当前请求数 | 未填充的请求数，以及调度器给下一批草稿的长度 |
| `scheduled` | `scheduled_spec_decode_tokens` 中各序列长度之和 | 本步排入的候选总量，裁剪前计数 |
| `verified` | [InputBatch.num_draft_tokens](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1619-L1633) | 本步实际准入验证的候选总量，见[预算重分配](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1541-L1548) |
| `target_rows`、`target_rows_padded` | 同一 InputBatch | 实际输入行数及填充后行数，可能包括预填充、锚点和候选 |
| `k` | [传入 propose 的参数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2367-L2402) | 下一轮实际允许保留的长度。若本步跳过起草，它可以低于 `planned_k` |
| `accepted` | [调度器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2392-L2431)与[请求汇总](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/stats.py#L397-L422) | 诊断整轮的接受总数，不含目标补发的一项。该计数先于[停止条件裁剪](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2887-L2899)，可能含最终未交付的 token |

手算一条轨迹。上一步有 16 个请求，每个留下 3 个候选。本步这些请求都继续，另有一个新请求加入。`batch=17` 使下一批 `planned_k=0`，本步仍有 `16×3=48` 个候选要验证。若本步未做自适应裁剪，`verified=48`。只看本步的 `batch×k` 会错算为零。

还有两笔容易混在一起的账。对这份 DSpark 权重，K 从 7 降为 3，仍为每个请求运行七行并行查询，再只保留前三列。当 K 降为 0，[只维护草稿上下文 KV，跳过查询](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L570-L577)。因此报告中的 `draft_query_rows` 按 K 正数的步骤累加 `7×batch`，`retained_slots` 累加 `k×batch`。两者均为填充前的逻辑槽位。请求提前结束、调度裁剪等因素还会改变下一步的 `scheduled`。

## 5. 从结果中做判断

```bash
python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

for path in sorted(Path(sys.argv[1]).glob("*.json")):
    run = json.loads(path.read_bytes())
    if run.get("mismatched_requests"):
        print(path.stem, "ID mismatch", run["mismatched_requests"][:5])
        continue
    times = run["timing_ms"]
    print(path.stem, "TTFT p95", times["ttft_ms"]["p95"],
          "E2E p99", times["e2e_ms"]["p99"], "lag p99", times["lag_ms"]["p99"])
    d = run.get("diagnostic")
    if d:
        print("  K", d["k_histogram"], "query rows", d["draft_query_rows"],
              "scheduled / verified / accepted", d["scheduled"], d["verified"], d["accepted"])
        print("  trimmed", d["trimmed"], "max batch", max(r["batch"] for r in d["trace"]))
PY
```

先看三个检查点。

1. **裁剪有没有生效。** `fixed` 和 `dynamic` 应满足 `verified=scheduled`。`adaptive` 应满足 `0≤accepted≤verified≤scheduled`。若 `trimmed=0`，说明本次诊断未观察到裁剪。检查批次分布和成本表，再试更高并发。`per_step_drafted` 即便打开，也只反映调度侧的计数。
2. **省下的槽位有没有改变执行形状。** 例如 `scheduled=14`、`verified=10`、`accepted=8`，裁掉了 4 个位置，准入后的接受率为 8/10，调度口径为 8/14。若两组仍落入相同的填充图尺寸，减少四行逻辑工作未必能缩短这一步。结合 `target_rows_padded` 与 profiler 再判断。
3. **延迟从什么时候算起。** `lag_ms` 是从计划到达到脚本开始提交的等待。TTFT 和 E2E 也从计划到达算起，TPOT 为每个请求的 `(E2E−TTFT)/95`。这里只计本机引擎和回放程序的时间，不含网络、网关和启动。若 `lag_ms` 随负载显著上升，先排查提交线程是否跟得上，再用独立客户端复核线上尾延迟。

沿用 [1.4 的分位数算法](../../part-01-inference/04-performance-metrics/README.md)，将样本升序排列，在从零开始的下标 `(N−1)×p/100` 处线性插值。64 条请求的 P99 只由最大的两条记录决定，适合检查流程。正式比较时更换 `OUT`，每档扩大到至少 1,000 条并独立重复多次，交替运行 `fixed` 和 `adaptive`。保存逐次 P95/P99 和样本量，另外检查每轮前后两半的等待是否持续增长。发生积压时报告到达率和积压现象，避免把有限批次排空前的结果当成稳态容量。

## 6. C500 上先核对哪几项

先在 [MACA 配套镜像](../03-separate-draft-models/gpu-lab.md#3-c500-验证实际后端)中跑纯目标，保留相同的输入 ID、到达计划与输出上限。然后按 [10.6 的检查项](../06-other-draft-methods-and-parallel-proposals/gpu-lab.md#4-在-c500-确认哪些条件)确认 Qwen3 DSpark 加载和固定七位提案。再检查该版是否支持置信度头、启动成本采样、变长图以及设备端预算重分配。若只能读到调度计数，`verified` 应记为未观测，不能由接受率倒推。

本脚本依赖上游 v0.34.0 的[同进程引擎](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/llm_engine.py#L173-L198)及其内部 runner，限定单张 A100。移植到其他发行版时，先在本版代码里找准各计数发生的位置，再适配采集逻辑。两张卡应分别用各自的目标基线和成本表。

以上公开文档及源码核对于 2026-12-17。
