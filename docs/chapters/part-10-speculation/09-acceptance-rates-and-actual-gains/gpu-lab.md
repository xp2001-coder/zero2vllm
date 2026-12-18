# 10.9 单卡实验 · 相同的 96 个输出，谁先交完

[本节正文](README.md) · [CPU 实验](lab.md) · [源码导读](source-walk.md) · [采集脚本](../07-dynamic-speculation-and-adaptive-verification/examples/measure_adaptive.py) · [离线比较](examples/compare_runs.py)

每秒放进两个请求，每个请求固定生成 96 个 token。如果三组都能在下一个请求到来前完成，拉长实验时间后，三组的输出吞吐都会靠近 192 token/s。即使某一组把单请求耗时减半，吞吐曲线也可能几乎重合。这时该看哪张表？

先看每个请求等了多久。再把到达率逐档调高，看哪一组开始积压、还能每秒交付多少条满足延迟要求的请求。最后才回到验证计数，解释加速或退化发生在哪里。

**实验进度**　离线脚本可用 Python 标准库运行。A100 和 C500 均待实测。下面的手算数字只用于核对公式。

## 1. 先从两条记录还原计时窗口

[10.7 的回放程序](../07-dynamic-speculation-and-adaptive-verification/gpu-lab.md)按计划到达顺序保存 `requests`。请求 `i` 从 0 编号，计划到达时刻相对第一条为 `1000 × i / QPS` 毫秒。`e2e_ms` 已包含脚本提交晚到的 `lag_ms`，再加一次会重复计时。

先把输出缩到三个 token，计划到达率取 100 请求/秒。设每条请求必须同时满足 TTFT ≤ 15 ms 和 TPOT ≤ 20 ms。

| 请求 | 计划到达 | TTFT | E2E | TPOT | 完成时刻 | 联合达标 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0 ms | 10 ms | 50 ms | (50−10)/2 = 20 ms | 50 ms | 是 |
| 1 | 10 ms | 18 ms | 30 ms | (30−18)/2 = 6 ms | 40 ms | 否，首 token 超时 |

请求 1 最后到达，却先返回。若只看数组末行，窗口会少算 10 ms。若把 E2E 相加，会把并发时间重复计算。这里取**首条计划到达到最后一条完成**的跨度，保留中途的空闲和最后的排空。

$$
T_{\rm ms} = \max_i \left(\frac{1000 i}{\lambda} + \mathrm{E2E}_{i,\rm ms}\right),
\qquad \lambda = \mathrm{QPS}.
$$

- 输出吞吐为 `6 / 0.050 = 120 token/s`。只数最终交付的输出 ID，不计输入、候选、拒绝项或超出停止条件的 token。
- 联合 goodput 为 `1 / 0.050 = 20 请求/秒`。在**同一条请求**上判定两项，再计数。若把 TPOT 门槛改成 10 ms，两项各有一条达标，交集却为空。
- 真实采集每条固定 96 个输出，TPOT 为 `(E2E−TTFT)/95`。同一次 `step()` 可能返回多个 token，单个请求的 TPOT 无法给出流式返回的最长停顿。

这与 [vLLM v0.34.0 逐请求判定多个 SLO](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/benchmarks/serve.py#L654-L693)及[用达标数除以整段时长](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/benchmarks/serve.py#L774-L782)的思路一致。这里的时间点来自本机引擎，包含提交延迟和排队，不含模型加载、图捕获、预热、网络和网关。线上复核时单独使用 [`vllm bench serve --goodput`](https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/#goodput)，记录客户端的计时边界。

## 2. 在 A100 上只改一个开关

沿用 [10.6 的两个模型快照](../06-other-draft-methods-and-parallel-proposals/gpu-lab.md)和 [10.7 的采集条件](../07-dynamic-speculation-and-adaptive-verification/gpu-lab.md#2-从-106-迁移到完整的解码图)。在 Linux 仓库根目录运行 Bash，环境为上游 vLLM 0.34.0，单张 A100，BF16、TP=1、`TRITON_ATTN`、`FULL_DECODE_ONLY`。关闭前缀缓存和异步调度。短提示轮流使用抄写题和解释题，贪心生成，忽略 EOS，固定输出长度。该实验不评估自然停止后的文本质量。

| 模式 | 相比哪组 | 实际改变 | 读结果时追问 |
| --- | --- | --- | --- |
| `target` | 同一轮、同一到达率的基线 | Qwen3-4B 独立生成 | 这一档是否已经排队？ |
| `fixed` | `target` | 增加 DSpark block7，验证排入本步的全部候选 | 少跑的目标步骤够支付起草、验证和调度开销吗？ |
| `adaptive` | `fixed` | 保持七位提案，打开自适应验证 | 减少的验证行有没有缩短尾延迟、增加达标请求？ |

`adaptive` 需要[完整解码图和允许设备端决定查询长度的后端](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/adaptive_verification/#requirements-and-limitations)。沿用 10.7 的 128 token 成本采样上下文。启动校验失败时保留日志，切换到 eager 会改变要验证的条件。这里先不加入动态 K，避免同时改变起草长度和验证预算。

**已有 10.7 记录**可直接跳到第 3 步。首次运行先用 64 条、单轮检查全流程。下面每个模式启动一个新进程，依次独占同一张卡。

```bash
set -euo pipefail
PART=docs/chapters/part-10-speculation
PROBE="$PART/07-dynamic-speculation-and-adaptive-verification/examples/measure_adaptive.py"
TARGET="$PWD/.local/models/qwen3-4b/1cfa9a7208912126459214e8b04321603b3df60c"
DRAFT="$PWD/.local/models/dspark-qwen3-4b/3457dff1417cb84927f6098a5fcb7cee85c934b7"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
mkdir -p .local/runs/part-10-speculation
OUT=$(mktemp -d .local/runs/part-10-speculation/09-gains-XXXXXX)
echo "$OUT"
nvidia-smi > "$OUT/device.txt"
python -m pip freeze > "$OUT/packages.txt"
git rev-parse HEAD > "$OUT/course-commit.txt"
printf '%s\n' "$TARGET" "$DRAFT" > "$OUT/models.txt"

N=64
ROUNDS=1
for ((r=1; r<=ROUNDS; r++)); do
  dir="$OUT/round-$r"
  mkdir "$dir"
  modes=(fixed adaptive)
  if ((r % 2 == 0)); then modes=(adaptive fixed); fi
  for q in 2 24 96; do
    opts=(--target "$TARGET" --draft "$DRAFT" --qps "$q" --requests "$N")
    baseline="$dir/target-$q.json"
    python "$PROBE" "${opts[@]}" --mode target --output "$baseline" \
      2>&1 | tee "$dir/target-$q.log"
    for mode in "${modes[@]}"; do
      python "$PROBE" "${opts[@]}" --mode "$mode" --baseline "$baseline" \
        --output "$dir/$mode-$q.json" 2>&1 | tee "$dir/$mode-$q.log"
    done
  done
done
```

这三档是探路值。低档观察单请求体验，中档寻找排队起点，高档观察积压。若三档的诊断批次都很小，向上补测。若最低档也在积压，向下补测。正式复测时从头执行本段，换成 `N=1000` 或更多、`ROUNDS=4` 或更多。固定目标先跑，轮换后两组次序。基线始终在前，频率、温度和同机负载仍可能形成顺序偏差，保留每轮结果。

## 3. 离线比较同一轮的三份 JSON

以下两项门槛是练习值。用于业务决策时应在实验前选定门槛，所有组共用。`--rates` 与实际采集的整数到达率一致。若沿用 10.7 的一轮结果，把 `"$OUT"/round-*` 换成包含 `target-2.json` 等文件的目录，例如 `.local/runs/part-10-speculation/07-adaptive/pilot-01`，同时将 `--output` 指向一个新文件。

```bash
COMPARE=docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/examples/compare_runs.py
python "$COMPARE" "$OUT"/round-* --rates 2 24 96 \
  --ttft-ms 200 --tpot-ms 20 --output "$OUT/comparison.json"
```

先核对设备、软件版本、图模式、提示 ID、到达率、请求数和每条输出长度。比较工具重新逐条核对计时输出与目标输出，并检查采集时的诊断比对结果。只要一条不一致，该组三份记录就无法通过。回到对应文件的 `mismatched_requests`，按请求序号找第一处分歧。报告里的设备名和软件版本无法证明三次用了相同的权重文件或同一张物理卡，复核时还需对照快照路径、设备记录和启动日志。

```bash
python - "$OUT/comparison.json" <<'PY'
import json, sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_bytes())
print("QPS round mode | lag99 TTFT95 TPOT95 E2E99 (ms) | tok/s good/s pass | A/V/S")
for qps, result in report["by_qps"].items():
    for dirname, trial in zip(report["trial_order"], result["trials"]):
        for mode, s in trial.items():
            d = s["diagnostic"]
            counts = "-" if d is None else f"{d['accepted']}/{d['verified']}/{d['scheduled']}"
            print(qps, Path(dirname).name, mode,
                  *(round(s[k], 2) for k in ("p99_lag_ms", "p95_ttft_ms", "p95_tpot_ms",
                                              "p99_e2e_ms", "output_tps", "goodput_rps")),
                  s["slo_pass"], counts)
PY
```

每个 `trials` 元素对应一轮。三组都用各自的窗口，最终输出数量相同，因此同轮 `output_speedup` 等于目标窗口除以本组窗口。`goodput_delta_rps` 是本组每秒达标请求数减去基线值。若基线为零，`goodput_ratio` 记为 `null`，仍可看差值。

打开 `paired_median` 时，先看清比较对象。

| 字段 | 同轮分子组 | 同轮基线组 | 要判断的影响 |
| --- | --- | --- | --- |
| `fixed` | 固定验证 | 纯目标 | 引入推测 |
| `adaptive` | 自适应验证 | 纯目标 | 启用整套方案 |
| `adaptive_vs_fixed` | 自适应验证 | 固定验证 | 只打开验证裁剪 |

先算同轮变化，再在**同一到达率**内取中位数。任一轮倍率缺失，该档的对应倍率中位数也为 `null`。第三行的逐轮值在 `trials[i].adaptive.vs_fixed`。两个相对纯目标的中位数相除，通常得不到第三行的结果。

## 4. 接受率上升，为什么上线结论还可能改变

`diagnostic` 来自按同一到达计划**另跑的一遍**。令 A 为接受数，V 为验证数，S 为调度数。脚本按步重算 S、V 并核对汇总，要求 `0 ≤ A ≤ V ≤ S`，固定验证另要求 `V = S`。`accepted_per_verified` 为 A/V，`accepted_per_scheduled` 为 A/S，空分母留空。若 A 仍是 8，V 从 14 降到 10，A/V 从约 57% 升到 80%，也可能只是裁掉了四个难以接受的位置。A 还是停止裁剪前的计数，不能直接当成多交付的输出。

两遍可能形成不同的批次。不要用诊断的 A 除以计时的秒数，也不要按步号把两遍拼成一条轨迹。按下面的顺序排查。

| 计时观察 | 回到哪份原始记录 | 可以下的结论 |
| --- | --- | --- |
| 低负载吞吐接近，TPOT 下降 | 同轮 TTFT、E2E 和到达间隔 | 可以报告该负载下的延迟改善，峰值容量仍需加压 |
| 输出吞吐增加，goodput 下降 | 比较 `slo_misses` 中仅 TTFT 超时、仅 TPOT 超时、两者都超时的请求数 | 三类互斥，与 `slo_pass` 相加应等于总请求数。先确认哪类超时增加，再决定是否启用 |
| A/V 上升，尾延迟无改善 | 对照诊断 `trace` 的 `target_rows_padded` 和 `batch` 分布 | 可能仍走相同图尺寸，需单独采 profile 验证算子耗时 |
| 高负载后半程 TTFT 持续上升 | 按到达顺序比较前后半段 TTFT 与 `lag_ms` | 若提交迟到也在增大，先用独立客户端复核。若已有积压，本轮排空吞吐不能当稳态容量 |

64 条请求的 P99 仅由最大的两条样本插值得到。报告中写明每档请求量、重复次数、SLO、逐轮波动和首次持续积压的到达率。若收益只出现在抄写题或低并发，结论也限定在该工作负载。

## 5. 在 C500 上复核

先在 [MACA 配套环境](../03-separate-draft-models/gpu-lab.md#3-c500-验证实际后端)记录卡型、驱动、镜像与 vLLM 分支，复现纯目标的输入 ID、到达计划和输出上限。再依次核对 [DSpark 固定提案](../06-other-draft-methods-and-parallel-proposals/gpu-lab.md#4-在-c500-确认哪些条件)、置信度头、变长查询、图回放、成本采样与设备端裁剪。每一步都与本卡目标输出核对。

10.7 采集器和本节三组比较入口限定 A100。若 C500 环境只能跑固定提案，保留本卡目标与固定两组，适配逐请求计时后可单独复用 `window_metrics`。缺少验证读数时将 V 和 A/V 记为未观测。不要把 A100 的成本表、延迟或基线搬到 C500 补齐缺项。
