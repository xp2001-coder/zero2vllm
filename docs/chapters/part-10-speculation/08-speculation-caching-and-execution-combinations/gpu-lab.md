# 10.8 单卡实验 · 取消一条请求后，下一条读到了谁的前缀？

[本节正文](README.md) · [CPU 实验](lab.md) · [源码导读](source-walk.md) · [单卡检查脚本](examples/check_cache_recovery.py)

两个人把同一份库存表交给模型。A 要求逐行复述，B 要求解释两列的关系。A 生成到一半被取消。接着 B 发来问题，最后 A 又从头提交了一次。B 能复用多少个 token？A 重试时会不会接着上一次的半句话写？

这个实验把两个问题放在同一次引擎运行里。A 与 B 共享足够多的完整块，最后的指令不同。我们希望看到 B 有前缀命中，同时希望 B 的输出和它单独运行时逐个 ID 一致。只检验其中一项，既可能漏掉缓存污染，也可能误把完全没有命中的运行当成通过。

**设备验证进度**　已离线检查参数、请求流转和结果判定。A100 与沐曦 C500 的模型执行均待实测。以下计数例子用于手算，不是设备报告。

## 1. 在同一进程内制造一次可定位的中断

沿用 [10.6 的 Qwen3-4B 和 DSpark block7](../06-other-draft-methods-and-parallel-proposals/gpu-lab.md)，固定上游 vLLM `0.34.0`，单卡 BF16，TP、DP、PP 均为 1。脚本按非思考模板把两个问题分别编码，保存 `prompt_token_ids`。即使问题里两段文字看起来相同，也要比较实际 ID。分词器可能把公共部分最后一个字和后面的标点合并。

| 模式 | 七项推测 | 自动前缀缓存 APC | 目标解码完整图 | 异步调度 | 请求顺序 |
| --- | --- | --- | --- | --- | --- |
| `target` | 关 | 关 | 关 | 关 | B → A，各自生成完整答案 |
| `spec` | 开 | 关 | 关 | 关 | 取消 A-old → B → A |
| `apc` | 开 | 开 | 关 | 关 | 同上 |
| `graph` | 开 | 开 | 开 | 关 | 同上 |
| `async` | 开 | 开 | 开 | 开 | 同上 |

每组启动独立进程。组内复用同一个引擎，前端每次只有一条活跃请求。中途不重启、不清空前缀缓存，也不事先拿 A 或 B 做预热。否则 B 的命中可能来自预热请求。所有推测组都关闭 10.7 的自适应验证，消除验证前主动裁剪的影响。

1. 用外部 ID `A-old` 提交 A。读取累计输出，看到首个长度达到 9 且尚未结束的结果就取消。推测解码可能一次返回多个 token，恰好停在第 9 个并无保证。保留取消前收到的所有 ID。
2. 立即提交 B。比较 B 的缓存命中长度与两个输入的最长公共前缀，逐个核对它与 `target` 中 B 的输出。
3. 用新 ID `A` 重新提交原始 A 的全部提示词。不要把之前收到的半段答案附加进去。比较完整 A 和基线，同时检查取消前的输出是否是基线 A 的前缀。

每次要求生成 96 个 token，使用 Greedy 和 `ignore_eos=True`，完整请求必须以 `length` 结束。这样能将结束边界固定在同一位置。越过自然 EOS 的文本不用于评价答案质量。

## 2. 在 A100 上执行

使用 Linux Bash，在仓库根目录操作。先按 [10.6 第 1、2 步](../06-other-draft-methods-and-parallel-proposals/gpu-lab.md)准备两份完整快照。脚本复用上一节的 SHA-256 检查，`target` 组也需草稿的 `config.json`，但不会加载草稿权重。选择分配给你的单卡，使用新的结果目录。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
TARGET="$PWD/.local/models/qwen3-4b/1cfa9a7208912126459214e8b04321603b3df60c"
DRAFT="$PWD/.local/models/dspark-qwen3-4b/3457dff1417cb84927f6098a5fcb7cee85c934b7"
PROBE=docs/chapters/part-10-speculation/08-speculation-caching-and-execution-combinations/examples/check_cache_recovery.py
OUT="$PWD/.local/runs/part-10-speculation/08-cache-recovery/trial-01"
mkdir -p "$OUT"
nvidia-smi > "$OUT/device.txt"
python "$PROBE" --help
opts=(--target "$TARGET" --draft "$DRAFT")
python "$PROBE" "${opts[@]}" --mode target --output "$OUT/target.json" \
  2>&1 | tee "$OUT/target.log"

for mode in spec apc graph async; do
  python "$PROBE" "${opts[@]}" --mode "$mode" --baseline "$OUT/target.json" \
    --output "$OUT/$mode.json" 2>&1 | tee "$OUT/$mode.log"
done
```

`spec` 用同步 eager 执行。`apc` 只增加缓存复用。`graph` 关闭 eager，请求 [`FULL_DECODE_ONLY`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L129-L145)，并由脚本检查启动后的图配置。`async` 再打开 `async_scheduling`。四组使用相同的 `TRITON_ATTN` 配置和 `uni` 执行器。[TRITON_ATTN 的图支持级别](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/triton_attn.py#L94-L100) · [单进程执行器的异步调度声明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/uniproc_executor.py#L156-L158)

如果某组以非零状态退出，`pipefail` 会使整个循环在这一组停下。若得到 JSON，先读 `errors`。若启动或执行中途抛出异常，保留对应的日志，重新运行时换一个结果目录。不要把未运行的后续模式填成通过。`target` 和 `spec` 同时改变了推测方式和取消场景，首次分歧出现在这里时，可先用 10.6 的无取消实验排查模型配对。

## 3. 读一份验收记录

```bash
python - "$OUT" <<'PY'
from pathlib import Path
import json
import sys

for path in sorted(Path(sys.argv[1]).glob("*.json")):
    record = json.loads(path.read_bytes())
    print(path.stem, "shared", record["common"], "block", record["block_size"],
          "FULL replays", len(record["graph_rows"]), "errors", record["errors"])
    if "cancelled" in record:
        old = record["cancelled"]
        print("  A-old tokens", len(old["ids"]), "pending", old["pending_batches"])
    for name, row in record["completed"].items():
        m = row["metrics"]
        steps = list(zip(m.get("per_step_drafted", []), m.get("per_step_accepted", [])))
        print(" ", name, "cached", row["cached"], "finish", row["finish"],
              "drafted/accepted", steps[:6],
              "first rejection before a later verify",
              next((i for i, (d, a) in enumerate(steps[:-1]) if a < d), None))
PY
```

### B 读了多少旧内容

`common` 是 A 和 B 从头开始相同的 token 数。`block_size` 是运行时调度器的块大小。`completed.B.cached` 来自 [RequestOutput.num_cached_tokens](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/output_processor.py#L462-L475)，其来源是[首次预填充的计数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1290-L1297)。本实验没有接入远程 KV 传输，且 B 之前只提交过 A-old。于是 B 的命中数量不应超过 `common`。

假设公共前缀有 101 项、块大小为 16，单看完整块，前 6 块共 96 项有机会复用。第 7 块跨过了两条请求的分歧点。若 B 报告 112 项命中，应检查是否有额外预热、读错了请求或错误复用了后缀。即使 96 项都可复用，也可能因为淘汰等原因实际只命中一部分。脚本对开启 APC 的两条完整请求都要求观察到正的命中。零命中表示本次没有覆盖想测的路径。

重试 A 时，A-old 的整个输入都可能已算过。仍需[重新计算最后一个输入位置来产生 logits](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_manager.py#L311-L329)。因此对 A 检查 `0 < cached < len(prompt_A)`，不能把 B 的 `common` 上限套到 A 上。另请注意，[这版 DSpark 与 EAGLE 的草稿 KV 依赖不同](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1767-L1778)，换起草器后要重新核对块哈希与尾块策略。

### 怎样确认发生过拒绝，之后又继续生成

开启 `per_request_spec_decode_metrics="detailed"` 后，从[完整请求结束时附带的统计](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/output_processor.py#L520-L531)中读取 [`per_step_drafted` 和 `per_step_accepted`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/stats.py#L388-L422)。两列记录有草稿并且有采样输出的验证步骤，不能把数组下标当作 `engine.step()` 的调用编号。A-old 被取消，没有要求它提供完整统计。

例如两列分别为 `[7, 7, 7]` 和 `[2, 7, 1]`。第一条记录中，两个候选通过，后五项没有提交，随后又经历了两轮验证。最后一条记录要特别小心，调度器[先统计验收](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2392-L2431)，再[逐个处理停止条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2884-L2903)。脚本要求 A、B 各出现至少一次七项提议，并且两条请求中至少一条出现过**未全接受后又有下一次验证**。这样才能检查后续输出是否沿着纠正后的前缀继续。

### 完整图真的回放了吗

`graph_mode` 记录图配置。`graph_rows` 只在[目标 Runner 调用 `run_fullgraph`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2118-L2129)并返回时追加描述符中的行数，底层的[实际回放调用在这里](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/cudagraph_utils.py#L604-L617)。列表包含有填充的图尺寸，覆盖这一组所有请求。它不包括草稿模型自己的图，也不提供逐请求的有效 KV 长度。为了排除只完成了捕获却没有回放的情况，`graph` 和 `async` 都要求它非空。

### 取消时，旧请求还有在途结果吗

`LLMEngine.add_request` 返回[内部 ID](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/llm_engine.py#L286-L300)，它与传入的 `A-old` [可能不同](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/input_processor.py#L342-L359)。脚本在取消前用内部 ID 检查 [EngineCore 的批次队列](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L774-L830)，统计仍携带本请求调度记录、尚未由引擎消费的批次。`async` 组要求 `pending_batches > 0`。这证明结果处理仍有积压，无法单凭它判断 GPU 当时是否还在执行内核。

取消时传外部 ID 列表 `engine.abort_request(["A-old"])`。调用返回后，单卡、同进程环境中的 [`has_unfinished_requests()`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/llm_engine.py#L200-L227) 可以立即为假，因为[前端已经移除对应请求](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/output_processor.py#L630-L643)。这与旧批次还有待处理的结果并不矛盾。读取下一条请求时，检查调度器[如何处理已取消请求的迟到结果](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2373-L2385)。脚本遇到错误的外部请求 ID 会立即报错。这个实验能验证对外输出和取消后复用，不能证明具体物理页在某个时刻已释放或清零。

## 4. 出现差异时怎样缩小范围

| 最早出现问题的地方 | 下一步排查 |
| --- | --- |
| `A-old` 的前缀与基线不符 | 对照实际模板 ID、模型修订、分片摘要和采样参数。分歧发生在取消之前 |
| `spec` 一致，`apc` 的 B 首次分歧 | 保存第一个不同 ID 的下标，对照公共前缀、命中长度和第一块需重算的位置 |
| `apc` 一致，`graph` 出现差异 | 检查图尺寸与有效 query、位置、块表的更新。仅有图回放次数还定位不到具体内核 |
| 仅 `async` 失败 | 同时检查 `pending_batches`、被取消的内部 ID 和完成请求的输出 ID，核对哪些旧结果被丢弃 |

贪心结果在不同执行形状下也可能因近似并列的 logits 出现差异。定位首个不同位置后，可在完全相同的已确认前缀上单独复算下一步，比较前两名 logits 的间距。先保留原始失败再做消融，不能从一次不一致直接推断发生了 KV 污染。

## 5. 沐曦 C500 的复核顺序

脚本直接读取上游同进程 Runner，限定单张 A100。C500 先按 [10.3 的 MACA 环境检查](../03-separate-draft-models/gpu-lab.md#3-c500-验证实际后端)保存镜像、驱动和实际后端，再按 [10.6 的 DSpark 检查](../06-other-draft-methods-and-parallel-proposals/gpu-lab.md#4-在-c500-确认哪些条件)分别核对模型加载、草稿执行和验证计数。

可以直接复用本脚本生成的两份输入 ID 和请求顺序。先在本卡上跑独立目标基线，再依次加入该版本支持的推测、前缀缓存、图执行和异步调度。对应后端若没有逐请求命中或可观测的图回放入口，记录为未观测，附第一个无法复核的阶段。不同卡各自比较同一软件栈内的基线，避免把设备间差异当作回滚失败。
