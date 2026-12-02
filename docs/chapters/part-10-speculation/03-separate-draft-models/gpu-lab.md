# 10.3 单卡实验 · 独立 Draft Model

[返回 10.3](README.md)

实验用 `Qwen3-8B` 做 target，`Qwen3-0.6B` 做 draft。同一张卡上先跑纯 target，再让 draft 每轮尝试提出 1、2、4 或 8 个 token。读出逐 token 的输出、各位置的接受次数，以及完整离线调用的耗时。A100 和 C500 均待实测，下面给出复现步骤和记录口径。 [vLLM v0.34.0 官方模型对与示例](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/speculative_decoding/draft_model.md#L3-L20)

## 1. 固定模型与 tokenizer

在 Linux 的仓库根目录运行命令。GPU 环境使用已经能在目标硬件导入相应 vLLM 和 PyTorch 的发行镜像。值 `TARGET`、`DRAFT` 指向本地模型快照目录，目录名使用 Hugging Face revision。若已有完整快照，可直接设置路径。下面两次下载包含完整模型权重。 [Qwen3-8B 快照](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) · [Qwen3-0.6B 快照](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

```bash
TARGET_REV=b968826d9c46dd6066d109eabc6255188de91218
DRAFT_REV=c1899de289a04d12100db370d81485cdf75e47ca
export TARGET="$PWD/.local/models/qwen3-8b/$TARGET_REV"
export DRAFT="$PWD/.local/models/qwen3-0.6b/$DRAFT_REV"
export RUNNER=docs/chapters/part-10-speculation/03-separate-draft-models/examples/run_vllm_draft.py

hf download Qwen/Qwen3-8B --revision "$TARGET_REV" --local-dir "$TARGET"
hf download Qwen/Qwen3-0.6B --revision "$DRAFT_REV" --local-dir "$DRAFT"

python "$RUNNER" --target "$TARGET" --draft "$DRAFT" \
  --preflight-only --output .local/lesson1003/tokenizers.json
```

[实验脚本](examples/run_vllm_draft.py) 的 `--preflight-only` 可以在有 Transformers 的 CPU 环境运行，也可以只下载两个 revision 的 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`。它检查完整的 token → ID 映射、特殊 token ID、模型配置 `vocab_size` 和四段文本的实际编码，并记录映射摘要。两个固定快照的 `tokenizer.json` 指向同一个 Hugging Face 对象，模型配置也都声明了 151936 个词表位置。下载后跑预检，可验证本地使用的确实是相符的 tokenizer。 [Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/tokenizer.json) · [Qwen3-0.6B tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json)

`vocab_size` 一样只说明输出的 ID 空间大小可能匹配。假设 draft 的 `ID=42` 对应 `猫`，target 的 `ID=42` 对应 `桥`，两个模型即使都有同样多的 logits，直接按数字比较也会把两个 token 当作同一个。 [v0.34.0 的词表大小校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1722-L1740)

这轮只用普通补全文本。脚本把 `prompt_token_ids` 直接提供给 vLLM，基线和草稿组吃进相同 ID，不套 chat template。以后测对话时，需要另外固定完整模板、thinking 选项、BOS/EOS、截断规则及渲染后的 ID，并核对两边为续写使用的是同一个前缀。

## 2. A100 从基线做起

使用上游 `vllm==0.34.0`，确认实际选到的卡名是 A100。C500 使用下一节独立的环境。`K=0` 的引擎配置完全关闭推测，`K>0` 传入 `method="draft_model"`、本地 draft 路径、`num_speculative_tokens=K`、`draft_tensor_parallel_size=1`。target 的 `tensor_parallel_size` 同为 1。 [官方单卡 CUDA 环境](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/) · [Draft TP 配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1530-L1551)

```bash
# 在对应 GPU 镜像的 Bash 中定义，后面的 C500 实验复用此函数。
set -o pipefail
export HF_HUB_OFFLINE=1

run_case() {
  local workload="$1" k="$2"
  python "$RUNNER" --target "$TARGET" --draft "$DRAFT" \
    --vllm-version "$VLLM_VERSION" --workload "$workload" --k "$k" \
    --output-tokens 64 --repeat 5 --gpu-memory-utilization 0.85 \
    --output "$OUT/$workload-k$k.json" 2>&1 | tee "$OUT/$workload-k$k.log"
}
```

```bash
export CUDA_VISIBLE_DEVICES=0  # 换成主机实际分配给你的 A100 索引
export VLLM_VERSION=0.34.0
mkdir -p .local/lesson1003
export OUT=$(mktemp -d .local/lesson1003/a100.XXXXXX)
nvidia-smi | tee "$OUT/device.txt"

run_case repeated 0 && run_case repeated 1
```

先核对这两份 JSON。`prompt_token_ids` 应相同，两组每次调用应生成相同的 64 个 token ID，K=1 应记录到正数的 `draft_steps`。若输出分叉，记下第一个分叉位置，检查该位置之前的前缀、终止条件、dtype，以及 target logits 的 top-2 差值。接近并列的 logits 可能受到低精度舍入和批形变化影响。核对通过后，再做扫参。

```bash
for k in 2 4 8; do
  run_case repeated "$k" || break
done
for k in 0 1 2 4 8; do
  run_case open "$k" || break
done
```

每条 `run_case` 启动一个独立进程，固定 FP16、最大上下文 1024、eager、无 Prefix Cache、greedy 与相同输出预算。先用该样本 warmup 一次，再逐次进行五次并发度为 1 的调用。`repeated` 和 `open` 与 10.2 使用相同的两段原始文本。各自对照自己的 K=0 结果，能观察同一 draft 遇到重复序列和开放续写时的差异。 [10.2 的查找类对照样本](../02-n-gram-and-suffix-methods/gpu-lab.md)

## 3. C500 验证实际后端

使用沐曦发布的 `vLLM-MetaX v0.29.0` 镜像和匹配的 MACA 3.9.0.x 软件栈。发布说明把 speculative-decoding 路径列为需要升级后复验的功能。先按发行方文档选镜像并挂载本仓库和两个模型目录。在分配到一张 C500 的容器里重新导出 `TARGET`、`DRAFT`、`RUNNER`，重新定义 `run_case`。用容器或调度系统分配单卡，脚本会检查 `torch.cuda.device_count()` 恰为 1。 [MetaX 0.29.0 发行说明与镜像](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html) · [MetaX 设备和容器核验](https://vllm-metax.readthedocs.io/en/latest/getting_started/deployment/en.html)

```bash
export VLLM_VERSION=0.29.0
mkdir -p .local/lesson1003
export OUT=$(mktemp -d .local/lesson1003/c500.XXXXXX)
mx-smi | tee "$OUT/device.txt"
python -c 'import torch, vllm; print(torch.__version__, vllm.__version__); print(torch.cuda.device_count(), torch.cuda.get_device_name(0))'

run_case repeated 0 && run_case repeated 1
```

保留镜像标签或 digest、MACA/驱动及插件版本、引擎日志中的 runner 与 Attention backend。如果基线成功而 K=1 在配置解析、加载草稿、分配 KV Cache 或首次生成时报错，保留日志中的第一个异常和发生阶段。若 K=1 能生成，先核对输出 ID 和正数的 `draft_steps`，再执行 A100 一节中的 K 扫描。计数缺失时，需要后端日志或适配后的指标来证实进入了草稿路径。此处使用 v0.29.0 的接口，结果在各自软件栈内做 K 对照。

## 4. 读取验收记录

| 记录 | 怎样解释 |
| --- | --- |
| `prompt_token_ids`、`completion_token_ids`、`finish_reason` | 对各个 repeat 逐 ID 对照 K=0，检查长度和终止原因 |
| `draft_steps`、`proposed_tokens`、`accepted_tokens` | 每次调用按 warmup 后的引擎计数差统计。`accepted_tokens / proposed_tokens` 取有效分母，末轮预算等因素可能改变每轮提案数 |
| `accepted_per_position` | 下标 0 表示第一个草稿位置，依次报告每个位置的接受数。用其除以 `draft_steps` 得到相对所有草稿轮的频率。估计到达该位置后的条件接受率还需对应位置的有效尝试数 |
| `offline_wall_seconds`、`median_offline_wall_seconds` | `generate()` 整次阻塞调用的时间，含 prefill、decode、草稿与主控开销。与同机器同样本的 K=0 比，使用 `median(T0) / median(TK)` |
| `engine_start_seconds`、`device_memory_snapshots` | 分别记录引擎初始化耗时，以及启动前、引擎就绪、生成后整卡显存使用量 |

计数名称沿用 v0.34.0 官方离线例子。`null` 表示无法取得计数差，只有成功读取到的 0 才表示观测为零。对每个 K 留下五次原始耗时。短请求的固定开销容易盖住 decode 变化，要提高置信度，可调换启动顺序、用不同进程复测，并追加更长的输出预算。 [v0.34.0 指标示例](https://docs.vllm.ai/en/v0.34.0/examples/features/speculative_decoding/) · [10.9 接受率与实际收益](../09-acceptance-rates-and-actual-gains/README.md)

显存快照通过 `torch.cuda.mem_get_info()` 取得整卡的空闲和总字节数，相减得到整卡占用。保持卡上只有这一项实验。单独保存 `nvidia-smi` 或 `mx-smi` 的设备快照和引擎初始化日志中的权重加载、可用 KV 容量与 block 数。引擎会按显存预算申请 KV 池，即使不同 K 的整卡占用接近，也可能出现 draft 多占一些常驻权重而 target 可用 KV 容量变小。测运行阶段的最高占用时额外做采样，并附采样周期和单位。 [PyTorch 显存查询](https://docs.pytorch.org/docs/stable/generated/torch.cuda.mem_get_info.html) · [NVIDIA SMI 查询选项](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

可以先用下面的命令定义已通过 ID 核对的候选集合，再讨论 K 与耗时的关系。

```bash
python - "$OUT" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
for workload in ("repeated", "open"):
    baseline_path = out / f"{workload}-k0.json"
    if not baseline_path.exists():
        continue
    baseline = json.loads(baseline_path.read_text())["measurement"]
    baseline_ids = baseline["records"][0]["completion_token_ids"]
    if len(baseline_ids) != baseline["output_tokens"] or any(
        row["completion_token_ids"] != baseline_ids or row["finish_reason"] != "length"
        for row in baseline["records"]
    ):
        raise ValueError(f"Inconsistent target-only baseline: {workload}")
    for k in (0, 1, 2, 4, 8):
        path = out / f"{workload}-k{k}.json"
        if not path.exists():
            continue
        run = json.loads(path.read_text())["measurement"]
        same = run["prompt_token_ids"] == baseline["prompt_token_ids"] and all(
            row["completion_token_ids"] == baseline_ids and row["finish_reason"] == "length"
            and len(baseline_ids) == run["output_tokens"] for row in run["records"]
        )
        observed_draft = any(
            (row["spec_counter_deltas"]["draft_steps"] or 0) > 0 for row in run["records"]
        )
        speedup = baseline["median_offline_wall_seconds"] / run["median_offline_wall_seconds"]
        speedup_label = f"{speedup:.3f}x" if same and (k == 0 or observed_draft) else "n/a"
        print(f"{workload:8} K={k}  ids_match={same}  draft_observed={observed_draft}"
              f"  offline_speedup={speedup_label}")
PY
```

最后读一次逐位置接受数。假设第一个位置常被接受，第四个位置很少被接受，扩 K 会把更多草稿计算投入后半段。后半段经常被丢弃时，验证少跑了多少轮，草稿又多跑了多少步？这两个问题要分别看计数，最终用 wall time 判定。若要对线上指标下结论，还需要固定到达率与并发的服务实验，报告 TTFT、TPOT、吞吐和尾延迟。
