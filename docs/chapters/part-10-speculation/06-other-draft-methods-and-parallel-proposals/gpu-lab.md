# 10.6 单卡实验 · 七个候选要填几个 mask

[本节正文](README.md) · [CPU 实验](lab.md) · [源码导读](source-walk.md) · [实验脚本](examples/run_vllm_dspark.py)

[DeepSpec 发布表](https://github.com/deepseek-ai/DeepSpec#released-checkpoints)将 `deepseek-ai/dspark_qwen3_4b_block7` 配给 `Qwen/Qwen3-4B`，训练数据由配套目标在非思考模式生成。这里先从两份实际配置推导查询布局，再在单卡上检查是否真的提到了第七位。**配置预检已在 CPU 上通过。A100 与 C500 的实机结果待补。**

## 1. 只下载两个配置文件

在仓库根目录用 Bash 和 Hugging Face CLI 下载。预检脚本只依赖 Python 3.11 或更高版本的标准库。

```bash
TREV=1cfa9a7208912126459214e8b04321603b3df60c
DREV=3457dff1417cb84927f6098a5fcb7cee85c934b7
TARGET="$PWD/.local/models/qwen3-4b/$TREV"
DRAFT="$PWD/.local/models/dspark-qwen3-4b/$DREV"
OUT="$PWD/.local/runs/part-10-speculation/06-dspark"
PROBE=docs/chapters/part-10-speculation/06-other-draft-methods-and-parallel-proposals/examples/run_vllm_dspark.py

hf download Qwen/Qwen3-4B config.json --revision "$TREV" --local-dir "$TARGET"
hf download deepseek-ai/dspark_qwen3_4b_block7 config.json --revision "$DREV" --local-dir "$DRAFT"
python "$PROBE" --target "$TARGET" --draft "$DRAFT" \
  --preflight-only --output "$OUT/preflight.json"
```

打开[目标配置](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json)和[草稿配置](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/blob/3457dff1417cb84927f6098a5fcb7cee85c934b7/config.json)，用下面三步核对脚本输出。脚本也会校验两份配置的原始字节摘要。若手工改过 JSON 排版，请恢复下载的原件。

1. 两份配置的 `model_type` 都是 `qwen3`。看 `architectures` 才能区分目标 `Qwen3ForCausalLM` 和草稿 `Qwen3DSparkModel`。前者有 36 层，后者有 5 层、`markov_rank=256`。沿[注册表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/registry.py#L699-L712)找到草稿类。
2. `target_layer_ids=[1,9,17,25,33]` 按零起始层号写入配置。[采集代码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py#L126-L131)对每项加一，得到 `[2,10,18,26,34]`。每个位置有五份 2,560 维向量，[拼接](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L417-L443)后投影的[输入宽度](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dflash.py#L125-L134)是 12,800。
3. `block_size=7` 指草稿块宽。快照没有给出 `sample_from_anchor`，上游 [DSpark 默认取 true](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L59-L68)。第 0 行读锚点，其余六行读 `mask_token_id=151669`。七行都贡献预测。[查询和采样下标](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L853-L899)能说明为什么不需要第七个 mask。

假设提示词最后一个位置是 39，已选锚点在 40。完整的一轮中，两边的输入如下。

| 执行阶段 | 输入位置 | 输入 token | 本次预测 |
| --- | --- | --- | --- |
| DSpark 查询块 | 40 至 46 | 锚点 + 6 个 mask | 41 至 47 的 7 个候选 |
| 目标因果验证 | 40 至 47 | 锚点 + 7 个候选 | 逐位验证，全部通过时位置 47 对应的最后一行还可给出位置 48 的 bonus |

可用[收录的预检报告](results/dspark-preflight.json)对照。两份 JSON 只够推导布局。是否加载了匹配的张量、是否调度过完整一轮，都需要另外检查。

## 2. 在 A100 比较关闭推测与 DSpark

使用 [vLLM v0.34.0 的 CUDA 环境](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)，沿用上一步变量。权重共约 10.83 GB，另外预留缓存和运行时显存。脚本在加载前流式核对[目标的三个分片](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)和[草稿的单个分片](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/tree/3457dff1417cb84927f6098a5fcb7cee85c934b7)的 SHA-256，基线组只查目标分片。

```bash
hf download Qwen/Qwen3-4B --revision "$TREV" --local-dir "$TARGET"
hf download deepseek-ai/dspark_qwen3_4b_block7 --revision "$DREV" --local-dir "$DRAFT"
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
set -o pipefail
mkdir -p "$OUT"
nvidia-smi | tee "$OUT/device.txt"
python "$PROBE" --target "$TARGET" --draft "$DRAFT" --k 0 \
  --output "$OUT/k0.json" 2>&1 | tee "$OUT/k0.log" &&
python "$PROBE" --target "$TARGET" --draft "$DRAFT" --k 7 \
  --baseline "$OUT/k0.json" --output "$OUT/k7.json" 2>&1 | tee "$OUT/k7.log"
```

两个进程都固定 BF16、TP=1、eager、单请求、关闭前缀缓存。按[目标模型的模板](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)设置 `enable_thinking=False`。用 Greedy 做输出 ID 回归，每题最多生成 96 项，保留正常停止条件。两道题分别做重复抄写和开放解释。每题预热一次，再测三次从 `generate()` 调用到返回的耗时，包含预填充、解码和接口开销。

- `--k 0` 是本脚本的基线标记。引擎收到 `speculative_config=None` 和 `per_request_spec_decode_metrics="none"`，符合[配置校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1665-L1672)。
- `--k 7` 显式选择 `method="dspark"` 和草稿目录，设 `num_speculative_tokens=7`、`draft_sample_method="greedy"`、`per_request_spec_decode_metrics="detailed"`。保持 `enable_adaptive_verification=False`。即使配置里有置信度头，这轮也[不按置信度裁剪](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L177-L185)。这有助于隔离本节关注的并行提案和顺序 Markov 采样。

## 3. 先核对生成，再看第七位

看 `k7.json` 的 `comparisons`。每题都需满足 `same_ids_and_stop` 和 `observed_seven`，否则该题不报加速比，脚本保留结果并以非零状态退出。前者核对输入、所有轮次的输出 ID、结束类型和停止原因。后者要求每次正式生成至少有一轮提出七个候选。**提到第七位与接受第七位需要分别计数。**

```bash
python - "$OUT/k7.json" <<'PY'
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_bytes())
for name, request in data["requests"].items():
    m = request["runs"][0]["metrics"]
    if not m or not m.get("per_step_drafted"):
        print(name, "missing per-step data")
        continue
    pairs = list(zip(m["per_step_drafted"], m["per_step_accepted"], strict=True))
    full = [a for d, a in pairs if d == 7]
    print(name, "rounds", len(pairs), "proposed_7", len(full),
          "reached_7", sum(a >= 6 for a in full), "accepted_7", full.count(7))
PY
```

例如四轮的 `(提出, 接受)` 分别是 `(7,5)、(7,6)、(7,7)、(2,1)`。第七位被提议三次，真正比较两次，通过一次。按提议算为 1/3，按比较算为 1/2，按总轮数算只多推进 1/4 个 token。这是手算数据。实测时以[逐轮数组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/stats.py#L388-L422)为准，不要把目标纠正和 bonus 记成草稿命中。

`offline_speedup` 是同一道题两组耗时中位数之比，基线作分子。若某题低于 1，先对照两题的首位拒绝数、完整通过数和实际输出长度，再用 profiler 拆开草稿前向、Markov 采样和目标验证。两个单请求样例不足以判断服务吞吐或尾延迟。

## 4. 在 C500 确认哪些条件

C500 可先完成第 1 步。在[配套 MACA 镜像](../03-separate-draft-models/gpu-lab.md#3-c500-验证实际后端)中另记 vLLM-MetaX、驱动、设备、runner 和 Attention 后端。上面的设备脚本限定上游 CUDA 版本及 A100。

[MetaX 支持表](https://vllm-metax.readthedocs.io/en/latest/models/supported_models.html)列有 `Qwen3ForCausalLM`，[v0.29.0 发行说明](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html)提到 DeepSeek-V4 的 DSpark。要确认这对 **Qwen3** 权重能运行，还需在所用镜像中逐项核对 `Qwen3DSparkModel` 注册、目标特征采集、非因果查询块和 Markov 头。先保留单卡目标基线，再在支持的版本上按相同输入 ID 运行推测组。若镜像只提供合计接受数，记录可用指标并注明缺少逐位证据。
