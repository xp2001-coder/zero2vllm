# 10.5 单卡实验 · 只下载两个 JSON，先判断能否测试 MTP

[返回 10.5](README.md) · [CPU 实验](lab.md) · [源码导读](source-walk.md) · [实验脚本](examples/run_vllm_mtp.py)

拿到一份标有 MTP 的模型，先找出预测层的权重，再考虑给它多少显存。这里选 [Qwen/Qwen3.5-0.8B 的固定快照](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。它只有一个 MTP 层。把草稿上限从 1 调到 2 后，第 2 个位置能有多少次机会？又有多少次真的被接受？

配置和索引已在 CPU 上做过[预检](results/qwen35-preflight.json)。下文给出 A100 的测量方法与 C500 的核验步骤，两张卡均待实测。

## 1. 在普通电脑上查清楚权重属于谁

以下 Bash 命令从课程仓库根目录运行。下载使用 Hugging Face CLI，预检只需要 Python 3.11 或更高版本。先取配置和索引，合计约 54 KB。

```bash
REV=2fc06364715b967f1860aea9cf38778875588b17
TARGET="$PWD/.local/models/qwen3.5-0.8b/$REV"
PROBE=docs/chapters/part-10-speculation/05-mtp-and-native-multi-token-prediction/examples/run_vllm_mtp.py
OUT="$PWD/.local/runs/part-10-speculation/05-mtp"

hf download Qwen/Qwen3.5-0.8B config.json model.safetensors.index.json \
  --revision "$REV" --local-dir "$TARGET"
python "$PROBE" --target "$TARGET" --preflight-only --output "$OUT/index.json"
cat "$OUT/index.json"
```

对着 [config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json) 和 [权重索引](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors.index.json) 查三个问题。

| 想确认什么 | 查哪里 | 此快照的结果 |
| --- | --- | --- |
| 目标模型要管理哪些状态 | `text_config.layer_types` | 24 层里有 18 层线性注意力、6 层全注意力。两种状态都要跟随接受前缀 |
| 草稿有几组参数 | `text_config.mtp_num_hidden_layers` 和 `weight_map` | 一层。共有 15 个 `mtp.*` 张量，层号只有 `mtp.layers.0` |
| 输入嵌入从哪里来 | `mtp_use_dedicated_embeddings` 和 `model.language_model.embed_tokens.weight` | 专属嵌入开关为 false，索引中有主干的嵌入权重。两路输入还有各自的 `mtp.pre_fc_norm_*.weight` |

再找 `mtp.fc.weight`。嵌入和隐藏态各有 1,024 维，拼接成 2,048 维，投影回 1,024 维。按 PyTorch 线性层的 `[out, in]` 约定，单卡应看到 `[1024, 2048]`。这是按[固定版本投影层定义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/mtp.py#L80-L88)推导的形状。索引只提供名称和分片位置。

第一次输出里的 `weight_sha256: null` 表示尚未校验权重文件。有完整分片时，探针会流式计算 SHA-256，并与[发布方给出的文件摘要](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors-00001-of-00001.safetensors)比对。若想验证错误分支，可以在临时副本的索引中移除 `mtp.fc.weight` 再预检。此时层数仍是 1，探针会明确指出缺失的参数名。

## 2. 在一张 A100 上跑同一组输入

使用已能运行 [vLLM v0.34.0 的 CUDA 环境](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)。继续沿用上一步的变量。完整快照约 1.77 GB。下载后先查实际形状，下面的 `get_slice` 只读张量元数据。

```bash
hf download Qwen/Qwen3.5-0.8B --revision "$REV" --local-dir "$TARGET"
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
mkdir -p "$OUT"
python "$PROBE" --target "$TARGET" --preflight-only --output "$OUT/preflight.json"
python - "$TARGET" <<'PY'
from pathlib import Path
import sys
from safetensors import safe_open

shard = Path(sys.argv[1]) / "model.safetensors-00001-of-00001.safetensors"
with safe_open(str(shard), framework="pt", device="cpu") as f:
    print("mtp.fc.weight", f.get_slice("mtp.fc.weight").get_shape())
PY
```

每组用新进程。K=0 时传 `speculative_config=None`，并将 `per_request_spec_decode_metrics` 设为 `"none"`，否则会触发[上游配置检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1665-L1672)。K=1、2 时传 `{"method": "mtp", "num_speculative_tokens": K}`，将逐请求统计调至 `"detailed"`。Qwen 的预测层就在同一份快照中。K=2 会再次使用同一层，留意启动日志中关于多步预测的提示。 [上游 MTP 用法](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/mtp/) · [预测层选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/mtp.py#L135-L153)

```bash
set -o pipefail
nvidia-smi | tee "$OUT/device.txt"
run_mtp() {
  local k="$1"
  shift
  python "$PROBE" --target "$TARGET" --k "$k" --output "$OUT/k$k.json" "$@" \
    2>&1 | tee "$OUT/k$k.log"
}
run_mtp 0 &&
  run_mtp 1 --baseline "$OUT/k0.json" &&
  run_mtp 2 --baseline "$OUT/k0.json"
```

脚本固定 BF16、TP=1、纯文本、eager、单请求、关闭前缀缓存与 thinking。两道题分别要求重复句子和解释缓存。每题预热一次，再独立调用三次，Greedy 最多生成 96 个 token，允许自然结束。每次计时从调用 `generate()` 到返回，覆盖 prefill 与 decode，排除权重校验、加载和预热。

## 3. 第 2 位究竟值不值得算

先看各组 `comparisons`。同一道题必须满足以下两项，脚本才会给出基线中位耗时除以当前中位耗时的 `offline_speedup`。任一题失败会保留报告，并以非零状态退出。

- `same_tokens_and_stop` 检查两组的输入 ID、每次的输出 ID、结束类型和停止原因。遇到差异，先找第一个分叉的 token，再检查输入模板、数值精度及拒绝后的状态。
- `k_observed` 要求每次正式请求里至少有一轮提到了第 K 位。该位全部被拒仍算提出过。若日志显示启用了 MTP 却没看到提案，检查输出是否过早终止、配置是否生效、逐请求统计是否开启。

逐题查看一次正式请求，保留原始计数。

```bash
python - "$OUT/k2.json" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
for name, request in report["requests"].items():
    run = request["runs"][0]
    print(name, report["comparisons"][name])
    print(run["metrics"]["per_step_drafted"], run["metrics"]["per_step_accepted"])
    print(run["positions"])
PY
```

用一组**手算数据**练习读表。在 CPU 实验的三轮计数后加一轮，只提出一位且被接受。这时 `per_step_drafted` 为 `[2, 2, 2, 1]`，`per_step_accepted` 为 `[1, 2, 0, 1]`。一轮只接受连续前缀。到达第 j 位的条件是本轮至少提出 j 个候选，且前 j−1 位均已通过。

| 位置 | 提出 proposed | 到达 reached | 接受 accepted | accepted / proposed | accepted / reached |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 4 | 3 | 3/4 | 3/4 |
| 2 | 3 | 2 | 1 | 1/3 | 1/2 |

第三轮一开始就拒绝了。第 2 位花了计算量，却没有机会贡献 token。第四轮只提了一个候选，第 2 位的两个分母都不加一。没有到达样本时条件接受率记为 `null`。把两行接受数和提出数分别相加，就能核对整体草稿接受率 `4/7`。计数来自[调度器处理的验证轮](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2392-L2431)，[逐轮数组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/stats.py#L388-L422)不含额外的 correction 或 bonus。最终向用户返回了多少 token，应直接数 `token_ids`。

最后按题分别比较 K=1 和 K=2。第 2 位贡献了多少次接受？多跑一次预测层后，整次请求的中位耗时有没有下降？同一条 Greedy 提示重复三次可以观察计时波动，不能当成三条独立语料来推断普遍接受率。

## 4. C500 先确认混合模型和 MTP 组合

C500 可以先做第 1 步。上面的测量脚本固定上游 A100 环境。C500 实机应使用配套 MACA 镜像，记录设备、驱动、vLLM-MetaX 版本和实际后端。以 [MetaX v0.29.0 发行说明](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html)和[支持列表](https://vllm-metax.readthedocs.io/en/latest/models/supported_models.html)为例，其他家族的 MTP 记录不足以确认这个 Qwen 快照在 C500 上可用。

先按[单卡环境核验步骤](../03-separate-draft-models/gpu-lab.md#3-c500-验证实际后端)确认镜像，依次测试目标模型、K=1 和 K=2。保留相同的输入 ID 和停止条件，检查线性注意力状态更新、MTP 权重加载与实际提案计数。缺少逐轮数组时，只报告发行版能提供的计数，不能用总体接受率倒推第 2 位的条件接受率。两张卡各自和自己的 K=0 比较。
