# 10.4 单卡实验 · 核对 EAGLE-3 配对与实际接受

[返回 10.4](README.md) · [源码导读](source-walk.md)

这节使用两份公开 checkpoint。在单卡上先测目标模型的 Greedy 基线，然后保持相同输入和采样，观察 EAGLE-3 在不同草稿长度下的输出、接受记录和耗时。A100 与 C500 的实机结果均待补。课程固定的是上游 vLLM v0.34.0 的 EAGLE-3 路径。树状候选和跨分支可见性见 [CPU 实验](lab.md)。 [vLLM v0.34.0 EAGLE 文档](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/eagle/)

## 1. 固定模型，先读配置

| 角色 | 模型 |
| --- | --- |
| 目标模型 | [Qwen/Qwen3-8B @ b968826](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) |
| 训练配套的 EAGLE-3 | [RedHatAI/Qwen3-8B-speculator.eagle3 @ 0d74703](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/tree/0d7470377560f4c9827a0816d7ecc0d23f0e0b1c) |

模型卡给出的 verifier 正是 Qwen3-8B，训练使用其对话模板并关闭 thinking。实验按同样的模式渲染输入。草稿自身使用一层 Llama 风格 decoder，融合输入的 target hidden size 为 4,096。局部输出词表为 32,000，输入侧使用目标的 151,936 维词表。这里应检查映射后的目标 token ID。即使另一个模型恰好有相同的隐藏维度和词表大小，也需要核对它是否为 checkpoint 声明的 verifier。 [目标配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) · [草稿配置](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/blob/0d7470377560f4c9827a0816d7ecc0d23f0e0b1c/config.json) · [草稿发布说明](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/blob/0d7470377560f4c9827a0816d7ecc0d23f0e0b1c/README.md)

以下命令从 Linux 的课程仓库根目录运行。第一组命令只下载两份配置。`--preflight-only` 可直接用 Python 3.11 或更高版本执行。

```bash
TARGET_REV=b968826d9c46dd6066d109eabc6255188de91218
DRAFT_REV=0d7470377560f4c9827a0816d7ecc0d23f0e0b1c
TARGET="$PWD/.local/models/qwen3-8b/$TARGET_REV"
DRAFT="$PWD/.local/models/qwen3-8b-eagle3/$DRAFT_REV"
PROBE=docs/chapters/part-10-speculation/04-eagle-and-eagle3/examples/run_vllm_eagle3.py
OUT="$PWD/.local/runs/part-10-speculation/04-eagle3"

hf download Qwen/Qwen3-8B config.json --revision "$TARGET_REV" --local-dir "$TARGET"
hf download RedHatAI/Qwen3-8B-speculator.eagle3 config.json \
  --revision "$DRAFT_REV" --local-dir "$DRAFT"
python "$PROBE" --target "$TARGET" --draft "$DRAFT" \
  --preflight-only --output "$OUT/config-only.json"
```

已经有草稿权重时，[探针](examples/run_vllm_eagle3.py) 还会从文件头读取 `fc.weight` 的 `[4096, 12288]`、`lm_head.weight` 的 `[32000, 4096]` 和 `d2t` 的 `[32000]`，然后只读偏移表的数据，检查 `target_id = draft_id + d2t[draft_id]` 是否在合法范围内且无重复。检查既能在纯 CPU 上完成，也避免加载草稿层权重。`draft_weights: null` 表示只有配置时跳过了文件检查。保留两个配置的 SHA-256，并从上述 revision 对应的本地目录加载。形状和范围检查通过后，还要由推理实验验证实际输出和接受行为。 [上游词表映射源码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/llama_eagle3.py#L368-L386)

## 2. A100 上按 K=0、1、3、5 启动

在已经可用的 Linux CUDA 环境中使用上游 `vllm==0.34.0`。下面的 `hf download` 会下载完整权重。如果复用 10.3 的目标快照，确认目录仍是对应 revision。实验固定单卡、BF16、TP=1、eager、无 Prefix Cache，以及 2,048 token 上下文。先用 K=1 确认完整路径，再运行发布方示例里的 K=3 和更长的 K=5。 [上游 CUDA 安装](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/) · [发布方 TP1 与 K=3 示例](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/blob/0d7470377560f4c9827a0816d7ecc0d23f0e0b1c/README.md#use-with-vllm)

```bash
hf download Qwen/Qwen3-8B --revision "$TARGET_REV" --local-dir "$TARGET"
hf download RedHatAI/Qwen3-8B-speculator.eagle3 config.json model.safetensors \
  --revision "$DRAFT_REV" --local-dir "$DRAFT"

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
mkdir -p "$OUT"
set -o pipefail
nvidia-smi | tee "$OUT/device.txt"

python "$PROBE" --target "$TARGET" --draft "$DRAFT" \
  --preflight-only --output "$OUT/preflight.json"

run_case() {
  local k="$1"
  shift
  python "$PROBE" --target "$TARGET" --draft "$DRAFT" \
    --k "$k" --output-tokens 96 --repeats 3 --output "$OUT/k$k.json" "$@" \
    2>&1 | tee "$OUT/k$k.log"
}

run_case 0 &&
  run_case 1 --baseline "$OUT/k0.json" &&
  run_case 3 --baseline "$OUT/k0.json" &&
  run_case 5 --baseline "$OUT/k0.json"
```

每个 K 都启动新进程，两个 prompts 用目标 tokenizer 渲染，一条中文解释、一条代码题。两组都允许自然结束。每个 prompt 有一次预热和三次正式调用。墙钟时间覆盖一次阻塞的 `generate()`，因此含 prefill、decode、草稿及主控开销，模型加载位于计时区间之外。上线评估可参照 [10.9 的验收思路](../09-acceptance-rates-and-actual-gains/README.md)另测同并发下的 TTFT、TPOT 与吞吐。

## 3. 先读正确性，再读收益

在 `comparisons` 里核对两个 prompt 的 `same_tokens_and_stop` 和 `draft_observed`。前者逐次检查输入 ID、输出 ID、停止原因和结束类型，后者要求每个正式请求都有正数的 `num_spec_steps`。两项都通过才给中位墙钟加速比。若提前退出，检查该组 JSON 和日志，以第一个不同的 token 位置或错误阶段为排查入口。

基线关闭推测时将 `per_request_spec_decode_metrics` 设为 `none`，否则 vLLM 0.34.0 会在[初始化校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1665-L1672)时报错。推测组设为 `detailed`，每次调用记录 `CompletionOutput.spec_decode_metrics`。对照下表及原始统计。 [逐请求统计文档](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/acceptance_metrics/) · [固定统计源码](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/metrics/stats.py#L397-L422)

| 字段 | 怎样读 |
| --- | --- |
| `per_step_drafted`、`per_step_accepted` | 逐验证轮的提案数和接受数。输出结束前一轮可能短于 K |
| `acceptance_histogram[j]` | 接受 j 个草稿的轮数。看 j=0 的频率及高 j 尾部 |
| `draft_acceptance_rate` | 总接受草稿数 / 总提案数 |
| `mean_acceptance_length` | 上游口径为 `1 + num_accepted_draft_tokens / num_spec_steps`。API 实际返回的 token 数从 `token_ids` 读 |
| `offline_speedup` | 同一 prompt 的基线中位耗时除以当前中位耗时。样本仅覆盖单请求与固定环境 |

例子。若连续三轮的草稿数是 `[3, 3, 1]`，接受数是 `[0, 2, 1]`，草稿接受率为 `3/7`。第 2 个位置只在前两轮有机会，接受一次，对应 `1/2`。如果只看通过第 1 个候选且曾提出第 2 个候选的轮次，只有中间一轮达到，条件接受率为 `1/1`。试用这两个分母对照 K 增大后后几个位置是否值得继续提议。

## 4. C500 先确认发行版和最小能力

先按设备配套的 MetaX 镜像运行目标模型。使用该镜像的 `--help`、发行说明及引擎日志确认是否有 EAGLE-3 proposer、能否提供辅助隐藏态，以及能否识别这份 RedHat 配置。三个入口均确认后，保留相同 tokenizer、prompt ID 和单卡设置，加 K=1 复跑。A100 脚本固定上游版本与逐请求指标接口，C500 用对应发行版的入口及指标口径单独记录。若指标缺失，可保留 proposer 的运行日志，并从该版本公布的引擎计数核实实际草稿轮。 [MetaX v0.29.0 发行说明](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html) · [10.3 的 C500 环境核验方法](../03-separate-draft-models/gpu-lab.md#3-c500-验证实际后端)

验收记录至少包含镜像或包版本、设备与 Attention 后端、两份 checkpoint revision、配对检查、每组输入输出与终止信息。遇到配置、隐藏态采集、权重或首次执行异常时，记录第一个错误和所在阶段。A100 与 C500 分别留表，各自只在 baseline 与推测组都完成后解释差值。
