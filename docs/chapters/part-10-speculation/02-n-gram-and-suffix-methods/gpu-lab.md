# 10.2 单卡实验 · 查找路径与 Greedy 对照

[正文](README.md) · [固定源码](source-walk.md) · [CPU 实验](lab.md)

这里提供 A100 的固定上游流程，以及 C500 的独立核验步骤。目标是验证每种模式可以生成完整输出，且比较时用同一个目标模型、精度、token 输入和输出预算。以下设备命令等待实机执行。 [环境记录规范](../../../platforms/README.md)

## 1. 设定对照组

准备一个能够在单卡以 FP16 加载的本地模型快照。可沿用 9.14 固定的未量化小测试输入和模型版本，也可以选择较小的稠密模型。所有模式使用同一个目录，并记录模型、tokenizer revision 及文件摘要。A100 用上游 `vllm==0.34.0`，先核对 CUDA/PyTorch 和单 GPU 可见性。测试脚本用 eager 关闭图捕获，Suffix 的全局 corpus 与 adaptive verification 均关闭，两个条件可在后续独立实验中开启。 [9.14 版本和产物核对](../../part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/gpu-lab.md) · [固定上游 Suffix 配置](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/suffix/)

使用 Bash，从课程仓库根目录执行。下面的 `MODEL` 需指向实际快照。

```bash
set -euo pipefail
export MODEL=/path/to/local/model-snapshot
export RUN1002="$PWD/.local/runs/part-10-speculation/02-prompt-lookup/a100"
PROBE=docs/chapters/part-10-speculation/02-n-gram-and-suffix-methods/examples/run_vllm_lookup.py
mkdir -p "$RUN1002"
nvidia-smi > "$RUN1002/device.txt"
python -m pip show vllm torch > "$RUN1002/packages.txt"
{
  sha256sum "$MODEL/config.json"
  for file in tokenizer.json tokenizer_config.json; do
    if [ -f "$MODEL/$file" ]; then sha256sum "$MODEL/$file"; fi
  done
} > "$RUN1002/model-files.sha256"

for workload in repeated open; do
  for method in baseline ngram ngram_gpu suffix; do
    python "$PROBE" --model "$MODEL" --workload "$workload" --method "$method" \
      --output "$RUN1002/$workload-$method.json" 2>&1 | tee "$RUN1002/$workload-$method.log"
  done
done
```

每个进程只测一组，以避免跨组复用状态。脚本将 prompt 编码成 token IDs，固定 Greedy、最多 32 token、ignore EOS 和一次同输入预热。重复文本与开放文本代表不同的工作负载，各自配相应的 target-only 基线。真实模型的输出模式需从结果观察。 [设备探针](examples/run_vllm_lookup.py)

## 2. 对齐输出、计数和失败

用下面的命令复核所有候选的输入与输出。若某个模式启动失败，保留首个错误、安装栈与已完成的结果。不能成功得到的 JSON 在报告中记为未验证。

```bash
python - "$RUN1002" <<'PY'
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
for workload in ("repeated", "open"):
    baseline = json.loads((directory / f"{workload}-baseline.json").read_text(encoding="utf-8"))
    for method in ("ngram", "ngram_gpu", "suffix"):
        run = json.loads((directory / f"{workload}-{method}.json").read_text(encoding="utf-8"))
        assert run["prompt_token_ids"] == baseline["prompt_token_ids"], (workload, method)
        print(workload, method, {
            "same_greedy_ids": run["completion_token_ids"] == baseline["completion_token_ids"],
            "counter_deltas": run["spec_counter_deltas"],
            "wall_seconds": run["offline_wall_seconds"],
        })
PY
```

对不一致的结果，先定位第一个不同的 ID，再记录目标 logits 或 logprobs 是否接近 tie，核对量化格式、输出处理、调度及数值路径。设备上的浮点计算和 batch 形状也可能影响 Greedy 边界。

`get_metrics()` 采集前后快照的差。重点看 `vllm:spec_decode_num_drafts`、`vllm:spec_decode_num_draft_tokens` 与 `vllm:spec_decode_num_accepted_tokens`。接受/草稿可用于对比本次运行的实际候选，但宽度填充已经可能包含在指标内。验证过的槽位与匹配到的历史延续要用源码标记或调试日志分开确认。单次离线 wall time 只作功能检查，正式比较还要做 warmup、重复、形状和并发扫描。 [官方指标读取例子](https://docs.vllm.ai/en/v0.34.0/examples/features/speculative_decoding/) · [性能验收](../09-acceptance-rates-and-actual-gains/README.md)

## 3. C500 独立确认

沿用配套 vLLM-MetaX 与 MACA 栈，保存 `mx-smi`、镜像 digest、`pip show vllm vllm-metax torch` 和实际启用的模型 Runner。如果用的是 vLLM-MetaX 0.29.0，先跑 FP16 target-only 基线，再核对安装版本中的 `ngram` 注册及选中实现。上游 0.29.0 的匹配顺序可能与本节 A100 路径不同。

若当前发行镜像确认支持 `ngram`，使用同一探针分别跑 `--method baseline` 和 `--method ngram`，输出到独立 C500 目录，核对 token 级一致性与可用计数。要测试它的 `ngram_gpu` 或 `suffix` 时，按对应发行版核对选项和实现。上面的 0.34.0 参数对应固定上游实现。 [MetaX v0.29.0 软件栈](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html) · [版本间的查找差异](source-walk.md)
