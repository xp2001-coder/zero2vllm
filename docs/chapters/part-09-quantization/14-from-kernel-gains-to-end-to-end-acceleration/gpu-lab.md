# 9.14 单卡验收 · 从 Linear 到服务

[本节正文](README.md) · [CPU 实验](lab.md) · [9.13 单层探针](../13-integrating-quantization-into-vllm/gpu-lab.md)

本页是 Linux Bash 实机协议。A100 和 C500 的测量目前待执行。两张卡分别做组内对照，每组都包含未量化和 AWQ 两个 checkpoint。每次只启动一个模型进程，单卡 TP=1。报告中同时保留实验失败和 OOM。

## 1. 锁定平台、模型和试验变量

| 项目 | A100 | C500 |
| --- | --- | --- |
| 推理环境 | 上游 vLLM v0.34.0、与 wheel 匹配的 CUDA/PyTorch | vLLM-MetaX v0.29.0、vLLM v0.29.0、MACA 3.9.0 系列，核对发行镜像依赖 |
| 环境记录 | GPU 型号与显存、Driver、CUDA、wheel 来源或镜像 digest | GPU 型号与显存、Driver、MACA、插件提交、mcoplib、镜像 digest |
| AWQ Kernel | 记录自动选中类与 Nsight Systems 设备事件 | 记录插件类的模块名、实际设备库与 mcTracer 设备事件 |
| 共同变量 | 同一 tokenizer、FP16 activation、FP16 KV、单卡 TP1、相同调度参数和负载 | 同左，参数以镜像的帮助输出和启动日志实核 |

让两种权重在同一个已锁定的软件环境里运行，使用同一套客户端。安装和 GPU 探针沿用上一节；两个平台的实测数据各自归档。 [vLLM v0.34.0 GPU 安装](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/) · [MetaX v0.29.0 依赖矩阵](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html#2-versions-and-images)

未量化模型用官方 `Qwen/Qwen3-8B`，候选用官方 `Qwen/Qwen3-8B-AWQ`。两者运行时均显式指定 FP16。前者磁盘权重是 BF16，后者是 W4A16 GEMM、G128，具有 zero-point。这个对照回答“在各自正确部署的前提下，这两个官方产物的收益和代价是什么”。若要把结论限定为同一份原权重量化本身的影响，应从已下载的未量化 revision 重新导出，记录转换和校准合同后重复实验。 [未量化 revision](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) · [AWQ revision](https://huggingface.co/Qwen/Qwen3-8B-AWQ/tree/4da05a8edb55c6046cce958586c33b61da07bb79)

从课程仓库根目录执行。在 C500 环境把 `CARD914` 改为 `c500`。模型目录可下载一次，之后只读挂载到不同环境。

```bash
set -e -o pipefail
export CARD914=a100
export RUN914="$PWD/.local/runs/part-09-quantization/14-acceleration/$CARD914"
export MODELROOT914="$PWD/.local/models/09-14"
export BASE914="$MODELROOT914/qwen3-8b"
export AWQ914="$MODELROOT914/qwen3-8b-awq"
export PROBE913="$PWD/docs/chapters/part-09-quantization/13-integrating-quantization-into-vllm/examples/probe_awq_runtime.py"
mkdir -p "$RUN914" "$MODELROOT914"
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir "$BASE914"
hf download Qwen/Qwen3-8B-AWQ --revision 4da05a8edb55c6046cce958586c33b61da07bb79 --local-dir "$AWQ914"
sha256sum "$BASE914"/{config.json,tokenizer.json,model.safetensors.index.json,*.safetensors} \
    "$AWQ914"/{config.json,tokenizer.json,model.safetensors.index.json,*.safetensors} > "$RUN914/checkpoints.sha256"
vllm --version > "$RUN914/version.txt"
vllm serve --help > "$RUN914/serve-help.txt"
vllm bench latency --help > "$RUN914/latency-help.txt"
vllm bench serve --help > "$RUN914/bench-help.txt"
python -m pip show vllm torch > "$RUN914/packages.txt"
python -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))' \
    > "$RUN914/device.txt"
if [ "$CARD914" = a100 ]; then
    nvidia-smi > "$RUN914/driver.txt"
else
    mx-smi > "$RUN914/driver.txt"
    python -m pip show vllm-metax mcoplib >> "$RUN914/packages.txt"
fi
```

以下实验共用 baseline tokenizer。在线的 server 和 benchmark 客户端均传相同路径，离线 PPL 直接使用保存的 token IDs。激活和 KV 的实际 dtype、batch token 上限和图模式以日志为准。

## 2. 第一层 · 数值正确性

先在 AWQ 上执行上一节的目标层探针。它用同一量化 checkpoint 的原始 qweight、qzeros、scale 构造独立的反量化参考，比较的是实现误差。将未量化模型与 AWQ 之间的差异放到质量关卡评估。A100 使用自动选择，C500 使用其发布镜像的插件默认路径。

```bash
python "$PROBE913" "$AWQ914" --disk-only --output "$RUN914/layer-disk.json"
python "$PROBE913" "$AWQ914" --output "$RUN914/layer-device.json" \
    2>&1 | tee "$RUN914/layer-device.log"
```

9.13 探针以固定稀疏输入检查 `down_proj` 的所有输出列和 `M=1,17`。若针对图模式或大 M 做优化，把对应形状加到验证。C500 若未得到预期的插件模块名或设备 trace，保留实际结果并把该路径记为尚未验证。 [9.13 的设备验证方法](../13-integrating-quantization-into-vllm/gpu-lab.md)

## 3. 第二层 · 模型质量

PPL 从同一 token 序列的 conditional log probability 计算。每段第一个 token 缺少左文，跳过该位置，其后的真实 token 均参与打分。生成的一个辅助 token 只用于完成 API 调用。两段文字只验证打分链路。正式质量验收需固定评测集版本、样本 ID 和任务判分方式，并记录语域、长度分桶和校准数据隔离情况。 [vLLM v0.34.0 prompt logprobs](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/logprobs.py) · [vLLM v0.29.0 prompt logprobs](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/v1/engine/logprobs.py)

```bash
python - "$BASE914" "$RUN914/quality-tokens.json" <<'PY'
import json
import sys

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
sentences = [
    "The cache stores keys and values from earlier tokens.",
    "记录推理时延时，应把首次加载与稳态请求分开。",
]
token_ids = [tokenizer.encode(text, add_special_tokens=False) for text in sentences]
with open(sys.argv[2], "w", encoding="utf-8") as stream:
    json.dump({"texts": sentences, "token_ids": token_ids}, stream, ensure_ascii=False, indent=2)
PY

cat > "$RUN914/score-ppl.py" <<'PY'
import json
import math
import sys

from vllm import LLM, SamplingParams


def main():
    model, tokenizer, fixture, output = sys.argv[1:]
    with open(fixture, encoding="utf-8") as stream:
        sequences = json.load(stream)["token_ids"]
    engine = LLM(
        model=model, tokenizer=tokenizer, dtype="float16", tensor_parallel_size=1,
        max_model_len=256, enforce_eager=True, enable_prefix_caching=False,
        kv_cache_dtype="auto", kv_cache_memory_bytes=2147483648,
    )
    requests = [{"prompt_token_ids": ids} for ids in sequences]
    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1)
    rows = []
    for ids, result in zip(sequences, engine.generate(requests, params, use_tqdm=False), strict=True):
        assert list(result.prompt_token_ids) == ids
        assert len(result.prompt_logprobs) == len(ids)
        scores = [result.prompt_logprobs[pos][token].logprob for pos, token in enumerate(ids) if pos > 0]
        assert scores and all(math.isfinite(score) for score in scores)
        rows.append({"scored_token_ids": ids[1:], "negative_logprobs": [-score for score in scores]})
    all_nll = [score for row in rows for score in row["negative_logprobs"]]
    mean_nll = math.fsum(all_nll) / len(all_nll)
    with open(output, "w", encoding="utf-8") as stream:
        json.dump({"tokens": len(all_nll), "mean_nll": mean_nll,
                   "ppl": math.exp(mean_nll), "samples": rows}, stream, indent=2)


if __name__ == "__main__":
    main()
PY

for variant in fp16 awq; do
    model="$BASE914"
    if [ "$variant" = awq ]; then model="$AWQ914"; fi
    python "$RUN914/score-ppl.py" "$model" "$BASE914" \
        "$RUN914/quality-tokens.json" "$RUN914/quality-$variant.json" \
        2>&1 | tee "$RUN914/quality-$variant.log"
done
```

汇总时先对比打分位置和 token 数，再报 `PPL_AWQ / PPL_FP16 = exp(NLL_AWQ − NLL_FP16)`。长文本滑窗只统计新 token 的得分，重叠位置提供上下文。任务准确率按固定 prompt template、decode policy 与判分脚本独立验收。性能压测阶段移除 logprobs。

## 4. 第三层 · Kernel 和层级耗时

在不同 M 下观测同一个 GEMM 及它附近的 DQ、拷贝、临时 buffer 和 epilogue。保持 `(K,N)`、FP16 activation 和输入相同。用 9.13 的 `M=1,17` 启动 AWQ trace，再补充接近实际 prefill 的 M。要比较同一个 `down_proj`，FP16 也运行同样形状和激活，仅使用其对应的加载和执行方式。把完整 Linear 时间和设备事件放在同一份报告中，核对外置的 conversion 或拷贝。

- **A100**。使用 9.13 的 Nsight Systems/NVTX 步骤，核对 Repack 和 GEMM 是否出现在不同时间窗。若要看 HBM bytes、tensor 指令和 occupancy，按实测符号用 Nsight Compute 做单次选 kernel 采样，把报告与未采样的稳态时间分开。 [上游 profiling 文档](https://docs.vllm.ai/en/v0.34.0/contributing/profiling/)
- **C500**。用 9.13 的 mcTracer 路线，记录插件方法和 device events。若只能看到运行时 wrapper，保留 PID、调用范围、目标层和对应启动事件，把具体设备符号记为未解析。 [mcTracer 文档](https://developer.metax-tech.com/api/client/document/preview/995/split_files/mctracer.html)

下列探针用两种引擎的同一个目标层、同一个输入，取 CUDA Events 或兼容 API 的完整层耗时分布。A100 和 C500 的计时各自对照。`M=1,17,256` 只是形状扫描，实际服务中每次提交的 M 以 trace 为准。探针在 eager 环境使用层的正常 `forward`，计时窗口包含量化包装做的工作。做 profiler 采样时另外启动一次探针，独立保存事件名和时间。

```bash
cat > "$RUN914/measure-layer.py" <<'PY'
import json
import os
import statistics
import sys

import torch
from vllm import LLM


def timed_layer(model):
    layer = model.get_submodule("model.layers.0.mlp.down_proj")
    method = type(layer.quant_method)
    packed_weight = getattr(layer, "qweight", None)
    weight = layer.weight if packed_weight is None else packed_weight
    device = weight.device
    results = []
    with torch.cuda.device(device), torch.inference_mode():
        for m in (1, 17, 256):
            row = torch.arange(12288, device=device).remainder(31).sub(15)
            inputs = row.to(torch.float16).mul_(1 / 32).expand(m, -1).contiguous()
            for _ in range(20):
                layer(inputs)
            torch.cuda.synchronize(device)
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(50)]
            for start, end in events:
                start.record()
                layer(inputs)
                end.record()
            torch.cuda.synchronize(device)
            times = [start.elapsed_time(end) for start, end in events]
            results.append({"m": m, "k": 12288, "n": 4096,
                            "times_ms": times, "median_ms": statistics.median(times)})
    return {"pid": os.getpid(), "method": f"{method.__module__}.{method.__qualname__}",
            "results": results}


if __name__ == "__main__":
    model, tokenizer, output = sys.argv[1:]
    engine = LLM(
        model=model, tokenizer=tokenizer, dtype="float16", tensor_parallel_size=1,
        max_model_len=256, enforce_eager=True, enable_prefix_caching=False,
        kv_cache_dtype="auto", kv_cache_memory_bytes=2147483648,
    )
    worker, = engine.apply_model(timed_layer)
    with open(output, "w", encoding="utf-8") as stream:
        json.dump(worker, stream, indent=2)
PY

for variant in fp16 awq; do
    model="$BASE914"
    if [ "$variant" = awq ]; then model="$AWQ914"; fi
    python "$RUN914/measure-layer.py" "$model" "$BASE914" "$RUN914/layer-time-$variant.json" \
        2>&1 | tee "$RUN914/layer-time-$variant.log"
done
```

用 trace 对照单层路径、完整 prefill、连续 decode 的第一段和稳定阶段。独立保留每个平台的原始时间数组和选中方法。CPU 侧提交时长无法代表计算完成时长。

## 5. 第四层 · 整模型、KV 与启动

先固定 2 GiB KV 预算，并在各组保持相同 cache dtype 和 block size。分别记录权重的常驻显存、加载峰值和 KV 容量。启动日志里的 KV block 数和 token 容量可核对估算。设备监视器的已使用显存还包括 reserve、上下文和工作区，每秒采样得到的最大值是峰值下界。比较固定显存预算内的最大吞吐时，另开实验，将启动选项的 `--kv-cache-memory-bytes` 换成相同 `--gpu-memory-utilization 0.85`，重新记录分到的 cache 容量。 [v0.34.0 CacheConfig](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py) · [v0.29.0 CacheConfig](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/config/cache.py)

运行离线端到端 latency sweep。两种模型顺序执行，并使用相同引擎选项。短输出档缩短了 decode 占比，仍包含首 token 采样和调用开销。阶段耗时应从对应 trace 取得。

```bash
for variant in fp16 awq; do
    model="$BASE914"
    if [ "$variant" = awq ]; then model="$AWQ914"; fi
    for shape in '2048 1 1' '128 128 1' '512 128 8'; do
        read -r input output batch <<< "$shape"
        tag=$(printf '%s-i%s-o%s-b%s' "$variant" "$input" "$output" "$batch")
        vllm bench latency --model "$model" --tokenizer "$BASE914" --dtype float16 \
            --tensor-parallel-size 1 --enforce-eager --no-enable-prefix-caching \
            --kv-cache-dtype auto --kv-cache-memory-bytes 2147483648 \
            --max-model-len 4096 --max-num-seqs 32 --max-num-batched-tokens 4096 \
            --input-len "$input" --output-len "$output" --batch-size "$batch" \
            --seed 914 --num-iters-warmup 10 --num-iters 30 \
            --output-json "$RUN914/model-$tag.json" 2>&1 | tee "$RUN914/model-$tag.log"
    done
done
```

两版离线 latency 的计时循环从加载和 warmup 之后开始，内置采样用 `temperature=1.0` 和 `ignore_eos=True`。**启动**单独测，从创建进程到 `/health` 首次可达，保存加载、Repack、KV 初始化和编译或图捕获的日志。若要拆 Repack 时间，把一次诊断运行的 `process_weights_after_loading()` 区间与设备事件对齐。双方采用相同文件缓存条件，记录是暖缓存还是冷缓存。 [v0.34.0 latency 实现](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/benchmarks/latency.py) · [v0.29.0 latency 实现](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/benchmarks/latency.py)

## 6. 第五层 · 在线负载和 Goodput

每个平台先跑 `fp16`，停止服务后换成 `awq`。两个终端均设置第一节的路径变量和相同的 `VAR914`。这里保留 eager 作为机制对照。若交付部署报告，在双方支持的图模式下各跑一组，单独归档。

```bash
export VAR914=fp16
model="$BASE914"
if [ "$VAR914" = awq ]; then model="$AWQ914"; fi
date +%s.%N > "$RUN914/$VAR914-start.txt"
vllm serve "$model" --tokenizer "$BASE914" --served-model-name lesson914 \
    --host 127.0.0.1 --port 8000 --dtype float16 --tensor-parallel-size 1 \
    --generation-config vllm --enforce-eager --no-enable-prefix-caching \
    --kv-cache-dtype auto --kv-cache-memory-bytes 2147483648 \
    --max-model-len 4096 --max-num-seqs 32 --max-num-batched-tokens 4096 \
    2>&1 | tee "$RUN914/$VAR914-server.log"
```

先确认端口空闲，在另一个终端启动下列轮询，然后启动服务。每秒轮询带来约一个采样周期的分辨率。下列选项取自上游两版，C500 还要核对发行镜像的帮助输出。长输入/短输出与短输入/长输出两档固定长度采样范围，实际 token 数以服务返回或测量结果为准。1000 ms TTFT 和 50 ms TPOT 是教学门槛，换成业务门槛后双方用同一值。 [v0.34.0 bench serve](https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/) · [v0.29.0 bench serve](https://docs.vllm.ai/en/v0.29.0/cli/bench/serve/)

```bash
export VAR914=fp16
ready=false
for attempt in $(seq 1 600); do
    if curl --silent --fail http://127.0.0.1:8000/health >/dev/null; then
        date +%s.%N > "$RUN914/$VAR914-ready.txt"
        ready=true
        break
    fi
    sleep 1
done
if [ "$ready" = false ]; then
    echo "Service did not become ready; check the startup log." >&2
    exit 1
fi
curl --silent --show-error --fail http://127.0.0.1:8000/v1/models \
    > "$RUN914/$VAR914-models.json"
for shape in '2048 32' '128 128'; do
    read -r input output <<< "$shape"
    for rate in 2 8 16; do
        for trial in 1 2 3; do
            tag=$(printf '%s-i%s-o%s-r%s-t%s' "$VAR914" "$input" "$output" "$rate" "$trial")
            vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
                --endpoint /v1/completions --model lesson914 --tokenizer "$BASE914" \
                --dataset-name random --random-input-len "$input" \
                --random-output-len "$output" --random-range-ratio 0 \
                --seed 914 --num-prompts 256 --num-warmups 16 --request-rate "$rate" \
                --temperature 0 --ignore-eos --goodput ttft:1000 tpot:50 \
                --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
                --save-result --save-detailed --result-dir "$RUN914" \
                --result-filename "serving-$tag.json" 2>&1 | tee "$RUN914/serving-$tag.log"
        done
    done
done
```

种子固定同一客户端版本的采样，实际发送间隔仍受客户端进程和负载影响。按相同请求数、长度、实际发送规则和错误记录确认可比性。每个档位保留三次试验的独立结果，报告中位数和波动范围。若差异接近波动或出现热降频，再交换两种模型的执行顺序重复。若基线在相同预算下 OOM，记录该档不可运行，并单列 AWQ 可部署的证据。

要验证时间严格对齐、漏发和超时的影响，按 [13.2 的客户端协议](../../part-13-disaggregation/02-isolated-measurement-and-workload-protocol/README.md) 保留请求级到达与完成记录。当前两版 bench 按成功输出统计延迟，失败应另报数量和实际请求分母。单 token 输出的 TPOT 与 SSE 多 token 聚合也需注明口径。joint Goodput 数的是同时达到 TTFT/TPOT 的成功请求，除以观测时长。两个边际 P95 无法得出联合达标人数。 [v0.34.0 指标实现](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/benchmarks/serve.py) · [v0.29.0 指标实现](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/benchmarks/serve.py)

## 7. 每张卡分别签收

| 关卡 | 报告至少包含 | 判读 |
| --- | --- | --- |
| 数值 | checkpoint 哈希、真实设备方法、独立 DQ 参考、容差与失败位置 | 验证实现与布局正确性 |
| 质量 | 共用 token IDs、NLL/PPL、按业务约定的任务准确率及评测范围 | 确认精度损失是否在预算内 |
| Kernel | `(M,K,N)`、选中实例、M sweep、完整层时间、采样证据 | 确定收益来自哪一项 |
| Model | 拉起时间、装载峰值、稳态权重/KV、prefill/decode、离线 JSON | 分离启动成本与稳态时间 |
| Serving | 固定预算、实际到达档、请求数、失败率、TTFT/TPOT/ITL 尾延迟、token/s 和 joint Goodput | 判断目标负载是否真正可用 |

合并式服务的在线结果可用于定位瓶颈。更新 P/D 集群配比还需按 [Part 13](../../part-13-disaggregation/README.md)，在实际 P 和 D 角色、同一 token 分布、SLO 和传输协议下重测容量。
