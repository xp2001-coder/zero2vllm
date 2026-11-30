# 9.11 实验手册：分页正确性、容量与长上下文对照

[正文](README.md) · [报告模板](kv-report.md) · [练习与答案](exercises.md)

| 路线 | 当前证据 |
| --- | --- |
| CPU 标准库 | 分页 GQA、K/V 独立量化、因果截止与解析容量已通过 |
| A100 | 固定 vLLM 版本的同后端启动与 bench 方案，GPU 数据待采 |
| C500 | 已定位 MetaX 对应写读与后端注册，实际安装和性能待上卡 |
| 固定 token 检索探针 | 以模拟服务验证协议和配对逻辑，实际模型输出待验收 |

## 1. 重建 28 组 CPU 对照

在仓库根目录使用 Python 3.11+：

```bash
python -m scripts.experiments.lesson0911
python -m unittest tests.quantization.test_kv_cache -v
```

报告默认在 `.local/runs/part-09-quantization/11-kv-cache/cpu/summary.json`，可通过 `--output-dir` 改路径。用 $B=8,H_q=4,H_{\rm kv}=2,D=8$ 构造一个单层、单序列缓存。先追加 7 个 token，再追加 2 个跨过页边界，随后增长到 65 个。对 1、7、8、9、17、33、65 七个可见前缀，分别测浮点、K INT8、V INT8、K/V INT8。四种模式都复用同一个 query 和原始 K/V。 [CPU 结果](results/cpu-summary.json) · [缓存代码](../../../../zero2vllm/quantization/kv_cache.py)

逐页在线 softmax 和相同重建 KV 的稠密 GQA 的最大差约为 $2.22\times10^{-16}$。追加后再读旧的 `[0,7)` 输出保持一致。显示量化差时，各方案对照同一份原始浮点 KV：

| 方案 | 65 个 token 时的分配字节 | 在可见前缀 65 的 Attention 最大绝对差 |
| --- | ---: | ---: |
| 浮点 K/V，按 A16 计容量 | 4608 | 约 $10^{-16}$ |
| 只量化 K | 4032 | 0.00113654 |
| 只量化 V | 4032 | 0.00174895 |
| 两者都量化 | 3456 | 0.00209019 |

这些值来自 9 页、72 个 slot 的教学缓存，计入 K/V 的 FP32 scale。逻辑大小与 Python 的实际内存或 GPU 轴对齐分别处理。65 个 token 时 INT8 有效数据加 scale 是 3120 B，分配为 3456 B，差额是 7 个尾槽。这些 Attention 差值只用于核对该 fixture 的量化影响。

## 2. 手算 scale 放置与因果截止

在仓库根目录的 Python 交互环境执行：

```python
from math import e, isclose
from zero2vllm.quantization.kv_cache import QuantizedKVCache

cache = QuantizedKVCache(1, kv_heads=1, head_dim=1, scale_dtype="float64")
assert cache.append([[[1]], [[2]]], [[[1]], [[3]]]) == (0, 2)
correct = cache.attention([[1]])[0][0]
assert isclose(correct, (1 + 3 * e) / (1 + e), abs_tol=1e-12)
assert cache.attention([[1]], upto=1) == [[1.0]]
```

末行表示只看 token 0。第二个 token 在缓存里，却超出当前 query 的因果截止。尝试手算如果对两个页分别 softmax 再等权平均，结果为何会变为 2。接着对照报告的 `scale_placement_witness`。忽略 K scale 在这个样例里也会得到 2，因此排错时还要核对原始 logits，区分误差来源。

## 3. 单卡 A100：固定 backend 与 KV 池

选一个在机器上可运行的 **vLLM v0.34.0** CUDA 镜像，固定同一模型 revision 和 tokenizer。以本地 Qwen3-8B 权重路径为例，CUDA 只暴露一张设备。先用 BF16 和 `KV=auto` 启动，再结束该服务，使用 `KV=int8_per_token_head` 重启。每次只运行一个实例。以下以 2 GiB KV 池做容量对照，该预算值应在模型和工作区占用之外留有足够空间。 [v0.34.0 serve CLI](https://docs.vllm.ai/en/v0.34.0/cli/serve/) · [Attention backend 表](https://docs.vllm.ai/en/v0.34.0/design/attention_backends/)

```bash
MODEL=/absolute/path/to/Qwen3-8B
OUT=.local/runs/part-09-quantization/11-kv-cache/a100
KV=auto
mkdir -p "$OUT"
set -o pipefail
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" --served-model-name kv-lab \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --attention-backend TRITON_ATTN --block-size 16 --kv-cache-dtype "$KV" \
  --kv-cache-memory-bytes 2147483648 --max-model-len 4352 \
  --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --enable-chunked-prefill --disable-prefix-caching --enforce-eager \
  2>&1 | tee "$OUT/start-$KV.log"
```

确认启动日志的实际 backend、cache dtype、页大小和可容纳的缓存 token 数。固定 v0.34.0 的 A100 Triton 对照只用以上两种 cache dtype。若另看 FP8 KV，先检查目标 FlashInfer Native 的可用性，并在同一 FlashInfer backend 上做自己的 A16/FP8 对照。保留 scale 的来源和 Q dtype。 [Triton 初始化限制](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L475-L498)

## 4. 区分算子对照与容量压力

另开 Bash，设相同的 `MODEL`、`OUT` 和当前服务的 `KV`。先用单请求并发，再用同样命令改 `C=8` 观察固定池内的容量压力。请求长度和随机生成规则保持一致。核对实际 prompt 及完成 token 数。 [v0.34.0 bench serve CLI](https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/)

```bash
C=1
vllm bench serve --backend openai --host 127.0.0.1 --port 8000 \
  --endpoint /v1/completions --model kv-lab --tokenizer "$MODEL" \
  --dataset-name random --random-input-len 4096 --random-output-len 128 \
  --random-range-ratio 0 --seed 11 --num-prompts 64 --num-warmups 4 \
  --max-concurrency "$C" --request-rate inf --temperature 0 --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --save-result --save-detailed --result-dir "$OUT" --result-filename "$KV-c$C.json"
```

低并发时，比较两边都可驻留的相同负载。并发提高后，记录实到请求数、抢占、完成率、峰值驻留与 TTFT/TPOT。在容量压力大时，加速可能来自调度减少重算与等待。若要看相同逻辑容量的算子差异，另做一轮调整 KV 池到两边启动报告拥有同样的可用 slot，再测低负载。在 [报告](kv-report.md) 中分开这两种问题。

Prefill 对照可把 `--random-output-len` 改为 1，分别测试输入长度 512、2048、4096，观察 TTFT 并在 timeline 分出写缓存和 Attention。Decode 采用较长固定输出，记录 TPOT、ITL 和不同历史长度的内核。TTFT 包含排队等环节，TPOT 也含其他生成计算。对照算子 profiler 时，保留记录 cache 更新、scale/DQ、Attention 核心与 split 合并的 trace。 [CUDA profiling 方法](../09-weight-only-gemv-gemm-and-tuning/lab.md)

## 5. 固定 token ID 重放检索样本

从仍在运行的 `auto` 基线服务生成一次 fixture，只用本机环回端点。探针以 tokenizer 处理题干、干扰文本和证据段，再拼成确切长度的 token ID 序列。深度参数按可用于填充的区间定义，报告同时保留证据起始的真实 token 下标。两种 KV 运行使用同一份文件。 [探针源码](examples/probe_retrieval.py) · [vLLM 完成请求的 token ID 字段](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/openai/completion/protocol.py)

```bash
probe=docs/chapters/part-09-quantization/11-kv-cache-quantization-and-attention/examples/probe_retrieval.py
python "$probe" prepare --model kv-lab --lengths 1024 4096 --depths 0.1 0.5 0.9 \
  --trials 3 --output "$OUT/retrieval-fixture.json"
python "$probe" run --model kv-lab --fixture "$OUT/retrieval-fixture.json" \
  --logprobs --output "$OUT/quality-auto.json"
```

切换到量化 KV 的服务后重放。保留相同的 seed、max tokens 和 greedy 设置。

```bash
python "$probe" run --model kv-lab --fixture "$OUT/retrieval-fixture.json" \
  --logprobs --baseline "$OUT/quality-auto.json" --output "$OUT/quality-int8.json"
```

脚本要求 API 回传相同 prompt token IDs 与计数。支持这些字段的服务才能进入配对质量统计。检查完成、失败及精确答案；首 token 的 logprob 只在同一个 ID 上比较。合成检索容易受 prompt、模型指令能力和证据位置影响，先看浮点基线能否做对各层样本。真实长上下文质量再用固定任务或 teacher-forced NLL，锁定计分 token ID 和有效位置，报告长度分桶和样本数。性能 bench 使用自己的运行记录。

## 6. 单卡 C500：核对实际安装的后端

先按 [平台环境模板](../../../platforms/README.md) 固定 MACA、PyTorch、vLLM-MetaX 和库版本，记录 `mx-smi` 和 `vllm serve --help`。从 `auto` 基线启动。用当前镜像支持的后端名称与 cache dtype 检查日志，确认固定 MetaX 源码中找到的 per-token/head 分支是否命中。C500 的可用 cache dtype 应由目标镜像和设备一并证明。 [MetaX v0.29.0 发布说明](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html) · [固定 MetaX Triton 源码](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/v1/attention/backends/triton_attn.py#L275-L316)

```bash
mx-smi
python -m scripts.environment.collect --output .local/runs/part-09-quantization/11-kv-cache/c500/environment.json
```

使用 mcTracer 核对写缓存、Attention 或额外转换的调用，用 mcProfiler 测该平台相应的内存与计算信号。性能和质量可复用相同长度、并发和统计协议，实际设备的版本、命令、结果单独保存。 [沐曦性能工具](https://developer.metax-tech.com/doc?category_ids=61)
