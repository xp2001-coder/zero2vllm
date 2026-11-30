# 9.12 实验手册：切分、放置与精度预算

[正文](README.md) · [切分契约与 MoE 报告](parallel-report.md) · [练习与答案](exercises.md)

| 路线 | 当前证据 |
| --- | --- |
| CPU | 原量化 Linear 的 N/K 切分与重组、跨组拒绝、固定路由归并、精度消融已核验 |
| 单卡 A100 / C500 | 有固定源码与实机核验步骤，加载、数值、kernel 与时延待采 |
| 多卡 | 提供通信计量协议。CPU 的 rank、路由条数与字节均是模型计算 |

## 1. 重建 CPU 基线

在仓库根目录用 Python 3.11+ 和标准库运行：

```bash
python -m scripts.experiments.lesson0912
python -m unittest tests.quantization.test_tensor_parallel tests.quantization.test_moe -v
```

默认输出 `.local/runs/part-09-quantization/12-moe-parallel/cpu/summary.json`，可用 `--output-dir` 更换。公开基线记录金字、每个 rank 的输出、路由表与专家精度配置。 [公开结果](results/cpu-summary.json) · [TP 实现](../../../../zero2vllm/quantization/tensor_parallel.py) · [MoE 实现](../../../../zero2vllm/quantization/moe.py)

## 2. 复算 W4 的 pack、scale 与 bias

CPU 夹具逻辑形状 `W[7,13]`，沿 K 每 3 行一组，INT4 无符号 code 与非零 zero-point：

$$
q[k,n]=(k+2n)\bmod16,\quad s[g,n]=(1+g+n\bmod4)/16,\quad z[g,n]=(3+g+2n)\bmod16.
$$

选同一个 $X=[1,2,0,1,-1,0.5,-2]$，所有输出列的 bias 都为 0.25。量化参数在拆分前就固定。

| 对照 | 预期 |
| --- | --- |
| 原始 qweight code | 7 行 × 每行 2 U32，共 56 B |
| N 在 8 切 | 两个 shard 的 code 仍为 56 B |
| N 在 5 和 9 切 | 输出宽度 5、4、4。code 合计 84 B，rank 1 第一个 word 为 `0x00000eca` |
| K 在 3 和 6 切 | 输入长度 3、3、1，保持源组。第 0 输出列的本地部分和是 `[-7,-1,-6]/16` |
| K 在 4 切 | 切开源组，参考明确拒绝 |
| 拼接或归约后 | 两条路线与原量化 Linear 完全相等 |

用第 0 列检查 bias。部分和是 $-14/16=-0.875$，加一次为 $-0.625$。如果在三个 rank 的局部输出各加 0.25，再求和会变成 $-0.125$。对照 `wrong_bias_per_rank_output_n0`。在真实 GPU 上，归约顺序变化还可能引入小的浮点差，需用同 dtype、独立参考和预先设置的容差核对。

## 3. 手工复查路由与两种 EP 放置

从 CPU 报告的 `expert_placement` 读取五行 X、四个专家和两条 route。第 0 行输入为 `[2,3]`，选择专家 1 权重 0.25 和专家 0 权重 0.75。专家 1 产生 `[-3,2]`，专家 0 产生 `[4,3]`。逐元素按权重相加得 `[2.25,2.75]`。交换执行先后仍要按原 token 和权重归并。

| 放置 | 专家 0–3 所在 rank | Source→Destination 计数 | Rank 输入行 | 跨 rank 路由 |
| --- | --- | --- | --- | ---: |
| A | `[0,1,1,0]` | `[[3,3],[1,3]]` | `[4,6]` | 4 |
| B | `[0,0,1,1]` | `[[6,0],[2,2]]` | `[8,2]` | 2 |

矩阵的行是来源 rank，列是专家目标 rank。对角线是本地；其他项是跨 rank 路由。专家数相等的两个 rank，输入行可以很不同。按每条跨 rank 路由独立发送和返回 A16 二维向量估算，A 方案是 16 B 发送和 16 B 返回，B 是 8 B 和 8 B，未计路由 ID、权重或协议。这是手算 payload。在底层通信中，多路复用、padding 与 metadata 都会改变线上字节。

专家负载为 `[4,4,2,0]`。若每位专家用 4 行 tile，按 `ceil(rows/4)*4` 得 `[4,4,4,0]`，总共 12 行的几何容量。检查按专家、按 rank、按 kernel tile 这三种统计各回答什么。

## 4. 固定路由做同预算精度对照

用 seed 112、K=7、N=5、G=4，保持上面的路由与权重。这里刻意将专家 2 的权重范围放大，以便分辨路由频率与数值敏感度。量化为对称 W4 或 W8，scale 为 FP16。混合方案每次只升级一个专家。体积按 9.2 的按字节对齐的码和 scale 缓冲计算。

| 精度策略，专家 0–3 | 模型中的权重占用 | 对原浮点 MoE 的 MSE |
| --- | ---: | ---: |
| 全部 W4 | 152 B | 0.05348907 |
| 只把专家 0 改 W8 | 169 B | 0.05133784 |
| 只把专家 1 改 W8 | 169 B | 0.04902242 |
| 只把专家 2 改 W8 | 169 B | 0.00674899 |
| 只把专家 3 改 W8 | 169 B | 0.05348907 |
| 全部 W8 | 220 B | 0.00022292 |

专家 2 只有两行，在这个样张里却是更好的 169 B 选择。专家 3 这一批没有路由，升级仍要占空间。每种精度的按专家分组输出都与逐条路由、使用同一份重建权重的稠密参考相等。真实研究要用留出输入监测命中分布变化和误差，并检查不同位宽是否必须拆 kernel。

## 5. 单卡 A100：核对实际专家路径

进入固定的上游 vLLM v0.34.0 CUDA 环境，选已核查格式且能在目标 GPU 上加载的 MoE checkpoint。从 config 记录专家数、top-k、H、I 和量化方案。Qwen3-30B-A3B 在正文用于结构核算。实际用哪一版 checkpoint，要根据权重、KV、工作区和设备空间决定。

与 [9.11](../11-kv-cache-quantization-and-attention/lab.md) 一样单进程、单卡。假定本地已有符合条件的模型目录，以下用 Bash 启动。阈值与 dtype 应符合你的 checkpoint 与后端。

```bash
MODEL=/absolute/path/to/a-fitting-moe-checkpoint
OUT=.local/runs/part-09-quantization/12-moe-parallel/a100
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" --served-model-name moe-lab \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --tensor-parallel-size 1 --data-parallel-size 1 \
  --max-model-len 1024 --max-num-seqs 4 --enforce-eager \
  2>&1 | tee "$OUT/start.log"
```

另开终端，在同一地址做一次固定 prompt 的最小生成：

```bash
curl --fail http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"moe-lab","prompt":"Answer in one sentence: what is a matrix?","temperature":0,"max_tokens":16}'
```

若启动成功，可用固定 seed 采集请求压力。另开终端时重新设置上文的 `MODEL` 与 `OUT`。先并发 1，再改为 4，保留两个原始结果。

```bash
C=1
vllm bench serve --backend openai --host 127.0.0.1 --port 8000 \
  --endpoint /v1/completions --model moe-lab --tokenizer "$MODEL" \
  --dataset-name random --random-input-len 256 --random-output-len 32 \
  --random-range-ratio 0 --seed 12 --num-prompts 32 --max-concurrency "$C" \
  --request-rate inf --temperature 0 --ignore-eos \
  --save-result --save-detailed --result-dir "$OUT" --result-filename "c$C.json"
```

用启动日志与 profiler 定位本地 quantization method、权重 repack、router、排序、`w13`、激活、`w2` 和归约。在可控的层实验里保存固定输入与路由，先用同一份重建权重作数学参考。随后改变 M 或使用受控路由分布，对照各专家有效行、补齐后的行、分项时延和显存。请求并发与 layer 的实际 token 行数分别记录。Nsight Systems/Compute 可沿用 [9.9](../09-weight-only-gemv-gemm-and-tuning/lab.md)。A100 的这套 GPU 命令和结果留待真实运行。 [serve CLI](https://docs.vllm.ai/en/v0.34.0/cli/serve/) · [bench CLI](https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/) · [MoE backend 与模块分工](https://docs.vllm.ai/en/v0.34.0/design/fused_moe_modular_kernel/)

## 6. 单卡 C500 与未来多卡验证

C500 先在配套 MACA 镜像执行 `mx-smi`、`vllm --version` 与 `vllm serve --help`。保存镜像和依赖信息，选择该版本实际支持的 MoE scheme。先用 TP=1 的单卡组合核对加载，比对日志中的 WNA16 格式、dtype、repack 和 grouped kernel。用 mcTracer/mcProfiler 区分 dispatch 排序、expert matmul 和 combine。普通 CUDA 启动的变量和 kernel 结果由 A100 报告记录，MACA 环境按 [平台指南](../../../platforms/README.md) 配置。 [MetaX 发布说明](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html) · [MetaX quantized MoE 分派](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/model_executor/layers/fused_moe/fused_moe.py#L1241-L1314) · [沐曦 profiler](https://developer.metax-tech.com/doc?category_ids=61)

有多卡后才测 TP 的实际归约与 EP 的 dispatch/combine。先固定模型、精度、路由、消息和拓扑，再分别测本地 grouped GEMM、传输以及整体层时延。报告物理放置和逻辑专家映射、不同 rank 的 p95/最大工作量、发送/返回实际字节、实际 backend 和重叠。把数值、容量与性能证据填入 [切分契约与 MoE 报告](parallel-report.md)。
