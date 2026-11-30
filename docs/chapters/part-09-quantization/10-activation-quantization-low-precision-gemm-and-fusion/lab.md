# 9.10 实验手册：INT8 整数归约与 epilogue 融合

[正文](README.md) · [分项报告](gemm-report.md) · [练习与答案](exercises.md)

| 路线 | 当前证据 |
| --- | --- |
| CPU 标准库 | 12 组固定输入，覆盖共同分段、静态与动态激活量化、bias/ReLU 和逐行消费 |
| 单卡 A100 | 有 Triton W8A8 示例，已核对 Python 入口、CPU 端舍入和整数 oracle。目标设备上的编译、执行与计时待验收 |
| 单卡 C500 | 提供 INT8 源码路径与环境采集，实际选路和性能待目标卡验收 |

## 1. 重建 CPU 数值基线

在仓库根目录使用 Python 3.11+：

```bash
python -m scripts.experiments.lesson0910
python -m unittest tests.quantization.test_low_precision_gemm -v
```

报告默认在 `.local/runs/part-09-quantization/10-low-precision-gemm/cpu/summary.json`。用 `--output-dir` 可换输出目录。报告包含 seed 110、$[M,K,N]=[4,7,5]$ 的固定输入、原始权重、bias、校准输入、每种量化的 scale 与实际整数分段。 [公开 CPU 基线](results/cpu-summary.json) · [CPU 实现](../../../../zero2vllm/quantization/low_precision_gemm.py) · [本节实验入口](../../../../scripts/experiments/lesson0910.py)

激活有静态 per-tensor、动态 per-token、动态 per-token/K-block 3 三种，权重按整 K 或按 K-group 4，epilogue 用 bias 或 bias+ReLU。一行激活全零，另一行包含数值 5 的异常点。静态校准只覆盖到绝对值 0.5。选 bias-only、整 K 权重时可对照：

| 激活方案 | 超出可表示范围项数 | 落在端点码的项数 | 量化输出对原始最大绝对差 |
| --- | ---: | ---: | ---: |
| 动态 per-token | 0 | 3 | 0.0218549 |
| 动态 per-token / K-block 3 | 0 | 10 | 0.0281639 |
| 静态 per-tensor | 7 | 8 | 6.5369104 |

这些数属于受控输入。端点码可以来自范围正好覆盖的最大值，不能将端点数直接当作裁剪次数。沿 K 分组时，在报告内找 `activation_group_size=3`、`weight_group_size=4` 的组合，检查共同边界是 `[0,3),[3,4),[4,6),[6,7)`。12 组中，整数分段和先反量化再直接乘法的最大绝对差约为 $1.78\times10^{-15}$。实验验收容差为 $10^{-12}$。

对于动态 per-token，CPU 改成量化并消费一整行后，再处理下一行。四组对应比较中的 scale、整数部分和和输出完全一致。活跃的逻辑 code 中间量从 $4\times7=28$ 降到了 7。该计数只覆盖激活码。

## 2. 手工复查放错 scale 的反例

在仓库根目录的 Python 交互环境直接运行：

```python
from zero2vllm.quantization.activation import activation_quantize
from zero2vllm.quantization.low_precision_gemm import integer_w8a8, quantize_w8

a = activation_quantize([[127, 0, -127, 0, 0]], mode="dynamic_token")
w = quantize_w8([[127], [0], [254], [0], [0]], group_size=2)
correct = integer_w8a8(a, w)
partials = correct["partials"][0][0]
assert partials == [16129, -16129, 0]
assert sum(partials) == 0
assert correct["output"] == [[-16129.0]]

with_relu = integer_w8a8(a, w, bias=[0.5], relu=True)
assert with_relu["output"] == [[0.0]]
```

如果错误地用同一个 scale 乘整数和，输出会变成 0，下一步加 bias、做 ReLU 后是 0.5。正确路径把两组分别缩放，完成求和后才应用 bias 和 ReLU。

## 3. 单卡 A100：编译后先验收尾块

沿用 [9.9 CUDA 环境](../09-weight-only-gemv-gemm-and-tuning/lab.md) 的 Linux x86_64 和 NVIDIA CUDA SM80+ 配置。固定起点为 PyTorch 2.7.1 的 CUDA 12.6 wheel 与 Triton 3.3.1。GPU 示例用 A16 输入、对称动态逐行 A8 和离线每输出列 W8。权重码按 `[N,K]` 连续存放，$q_W$ 在 dot 中作为逻辑 $[K,N]$ 读取。Triton INT8 dot 使用 INT32 累加，FP32 恢复尺度加 bias，FP16 输出。 [Triton v3.3.1 dot 语义](https://github.com/triton-lang/triton/blob/v3.3.1/python/triton/language/semantic.py#L1388-L1441) · [驱动入口](examples/triton_w8a8.py) · [kernel 实现](examples/_triton_w8a8_kernels.py)

在仓库根目录的 Bash 运行下面命令。使用目标卡的设备序号，先执行尾块正确性检查。

```bash
export CUDA_VISIBLE_DEVICES=0
demo=docs/chapters/part-09-quantization/10-activation-quantization-low-precision-gemm-and-fusion/examples/triton_w8a8.py
out=.local/runs/part-09-quantization/10-low-precision-gemm/a100
mkdir -p "$out"
python "$demo" --m 1 17 --k 127 --n 63 --check-only --output "$out/tail-check.json"
```

这套测试覆盖 K 和 N 尾块。脚本在进入计时前核对完整的激活码和 scale，用 CPU INT64 对头尾等选定坐标查 INT32 点积与输出 epilogue，再要求整张融合输出和非融合输出相同。GPU 示例固定 tile `[16,32,64]`，限制 $K,N\leq8192$、$M\leq1024$、$KN\leq2^{25}$。代码生成了零行与正负半整数样例，检查全零行约定和舍入。CPU 端的参考可以运行在无 GPU 环境，带 Triton 的检查需要真实设备。

## 4. 扫 M，并分别记录分项与总时间

尾块通过后，运行同一个 N/K 并分别选择 M=1、16、128。之后可将 N 改至 1024，对照小输出列的投影。

```bash
python "$demo" --m 1 16 128 --k 4096 --n 4096 \
  --warmup 5 --samples 9 --iterations 10 --output "$out/w8a8.json"
```

| 报告字段 | 计时范围 |
| --- | --- |
| `original_fp16_total` | FP16 原始权重、FP16 输入和 bias 的 Linear |
| `split_int8_total` | 动态 Q + INT8 dot 写 INT32 + 独立 scale/bias/cast |
| `fused_epilogue_total` | 动态 Q + 带 epilogue 的整数 GEMM |
| `token_quantize` | 同一个 kernel 内完成整行统计、计算 scale、舍入和写 A8 |
| `int8_dot_to_int32` / `separate_epilogue` | 各自的独立 stage 计时 |
| `int8_dot_with_fused_epilogue` | 整个 GEMM kernel 的时间 |

计时只覆盖驻留缓冲上的前向。权重的预先量化、分配、JIT 首次编译留在区间外。event 多次采样后取每组平均的 median 与 p95。分项在另一次计时里单独运行，整条链也单独测量。使用 median 时保留原始采样和缓存状态。NVIDIA 上可用 Nsight Systems 查看动态 Q 与两个输出路径的调用次数，再用 Nsight Compute 检查 INT8 指令、寄存器、L2 和 DRAM。 [9.9 profiler 入口](../09-weight-only-gemv-gemm-and-tuning/lab.md) · [CUDA event 文档](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)

`split_int32_intermediate_bytes` 是 INT32 中间矩阵容量，`split_int32_nominal_write_read_bytes` 是名义写加读。$M=128,N=4096$ 对应 2 MiB 中间矩阵和 4 MiB 逻辑访问。若要测部署峰值，需独立进程或控制两条方案各自的活跃缓存，本基准为了公平计时会一次预分配全部对照缓冲。

## 5. 单卡 C500 核验入口

使用 [平台环境模板](../../../platforms/README.md) 确认配套的 MACA、vLLM-MetaX、PyTorch 和 mcoplib，再采集设备与安装包版本。A100 的 Triton 例程是 CUDA 入口。C500 跟踪自己的 W8A8 算子与 dtype，优先确认实际注册并命中的 kernel。 [固定 MetaX INT8 实现](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/registry/linear_kernels/int8.py#L27-L71)

```bash
mx-smi
python -m scripts.environment.collect --output .local/runs/part-09-quantization/10-low-precision-gemm/c500/environment.json
```

选该配套环境已经支持的 W8A8 checkpoint，按相同 M/K/N 与同一 scale 方案做对照。记录实际 `scaled_int8_quant` 输出、进入 scaled GEMM 的 scale 形状与布局、输出 dtype 和回退。用 mcTracer 确认时间线，用对应 mcProfiler 指标核对流量或计算资源。收齐结果后填 [分项报告](gemm-report.md)。 [沐曦工具目录](https://developer.metax-tech.com/doc?category_ids=61)
