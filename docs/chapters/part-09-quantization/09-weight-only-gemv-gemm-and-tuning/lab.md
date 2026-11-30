# 9.9 实验手册：正确性、形状扫描与单卡 profiling

[正文](README.md) · [调优报告](kernel-report.md) · [练习与答案](exercises.md)

| 路线 | 当前证据 |
| --- | --- |
| CPU 标准库 | W4/W8、FP16/BF16、对称/非对称，32 组固定输入的三基线结果 |
| NVIDIA CUDA / A100 | 提供 Triton W4A16 样例。已检查 Python 入口与 CPU 上的打包还原，待实机编译、执行与计时 |
| MACA / C500 | 提供固定版本源码路径与采集步骤，待实机核验 |

## 1. 完成 CPU 三基线

在仓库根目录用 Python 3.11+ 运行：

```bash
python -m scripts.experiments.lesson0909
python -m unittest tests.quantization.test_weight_only -v
```

报告默认在 `.local/runs/part-09-quantization/09-weight-only/cpu/summary.json`，可对照 [公开 CPU 基线](results/cpu-summary.json)。以 seed 99 构造 $K=19,N=13,G=8$ 和 M=1、4、16、64。CPU 教学权重沿 N 打包，每行以 U32 边界开头。W4 每行 2 word，总计 152 B，W8 每行 4 word，总计 304 B，两者都包含该行尾部的空槽。scale 和零点另外计。 [CPU 数学参考](../../../../zero2vllm/quantization/weight_only.py) · [实验入口](../../../../scripts/experiments/lesson0909.py)

计算使用 $T_M=4,T_K=8,T_N=8$。最后一个 K group 只有 3 个有效输入，最后一个 N tile 只有 5 个有效输出。CPU 将 X、原始浮点 W 和反量化 W 各按规定舍入到 A16，再用同一 K 顺序做 float64 乘加，输出保留为 float64。量化基于已舍入的密集 W，scale 一律用 FP16 存储。

| FP16 输入，非对称量化 | W4：显式 DQ 对原始最大绝对差 | W8：显式 DQ 对原始最大绝对差 | 两位宽的分块对显式差 |
| --- | ---: | ---: | ---: |
| $M=1$ | 0.1793156 | 0.0061150 | 0 |
| $M=64$ | 0.2258701 | 0.0108490 | 0 |

显式路径保存 $19\times13=247$ 个反量化值。分块路径最多同时消费 $8\times8=64$ 个权重片段值，但需要为每个 M tile 重建。$M=1$ 只需反量化 247 项，$M=64$ 共反量化 $16\times247=3952$ 项。减少写回与重复做解包可以同时发生。CPU 报告从循环结构计数，设备上的共享内存、寄存器与 L2 使用需另测。

## 2. 单卡 A100：先做尾块正确性

使用 Linux x86_64 下与 NVIDIA 驱动匹配的 CUDA PyTorch/Triton 环境，样例要求 SM80 或以上。下面是一套固定的安装起点，Torch 2.7.1 的官方 CUDA 12.6 wheel 在该平台配套 Triton 3.3.1。已有适配环境可先记录版本并使用。 [PyTorch 历史版本安装](https://pytorch.org/get-started/previous-versions/#v271) · [PyTorch 2.7.1 的 Triton 版本](https://github.com/pytorch/pytorch/blob/v2.7.1/.ci/docker/triton_version.txt)

```bash
python3 -m venv .local/venvs/weight-only-cuda
source .local/venvs/weight-only-cuda/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -c "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__)"
nvidia-smi
```

在仓库根目录启动一个带奇数 K、非对齐 N 与 M 的检查。以下用 Bash，将设备序号换成你要使用的卡。这一步执行两种 DQ 路径，跳过计时。

```bash
export CUDA_VISIBLE_DEVICES=0
demo=docs/chapters/part-09-quantization/09-weight-only-gemv-gemm-and-tuning/examples/triton_w4a16.py
out=.local/runs/part-09-quantization/09-weight-only/a100
mkdir -p "$out"
python "$demo" --m 1 17 --k 127 --n 63 --group-size 32 --check-only --output "$out/tail-check.json"
```

这个 CUDA 样例用课堂自定义的 `U8[ceil(K/2),N]`。两个相邻 K code 共用一字节，偶数 K 用低槽。FP16 scale 和 U8 zero-point 按组、输出通道读取，尾部通过掩码处理。显式 DQ 单独写 A16 暂存，再调 `torch.mm`。融合 kernel 在 K×N tile 展开 FP16 片段，`tl.dot` 用 FP32 累加，FP16 写出。GPU 样例按 K 打包，前面的 CPU 样张按 N 打包。 [GPU 驱动与计时](examples/triton_w4a16.py) · [Triton kernels](examples/_triton_w4a16_kernels.py)

显式 DQ 先与打包前独立恢复的 FP16 权重逐元素比较。融合输出再与显式输出按 `atol=0.002, rtol=0.002` 比较。通过后报告最大绝对差、RMSE 和相对 L2。若参考输出全为零，相对 L2 记录为 `null`。量化差另与原始 FP16 输出比较。

## 3. 单卡 A100：扫 M，再改一个 tile 参数

通过尾块检查后，用同一个 shape 和 G128 比较：

```bash
python "$demo" --m 1 4 16 64 256 --k 4096 --n 4096 --group-size 128 \
  --tile-m 16 --tile-n 32 --tile-k 32 --num-warps 4 --num-stages 2 \
  --warmup 5 --samples 15 --iterations 10 --output "$out/baseline.json"

python "$demo" --m 1 4 16 64 256 --k 4096 --n 4096 --group-size 128 \
  --tile-m 16 --tile-n 64 --tile-k 32 --num-warps 4 --num-stages 2 \
  --warmup 5 --samples 15 --iterations 10 --output "$out/tile-n64.json"
```

第二轮只改了 `tile_n`。解释差异前，先验证同一 seed、输入 shape 和数值门槛。脚本使用 CUDA event 对同一 stream 的重复调用计时，先热身，再把每个 event 区间除以调用次数。JSON 存所有样本均值及其 median、p95，后者描述的是**区间均值的分位数**。packing、JIT、scratch 和输出分配在计时之外，显式路径计入 DQ 加 GEMM。同一批数据反复使用，分析结果时标注暖缓存状态。 [CUDA event 定义](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)

| 扩展对照 | 值 |
| --- | --- |
| 形状 | Q/O `K=4096,N=4096`，K/V `4096,1024`，Gate/Up `4096,12288` |
| 分组 | G32、G64、G128。更改 G 会影响量化本身，保留各自的数值对照 |
| Tile 消融 | `--tile-n` 32 → 64，或 `--num-stages` 2 → 3，逐项跑 |
| 观察重点 | 小 M 看启动、带宽与并行工作数，大 M 看权重复用、算力利用与 spill |

## 4. 看 timeline，再看 counters

在 A100 上先用 Nsight Systems 确认是否出现 `dequantize_w4` 后接普通 GEMM。用 `--profile fused` 可只对融合路径进入反复计时，计时前仍会检查三基线。若要测显式路径，换成 `--profile explicit`。下面使用上一节定义的 `demo` 和 `out`。

```bash
nsys profile --trace=cuda --sample=none --cpuctxsw=none -o "$out/m1-fused" \
  python "$demo" --m 1 --profile fused --output "$out/m1-fused-profile.json"
ncu --list-sections
```

根据已安装的 `ncu` 版本选 Memory Workload、Compute Workload 与 Occupancy，采集 DRAM/L2 字节、Tensor 指令利用、寄存器和 spill。记录 replay/cache 设置，把 profiler 运行和基准 event 运行分别存结果。 [Nsight Systems CUDA trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-trace) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## 5. 单卡 C500：复用验收方法

从厂商配套环境开始，用 [C500 配置与环境采集说明](../../../platforms/README.md) 固定 MACA、镜像、PyTorch、vLLM-MetaX、mcoplib 单卡组合。设备可见后，先保存版本和设备证据，再用已经确认能加载的同格式 checkpoint 对照普通 A16 与 weight-only 路径。C500 使用其对应加载器和算子 ABI。

```bash
mx-smi
python -m scripts.environment.collect --output .local/runs/part-09-quantization/09-weight-only/c500/environment.json
```

固定源码案例用 `group_size=128` 可读到重排和 `mx_ops.awq_gemm` 分支。对真实安装，保存实际加载与 dispatch 的日志，确认库版本、形状、group 和 dtype。用 mcTracer 看 API 与算子时间线，mcProfiler 看访存、计算和调度。测量时复用 M/K/N 表、误差定义和分项思路，各平台独立记录容器、路径、耗时、零点和 workspace。 [沐曦工具目录](https://developer.metax-tech.com/doc?category_ids=61) · [固定 AWQ 分支](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/registry/quant_config/auto_awq.py#L82-L172)

最后填写 [调优报告](kernel-report.md)。当平台、实际执行路径、数值对照与性能证据齐全时，再划定某种实现占优的 M/K/N 区间。
