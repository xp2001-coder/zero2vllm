# 维护与运行工具

[目录规范](../docs/maintenance/repository-layout.md)

在仓库根目录用模块方式运行。这里按职责放工具；学生需要阅读的示例在各节 examples/。

| 目录 | 用途 | 入口 |
| --- | --- | --- |
| docs/ | 课程生成、翻译装配、链接与仓库布局检查 | `python -m scripts.docs.course --check` / `python -m scripts.docs.layout` |
| experiments/ | 章节实验批量运行 | `python -m scripts.experiments.part01` / `python -m scripts.experiments.lesson0201` / `python -m scripts.experiments.lesson0202` |
| environment/ | 设备环境信息采集 | `python -m scripts.environment.collect` |
| common.py | 共享根目录与源码指纹 | 内部复用，不单独运行 |

实验默认写 .local/runs/，质量检查写 .local/checks/。核验后按章节选择结果公开，不能把整个本地区上传。

2.2 首次准备真实权重需显式加 `--download`，随后默认离线运行。安装与复现步骤见[本节实验](../docs/chapters/part-02-engine/02-loading-real-model-weights/lab.md)。

2.3 使用 `python -m scripts.experiments.lesson0203`，默认标准库运行 11 个案例；`--real-checkpoint` 复用已有快照离线验证请求封装。见[本节实验](../docs/chapters/part-02-engine/03-request-and-cache-lifecycles/lab.md)。

2.4 使用 `python -m scripts.experiments.lesson0204 --trace`，标准库回放六组负载的两种策略；可分别覆盖三种上限，见[实验页](../docs/chapters/part-02-engine/04-from-static-to-continuous-batching/lab.md)。

2.5 使用 `python -m scripts.experiments.lesson0205`，CPU PyTorch 执行 11 个分页张量案例；`--case` 可单独检查映射、复用、分配失败、logits 或调度，见[实验页](../docs/chapters/part-02-engine/05-paged-caching/lab.md)。

2.6 使用 `python -m scripts.experiments.lesson0206`，执行 12 个 CPU 前缀共享案例；`--case` 分离冷暖、分叉、边界、碰撞、压力与调度，见[实验页](../docs/chapters/part-02-engine/06-prefix-caching/lab.md)。

2.7 使用 `python -m scripts.experiments.lesson0207`，运行 14 个 HTTP、受控背压和协议案例；`--include-prefix` 加上第 15 个真实 HTTP 前缀后端案例。真实网络需要 Uvicorn，前缀扩展还需 CPU PyTorch。`http_probe.py` 提供回环服务器与 ASGI 受控实验工具，见[实验页](../docs/chapters/part-02-engine/07-http-and-streaming-output/lab.md)。

3.1 使用 `python -m scripts.experiments.lesson0301 --fetch` 显式准备固定版本源码；之后默认离线，`--focus` 选择阅读阶段。工具只核验文本和语法树，不导入 vLLM，见[源码实验](../docs/chapters/part-03-vllm/01-a-request-s-journey-through-vllm/lab.md)。

3.2：`python -m scripts.experiments.lesson0302` 默认运行 10 个离线计数案例；`--inspect-source` 核验已有固定源码，`--fetch-source` 显式下载并核验。见[调度与 KV 实验](../docs/chapters/part-03-vllm/02-scheduling-and-kv-management-in-vllm/lab.md)。

3.3：`python -m scripts.experiments.lesson0303 --mode metadata` 只需标准库；默认运行 12 个案例，需要 CPU PyTorch。`--dtype float32` 切换数值精度；`--inspect-source` 静态核验现有源码，`--fetch-source` 显式准备固定官方文件。见[模型执行实验](../docs/chapters/part-03-vllm/03-model-execution-and-attention-backends/lab.md)。

3.4/3.5：`python -m scripts.experiments.lesson0304` 与 `python -m scripts.experiments.lesson0305` 分别运行 10/12 个标准库案例，默认离线。两者支持 `--inspect-source` 与显式联网的 `--fetch-source`；共享源码检查只筛选所需符号，仍拒绝目标歧义。见 [3.4 实验](../docs/chapters/part-03-vllm/04-v1-and-modelrunner-evolution/lab.md)与 [3.5 实验](../docs/chapters/part-03-vllm/05-resolving-configuration-and-capabilities/lab.md)。

9.1：`python -m scripts.experiments.lesson0901` 默认离线运行 17 个 Q/DQ/RQ、Linear 与 Passport 案例；可用 `--inspect-source` 静态检查缓存，`--fetch-source` 显式获取固定源码。见[实验页](../docs/chapters/part-09-quantization/01-quantization-system-overview/lab.md)。

9.2：`python -m scripts.experiments.lesson0902` 默认运行 20 个离线 CPU 案例；`--torch-check` 显式增加 512 个 FP8 位模式对照。见[实验手册](../docs/chapters/part-09-quantization/02-numerical-representations-and-tensor-contracts/lab.md)。

9.3：`python -m scripts.experiments.lesson0903` 运行 20 个离线校准与误差案例；`--torch-check` 显式对照 PyTorch Observer。见[实验手册](../docs/chapters/part-09-quantization/03-calibration-observers-and-error-measurement/lab.md)。

9.4：`python -m scripts.experiments.lesson0904` 运行 23 个离线算法案例；`--torch-check` 对照 GPTQ 补偿和 STE 的 PyTorch 数学表达。见[实验手册](../docs/chapters/part-09-quantization/04-quantization-algorithms-and-error-control/lab.md)。

9.5 用 `python -m scripts.experiments.lesson0905` 运行 CPU 激活量化和混合精度预算对照，输出整数部分和、敏感度、候选表与 Passport。 [实验手册](../docs/chapters/part-09-quantization/05-activation-quantization-and-mixed-precision/lab.md)

9.6 用 `python -m scripts.experiments.lesson0906` 重建最小 checkpoint 并检查容器。传入 `--checkpoint` 可预检已有的本地目录，也可以用 `--contract` 核对张量名称、类型和布局声明。 [实验手册](../docs/chapters/part-09-quantization/06-quantization-frameworks-and-export/lab.md)

9.7 用 `python -m scripts.experiments.lesson0907` 比较三个 GPTQ/AWQ 教学 profile，输出黄金 word 和错误位槽、zero-point、`g_idx` 对 Linear 的影响。 [实验手册](../docs/chapters/part-09-quantization/07-checkpoint-formats-and-quantized-weight-abi/lab.md)

9.8 用 `python -m scripts.experiments.lesson0908` 写入并读回六个原始 bitstream 文件，输出跨界字节、行对齐和双向 Repack 的独立数值检查。 [字节级实验](../docs/chapters/part-09-quantization/08-bit-packing-serialization-and-repack/bitstream-lab.md)

9.9 用 `python -m scripts.experiments.lesson0909` 对照原始 A16、显式 DQ 和分块 DQ，输出 32 组 CPU 正确性和片段工作量。 [实验手册](../docs/chapters/part-09-quantization/09-weight-only-gemv-gemm-and-tuning/lab.md)

9.10 用 `python -m scripts.experiments.lesson0910` 跑 W8A8 共同分段、整数及稠密参考、静态/动态激活和逐 token 调度。 [实验手册](../docs/chapters/part-09-quantization/10-activation-quantization-low-precision-gemm-and-fusion/lab.md)

9.11 用 `python -m scripts.experiments.lesson0911` 重建四种 CPU KV Cache 模式与七段可见前缀的 GQA 对照、scale 反例和容量模型。 [实验手册](../docs/chapters/part-09-quantization/11-kv-cache-quantization-and-attention/lab.md)

9.12 用 `python -m scripts.experiments.lesson0912` 重建量化 TP 切分、MoE 固定路由、EP 放置和专家精度预算对照。 [实验手册](../docs/chapters/part-09-quantization/12-moe-parallel-sharding-and-quantization/lab.md)

9.13 用 `python -m scripts.experiments.lesson0913` 从 safetensors 字节重建 AWQ/GPTQ 装载、Repack、分派契约和故障轨迹。 [CPU 实验](../docs/chapters/part-09-quantization/13-integrating-quantization-into-vllm/lab.md) · [单卡探针](../docs/chapters/part-09-quantization/13-integrating-quantization-into-vllm/gpu-lab.md)

9.14 用 `python -m scripts.experiments.lesson0914` 重建阶段加速、启动摊销、内存与 Goodput 对照、P/D 配比的合成 CPU 报告。 [实验手册](../docs/chapters/part-09-quantization/14-from-kernel-gains-to-end-to-end-acceleration/lab.md)

10.1 用 `python -m scripts.experiments.lesson1001` 复现精确单步概率、固定验证轨迹和两 token 联合分布。 [实验手册](../docs/chapters/part-10-speculation/01-drafting-verification-and-rejection-sampling/lab.md)

10.2 用 `python -m scripts.experiments.lesson1002` 重建 N-gram 和频次版 Suffix 的命中、Greedy 接受与推进对照。 [CPU 实验](../docs/chapters/part-10-speculation/02-n-gram-and-suffix-methods/lab.md) · [单卡探针](../docs/chapters/part-10-speculation/02-n-gram-and-suffix-methods/gpu-lab.md)

10.3 用 `python -m scripts.experiments.lesson1003` 重建独立 draft 的 K 扫描、条件接受和双模型显存账本。 [CPU 实验](../docs/chapters/part-10-speculation/03-separate-draft-models/lab.md) · [单卡实验](../docs/chapters/part-10-speculation/03-separate-draft-models/gpu-lab.md)

10.4 用 `python -m scripts.experiments.lesson1004` 复算树掩码、链与树的 Greedy 验证及提交。 [CPU 实验](../docs/chapters/part-10-speculation/04-eagle-and-eagle3/lab.md) · [单卡实验](../docs/chapters/part-10-speculation/04-eagle-and-eagle3/gpu-lab.md)

10.5 用 `python -m scripts.experiments.lesson1005` 复算 MTP 三轮草稿和逐位置接受率，检查拒绝后的递推状态。 [CPU 实验](../docs/chapters/part-10-speculation/05-mtp-and-native-multi-token-prediction/lab.md) · [权重预检与单卡实验](../docs/chapters/part-10-speculation/05-mtp-and-native-multi-token-prediction/gpu-lab.md)

10.6 用 `python -m scripts.experiments.lesson1006` 对比独立读出和 Markov 修正的草稿、接受数与验证行数。 [CPU 实验](../docs/chapters/part-10-speculation/06-other-draft-methods-and-parallel-proposals/lab.md) · [方法注册检查](../docs/chapters/part-10-speculation/06-other-draft-methods-and-parallel-proposals/examples/inspect_methods.py) · [单卡实验](../docs/chapters/part-10-speculation/06-other-draft-methods-and-parallel-proposals/gpu-lab.md)

10.7 用 `python -m scripts.experiments.lesson1007` 在三档到达率下对照草稿长度、送验量和尾延迟。 [CPU 实验](../docs/chapters/part-10-speculation/07-dynamic-speculation-and-adaptive-verification/lab.md) · [验证预算枚举](../docs/chapters/part-10-speculation/07-dynamic-speculation-and-adaptive-verification/examples/budget.py) · [单卡实验](../docs/chapters/part-10-speculation/07-dynamic-speculation-and-adaptive-verification/gpu-lab.md)

10.8 用 `python -m scripts.experiments.lesson1008` 比较候选拒绝后从不同位置续写的结果，复现过期回调。 [CPU 实验](../docs/chapters/part-10-speculation/08-speculation-caching-and-execution-combinations/lab.md) · [槽位演算](../docs/chapters/part-10-speculation/08-speculation-caching-and-execution-combinations/examples/trace_slots.py) · [单卡恢复测试](../docs/chapters/part-10-speculation/08-speculation-caching-and-execution-combinations/gpu-lab.md)

10.9 用 `python -m scripts.experiments.lesson1009 --draft-ms 6.8` 复现整组打平、单请求退化的情况。 [CPU 实验](../docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/lab.md) · [接受率复算](../docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/examples/inspect_acceptance.py) · [单卡对照](../docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/gpu-lab.md)

11.1 用 `python -m scripts.experiments.lesson1101` 计算 rank 5 的各组成员和单次 TP 归约的发送量。 [参数与对照](../docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/lab.md) · [多进程 Gloo](../docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/distributed-lab.md)

11.2 用 `python -m scripts.experiments.lesson1102` 运行张量并行实验。[参数与结果](../docs/chapters/part-11-parallelism/02-tensor-parallelism/lab.md)

11.3 用 `python -m scripts.experiments.lesson1103` 运行流水线并行实验。[参数与结果](../docs/chapters/part-11-parallelism/03-pipeline-parallelism/lab.md)

11.4 用 `python -m scripts.experiments.lesson1104` 运行数据并行实验。[参数与结果](../docs/chapters/part-11-parallelism/04-data-parallelism/lab.md)

11.5 用 `python -m scripts.experiments.lesson1105` 运行上下文并行实验。[参数与结果](../docs/chapters/part-11-parallelism/05-context-parallelism-concepts/lab.md)

11.6 用 `python -m scripts.experiments.lesson1106` 运行预填充上下文并行实验。[参数与结果](../docs/chapters/part-11-parallelism/06-prefill-context-parallelism/lab.md)

11.7 用 `python -m scripts.experiments.lesson1107` 运行解码上下文并行实验。[参数与结果](../docs/chapters/part-11-parallelism/07-decode-context-parallelism/lab.md)

11.8 用 `python -m scripts.experiments.lesson1108` 运行序列并行与 Async TP实验。[参数与结果](../docs/chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/lab.md)

11.9 用 `python -m scripts.experiments.lesson1109` 运行组合并行与拓扑规划实验。[参数与结果](../docs/chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/lab.md)

11.10 用 `python -m scripts.experiments.lesson1110` 运行分布式启动与排错实验。[参数与结果](../docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/lab.md)

13.1：`python -m scripts.experiments.lesson1301`分析6组合成请求轨迹，支持自定义输入和SLO阈值；保留失败/未完成请求并检查声明的GPU预算。只做离线统计，不模拟GPU或估算稳态容量，见[实验手册](../docs/chapters/part-13-disaggregation/01-prefill-decode-disaggregation/lab.md)。

13.2：`python -m scripts.experiments.lesson1302`运行8组协议案例及客户端门限回放；`--input`审计单份同schema记录，结构错误/契约问题使用不同退出码。见[实验手册](../docs/chapters/part-13-disaggregation/02-isolated-measurement-and-workload-protocol/lab.md)。
