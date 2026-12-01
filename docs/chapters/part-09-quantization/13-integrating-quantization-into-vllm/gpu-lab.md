# 9.13 单卡实验：从磁盘 AWQ 到设备 Kernel

[本节正文](README.md) · [检查脚本](examples/probe_awq_runtime.py) · [单卡平台指南](../../../platforms/README.md)

本手册给出 A100 与 C500 分开执行的验收步骤。当前已核对源码和公开 checkpoint 配置。设备侧执行、trace 和在线响应由实机采集。

## 1. 固定模型、版本和形状

选择官方 `Qwen/Qwen3-8B-AWQ`，保持 revision 为 `4da05a8edb55c6046cce958586c33b61da07bb79`。该产物声明 AWQ GEMM、4 bit、group size 128 和显式 zero-point。固定检查第一层 `model.layers.0.mlp.down_proj`，逻辑形状是 `K=12288, N=4096`，有 96 个 K group。这个投影在 TP=1 下可以单独与磁盘对照。Q/K/V 与 gate/up 的名字映射和加载拼接留在正文的源码链中观察。 [Qwen 模型配置](https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/4da05a8edb55c6046cce958586c33b61da07bb79/config.json) · [固定模型文件列表](https://huggingface.co/Qwen/Qwen3-8B-AWQ/tree/4da05a8edb55c6046cce958586c33b61da07bb79)

| 设备 | 固定版本 | 首轮变量 |
| --- | --- | --- |
| A100 | 上游 vLLM v0.34.0，配套的 CUDA/PyTorch 包 | 自动选择和显式请求 `marlin` 两次启动 |
| C500 | vLLM-MetaX v0.29.0，vLLM v0.29.0，MACA 3.9.0 系列 | 使用发行镜像的插件默认路径，固定 `mcoplib` 和驱动 |
| 两组共同 | 同一份 safetensors、FP16、TP=1、eager、关闭 prefix cache | 同一层 `M=1` 和 `M=17` 的稀疏投影，单请求固定生成 8 token |

共同设置便于核对数值和语义。版本、二进制和调度实现不同，两个平台的 profile 各自归档。 [A100 安装入口](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/) · [MetaX 发布版本与依赖](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html#2-versions-and-images)

以下为 Linux Bash 命令，在课程仓库根目录运行。两个环境各只暴露一张目标 GPU。checkpoint 下载约 6.11 GB，只需准备一次，可作为只读目录挂载进 GPU 容器。实验日志和 trace 放到 `.local/runs`。

```bash
set -o pipefail
export LESSON913="$PWD/docs/chapters/part-09-quantization/13-integrating-quantization-into-vllm"
export RUN913="$PWD/.local/runs/part-09-quantization/13-runtime"
export REV913=4da05a8edb55c6046cce958586c33b61da07bb79
export MODEL913="$RUN913/weights/$REV913"
mkdir -p "$RUN913"
hf download Qwen/Qwen3-8B-AWQ --revision "$REV913" --local-dir "$MODEL913"
sha256sum "$MODEL913"/config.json "$MODEL913"/model.safetensors.index.json \
  "$MODEL913"/*.safetensors > "$RUN913/checkpoint.sha256"
```

进入选定的 GPU 环境后，记录包版本和兼容 API 路径下的物理设备名称。A100 另存 `nvidia-smi` 输出。C500 由 `mx-smi` 与镜像 digest 确认物理设备及部署栈，`torch.cuda` 是 PyTorch 兼容接口。建议在启动模型前保存帮助输出，顺便检查该镜像支持哪些参数。

```bash
python -m pip show vllm torch safetensors
python -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.__version__, torch.cuda.get_device_name(0))'
vllm serve --help > "$RUN913/serve-help.txt"
python "$LESSON913/examples/probe_awq_runtime.py" "$MODEL913" \
  --disk-only --output "$RUN913/disk-reference.json"
```

通过 HTTP Range 读取固定 revision 的 safetensors 文件头，已核验目标层的三个张量都在第一个 shard。范围、文件头哈希及命中张量记在 [公开文件头记录](evidence/qwen3-awq-header.json)。

| 张量 | 文件头 shape | 文件头 dtype |
| --- | --- | --- |
| `qweight` | `[12288,512]` | `I32` |
| `qzeros` | `[96,512]` | `I32` |
| `scales` | `[96,4096]` | `BF16` |

磁盘上的 BF16 scales 与配置里的 `torch_dtype: float16` 描述不同对象。实验显式请求 FP16 执行，参考值按 scale 先转 FP16 再扩回 FP32 计算。实机报告同时保留磁盘与后处理后的 dtype，方便验证实际的加载转换。 [发布者的文件索引](https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/4da05a8edb55c6046cce958586c33b61da07bb79/model.safetensors.index.json) · [第一个 safetensors shard](https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/4da05a8edb55c6046cce958586c33b61da07bb79/model-00001-of-00002.safetensors)

每个 int32 有 8 个 4-bit 码，两个 packed 张量沿 N 打包。脚本在 safetensors 中读取 K 的第 0、128、12287 行和对应的 group scales/zero-points，用逻辑通道映射 `[0,4,1,5,2,6,3,7]` 找位槽。对每个输出通道，显式计算

$$
y_n=(q_{0,n}-z_{0,n})s_{0,n}-\tfrac12(q_{128,n}-z_{1,n})s_{1,n}
     +\tfrac14(q_{12287,n}-z_{95,n})s_{95,n}.
$$

读取来源是磁盘三行，因此即使模型加载后把张量替换成不同 shape 和顺序，参考值仍独立。稀疏输入用于检测通道、分组或零点解释错误。输出校验的 FP16 容差为 `rtol=0.006, atol=0.00002`，两种 M 使用同一参考向量。 [上游 AWQ unpack 与转换](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L70-L160)

## 2. A100 的层、模型与离线报告

在 A100 环境核对 vLLM 版本。让 checkpoint 声明驱动量化解析，对同一权重、层和 dtype 只改变请求的 linear backend。禁用 V1 EngineCore 多进程使单卡追踪更集中；仍需用 trace PID 核对设备事件实际来自模型 worker。

```bash
nvidia-smi > "$RUN913/a100-device.txt"
python -c 'import vllm; assert vllm.__version__.split("+")[0] == "0.34.0"'
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL=DEBUG
python "$LESSON913/examples/probe_awq_runtime.py" "$MODEL913" \
  --linear-backend auto --output "$RUN913/a100-auto.json" \
  2>&1 | tee "$RUN913/a100-auto.log"

nsys profile --trace=cuda,nvtx --trace-fork-before-exec=true --cuda-graph-trace=node \
  --output "$RUN913/a100-marlin" \
  python "$LESSON913/examples/probe_awq_runtime.py" "$MODEL913" \
  --linear-backend marlin --nvtx --output "$RUN913/a100-marlin.json" \
  2>&1 | tee "$RUN913/a100-marlin.log"
nsys stats --report cuda_gpu_kern_sum "$RUN913/a100-marlin.nsys-rep" \
  > "$RUN913/a100-marlin-kernels.txt"
```

如需对比 `auto` 的 GPU kernel，把同一条 `nsys` 命令的输出名改成 `a100-auto-trace`，把 `--linear-backend` 改回 `auto`，并写到另一个 JSON。显式选项对当前层类型是否生效，仍要看真实 `kernel_object` 和日志。某些类型没有对应实现时会使用自动选择，有些约束不满足时会拒绝启动。 [linear backend CLI](https://docs.vllm.ai/en/v0.34.0/cli/serve/#-linear-backend) · [vLLM 的 Nsight Systems 指南](https://docs.vllm.ai/en/v0.34.0/contributing/profiling/#profile-with-nvidia-nsight-systems)

### 对齐三个阶段

1. **模型启动。** 从 `resolved_quantization` 读实际配置名。对齐 `disk.tensors` 与 `worker.post_load_tensors` 的 shape、stride、dtype，保留选中的 QuantMethod 和 kernel 对象类型。确认日志是在层构建时选 backend，权重后处理在 load 完成后。
2. **目标层前向。** Nsight Systems 打开 GPU trace，找两个 NVTX 区间 `lesson0913:model.layers.0.mlp.down_proj:M1` 与 `...:M17`。脚本在区间前同步，把初始化输入的 kernel 留在区间外。在区间内同步等待该层完成，选中 CUDA API 与关联的设备 kernel，保存全名、grid、block、PID。--report 的全程汇总同时包含启动、warmup、探针和真实请求，仍需回到区间查看。
3. **完整请求。** 脚本用 greedy 生成固定 8 token，附输入输出 token IDs。若前一步判断数值错误，脚本仍会写层报告并返回非零，修正磁盘或运行契约再做完整请求。固定采样只提供功能证据，跨版本或后端的舍入差异仍可能影响 token。

若目标层探测到 `MarlinLinearKernel`，预期加载后 trace 能区分重排与 GEMM。AWQ → GPTQ-like 转换使用普通张量操作，后续 Marlin 准备才有专用 repack。前向核验沿 `apply_gptq_marlin_linear` 追到 `ops.marlin_gemm`，并核对设备侧 profiler 的实际符号。若库符号不可见，保留可见的 launch、相关 ID 和对应区间，把设备符号写为未解析。 [Marlin 权重准备与 apply](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L74-L169) · [Marlin 的 Python wrapper](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/marlin_utils.py)

## 3. C500 的插件、Repack 和实际 Kernel

使用 vLLM-MetaX 0.29.0 发布说明指定的软件栈，另外记录镜像 digest、当前 MACA 和驱动。先确认发行版的注册类和模块实际来自 MetaX。不要把 A100 的 `--linear-backend` 选项传给 C500。

```bash
mx-smi > "$RUN913/c500-device.txt"
python -m pip show vllm vllm-metax torch mcoplib
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_LOGGING_LEVEL=DEBUG
python "$LESSON913/examples/probe_awq_runtime.py" "$MODEL913" \
  --output "$RUN913/c500.json" \
  2>&1 | tee "$RUN913/c500.log"

mcTracer --help > "$RUN913/c500-mctracer-help.txt"
mcTracer --odname "$RUN913/c500-trace" \
  python "$LESSON913/examples/probe_awq_runtime.py" "$MODEL913" \
  --output "$RUN913/c500-profile.json" \
  2>&1 | tee "$RUN913/c500-profile.log"
```

使用镜像内 CLI 帮助复核 `mcTracer` 选项。进程结束后用 mcTracer Viewer 打开对应 PID 的 `tracer_out-*.json`，检查 GPU 轨道与关联的 API 调用。用报告的 `worker.pid` 对齐轨道和日志。如果只采到父进程，可按手册用 `mcTracer --attach <pid>` 捕获 worker。缺少可对齐的设备事件时，保留方法和数值报告，把设备验证状态记为待采集。

固定插件实现中，`group_size % 32 == 0` 的路径在加载后调用 `awq_to_gptq_4bit`，随后调用 `mx_ops.awq_gemm`。其他 group 情况走显式 dequantize 加 matmul。给 C500 报告记录 `worker.method` 和独立层误差。该实现可直接调用 `mx_ops`，`kernel_object=null` 时查看 `apply` 分支和设备 trace。动态库里的 kernel 符号，只有 profiler 或相应工具能给出实际观察。 [MetaX AWQ 源码](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/registry/quant_config/auto_awq.py#L82-L172) · [MetaX 部署手册](https://vllm-metax.readthedocs.io/en/latest/getting_started/deployment/en.html) · [mcTracer 使用手册](https://developer.metax-tech.com/api/client/document/preview/995/split_files/mctracer.html)

如果模型进程在层探针前结束，保留首个异常和配置，分别检查平台插件未加载、模型不受支持、算子库符号缺失和设备内存不足。若实际插件走了另一条分支，以镜像版本和实测为准，并单独标记这个变更。

## 4. 抓加载前后的同层状态

只比较磁盘和启动后 shape，能看到布局变化，无法精确定位它在哪个钩子发生。要验证因果顺序，在与实机安装版本匹配的本地源码环境内运行 A100 或 C500 探针，为下面的入口临时加日志。只筛选 `model.layers.0.mlp.down_proj`，避免打印完整权重。可用创建层时传入的 prefix，或先对目标模块记录一个局部标记。

| 位置 | 应保存 |
| --- | --- |
| `get_quant_method` / `create_weights` | quant 配置、prefix、是否跳过、method、K/N 与分片形状、选择的 kernel、参数刚创建时的名称/shape/dtype |
| `load_weights` 调 `param.weight_loader` 后 | checkpoint 名称、运行期参数名、磁盘/内存 shape、loader 的对象或方法、设备 |
| 目标 method 的 `process_weights_after_loading` 前后 | rank/PID、输入和输出的 shape/stride/dtype、实际进入的 repack 函数及分支条件 |
| `apply` / `apply_weights` | op 名和 `M,K,N`，采样一次即可 |

日志按各 rank 内顺序对齐。观察到同一 tensor 先是 AWQ 磁盘布局，再变成 kernel 布局，应把两个状态和钩子都放进记录。用 profiler 补设备侧证据，然后撤销诊断日志，另起进程采性能。此处的同步和日志会扰动时延。

## 5. Online serving 最小闭环

停止已占用同一张卡的离线进程后启动一个本机服务。示例仍让框架从 checkpoint 解析量化方法。A100 要延续显式选择的对照时，可追加 `--linear-backend marlin`。C500 保留其发行镜像的语法。

```bash
vllm serve "$MODEL913" --host 127.0.0.1 --port 8000 \
  --served-model-name lesson0913-awq --model-impl vllm --load-format safetensors \
  --dtype float16 --tensor-parallel-size 1 --max-model-len 512 \
  --gpu-memory-utilization 0.8 --enforce-eager --no-enable-prefix-caching \
  2>&1 | tee "$RUN913/online.log"
```

另一个终端发一个 `/v1/completions` 请求，保持与离线脚本一样的原始字符串和采样设置。两组实验目录和 `online.log` 分开保存。

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  --data '{"model":"lesson0913-awq","prompt":"Write one sentence about quantized inference.","max_tokens":8,"temperature":0,"ignore_eos":true}' \
  | tee "$RUN913/online-response.json"
```

核对 HTTP 成功、`choices` 与 `usage`、请求模型名、输出 token 数和启动日志。仅凭服务响应可以验证模型和服务启动、请求被处理。若要确认在线 worker 的 kernel，给同一在线进程采设备 trace，并在请求时段核对 worker PID 和 kernel。 [vLLM OpenAI 兼容服务](https://docs.vllm.ai/en/v0.34.0/serving/online_serving/openai_compatible_server/)

## 6. 回传证据

| 证据 | 最少附什么 | 能验收什么 |
| --- | --- | --- |
| Config / checkpoint | 模型 revision、文件摘要、HF 声明、运行配置、device 和包版本 | 本次使用同一产物与固定环境 |
| Layer | `disk-reference.json`、GPU JSON、前后 shape、数值误差 | 该层实际加载后可按磁盘语义执行 |
| Repack | 加载/后处理日志、实际分支、rank/PID | 转换发生的时机和获得的布局 |
| Kernel | `M=1,17` 的 trace 区间、设备符号或明确的符号缺失、进程 | 设备执行的算子及证据强度 |
| Model / offline | 选中的方法类、实际 backend、8 个输出 token | 完整模型能执行固定请求 |
| Online | 启动日志、响应字段和请求时段，选做 worker trace | 同一 checkpoint 路径可以完成服务请求 |

记录中把 **源码推断**、**Python 对象或日志**、**设备 trace** 分开写。到 [9.14](../14-from-kernel-gains-to-end-to-end-acceleration/README.md) 再移除临时探针，做有并发的 TTFT、TPOT 和 goodput 对照。
