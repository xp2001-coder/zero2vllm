# 9.6 两条量化模型生产路线

[正文](README.md) · [实验手册](lab.md) · [产物证据](evidence/README.md)

| 路线 | 已实际检查 | 下一项验收 |
| --- | --- | --- |
| LLM Compressor | Windows CPU 上从随机小模型完整执行 W8A8 导出，读回两个 safetensors 文件头和输出配置 | 按固定校准协议生产 Qwen3-8B W4A16，验证实际加载 |
| LightCompress | 在合成配置上执行固定版本的 `save_vllm` 配置写入函数，另检查同项目公开的 LightLLM 导出物 | 在 Linux CUDA 环境运行完整 `save_vllm`，核对实际张量 |

## 1. LLM Compressor：在 CPU 上生成一份真实的小模型 checkpoint

先做成本小、差异明确的一轮。脚本以 seed 96 构造单层 Llama、64 项 WordLevel tokenizer 和 FP32 权重，把原始模型、导出模型写入两个子目录。recipe 使用 `QuantizationModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"])`。这次的权重范围由权重本身估计，动态输入激活的 scale 在执行时对每个 token 计算，所以选择 `datafree` pipeline。这个例子没有外部模型、语料或 GPU 的依赖。

复现环境是 Python 3.12、LLM Compressor 0.15.0、Transformers 5.15.0、compressed-tensors 0.20.1、safetensors 0.8.0 和 PyTorch 2.11.0 的 CPU wheel。建议用单独的虚拟环境。这次 CPU 实跑使用 Windows，部署场景根据项目的支持环境选择系统。 [LLM Compressor v0.15.0 安装说明](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/getting-started/install/) · [W8A8 配置说明](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/guides/compression_schemes/)

在仓库根目录用已激活的虚拟环境运行。首次安装依赖需要联网。

```bash
python -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "llmcompressor==0.15.0" "transformers==5.15.0" "compressed-tensors==0.20.1" "safetensors==0.8.0"
python docs/chapters/part-09-quantization/06-quantization-frameworks-and-export/examples/export_llmcompressor.py --output-dir .local/runs/part-09-quantization/06-export/llmcompressor-smoke
python -m scripts.experiments.lesson0906 --checkpoint .local/runs/part-09-quantization/06-export/llmcompressor-smoke/baseline --output-dir .local/runs/part-09-quantization/06-export/llmcompressor-baseline-audit
python -m scripts.experiments.lesson0906 --checkpoint .local/runs/part-09-quantization/06-export/llmcompressor-smoke/compressed --output-dir .local/runs/part-09-quantization/06-export/llmcompressor-audit
```

这次导出的 `model.safetensors` 由 54,824 B 变为 28,928 B。比较报告时同时看格式、目标层和未量化层：

| 证据 | baseline | compressed |
| --- | --- | --- |
| 顶层量化声明 | 无 | `quantization_config` 下记录 `quant_method=compressed-tensors`、`format=int-quantized`、`quantization_status=compressed` |
| `q_proj.weight` | F32 `[32,32]` | I8 `[32,32]` |
| `q_proj.weight_scale` | 无 | F32 `[32,1]` |
| `lm_head.weight` | F32 `[64,32]` | F32 `[64,32]` |
| `model.safetensors` 张量数 | 12 | 19，其中 7 个 INT8 权重、7 个 scale、5 个未量化张量 |

检查 `config_groups.group_0` 能看到 `weights.strategy=channel`、`weights.dynamic=false`，以及 `input_activations.strategy=token`、`input_activations.dynamic=true`。每个线性层的权重 scale 保存在磁盘。激活 scale 依赖运行时输入，这次文件头中只出现权重 scale。 `recipe.yaml` 记录 modifier，量化配置则是 loader 的直接输入。字节变化也包含 FP32 保留层和额外元数据，不能从 32 bit 与 8 bit 的比值直接推 checkpoint 大小。 [CPU 导出证据](evidence/llmcompressor-cpu.json)

把检查结论归档到 Passport，后面的课程还会补上内存布局和算子记录。

| Passport 项 | 本次 CPU 导出的填写示例 |
| --- | --- |
| 原始权重、生产过程 | 固定 seed 96 的单层 FP32 Llama，LLM Compressor 0.15.0，`QuantizationModifier` 和 `datafree` |
| 量化范围与校准 | 七个 Linear，跳过 `lm_head`，未使用外部校准样本 |
| 方案与数值表示 | W8A8，对称 INT8 权重存盘，对称 INT8 激活由配置声明 |
| 粒度、scale 和 zero-point | 权重按输出通道，每个通道一项 F32 scale。激活动态按 token。配置为对称，文件头未出现独立的 zero-point 张量 |
| 格式和磁盘布局 | compressed-tensors 0.20.1，`int-quantized`。`q_proj.weight` I8 `[32,32]`，`q_proj.weight_scale` F32 `[32,1]` |
| Repack、Kernel、累加类型 | 本次仅导出和检查，待运行时填入 |
| 设备与引擎 | Windows CPU 生产，A100、C500 与 vLLM 加载待验收 |

如果要把它迁移到本篇主线，用正文中的公开 Qwen3-8B recipe 作为读例。先固定原始模型与 tokenizer revision，准备 [9.3 校准协议](../03-calibration-observers-and-error-measurement/README.md)，再选择 GPTQModifier 和目标层，按组记录位宽、轴与对称性。W8A8 的 `int-quantized` 产物可用来熟悉磁盘检查，W4A16 的 packed 容器、分组和 zero-point 需要独立核对。要比较两个 producer 的算法，需要锁定输入、校准、scheme 和评测协议。

## 2. LightCompress：固定配方并追踪保存分支

下面是一条已对照上游源码的复现路线。完整入口初始化 NCCL 并将模型置于 GPU。当前课程跑了配置写入函数和公开 LightLLM 产物的检查，完整 CUDA 导出仍待验收。CUDA 路线需要 Linux 上可用的驱动、CUDA、NCCL 和与该提交相容的依赖；C500 的环境和导出支持需要独立验证。 [固定入口](https://github.com/ModelTC/LightCompress/blob/86f564ddb1d6548b228c67a10509a4ed7264345c/llmc/__main__.py) · [固定 Qwen3 模型注册](https://github.com/ModelTC/LightCompress/blob/86f564ddb1d6548b228c67a10509a4ed7264345c/llmc/models/qwen3.py)

在独立实验目录 clone 并固定版本。按固定提交的安装说明准备环境。用仓库里配方作为起点，将实验目录设为可写的绝对路径。

```bash
git clone https://github.com/ModelTC/LightCompress.git
cd LightCompress
git switch --detach 86f564ddb1d6548b228c67a10509a4ed7264345c
RUN_DIR=/absolute/path/to/lightcompress-run
mkdir -p "$RUN_DIR"
cp configs/quantization/backend/vllm/awq_w4a16.yml "$RUN_DIR/awq_w4a16.yml"
```

在复制的 YAML 中检查以下键。语料路径填按校准协议准备的本地数据集目录，`download: False` 的本地语料格式按固定提交说明准备。保留配方其余字段，再把实际运行配置随产物一起记录。

| 键 | 这条路线的值 |
| --- | --- |
| `model.type`、`model.path` | 注册名 `Qwen3`，指向固定 revision 的本地模型目录 |
| `calib.path`、`eval.path` | 本地校准集与评估集路径，分别核对数据和 token 预算 |
| `quant.method` | `Awq` |
| `quant.weight` | `bit: 4`、`symmetric: True`、`granularity: per_group`、`group_size: 128`、`need_pack: True` |
| `save.save_vllm`、`save.save_path` | `True`，以及尚未存在的绝对输出路径，例如 `$RUN_DIR/export` 展开后的实际路径 |

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" torchrun \
  --standalone --nnodes=1 --nproc-per-node=1 llmc/__main__.py \
  --config "$RUN_DIR/awq_w4a16.yml" --task_id qwen3-awq-w4a16
```

回到课程仓库，用 `--checkpoint` 指向输出的 `vllm_quant_model` 子目录。下面替换为真正的绝对路径。

```bash
python -m scripts.experiments.lesson0906 --checkpoint /absolute/path/to/lightcompress-run/export/vllm_quant_model --output-dir .local/runs/part-09-quantization/06-export/lightcompress-audit
```

本节调用了固定提交的 `update_vllm_quant_config`。输入的合成 JSON 包含旧 `quantization_config` 占位，该函数删除它并写入 `compression_config`，其中是 `pack-quantized`、`compressed-tensors`、对称 INT4 G128 和 `input_activations: null`。这是保存分支生成配置的直接证据。跑完完整课程路线，再用文件头确认真实 Layer 写出的 scale、zero-point、packed 和形状张量，按本次实际契约填写 [模型 Passport](../01-quantization-system-overview/README.md)。 [固定 AWQ 配方](https://github.com/ModelTC/LightCompress/blob/86f564ddb1d6548b228c67a10509a4ed7264345c/configs/quantization/backend/vllm/awq_w4a16.yml) · [固定启动脚本](https://github.com/ModelTC/LightCompress/blob/86f564ddb1d6548b228c67a10509a4ed7264345c/scripts/run_llmc.sh) · [配置写入与历史 LightLLM 观测](evidence/lightcompress-lightllm.json)

建议把 `framework/revision`、`algorithm`、`scheme`、`format`、`config_key`、目标 tensor 名与 shape 一并放在实验记录。只要其中一项来自不同运行，就先追溯产物和命令，再做数值或加载结论。
