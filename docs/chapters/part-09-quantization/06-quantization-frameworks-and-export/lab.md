# 9.6 实验手册：预检、发布产物与真实导出

[正文](README.md) · [练习与答案](exercises.md) · [框架对照表](framework-matrix.md)

建议先用小文件走完预检，再对照真实发布的权重。两组材料的证据范围不同。小文件可在普通电脑上重建，发布产物的记录来自固定 revision。实际生产环境和模型运行需要单独验证。

## 1. 在 CPU 上生成并检查最小产物

Python 3.11+ 标准库。在仓库根目录运行：

```bash
python -m scripts.experiments.lesson0906
python -m unittest tests.quantization.test_export_audit -v
```

默认读取 [fixture](data/fixture.json)，在临时目录写 `config.json` 和一个合法的 safetensors 容器，再调用和外部 checkpoint 相同的读头路径。默认报告留在 `.local/runs/part-09-quantization/06-export/summary.json`。可以对照 [公开基线](results/summary.json)。

| 本轮统计 | 预期 |
| --- | --- |
| 教学 format | `teaching-packed-int4-v1` |
| 文件头 / 载荷 / 整文件 | 224 / 32 / 264 B |
| 权重打包容器 | `linear.weight_packed`，I32，`[2,1]`，8 B |
| scale | `linear.weight_scale`，F16，`[2,2]`，8 B |
| 形状向量 | `linear.weight_shape`，I64，`[2]`，16 B |
| 核对结果 | `contract.status=matched` |

264 B 中还有文件开头的 8 B 长度字段。程序核对声明的 shape、dtype、数据区间和文件大小，可以识别头部重叠、截断、索引与文件不一致等问题。测试覆盖正常容器、分片、两种量化字段、缺失角色以及异常输入。本课 fixture 的 code 是教学值，任何 vLLM 启动结果都要用真实支持的产物获取。 [预检实现](../../../../zero2vllm/quantization/export_audit.py) · [safetensors 元数据说明](https://huggingface.co/docs/safetensors/metadata_parsing)

## 2. 从一个反例读懂 report

将以下内容保存到 `.local/lesson0906-wrong-shape.json`：

```json
{
  "schema_version": 1,
  "roles": [
    {
      "role": "packed weight",
      "tensor": "linear.weight_packed",
      "dtype": "I32",
      "shape": [2, 2]
    }
  ]
}
```

```bash
python -m scripts.experiments.lesson0906 --contract .local/lesson0906-wrong-shape.json --output-dir .local/lesson0906-wrong-shape
```

预期退出码为 1，仍保存报告。比较 `contract.roles[0].expected` 与 `observed`，可以看到文件里的正确形状是 `[2,1]`。这是对比输入契约与文件证据的结果，容器本身仍然完整。

| 退出码 | 使用时怎样理解 |
| ---: | --- |
| 0 | 清单已生成，若提供了契约，则该契约匹配 |
| 1 | 可读取文件，但与输入契约存在差异，报告仍可用于排查 |
| 2 | 文件结构或输入无法解析，或发生 I/O 错误 |

## 3. 用同一工具预检本地真实导出

把 `--checkpoint` 换成已导出目录。用于输出报告的目录放在 checkpoint 之外：

```bash
python -m scripts.experiments.lesson0906 --checkpoint .local/exports/quantized --output-dir .local/audits/quantized
```

可以再传 `--contract`。在契约里选定具体 `config_key`，填写 `quantization.quant_method` 与 `quantization.format` 的期望值，将角色对应到已由该格式文档或源码确认的精确张量名。生产方工具、revision、算法和 scheme 可提供在 `provenance`，报告会说明那是用户输入的声明。若两种顶层量化配置共存，就分别检查，记录运行时实际读了哪份。默认预检无需下载或反量化权重。

目前工具读取一份 `model.safetensors` 或由 `model.safetensors.index.json` 描述的分片，按 safetensors 的字节对齐 dtype 子集检查头部。解包后的数值、别名、模型能否启动和 GPU 后端留给对应实测。

## 4. 对照两个已发布产物

下面的记录核对了公开配置、索引和指定分片的文件头。可在无 GPU 的机器上阅读，模型和分片具体地址见记录。

| 证据对象 | q_proj 容器与 scale | 如何解释 |
| --- | --- | --- |
| LLM Compressor 的公开 RedHat Qwen3-8B | `weight_packed` I32 `[4096,512]`，`weight_scale` BF16 `[4096,32]` | 配置和 recipe 均为 G128，文件头与组数相符。模型卡正文里的 G64 保留为冲突记录。 [观测记录](evidence/redhat-qwen3-8b.json) |
| LightCompress 的公开 LightLLM 产物 | `weight` I32 `[16384,2048]`，`scales` BF16 `[16384,128]`，还有 `zeros` | 这是 `save_lightllm` 分支的发布产物。命名、零点张量和配置入口都应按对应引擎验证。 [观测记录](evidence/lightcompress-lightllm.json) |

第一个例子重点看配置与实物的一致性，第二个例子重点看不同消费端的存储约定。两个模型来自不同发布流程，用它们来学习如何留证据。算法质量、压缩率和运行时效率的公平对照需要固定同一个输入模型和实验协议。

## 5. 选一个生产路线继续做

先用小 checkpoint 验证生产、保存和读取过程，再替换成固定的 Qwen3-8B 主线。LightCompress 的单卡完整命令、LLM Compressor 的小模型导出及证据范围见 [两条生产路线](producer-runs.md)。跑完后把 config、recipe、分片清单、预检报告和质量结果填进 [Passport](../templates/model-passport.md)。一次校准或导出的完成记录，只代表对应阶段。设备运行和性能分别记录。
