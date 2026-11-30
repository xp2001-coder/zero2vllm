# 9.7 实验手册：从一个 word 到 Linear 输出

[正文](README.md) · [练习与答案](exercises.md) · [公开产物证据](evidence/real-checkpoints.json)

## 1. 重建 CPU 基线

在仓库根目录用 Python 3.11+ 运行。只需要标准库，实验数据由脚本固定生成。

```bash
python -m scripts.experiments.lesson0907
python -m unittest tests.quantization.test_checkpoint_abi -v
```

生成的报告位于 `.local/runs/part-09-quantization/07-checkpoint-abi/summary.json`，可对照 [公开基线](results/summary.json)。也可用 `--output-dir` 指定其他目录。实现见 [CPU ABI 参考](../../../../zero2vllm/quantization/checkpoint_abi.py) 和 [实验入口](../../../../scripts/experiments/lesson0907.py)。

固定 $N=16,K=32,G=8$。权重 code 为 $(n+k)\bmod16$，scale 为 $(1+g+n\bmod4)/16$，zero-point 为 $4+(g+n)\bmod8$。这些 scale 可由 FP16 精确表示。默认使用连续组，bias 取 0。输入一共有两行：

| 样本 | 非零输入 |
| --- | --- |
| `m=0` | `x[0]=1`，便于在输出中看到首个输入通道的权重 |
| `m=1` | `x[1]=1, x[3]=-1, x[23]=0.25`，让同一输出累加多个输入与分组 |

先不用解码器，直接用给定公式算第一行的 `y[0,0]=(0-4)/16=-0.25`。第二行的 `y[1,0]` 要累加 `k=1,3,23`，这三个权重分别是 $-3/16$、$-1/16$、$3/16$，所以 $-3/16+1/16+3/64=-5/64$。检查报告中的 `linear_reference_output`，再读每个 profile 的 `linear_max_abs_error`。

## 2. 验证三个正确 profile

| Profile | `qweight[0,0]` | `qzeros[0,0]` | 模拟张量 payload | 解包后 Linear 最大绝对差 |
| --- | --- | --- | ---: | ---: |
| `gptq-direct` | `0x76543210` | `0xBA987654` | 544 B | 0 |
| `gptq-v1-minus-one` | `0x76543210` | `0xA9876543` | 544 B | 0 |
| `awq-gemm` | `0x75316420` | `0xB975A864` | 416 B | 0 |

两个 GPTQ profile 只改了 zero-point 约定。AWQ 的 qweight 和 qzeros 都使用交错槽。三个 profile 以同一份逻辑矩阵独立编码，解包后都恢复了全部 code、scale、zero-point 和分组。这里的零差来自同一份已量化数据以及可精确表示的教学参数，实际量化带来的精度损失需对照原始浮点权重。

报告的 payload 以 I32 为 4 B、F16 为 2 B 计。三者的 qweight 都是 256 B、qzeros 都是 32 B、scales 都是 128 B。两个 GPTQ profile 各多出 128 B 的 I32 `g_idx`。这些值是张量布局的模拟字节数，实验代码不生成外部框架的 checkpoint，也不计序列化头和 bias。

实验还用 $z=8$、逻辑码 1 到 15 验证了对称的窄范围 $[-7,7]$。在教学 profile 中，N 必须按八槽对齐，GPTQ 的 K 也必须按八槽对齐，两种都要求 K 能完整分组。legacy 只接受数学零点 1 到 15。非整除尺寸、真实框架的填充与一般重排由 [9.8](../08-bit-packing-serialization-and-repack/README.md) 承接。

## 3. 注入三种错误

用同一个独立浮点参考验证格式解释。每个故障都保留了合法 shape 与 dtype。

| 改了什么 | 第一个该查的字段 | 两行输入的最大绝对差 |
| --- | --- | ---: |
| 读取 legacy qzeros 时使用 direct 约定 | producer 版本与 $z$ 偏移 | 0.25 |
| 将第一个 AWQ 权重 word 按普通槽序写入 | qweight 的槽排列 | 0.5625 |
| 把 `g_idx[k]=k%4` 当成 `k//8` | weight code 对应的组 | 2.078125 |

第三个故障对照中，正确的显式映射与错误的连续映射共享同样的 qweight bits。先用正文的 one-hot 手算单个权重，再看报告里两行输入覆盖到的输出。上表是这个 fixture 测出的差值，可用来检测回归。换模型和输入后，应重新计算误差。

## 4. 检查真实产物的元数据

[观测记录](evidence/real-checkpoints.json) 同时给出两份 Qwen 发布的固定 revision、config、index、分片名、哈希、准确的 HTTP 206 范围和选择的张量头字段。读者可直接用这份 JSON 完成手算，无需获取模型文件。两份文件分别取 88,232 B 和 70,464 B 的前缀与头，张量 offset 从 payload 起点计。

如果已有这些固定版本的完整本地目录，在仓库根目录用 [9.6 的预检命令](../06-quantization-frameworks-and-export/lab.md) 对照本节契约。以下目录名按实际路径替换。两个契约都指定 `quantization_config`，对比 `quant_method` 和选定张量的 dtype、shape。

```bash
python -m scripts.experiments.lesson0906 --checkpoint .local/models/qwen25-gptq --contract docs/chapters/part-09-quantization/07-checkpoint-formats-and-quantized-weight-abi/data/qwen25-gptq-contract.json --output-dir .local/runs/part-09-quantization/07-checkpoint-abi/real-gptq
python -m scripts.experiments.lesson0906 --checkpoint .local/models/qwen25-awq --contract docs/chapters/part-09-quantization/07-checkpoint-formats-and-quantized-weight-abi/data/qwen25-awq-contract.json --output-dir .local/runs/part-09-quantization/07-checkpoint-abi/real-awq
```

正确版本应得到 `contract.status=matched`。试着把 GPTQ 的契约传给 AWQ 目录，报告应指出 `quant_method`、`qweight` 的 shape 和 `g_idx` 存在差异。有些布局误读会通过这类检查，例如重量化时换了同形状的组参数，或只换了 nibble 读序。进一步验证使用与 producer 版本一致的解包路径，逐个确认 $q$、$z$、$s$，最后做 Linear 数值对照。

## 5. 把结论填入 Passport

| 记录项 | Qwen GPTQ-Int4 样例 | Qwen AWQ 样例 |
| --- | --- | --- |
| 输入与来源 | Qwen2.5-7B-Instruct，GPTQ 发布 revision `e9c932a…` | 同一原始模型，AWQ 发布 revision `b250375…` |
| 声明的方案 | INT4、G128、对称，`desc_act=false` | INT4、G128、GEMM，`zero_point=true` |
| 可观察的磁盘结构 | `qweight` I32 `[448,512]`，`g_idx` I32 `[3584]` | `qweight` I32 `[3584,64]`，该层无 `g_idx` 项 |
| 证据范围 | 指定配置、索引和头的 SHA-256。producer 具体版本与 payload 取值待核对 | 指定配置、索引和头的 SHA-256。具体位槽仍以 producer 与 payload 交叉验证 |
| 运行时 | 在目标版本、硬件上另填 loader、repack、kernel 和正确性 | 同左 |

继续用 [Passport 模板](../templates/model-passport.md) 记录其他层。GPU 实验要单独记录，尤其是 A100 和 C500 上的加载版本和实际后端。
