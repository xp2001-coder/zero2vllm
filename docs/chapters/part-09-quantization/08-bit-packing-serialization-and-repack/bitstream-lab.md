# 9.8 实验手册：写入字节、读回码、逆转布局

[正文](README.md) · [原有 INT4 Linear 实验](lab.md) · [练习与答案](exercises.md)

## 1. 生成本地二进制和报告

在仓库根目录用 Python 3.11+ 运行。本实验只使用标准库。

```bash
python -m scripts.experiments.lesson0908
python -m unittest tests.quantization.test_bitstream tests.quantization.test_repack -v
```

默认输出目录是 `.local/runs/part-09-quantization/08-bit-packing-serialization-and-repack/bitstream/`。其中有六个原始 `.bin` 文件和一份 `summary.json`。需要隔离不同的运行时可传 `--output-dir .local/runs/repack-practice`。报告含逻辑输入、容器视图、黄金 word、文件字节与 Repack 对照，可与 [公开基线](results/bitstream-summary.json) 核对。 [实验入口](../../../../scripts/experiments/lesson0908.py) · [位流实现](../../../../zero2vllm/quantization/bitstream.py)

## 2. 核对黄金文件

表中的 `0 × n` 表示 `n` 个连续的零。先手算第一个跨界码在当前 word 剩余几位，再核对第二个 word。使用完整 word 的小端序列化。

| 样例 | 输入 | word 值 | 文件字节 |
| --- | --- | --- | --- |
| INT3 跨界 | `0 × 10, 7, 5` | `c0000000, 0000000b` | `00 00 00 c0 0b 00 00 00` |
| INT5 跨界 | `0 × 6, 31, 21` | `c0000000, 000000af` | `00 00 00 c0 af 00 00 00` |
| INT6 跨界 | `0 × 5, 63, 37` | `c0000000, 0000025f` | `00 00 00 c0 5f 02 00 00` |
| INT7 跨界 | `0 × 4, 127, 85` | `f0000000, 000002af` | `00 00 00 f0 af 02 00 00` |
| INT3 补码 | `-4, -1, 0, 3` | `0000063c` | `3c 06 00 00` |
| AutoGPTQ INT3 的源码推导样例 | 32 个码，只有 `c[10]=5,c[21]=7` | `40000000, 80000001, 00000003` | `00 00 00 40 01 00 00 80 03 00 00 00` |

原有 INT4 半字节路径用 `[-8,-1,0,7,-7]` 对照 `f8 70 09`，仍可用 `python -m zero2vllm quant-demo` 重跑包含非整除 K 的 Linear。新实验还将 $[N,K]=[3,11]$ 的 INT3 权重分别按整矩阵和按行打包，结果是 16 B 与 24 B。前者跨行延续 bitstream，后者的每行起点按 8 B 间隔，逐行都能单独解码。

## 3. 用 Python 手工读出跨界码

在仓库根目录进入 `python` 交互环境，粘贴以下代码。默认实验输出位置如下，若使用自定义目录需改相应路径。

```python
from pathlib import Path

from zero2vllm.quantization.bitstream import deserialize_words, unpack_words

path = Path(
    ".local/runs/part-09-quantization/08-bit-packing-serialization-and-repack/"
    "bitstream/int3-crossing.bin"
)
payload = path.read_bytes()
words = deserialize_words(payload)
print(words)                                        # (3221225472, 11)
print(deserialize_words(payload, signed_words=True)) # (-1073741824, 11)
print(unpack_words(words, count=12, bits=3)[-2:])      # (7, 5)
```

接下来尝试在内存中改一份数据。保留磁盘上的基线文件，以便比对。

1. `deserialize_words(payload[:-1])` 截短一个字节，应报告不完整的 I32/U32 容器。
2. `unpack_words((*words, 0), count=12, bits=3)` 多提供一个 word，应报告数量不匹配。
3. `unpack_words((words[0], words[1] | (1 << 4)), count=12, bits=3)` 置位最后一个 word 的第一位填充位，应报告尾部非零。
4. 试 `unpack_words(words, count=13, bits=3)`。这次错误长度会把零 padding 的一部分当成真实的值 0，格式校验仍可能通过。这说明真实元素数应来自可信的上层契约。

最后一条给出了为什么要保存 `count` 的实际反例。除长度外，补码码值与容器符号也是两个独立选项。解码先用 U32 保存完整位型，再根据 `signed_codes` 解释每个 $b$ 位的 code。

## 4. 重排一个非方阵权重

用 $N=16,K=24,G=8$。定义 $q[n,k]=(3n+k)\bmod16$，$s[g,n]=(1+g+n\bmod4)/16$，$z[g,n]=(2n+g+1)\bmod16$。默认是沿 K 的连续组。两个方向调用同一个接口。 [Repack 实现](../../../../zero2vllm/quantization/repack.py)

```python
from zero2vllm.quantization.checkpoint_abi import (
    AWQ_GEMM, GPTQ_DIRECT, LogicalInt4Linear, pack_int4_linear,
)
from zero2vllm.quantization.repack import repack_int4_linear

layer = LogicalInt4Linear(
    [[(3 * n + k) % 16 for k in range(24)] for n in range(16)],
    [[(1 + g + n % 4) / 16 for n in range(16)] for g in range(3)],
    [[(2 * n + g + 1) % 16 for n in range(16)] for g in range(3)],
    group_size=8,
)
awq = pack_int4_linear(layer, layout=AWQ_GEMM)
gptq = repack_int4_linear(awq, layout=GPTQ_DIRECT)
assert repack_int4_linear(gptq, layout=AWQ_GEMM) == awq
```

验收时先检查两个黄金 word，再验证完整量化参数与 Linear：

| 检查项 | AWQ GEMM | GPTQ-direct |
| --- | --- | --- |
| `qweight` shape | `[24,2]` | `[3,16]` |
| `qweight[0,0]` | `0x5f932c60` | `0x76543210` |
| `qzeros[0,0]` | `0xfb73d951` | `0xfdb97531` |
| `qzeros` shape | `[3,2]` | `[3,2]` |
| scales 和 group | scales 原值，隐式连续组 | scales 原值，显式连续 `g_idx` |

对 $k=10,n=10$ 手查：AWQ 读 `qweight[10,1]` 的槽 1，GPTQ-direct 读 `qweight[1,10]` 的槽 2，两边均取到 $q=8$。$g=1$，$s=1/4$，$z=6$，因此输入 $X[10]=1$、其余为零时，第 10 个输出是 $0.5$。程序还用另一个 one-hot 输入检查 $k=0$。故意把 AWQ 的 `qzeros` 原样覆盖到 GPTQ 上时，该输入的第 1 个输出从 $0$ 变为 $-0.25$。正常路径 `linear_max_abs_error=0.0`，且逆向恢复了源 packed 张量。

## 5. 把证据写进 Passport

| 字段 | 本次 CPU 填法 |
| --- | --- |
| 数学契约 | 教学 INT4 无符号码，逐组逐输出 scale 与 zero-point，连续 G8 |
| 源布局 | AWQ GEMM，qweight 沿 N 交错，qzeros 使用相同交错槽 |
| 目标布局 | GPTQ-direct 自然槽，qweight 沿 K，qzeros 沿 N，零点直接编码 |
| 序列化 | I32 原始位型按小端写，其他位宽的普通 bitstream 由 `bits/count` 定义 |
| 数值证据 | 独立黄金字节，正反向和 $q/z/s/g$ 一致性，两个 one-hot 的误差为 0 |
| 路径与设备 | CPU 教学参考。正式后端的布局、启动时间、峰值内存和性能留给目标设备实测 |

参考 [Passport 模板](../templates/model-passport.md)。本次位移和数值对照验证的是教学变换，两种布局的尺度和零点能够直接对应。正式 Marlin 的分块置换由源码案例追踪。
