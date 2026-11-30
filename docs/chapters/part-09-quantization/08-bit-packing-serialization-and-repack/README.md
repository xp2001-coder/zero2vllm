# 9.8 位打包、序列化与 Repack

[本篇目录](../README.md) · [上一节 9.7](../07-checkpoint-formats-and-quantized-weight-abi/README.md) · [字节级实验](bitstream-lab.md) · [原有 INT4 Linear 实验](lab.md) · [练习与答案](exercises.md) · [下一节 9.9](../09-weight-only-gemv-gemm-and-tuning/README.md)

一个 3 bit 码从第 30 位开始，低两位在当前 I32，最高位在下一个 I32。另一个常见场景是权重已经量化，但 GPU 需要换打包轴和 tile 布局。它们都在搬位，验收标准分别是**字节一致**与**逻辑权重一致**。这一节把两条标准都落到 CPU 实验，并用 vLLM 源码说明磁盘布局怎样变成后端参数。

前置是 [9.2 数值表示与张量契约](../02-numerical-representations-and-tensor-contracts/README.md) 和 [9.7 权重 ABI](../07-checkpoint-formats-and-quantized-weight-abi/README.md)。这里直接接收已经确定的整数码，不重新求量化参数。

## 1. 先分清码、容器与文件字节

一个整数 code 的位宽由数值契约决定。INT4 的码可以使用无符号 $[0,15]$，也可以用 4 位补码表示 $[-8,7]$。要恢复数学权重，还要知道 scale 与 zero-point。把这些码放入 U8 或 I32 时，容器承载的是一组位，容器显示的符号只影响人怎样读这个 word。

沿用旧实验的补码数组 `[-8,-1,0,7,-7]`。五个 4 位码依次是 `8 f 0 7 9`。若低槽先放，旧 U8 实验两个码为一组，写 `f8 70 09`。同一扁平序列若要求 32 位 word 对齐，写 `f8 70 09 00`。两种写法分别交付 3 B 与 4 B，读取时都要知道逻辑元素数为 5。 [U8 打包和非对齐 Linear 实验](lab.md)

| 一层契约 | 例子 | 读错后的表现 |
| --- | --- | --- |
| 数值码 | 3 bit 补码的 `111` 是 $-1$，无符号是 $7$ | 所有字节一致，数值仍可能完全不同 |
| bit 槽 | 第一个码从容器的最低位开始，AWQ GEMM 等格式可以有槽置换 | 同一 word 被解成另一组逻辑通道 |
| 容器视图 | U32 `0xc0000000` 改用 I32 显示是 `-1073741824` | 如果误把容器当成单个有符号码，会在错的层次做符号扩展 |
| 序列化 | 小端写 `00 00 00 c0` | 每个 word 内读到了错误的高低字节 |

读补码时先提取完整的 $b$ 位，再检查该码的符号位。比如 INT3 的 `100,111,000,011` 分别解释为 $-4,-1,0,3$。这一步与读取负的 I32 容器分开。

## 2. 连续 bitstream 怎样跨过 word 边界

将第 $i$ 个 code 的最低位放在全局位置 $p=i\,b$。令 $w=\lfloor p/32\rfloor$、$r=p\bmod32$。当 $r+b\leq32$，从 `words[w]` 的位 $r$ 取出 $b$ 位即可。如果 $r+b>32$，当前 word 只剩 $a=32-r$ 位，剩余 $b-a$ 位放到下一 word 的低位。用无符号 word 读回的核心运算如下。

```python
mask = (1 << bits) - 1
raw = words[w] >> r
if r + bits > 32:
    raw |= words[w + 1] << (32 - r)
code_bits = raw & mask
```

最后的 mask 只保留一个 code。若契约采用 $b$ 位补码，当 `code_bits >= 1 << (b - 1)`，再减去 `1 << b`。对 4 bit 的连续 word，$r$ 只可能是 $0,4,\ldots,28$，不会拆 code。INT3、INT5、INT6、INT7 则出现跨界。

![INT3 的低两位和高一位分别进入相邻 word](assets/int3-crossing.svg)

以 INT3 的 `[0] * 10 + [7,5]` 为例，码 7 从 bit 30 开始，留下的两个低位 `11` 写入 word 0 的位 31:30，最高位 `1` 写入 word 1 的位 0。后面的码 5 从 word 1 的位 1 开始，所以 word 1 等于 $1+(5\ll1)=11$。读回码 7 时，低片段是 3，高片段是 1，组合为 $3+(1\ll2)=7$。最后一个有效位是全局位 35，两个 word 的其余高位补 0。 [字节级实验和黄金值](bitstream-lab.md)

| 打包策略 | INT3 的容量 | 读取特点 |
| --- | --- | --- |
| 连续 bitstream | 32 个码正好 96 bit，即 3 个 word | 某些码要读取相邻 word。任意 $L$ 个码要 $\lceil Lb/32\rceil$ 个 word |
| 每 word 只存完整 code | 每 word 10 个码，高 2 位闲置 | 可用 $i//10$ 和 $i\%10$ 定位，一个码只读一个 word |
| 分块对齐再连续打包 | 每块可按 32 个 INT3 码打包成 3 个 word，独立开头 | 可以按块定位，最后不足一块的处理由格式约定 |

连续流从 word 对齐开始，经过 $32/\gcd(32,b)$ 个码后会再次对齐。INT6 每 16 个码对齐到 3 个 word。工程里还会按 group、行或 tile 单独重启 bitstream，随机访问、尾部浪费和解包代价都会随这个选择变化。不能只用一个“INT3”标签确定实现。

### 固定源码里的 INT3 跨界

AutoGPTQ v0.7.1 的一条 CUDA QuantLinear 写入路径把一列上的 32 个 INT3 码分配到 3 个 word，零基索引 10 和 21 分别跨越第一、第二道 word 边界。例如只给 `c[10]=5`、`c[21]=7`，三个自然 word 分别为 `0x40000000`、`0x80000001` 和 `0x00000003`。本节把这组源码推导的值作为独立黄金值。该写入路径的宽度集合包含 2、3、4、8，课程的 INT5、INT6、INT7 是此处定义的连续流示例。 [AutoGPTQ v0.7.1 写入](https://github.com/AutoGPTQ/AutoGPTQ/blob/v0.7.1/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L127-L186) · [相应的拆码](https://github.com/AutoGPTQ/AutoGPTQ/blob/v0.7.1/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L256-L277)

## 3. 序列化、行边界和 padding

实验将 U32 word 逐个写成 4 个小端字节，再从文件读回。原始 `.bin` 只带 payload。解码契约另记 `bits`、`count`、`signed_codes`、`word_bits` 和 bit 槽顺序。`count` 缺失时，不能知道末尾哪些位属于真实 code。这里要求字节长度是 4 的倍数、word 数恰好匹配逻辑长度，并要求最后一个 word 的未用高位为零。截短一个字节、多写一个完整 word 和写脏高位分别由不同检查抓住。

safetensors 加上容器和张量目录。前 8 字节是小端无符号头长度，后面是 JSON 头和小端、连续行主序的张量 payload。头内的 `data_offsets` 是相对 payload 起点的半开区间。比如磁盘保存 `[Kpack,N]` 的 I32，单列 $n$ 的逻辑 word $i$ 和 $i+1$ 在文件里相距 $4N$ 字节。逻辑上的相邻 word 可以隔着其他列，不能直接在文件字节串上走一条每次加 4 的解码循环。 [safetensors 规范](https://github.com/huggingface/safetensors#format)

分清下面三种空白，因为它们所处的层次不同。

| 空白位置 | 例子 | 谁负责解释 |
| --- | --- | --- |
| 流尾的 bit | 12 个 INT3 是 36 bit，两 word 的末尾 28 位不属于任何码 | 由 `count` 跳过，教学格式要求其位型为零 |
| 行或块的边界 | $W[N,K]=[3,11]$ 的 INT3，每行 33 bit，按行重启并对齐要 24 B，整矩阵连续打包只要 16 B | 索引要带每行起点或固定行跨度，并跳过各行尾部 |
| GPU kernel 的填充 lane | 增加 K 或 N 以符合后端 tile 对齐 | 若无掩码且要编码数值零，仿射量化用 $q_{\rm pad}=z$。也可以由具体实现补零激活、切掉填充输出 |

例如 $s=0.25,z=5$，填一个会参与计算的 `q=0` 会解出 $-1.25$，而零激活乘它时该项为零。vLLM Marlin 的相应前向辅助函数会为 K 维补零激活，并裁去 N 维填充输出。把文件末尾清零的习惯直接用于仿射量化 lane，会把不同问题混在一起。 [vLLM v0.34.0 Marlin 前向](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L635-L677)

## 4. 按逻辑坐标实现 Repack

Repack 的核心工作是从逻辑坐标反查源槽，把同一个整数码写进目标槽。先看 CPU 例子。逻辑权重是 $[N,K]=[16,24]$，每 8 个输入一组，采用 9.7 学过的两种布局。AWQ GEMM 的权重沿 N 打包并交错，GPTQ-direct 权重沿 K 打包且自然排序。

![沿逻辑坐标把码从 AWQ 槽位搬到 GPTQ-direct 槽位](assets/repack-coordinate.svg)

实现按每个目标 word 枚举八个逻辑坐标。对每个 $(k,n)$，解源 word 的正确槽，把取出的四位放到目标槽。对 `qzeros`，坐标换成 $(g,n)$，两边都沿 N 打包，但槽序仍要转换。该参考直接搬整数，只在最后的独立数值验收中构造反量化权重。scale 保持原有的组和输出下标，AWQ 隐式连续组会变成 GPTQ-direct 显式 `g_idx[k]=k//G`。

逆向转换要求目标可以表达源契约。AWQ GEMM 的隐式连续分组无法表示 9.7 的非连续 `g_idx`，本实现遇到该情形会报错。目标为 GPTQ-direct 时 K 还须满足完整 8 码 word。GPTQ legacy $\text{stored}=z-1$ 也需要另行处理数值编码，此处只接受两个 direct zero-point 格式。 [CPU Repack 实现](../../../../zero2vllm/quantization/repack.py)

验收顺序先写独立的黄金 word，再检查双向搬回的字节，最后对照逻辑 `q/z/s`、分组和 Linear 输出。只做 encode/decode 的往返测试，两侧若共享同一个错置换，仍可能得到全绿。只检查 `qweight`，则会漏掉 `qzeros` 使用错误槽序的情况。比如保持 `qzeros[3,2]` 的形状却直接复制 AWQ word，一个 one-hot 输出会从 0 变成 −0.25。 [实验结果](results/bitstream-summary.json)

## 5. vLLM 实际把哪几层布局分开

固定 vLLM v0.34.0，沿 AWQ Marlin 路径读下面三步。先观察张量在 loader 注册时的形状，再检查 `process_weights_after_loading`，最后追到 `gptq_marlin_repack` 与 scale、zero-point 的置换。下面用无 padding 的 $K=128,N=64,G=32$ 权重算形状，组数 $C=K/G=4$。

| 位置 | qweight | qzeros 与 scales |
| --- | --- | --- |
| AWQ checkpoint 与 loader 初始张量 | `[K,N/8] = [128,8]`，沿 N 交错 | qzeros `[C,N/8]=[4,8]`，scales `[C,N]=[4,64]` |
| vLLM AWQ 归一化 | `[K/8,N]=[16,64]`，沿 K 按自然槽打包 | qzeros 转成 `[N/8,C]=[8,4]`，scales 仍是 `[4,64]` |
| Marlin 后端权重准备 | `[K_pad/16,N_pad*16/8]=[8,128]`，权重按 16×64 的 repack tile 组织 | scale 和 zero-point 走各自的置换，布局由后端定义 |

中间一行的 qzeros 已经转置。前一节的 GPTQ-direct 教学结构仍是 `[C,N/8]`，是另一个契约。最后一行的 repack tile 也有独立含义，实际 GEMM 如何安排线程块和工作量由算子实现决定。真实形状可能需要 padding，应在日志中记录 padded K/N。 [AWQ 初始化与归一化](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L88-L160) · [调用后端准备](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L420-L485) · [Marlin 后处理](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L73-L149) · [CUDA 重排](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/gptq_marlin_repack.cu) · [custom op 输出形状](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/_custom_ops.py#L990-L1014)

上表三行在这个无 padding 的例子中 qweight 都占 4,096 B，但初始化还可能同时持有源、目标和解包中间值。比如一个完全展开成 I32 的 $[K,N]$ 辅助数组就需要 $4KN$ B，是 4 bit packed qweight 的 8 倍。实际峰值要测，加载时的 repack 成本也要单独记录。后面的 [9.9](../09-weight-only-gemv-gemm-and-tuning/README.md) 会把一次性的权重准备与每次 Linear 的读权重、解包和乘法拆开看。

## 6. 验收

1. 手算一个跨 word 的 INT3 码，再核对文件字节与 I32/U32 两种视图。
2. 分别按整流、逐行对齐计算同一非整除形状的字节数，说清 padding 属于哪一层。
3. 用 [字节级实验](bitstream-lab.md) 验证无误差 Repack，解释只搬 qweight 为什么会算错。将源格式、目标格式、零点规则和数值证据写进 [Passport](../templates/model-passport.md)。
