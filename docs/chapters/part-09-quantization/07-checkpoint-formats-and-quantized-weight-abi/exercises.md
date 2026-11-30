# 9.7 练习与答案

[正文](README.md) · [实验手册](lab.md) · [真实产物观测](evidence/real-checkpoints.json)

## 1. 先看非方阵，避免轴被方阵掩盖

**题目。** $W[N,K]=[96,64]$，INT4，$G=32$。假定两轴都完整对齐，写出 GPTQ 风格和 AWQ GEMM 的 `qweight`、`qzeros` 和 `scales` shape。

**答案。** GPTQ 的 `qweight` 为 $[64/8,96]=[8,96]$，AWQ GEMM 为 $[64,96/8]=[64,12]$。两边都有两组，`qzeros` 为 $[2,12]$，`scales` 为 $[2,96]$。`qweight` 均占 $768\times4=3072$ B。外层尺寸和 payload 大小都无法确定同一 word 中放的是输入还是输出。

## 2. 从码槽到文件字节

**题目。** 一个逻辑八槽是 `[8,9,10,11,12,13,14,15]`。按 GPTQ 自然槽和 AWQ GEMM 交错槽分别写出十六进制和小端四字节。

**答案。** 自然槽从低到高为 `8 9 A B C D E F`，所以 word 是 `0xFEDCBA98`，文件字节为 `98 BA DC FE`。AWQ 槽从低到高为 `8 A C E 9 B D F`，word 为 `0xFDB9ECA8`，文件字节为 `A8 EC B9 FD`。两个都是合法的 I32 原始位型。用 `& 0xF` 提取槽，不从 word 的负号推测 code 的解释。

## 3. 给定逻辑坐标，定位两个物理槽

**题目。** $K=32,N=16$，同一逻辑元素 $k=18,n=13$。GPTQ 与 AWQ GEMM 各读哪个 weight word 和哪个槽？

**答案。** GPTQ 查 `qweight[2,13]` 槽 2。AWQ GEMM 查 `qweight[18,1]`，输出相对槽位 `13%8=5`，查逆序数组的索引 5 = 6。因此 AWQ 读槽 6。用正向排列去取码会得到另一个通道。

## 4. qzeros 形状相同仍可能算错

**题目。** 在一个连续组内 $q=3,z=8,s=0.25$。legacy GPTQ 写入哪个槽值？用 direct 规则误读后，权重变化多少？如果这个输入的激活是 $-2$，对本输出影响多少？

**答案。** legacy 写 $8-1=7$。正确恢复 $-1.25$，误读为 $0.25(3-7)=-1$，权重增量 $+0.25$。激活乘上增量后贡献 $-0.5$。整层的错误为组别和输出有关的项求和。

## 5. 打包字节和 bias 都没变，为什么输出变了

**题目。** 用正文 $(n,k)=(0,1)$ 的 fixture。给定 `x[1]=1, x[k≠1]=0`，比较 `g_idx[k]=k%4` 与 `k//8`。能否只用另一个常数 bias 修复所有输入？

**答案。** 显式映射时 $g=1$ 输出 $-1/2$，连续映射时 $g=0$ 输出 $-3/16$，差为 $-5/16$。将这一个激活翻倍时差也翻倍。常数 bias 只能拟合特定输入，正确修复需要还原组映射或做能保持权重的转换。

## 6. 估算这一个真实投影的位开销

**题目。** Qwen 这两份 `k_proj` 均为 $512\times3584$ 个权重。计算计入 `qweight`、`qzeros`、`scales` 和可见 `g_idx` 的有效位宽。bias 与头部排除。

**答案。** 量化权重是 $512\times3584=1{,}835{,}008$ 项。每边 `qweight` 917,504 B，`qzeros` 7,168 B，`scales` 28,672 B。GPTQ 的 `g_idx` 再占 14,336 B，总共 967,680 B 即 4.21875 bpw。AWQ 这层合计 953,344 B，即 4.15625 bpw。这个指标只覆盖所列张量，也不包含 repack 和 GPU 对齐。

## 7. 用一份错配契约定位首个问题

**题目。** 误把 GPTQ 的检查契约交给 AWQ 本地目录。哪些检查能抓到错误？哪些权重配错还能通过？

**答案。** 检查能报告 `quant_method` 不符、`qweight` shape 不符和缺少 `g_idx`。两边 `qzeros`、`scales`、`bias` 的 dtype 和 shape 一样，换成同形状的数据照样能通过结构检查。位序或 offset 语义错误要结合实现与 payload，最后用独立数值参考检查。

## 8. 挑一个能明确验证轴或槽的输入

**题目。** 你想区别「AWQ qweight 忘记解交错」与「末端 bias 填错」。设计最少两类输入。

**答案。** 先跑全零输入确认每个输出的 bias。再跑一个 one-hot 输入恢复某一逻辑输入到所有输出的权重，选择目标 word 中互不相同的八个码，观察是否符合交错造成的列错位。若 scale 和 zero-point 同时不同，先独立核验它们，再判断误差从哪条张量路径进入。

## 9. 用版本化源码拆解兼容性

**题目。** 一个 GPTQ checkpoint 包含非单组的 `desc_act=true`，且实测 `g_idx` 不连续。能否用一个文件头报告宣称 vLLM v0.34.0 可以执行？

**答案。** 在该版本校验器中，非单组的激活排序会被拒绝。该报告只说明参数可见，下一步要选择支持对应契约的运行时，或者研究一种能保持量化参数与权重值的转换，并做数值验证。更改配置使校验通过不足以保证正确解码。 [v0.34.0 校验器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/gptq_utils.py#L20-L46)

## 10. 从文件追到 Marlin 入口

**题目。** AWQ 磁盘上的 qweight 沿 N 打包，vLLM 源码里为什么会出现沿 K 打包的中间张量？

**答案。** vLLM 的 AWQ Marlin 路径先按导出器的布局接收 checkpoint，再把原始 bits 重新放到后端所需布局。沿 K 打包的中间张量属于加载后的转换。需要观察源码的形状变化、重排与后续 kernel 的参数契约，才能把归因写进 Passport。 [vLLM v0.34.0 AWQ 转换](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py#L422-L485)
