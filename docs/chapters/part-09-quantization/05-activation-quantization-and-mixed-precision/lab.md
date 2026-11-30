# 9.5 实验手册：从激活 scale 到精度分配

[正文](README.md) · [练习与答案](exercises.md) · [输入数据](data/fixture.json) · [实验结果](results/README.md)

## 1. 运行并核对设置

在仓库根目录运行，Python 3.11+ 标准库即可。默认文件写入 `.local/runs/part-09-quantization/05-activation/`。

```bash
python -m scripts.experiments.lesson0905
python -m unittest tests.quantization.test_activation -v
```

输出 `summary.json` 记录数值结果、scale、整数 code 和候选策略，`cpu-passport.json` 记录数值与执行契约。可以对照 [公开结果](results/summary.json) 与 [CPU Passport](results/cpu-passport.json)。固定输入的摘要写入两个文件，方便核对。

实验把原始数据先转换为 FP32，再用 Python 浮点算术生成基准输出。W8A8 的乘加部分使用 Python 整数，按每个 K 分块的 scale 乘积恢复浮点输出。W4A16/W8A16 把激活和恢复后的权重转到 IEEE binary16，再以 Python 浮点进行乘加。第二组实验仅改变权重，所有策略都使用浮点激活和同一条 Linear/ReLU 路径。具体实现见 [CPU 参考](../../../../zero2vllm/quantization/activation.py) 和 [实验入口](../../../../scripts/experiments/lesson0905.py)。

## 2. 用同一份 W8 看静态和动态 A8

输入 $X$ 有两行、五列，$W$ 为 $[5,3]$。校准的静态上界为 1。打开 `activation_comparison.splits.range_shift.methods`，将输出与完整浮点参考对照：

| 激活契约 | scale 形状 | 超范围元素 / 总数 | 落在端点的 code | 最终输出 NMSE |
| --- | --- | ---: | ---: | ---: |
| 静态 per-tensor | $[1,1]$ | 3 / 10 | 3 | 0.187485 |
| 动态 per-token | $[2,1]$ | 0 / 10 | 2 | 0.00003639 |
| 动态 token 内沿 K 每 2 项分组 | $[2,3]$ | 0 / 10 | 6 | 0.00001939 |

先看 `activation_counts.range_exceedances`，再看 `endpoint_codes`。分块方案的端点增多，是因为多个小组各自有最大绝对值。查看 `in_distribution` 也能看到静态方案没有超范围元素。做实际校准时，不能只从这一批漂移输入判定静态策略的整体可用性。

### 同一行出现异常值时看两种参考

`same_row_outlier` 的第一行为 `[12,0.012,0.26,-0.35,0.07]`。选 `dynamic_token_block` 时，K 被切为 `[0,2)`、`[2,4)` 和 `[4,5)`。从 `partials[0][0]` 可以读到第一个 token、第一个输出的三个整数部分和 `[14351,-15875,762]`。用第一行的三个 A scale 与第一列的 W scale 逐项乘，再相加，最后对照 `output[0][0]`。这样同时覆盖了不同 scale、正负点积和一个元素的尾组。

| 同一 W8 权重 | 相对固定 W8 的输出 NMSE | 相对原始浮点权重的输出 NMSE |
| --- | ---: | ---: |
| 动态 per-token | 0.00001765 | 0.000008838 |
| 动态 token 内 K 分组 | 0.000001816 | 0.00002668 |

第一列用原始激活和同一恢复后的 W8 权重作为参考，能观察激活变化带来的误差。第二列还纳入了权重误差。在这组小样本上，两种比较的排序反过来了。可以把 `w8_reference_output` 与 `reference_output` 的差写出来，检查权重扰动在最终结果里怎样与激活扰动叠加。这个反例说明了为何要同时保存两个基准。

## 3. 看逐层误差，再选整个网络的策略

`mixed_precision` 固定三层权重形状 $[8,8]$、$[8,6]$、$[6,4]$。有 27 种候选，`policies` 包含每一种选择集结果，`sensitivity` 记录其余两层保持 FP16 时单独置换一层的误差。查看 `weight_value_bytes` 与 `weight_scale_bytes` 可以复算逻辑大小。比如全 W4 有 136 个元素，4 bit 数据合计 68 B，三个权重矩阵共有 18 个输出通道，scale 再占 72 B。

| 策略目标 | 层 0 / 1 / 2 | 逻辑权重 | 选择集 NMSE | 留出 NMSE |
| --- | --- | ---: | ---: | ---: |
| 全 W4 基线 | 4 / 4 / 4 | 140 B | 0.0119554 | 0.0274839 |
| 不超过 180 B | 4 / 8 / 8 | 176 B | 0.0037790 | 0.0068376 |
| 选择集 NMSE 不超过 0.006 | 4 / 4 / 8 | 152 B | 0.0041281 | 0.0126498 |
| 全 W8 基线 | 8 / 8 / 8 | 208 B | 0.00002136 | 0.00001854 |
| 全 FP16 基线 | 16 / 16 / 16 | 272 B | 0.000000207 | 0.000000277 |

第三行在选择集满足目标，在留出集超过 0.006。这条结果应如实保留。若 0.006 是业务需要的外部阈值，这次选择没有通过留出验收。可以扩展选择样本重选策略，再用一套独立样本做新一轮确认。

把 [输入](data/fixture.json) 复制到本地目录，改 `network.max_bytes` 或 `network.max_nmse` 后运行：

```bash
python -m scripts.experiments.lesson0905 --input .local/my-lesson0905.json --output-dir .local/my-lesson0905
```

试把字节上限改成 139 B。最便宜的策略需要 140 B，`fixed_memory` 应返回 `null`。如果再试其他上限，先看可行集合，再观察获选策略和留出集误差。遇到选不出来的条件，记录无可行解及失败的约束。

## 4. 可选 PyTorch 数学对照

已有 CPU PyTorch 环境时可运行。这个例子直接写整数 code、FP64 scale 和可手算的张量，用矩阵乘验证逐行 scale 的外积，以及逐 K 块 scale 对部分和的应用顺序。

```bash
python docs/chapters/part-09-quantization/05-activation-quantization-and-mixed-precision/examples/torch_epilogue.py
```

整数和应为 `[[0,11],[-6,-9]]`。逐行输出为 `[[0,1.375],[-0.1875,-0.5625]]`，逐块结果同逐元素恢复后再乘的结果完全一致。这个参考使用 CPU 的宽整数张量，部署时还要核对 kernel 的累加宽度。

## 5. 从本实验迁移到单卡验收

1. 固定模型、tokenizer、校准集与留出任务，先跑 FP16/BF16、W4A16、INT8 W8A8 三种候选。
2. 对于实际支持的组合，记录 `A/W` 存储类型、乘法类型、累加、scale shape 和实际 kernel。比较分阶段算子时间与真实服务的 TTFT、TPOT、吞吐。
3. 将 A100 与 C500 的版本、命令、正确性和性能分开保存。CPU 基线验证的是数值契约和策略选择，实机结论用各平台的记录来支持。
