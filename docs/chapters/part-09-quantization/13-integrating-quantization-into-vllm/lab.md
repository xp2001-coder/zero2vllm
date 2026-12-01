# CPU 实验 · 从 safetensors 字节到 Linear

[9.13 正文](README.md) · [逐段读源码](source-walk.md) · [设备实验](gpu-lab.md)

本实验在 Python 3.11+ 的标准库环境下直接运行。它写入两个包含真实字节的微型 safetensors，随后读回配置、检查参数槽、加载 payload、进行整数 Repack 并算出 Linear。候选条件使用显式传入的设备属性和算子集合。所有数值均由 CPU 参考实现计算。

## 1. 生成输入并复现公开结果

从课程仓库根目录执行。

```bash
python -m scripts.experiments.lesson0913 --output-dir .local/runs/part-09-quantization/13-runtime-integration
python -m unittest tests.quantization.test_runtime_dispatch -v
```

`--output-dir` 下面包含以下产物。

| 子路径 | 内容 |
| --- | --- |
| `awq-gemm/` | 仿射 INT4 AWQ GEMM 的 `config.json`、`model.safetensors` |
| `gptq-legacy/` | 对称 INT4 GPTQ，旧版落盘零点采用 `z-1` |
| `invalid-desc-act/` | GPTQ 分组配置中把 `desc_act` 改为 true |
| `invalid-parameter-name/` | 保留 AWQ 零点 payload，把名字从 `qzeros` 改成 `zeros` |
| `summary.json` | 路径、参数规格、文件哈希、阶段输出和失败原因 |

用 [公开结果](results/cpu-summary.json) 核对。重新运行会生成相同的 JSON，实际路径、时钟和机器名称不写入结果。

## 2. 先手算一列，再看 word

逻辑权重 `W[N,K]=[64,128]`，沿 K 按 32 分组，组数是 4。指定 `model.layers.0.self_attn.o_proj` 的一个 CPU 教学层，bias 为零。两份产物共用整数码和 scale 生成式，零点各不相同。对输出列 $n$、输入位置 $k$ 及组 $g=\lfloor k/32\rfloor$，

$$
q_{n,k}=(n+3k+g)\bmod 16,\quad s_{g,n}=\frac{1+g+(n\bmod4)}{16},\quad
z_{g,n}^{\rm AWQ}=5+((g+n)\bmod7),\quad z_{g,n}^{\rm GPTQ}=8.
$$

输入有两行。

- 第 0 行只令 `x[0]=1`，结果等于反量化后的第 0 列权重。
- 第 1 行设置 `x[1]=1, x[41]=-0.5, x[72]=0.25, x[127]=2`，覆盖四个 K 组。每个输入位置先找到自己的 scale 和 zero-point，再把带符号输入乘进去。

AWQ 第 0 行输出的前四列为 `[-0.3125, -0.625, -0.9375, -1.25]`。例如 $n=1,k=0$ 时 $q=1,z=6,s=1/8$，所以 $y=-5/8$。GPTQ 第 0 行前四列为 `[-0.5, -0.875, -1.125, -1.25]`。这组可手算输入允许严格比较，输出不经过 Tensor Core，也不模拟 FP16 累加舍入。

打开 `runs.awq_marlin_candidate.process_weights_after_loading` 核对。

| 角色 | 磁盘 AWQ | CPU 预处理后 |
| --- | --- | --- |
| `qweight` | `[128,8]`，首个 word `0x75316420` | `[16,64]`，首个 word `0x52fc9630` |
| `qzeros` | `[4,8]`，首个 word `0x5a86b975` | `[4,8]`，首个 word `0x5ba98765` |
| `scales` | `[4,64]`，首值 `0.0625` | `[4,64]`，首值 `0.0625` |

`qweight` 原 word 对应第一行的八个输出通道。新 word 对应第一个输出通道的八个输入位置，最低 nibble 起的整数码是 `[0,3,6,9,12,15,2,5]`。CPU 模型用 [9.8 的 GPTQ-direct 教学格式](../08-bit-packing-serialization-and-repack/bitstream-lab.md)，zero-point 仍是 `[G,N/8]`。真实上游的 AWQ 中间 zero-point 是 `[N/8,G]`，Marlin 第二次转换还会做 Kernel 专用排列。 [源码形状对照](source-walk.md)

## 3. 顺序读五段报告

| 报告字段 | 此时可确认 | 在代码里继续追 |
| --- | --- | --- |
| `configuration` | 量化方法、磁盘 ABI、group size | `parse_config()` |
| `create_weights` | 层方法、候选类、预期布局、参数槽和拒绝原因 | `select_route()`、`parameter_specs()` |
| `load_weights` | 完整磁盘名、dtype、shape、相对 payload 起点的偏移及字节数 | `load_weights()` |
| `process_weights_after_loading` | Repack 前后 shape、首 word 和是否复用原对象 | `process_weights_after_loading()` |
| `apply` | CPU 参考消费的结果、输出形状及与独立公式的最大绝对误差 | `apply_reference()` 与实验脚本的 `_expected()` |

加载器以 **8 字节长度前缀 + 头部长度 + 张量起始偏移** 定位 payload。比如 AWQ `qweight` 长度为 $128\times8\times4=4096$ B。下一个 `qzeros` 读取相对偏移 `[4096,4224)`。交换 shape 的两维仍然是 4096 B，但参数槽校验会拒绝。用测试里的 `test_same_bytes_different_shape_rejected_by_destination` 观察这一点。 [实验 CLI](../../../../scripts/experiments/lesson0913.py) · [参考实现](../../../../zero2vllm/quantization/runtime_dispatch.py) · [定向测试](../../../../tests/quantization/test_runtime_dispatch.py)

### 同一份 AWQ 权重走两种消费契约

默认的 AWQ 路径和两条回退案例都读取同一个文件，`container_sha256` 相同。本实验的 batch-invariant 及缺失 Repack op 案例进入“保留 AWQ 布局，执行显式 DQ”的教学策略，`reused_loaded_object=true`。默认候选要求转换成 GPTQ-direct，`reused_loaded_object=false`。三者的数值输出相同，`max_abs_vs_scalar_equation=0`。对照这个表时记录两个字段，`kernel_candidate` 是被模拟选中的类或路线，`actual_consumer` 始终是 CPU reference Linear。

在真实 vLLM，候选筛选和扩展实际可用性是分开的检查点。缺少编译符号也可能到预处理或执行时才报错。本实验的预检提前拒绝缺符号候选，用来演示登记“为什么选路不同”。 [上游选择器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/__init__.py#L849-L912)

## 4. 注入故障并找第一处失败

| 故障 | 预期阶段 | 先观察什么 |
| --- | --- | --- |
| 分组 GPTQ 的 `desc_act=true` | configuration | 描述分组的字段是否属于当前版本支持的 profile |
| 强制 Marlin 并开启 batch-invariant | create_weights | 本实验拒绝的候选及原因 |
| 模拟 MetaX 平台但未提供该教学策略 | create_weights | 缺少已验证平台策略，不能用 CUDA 条件替代 |
| 本地 K=80，group size=32 | create_weights | 组在第 80 列切开 |
| 在 apply 前给出未经 Repack 的 AWQ 参数 | apply | 消费者要求的布局名与实参不同 |
| 零点内容完整，磁盘名改为 `zeros` | load_weights | 已注册的 `qzeros` 参数缺少匹配 |
| GPTQ 的 `z-1` 按直接零点读取 | 数值对照 | 形状、dtype 均合法，最大绝对误差 **1.0625** |

最后一行的原因可以手算。第 1 行输入按 $1,-1/2,1/4,2$ 分布在四组。对 $n=3$，四组 scale 分别是 $4/16,5/16,6/16,7/16$。把 $z=8$ 误读成 7，误差为

$$
\Delta y = 4/16 - (5/16)/2 + (6/16)/4 + 2(7/16)=17/16.
$$

真实上游对称 GPTQ 的 Kernel 通过 weight scalar type 使用固定 bias 8。这里读取和修改 `qzeros` 只用于演示旧版产物的零点契约。 [实际 AutoGPTQ 层方法](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_gptq.py#L316-L464)

## 5. 交付

提交给助教的实验记录应有配置和 checkpoint 哈希、至少一个位槽手算、两条不同选路的输出、一个拒绝错误和一处静默偏差的复算。用 [Runtime Trace](runtime-trace.md) 记录阶段证据，再选 [练习](exercises.md) 中一道切片题。模型加载、离线生成和在线服务的验证在 [实机实验](gpu-lab.md) 独立记录。
