# 9.13 练习与参考答案

[正文](README.md) · [源码导读](source-walk.md) · [CPU 实验](lab.md)

## 1. 三个名字分别指什么

checkpoint 写 `quant_method=awq`，层对象为 `AutoAWQMarlinLinearMethod`，profiler 出现 Marlin 模板名。哪个名称可用来判断磁盘 packing 轴？哪个名称能证明发生了设备计算？

**答案。** 磁盘配置和 producer 具体版本给出 ABI 线索，继续用权重文件头、bit order 和零点约定确认。层方法表明如何创建权重和走向后端。设备 profiler 中与该次 Linear 对齐的 Kernel 事件才证明计算实际发生。

## 2. 计算 K 和 V 的融合偏移

单卡 Qwen3-8B 的 Q、K、V 输出宽分别为 4096、1024、1024。INT4 AWQ 每个 INT32 容纳八个码。写出 V 投影的 `qweight`、`qzeros`、`scales` 在融合参数上的输出轴区间。

**答案。** V 的逻辑区间是 `[5120,6144)`。`qweight` 与 `qzeros` 沿 N 打包，区间是 `[640,768)`。`scales` 不打包，区间仍为 `[5120,6144)`。如果把 `640` 用作 scale 的起始逻辑列，写入位置会落在 Q 段。 [QKV 加载](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py#L1264-L1287)

## 3. 从首个 AWQ word 还原整数码

CPU 实验的 `0x75316420` 从低位开始解包后是什么？如何变回这一组的逻辑列顺序？与 Repack 后的第一个 word 有什么对应关系？

**答案。** 低位先得到 `[0,2,4,6,1,3,5,7]`。按索引 `[0,4,1,5,2,6,3,7]` 取出后恢复 `[0,1,2,3,4,5,6,7]`。重新沿 K 打包时，新首 word 取同一个输出通道的八个不同输入位置。其中最低 nibble 都取逻辑坐标 `(0,0)`，其余槽位通常对应不同的码。

## 4. 判断哪个形状可以补齐

设 $K=96,N=48,G_{\rm size}=32$，另有一个 rank 的 $K=80,N=48,G_{\rm size}=32$。哪个可以通过 tile padding 处理？第二个形状还缺什么信息？

**答案。** 前者有三组完整的 32，可为后端尺寸补齐到 K=128、N=64。后者用作均匀 K 分片时，80 切在一组中间，后端准备布局前还需确定全局起点、两边的量化组及 metadata 的切片或复制方案。固定 Marlin 路径拒绝正常分组的这种局部 K。 [Marlin 兼容条件](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L48-L68)

## 5. 形状正确，输出已经错了

假设旧 GPTQ 文件中存储 `qzeros=7`，生产者声明它表示 $z-1$。输入非零位置属于 scale 为 $1/16$ 的组，$x=2,q=10$。按直接零点读取会使输出贡献偏多少？

**答案。** 正确贡献是 $2\times(10-8)/16=1/4$。错读后是 $2\times(10-7)/16=3/8$，偏差 $1/8$，形状和 dtype 仍完全合法。将 `qzeros` 和 producer 零点编码与 layer 计算同时检查。 [CPU 故障注入](lab.md)

## 6. 配置文件写 FP16，scales 就一定是 FP16 吗

写出三个应该独立记录的 dtype，并解释看到它们不同的含义。

**答案。** 分别保留 checkpoint 张量 dtype、加载后参数 dtype、算子的实际输入和累加 dtype。Loader 可以在写入目标参数时做类型转换，后端也可以提供更宽累加。模型配置的默认 dtype 是构建输入，磁盘 dtype 应读 safetensors 头，设备 dtype 应结合预处理记录与 Kernel 实现。 [实机实验的 dtype 核对](gpu-lab.md)

## 7. 指定后端后程序仍启动了

给 vLLM 传了明确的后端名，服务随后正常生成。如何判断使用了目标后端？

**答案。** 首先核对这个选项在固定版本是否把当前量化类型的列表筛成目标类。如果目标类不属于该族，固定版本可告警并保留原列表。然后取当前层实际方法与候选类。用 profiler 把这一层的 operator 映射到 device event，并核对输入的形状和 dtype。启动成功只覆盖加载流程，完整的运行证据要包含这次前向。 [候选过滤](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/__init__.py#L401-L431)

## 8. 区分加载阶段与当前 M 的分派

两个请求使同一层先后获得 $M=1$ 和 $M=17$。在同一 worker 未重载模型的条件下，哪些步骤重新执行？

**答案。** 两次都要调用层后端并根据当前形状准备激活、选择 CUDA 执行配置。权重分配、checkpoint 装载、后处理与 Repack 都属于模型加载。Profiler 报告中可在加载区间寻找 Repack，在两个推理区间对照实际 Kernel，不能把启动成本计进稳态 Layer 数字。 [加载生命周期](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/model_loader/base_loader.py#L68-L118) · [Marlin 执行配置](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/marlin.cu#L274-L396)

## 9. C500 显示 cuda，该怎么记

在 C500 上看到 Python tensor 的 `device='cuda'` 和某个 `_C::awq_gemm` 事件。还要什么信息才能判断走了 MetaX 的原生后端或 Triton？

**答案。** 查 vLLM 平台类、`quant_method` 的完全限定名、`VLLM_USE_TRITON_AWQ`、已安装扩展和实际设备事件。MetaX 有意通过 PyTorch 的 CUDA 命名空间提供兼容层。固定插件上相同 Python 包装在两种开关下可以走不同实现。把插件提交、模型 revision 和实际 trace 一并留在记录。 [MetaX 平台](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/platform.py#L165-L189) · [MetaX AWQ wrapper](https://github.com/MetaX-MACA/vLLM-metax/blob/ae1df26a5177d8c3b90f4fc89bf08b3c4949aed8/vllm_metax/_custom_ops.py#L55-L77)
