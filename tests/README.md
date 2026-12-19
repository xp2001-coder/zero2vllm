# 测试分组

| 目录 | 范围 |
| --- | --- |
| reference/ | 数学参考、缓存、第一篇与量化 |
| quantization/ | 量化模型 Passport 的声明、观察、证据引用与序列化 |
| cache/ | CPU 分页 K/V 张量、有效前缀、GQA、句柄、前缀共享、引用计数与逐出 |
| modeling/ | 可选 PyTorch 模型、检查点加载与独立参考对照 |
| integration/ | 命令行、平台配置、请求生命周期与迭代调度 |
| serving/ | SSE 字节拆分、异步服务、队列背压、ASGI 取消与真实 HTTP 客户端 |
| maintenance/ | 课程生成、数据分片、目录规范 |

全套检查：`python -m unittest discover -s tests -v`。
2.1：`python -m unittest tests.reference.test_decoder tests.modeling.test_decoder -v`。
2.2：`python -m unittest tests.modeling.test_checkpoint -v`；固定依赖见[实验页](../docs/chapters/part-02-engine/02-loading-real-model-weights/lab.md)。该组在临时目录生成随机小检查点，不访问网络。

2.3：`python -m unittest tests.integration.test_lifecycle -v`；24 项生命周期测试只需标准库，真实模型扩展见[本节实验](../docs/chapters/part-02-engine/03-request-and-cache-lifecycles/lab.md)。

没有安装可选依赖时相关测试明确跳过；这不能作为相应模型验证通过的证据。2.2 的真实 SmolLM2 结果另见[本节实测](../docs/chapters/part-02-engine/02-loading-real-model-weights/results/README.md)。

2.4：`python -m unittest tests.integration.test_scheduler -v`；23 项检查覆盖补位、队首阻塞、预算、公平轮转、取消/失败与独立输出，另含小型参数网格，见[实验页](../docs/chapters/part-02-engine/04-from-static-to-continuous-batching/lab.md)。

2.5：`python -m unittest tests.cache.test_paged tests.integration.test_paged_engine -v`；26 项检查覆盖张量分页与引擎连接，依赖 CPU PyTorch，见[实验页](../docs/chapters/part-02-engine/05-paged-caching/lab.md)。

2.6：`python -m unittest tests.cache.test_prefix tests.integration.test_prefix_engine -v`；29 项检查覆盖完整前缀匹配、隔离、引用回收、碰撞、OOM、冷暖 logits 与引擎连接，依赖 CPU PyTorch，见[实验页](../docs/chapters/part-02-engine/06-prefix-caching/lab.md)。

2.7：`python -m unittest tests.serving.test_streaming tests.serving.test_http -v`；29 项检查中 25 项只需标准库，3 项真实 HTTP 检查依赖 Uvicorn，1 项共享引用检查依赖 CPU PyTorch。未安装相应依赖时明确跳过，见[实验页](../docs/chapters/part-02-engine/07-http-and-streaming-output/lab.md)。

3.1：`python -m unittest tests.maintenance.test_source_journey -v`；16 项离线检查验证源码摘要、限定名、调用作用域、消息字段及下载校验。真实上游快照核验单独运行 [3.1 实验](../docs/chapters/part-03-vllm/01-a-request-s-journey-through-vllm/lab.md)。

3.2：`python -m unittest tests.reference.test_scheduling -v`；25 项标准库检查覆盖预算与队列、抢占后历史保留、反馈边界、命中容量、共享引用、随机容量守恒及默认离线。它们验证教学计数程序，不执行上游 vLLM。

3.3：`python -m unittest tests.reference.test_execution tests.modeling.test_packed_attention -v`；13 项标准库检查覆盖输入契约与离线 CLI，17 项 CPU PyTorch 检查覆盖融合权重、带偏移的因果性、GQA、跨请求隔离、填充、重排和输出过滤。不执行上游 vLLM；缺少 PyTorch 时后 17 项明确跳过。

3.4/3.5：`python -m unittest tests.reference.test_runner_state tests.reference.test_config_resolution tests.maintenance.test_later_source_reading -v`；22 项状态/数学测试、18 项配置测试与 5 项共用源码/离线入口测试，共 45 项，只需标准库。覆盖状态归属、复用、整批校验、增量写、采样数学、图分派和字段来源；不执行 GPU 或上游 vLLM。

9.1：`python -m unittest tests.quantization.test_passport tests.reference.test_quantization_overview -v`；33 项检查覆盖记录结构、非零 zero-point、Q/DQ/RQ、舍入顺序、饱和、FP32 输入和 Linear 数值。只需标准库。

9.2：`python -m unittest tests.quantization.test_tensor_contract tests.quantization.test_minifloat tests.quantization.test_lesson0902 -v`；39 项检查覆盖分组轴、尾组、非零 z、scale 精度、浮点特殊值与 bpw。仅 PyTorch oracle 1 项需要可选 torch，其余使用标准库。

9.3：`python -m unittest tests.quantization.test_calibration -v`；39 项检查覆盖数据协议、Observer、裁剪目标、误差与 NLL。1 项 PyTorch 对照为可选，其余只需标准库。

9.4：`python -m unittest tests.quantization.test_algorithms -v`；33 项检查覆盖舍入、补偿、处理顺序、等价变换与替代梯度。1 项 PyTorch 数学核验为可选，其余只需标准库。

9.5 用 `python -m unittest tests.quantization.test_activation -v` 验证静态超范围、动态分组、带 scale 的整数部分和、权重字节预算、留出集及 CPU 报告。

9.6 用 `python -m unittest tests.quantization.test_export_audit -v` 验证 safetensors 文件头、分片索引、配置字段、张量角色与契约不匹配时的报告。

9.7 用 `python -m unittest tests.quantization.test_checkpoint_abi -v` 验证非方阵打包、黄金 word、零点范围、非连续分组、Linear 输出和故障注入。

9.8 用 `python -m unittest tests.quantization.test_bitstream tests.quantization.test_repack -v` 检查小端黄金值、不完整容器、padding、可逆整数槽移动和 zero-point 故障。

9.9 用 `python -m unittest tests.quantization.test_weight_only -v` 验证 W4/W8 尾块、符号和零点、A16 舍入以及三路径数值。

9.10 用 `python -m unittest tests.quantization.test_low_precision_gemm -v` 核对 K 共同分段、整数部分和、输出 epilogue、全零行和逐 token 调度。

9.11 用 `python -m unittest tests.quantization.test_kv_cache -v` 检查独立 K/V scale、页尾、稳定 softmax、GQA、追加一致性和容量。

9.12 用 `python -m unittest tests.quantization.test_tensor_parallel tests.quantization.test_moe -v` 核对量化分片、跨组拒绝、bias、固定路由、专家映射与混合精度。

9.13 用 `python -m unittest tests.quantization.test_runtime_dispatch -v` 核对参数槽、safetensors 装载、布局转换、CPU 数值和不兼容回退。

9.14 用 `python -m unittest tests.quantization.test_acceleration -v` 核对阶段预算、摊销边界、字节计量、请求 SLO 与整数配比。

10.1 用 `python -m unittest tests.reference.test_speculation -v` 核对正残差、首次拒绝、bonus、正确提交前缀、EOS 与预算。

10.2 用 `python -m unittest tests.reference.test_prompt_lookup -v` 核对最长和最近匹配、重叠与历史边界、分支限深、计数及提交。

10.3 用 `python -m unittest tests.reference.test_draft_budget -v` 核对独立草稿的 Greedy 对齐、计数、成本反转与按页显存账本。

10.4 用 `python -m unittest tests.reference.test_eagle_tree -v` 核对祖先可见性、树分支上的 Greedy 验证和停止边界。

10.5 用 `python -m unittest tests.reference.test_mtp -v` 检查 MTP 的移位输入、逐位置接受统计、拒绝后恢复的状态与逐 token 基线。

10.6 用 `python -m unittest tests.reference.test_parallel_draft -v` 检查并行分数的读出、拒绝位置和有效输出。

10.7 用 `python -m unittest tests.reference.test_adaptive_verification tests.reference.test_adaptive_probes -v` 检查前缀概率、预算分配、队列守恒、单卡实验参数和计数。测试在 CPU 上运行。

10.8 用 `python -m unittest tests.reference.test_speculative_cache tests.reference.test_cache_probes -v` 检查拒绝与覆写、取消回调、图回放槽位、上下文分片和单卡实验的结果判定。无需 GPU。

10.9 用 `python -m unittest tests.reference.test_speculative_gains tests.reference.test_gain_probes -v` 检查逐轮输出、接受率分母、起草成本临界点、逐请求达标和重复实验配对。使用合成数据，无需 GPU。

11.1 用 `python -m unittest tests.reference.test_parallel_groups tests.reference.test_collectives -v` 验证组成员、张量归属、四种集合通信和收发字节。另有[两进程和四进程 Gloo 实验](../docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/distributed-lab.md)。

11.2 用 `python -m unittest tests.reference.test_tensor_parallel -v` 验证张量并行实验。[实验说明](../docs/chapters/part-11-parallelism/02-tensor-parallelism/lab.md)

11.3 用 `python -m unittest tests.reference.test_pipeline_parallel -v` 验证流水线并行实验。[实验说明](../docs/chapters/part-11-parallelism/03-pipeline-parallelism/lab.md)

11.4 用 `python -m unittest tests.reference.test_data_parallel -v` 验证数据并行实验。[实验说明](../docs/chapters/part-11-parallelism/04-data-parallelism/lab.md)

11.5 用 `python -m unittest tests.reference.test_context_parallel -v` 验证上下文并行实验。[实验说明](../docs/chapters/part-11-parallelism/05-context-parallelism-concepts/lab.md)

11.6 用 `python -m unittest tests.reference.test_prefill_parallel -v` 验证预填充上下文并行实验。[实验说明](../docs/chapters/part-11-parallelism/06-prefill-context-parallelism/lab.md)

11.7 用 `python -m unittest tests.reference.test_decode_parallel -v` 验证解码上下文并行实验。[实验说明](../docs/chapters/part-11-parallelism/07-decode-context-parallelism/lab.md)

11.8 用 `python -m unittest tests.reference.test_sequence_parallel -v` 验证序列并行与 Async TP实验。[实验说明](../docs/chapters/part-11-parallelism/08-sequence-parallelism-and-async-tp/lab.md)

11.9 用 `python -m unittest tests.reference.test_parallel_topology -v` 验证组合并行与拓扑规划实验。[实验说明](../docs/chapters/part-11-parallelism/09-combining-parallelism-and-planning-topology/lab.md)

11.10 用 `python -m unittest tests.reference.test_distributed_launch -v` 验证分布式启动与排错实验。[实验说明](../docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/lab.md)

10.4 至 10.6 可用 `python -m unittest tests.reference.test_speculation_probes -v` 在 CPU 上检查单卡启动参数、逐位置计数和方法名解析。测试在构造引擎前截取参数，无需安装 vLLM。

13.1：`python -m unittest tests.reference.test_disaggregation -v`；22项标准库测试，覆盖联合SLO、首token/输出间隔、失败分母、窗口边界、同预算与非法数据。

13.2：`python -m unittest tests.reference.test_benchmark_protocol -v`；24项标准库测试，覆盖实际发送、计数/上下文、窗口、未发送/未完成请求及命令退出码。
