# 12.6 源码导读 · 从 DBO 开关到一次微批切换

[正文](README.md) · [CPU 实验](lab.md) · [练习](exercises.md)

固定 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。本页走 `vllm/v1/worker/gpu/` 下面的 V2 GPU Runner 路径。这里的目录名很容易让人混淆。即使都在 `v1` 目录下，带 `gpu/` 和不带它的两份 DP 工具也可能有不同的判定。

## 1. 能否启用？

先看[设计文档的两线程示意](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/dbo.md#L7-L46)，再对照同一提交里的配置校验。设计页聚焦 DeepEP，配置代码中还能看到 NIXL EP。部署时需要同时核对配置、实际安装的库和对应实现。

- [ParallelConfig 字段](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L276-L291)给出默认门槛。[use_ubatching 与 num_ubatches](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L719-L725)区分通用微批与 DBO。`enable_dbo` 为真时取两批。
- [后端检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L2090-L2116)的非 ROCm 分支列出 `deepep_low_latency`、`deepep_high_throughput` 与 `nixl_ep`。ROCm 分支额外列出 `allgather_reducescatter`。这是该版本的一处配置筛选，不能据此推断其他平台有可用的设备内核。尤其不能把 ROCm 的分支直接套到 MACA。
- [推测解码与不支持的组合](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3356-L3408)中，最低门槛与每个请求的统一查询长度有关。LoRA、PP、PCP、多模态、混合模型与 PIECEWISE 图等需核查。另有 [DeepSeek V4.1 的 Engram 限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1410-L1422)，不要从其他 MoE 的启动记录推出它也可用。
- [maybe_build_ubatch_runner](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/ubatch_utils.py#L583-L603) 在未使用微批或 DP 大小不超过 1 时返回空。即使打印了启用日志，也只说明构造了执行器。

## 2. 这一步真的拆了吗？

从 [model_runner 的投票入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1895-L1913)跟到 [gpu/dp_utils 的同步结果](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/dp_utils.py#L94-L142)。先读每个活跃成员的 token 数、均匀查询长度以及是否同意拆分。所有成员都允许后，检查是否符合跨 DP 的均匀解码条件，再把最小 token 数传给[阈值函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/ubatch_utils.py#L139-L147)。比较符号是大于等于。

在[候选图判断](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/dp_utils.py#L142-L178)旁写下 `min=32, max=64`。候选图行数为 64 时，`2*32 < 64` 为假，若已匹配 FULL 图则保留。换成 80，条件成立，候选被清空。新建的 eager 描述符仍带有微批数，补齐行数改为跨副本最大值 64。实验 `decision` 专门保留这组边界，便于在升级版本时复查。

[另一份 dp_utils](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/dp_utils.py#L79-L96) 使用 `is_last_ubatch_empty` 判断是否取消微批。读一次部署记录要先确认调用的文件。把两个分支各摘一半，会同时得到“放弃图”和“放弃拆分”两个结论。

## 3. 令牌行和 KV 索引如何一起切？

在 [prepare 调用处](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2007-L2024)找 `batch_desc.num_ubatches`，再打开 [create_ubatch_slices](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/ubatch_utils.py#L54-L93)。普通情况从补齐总行数的中部切，统一的多 token 查询在可行时会选请求边界。比如每个请求验证 3 行，共 15 行，要切两批，整除得到每批基数 2 个请求，切点是第 6 行的起始位置，避免把同一组验证拆开。

到 [UBatchRunner.prepare](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/ubatch_utils.py#L381-L423) 找 `slot_mappings` 和 `block_tables`。前者按 token 区间取，后者按请求区间取。若只切隐藏状态，第二批仍从第一个请求的 KV 表开始读，形状可能完全合法，注意力结果却会错。继续查看[执行入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2143-L2159)与[线程及结果合并](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/ubatch_utils.py#L486-L566)，合并按微批编号进行。

## 4. 谁让出执行权，谁等结果？

[prepare_async 调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1336-L1366)可能返回接收函数，也可能附带 hook。当有 hook 且 DBO 生效时，先注册再 `dbo_yield`。回程在 [finalize 路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1500-L1552)也有相应处理。不能要求每种后端在同一行代码发生切换。

打开 [UBatchContext](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/ubatching.py#L82-L147)，把 CPU 事件和设备流事件用两种颜色圈出来。前者决定哪个线程继续提交工作，后者决定设备侧何时能安全消费数据。`_cpu_yield` 先通知同伴，再等待自己的事件，醒来后恢复上下文。看到两个 CPU 线程并不表示两个 Python 前向一直同时运行。

## 5. 共享专家为什么有时没有辅助流？

[SharedExperts 的顺序选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/runner/shared_experts.py#L90-L140)先判断禁用条件，再看模块化内核能否内部安排重叠，最后才检查辅助流、设备条件与行数上限。EPLB 与通信后端的组合也参与选择。三个可能结果为串行、内核内部重叠、独立流重叠。

在[事件记录与等待](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/runner/shared_experts.py#L142-L170)中，辅助流先等输入就绪，主流在取结果时等对应的输出事件。DBO 使用微批编号索引，防止上一批的完成信号被下一批误用。再看 [Runner 等待和返回](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L651-L666)。实验中两个微批的 S 在辅助流依次启动，是便于分析的一种合法排程。实测时请以 trace 中实际出现的事件、先后顺序和等待位置为准。
