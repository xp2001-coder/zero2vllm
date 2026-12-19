# 11.3 源码导读 · 第 8 层归谁，激活从哪里来

[本节正文](README.md) · [CPU 实验](lab.md) · [练习](exercises.md)

固定 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)，以下链接均锁定到同一提交，核对日期为 2026-12-19。看 V1 普通多进程 GPU worker 和 Llama 生成模型的代码路径。假设 TP 为 2、PP 为 3，其他并行度为 1，不使用外部启动器、推测解码或额外辅助隐藏状态。十二层是读代码用的输入，未实际启动六个进程。

全局 rank 3 打印出 `len(model.layers) == 12`。这是三段都加载了全部权重，还是正常现象？沿构造、前向、发送和调度四处各留一条证据。

## 1. 构造时，先找组内编号

先看 [PP 组的构建](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2294-L2310)。用[正文图](assets/handoff.svg)中六个编号，沿 PP 轴取出 `[0,2,4]` 和 `[1,3,5]`。全局 3 是后一个组的成员，组内编号为 1。[`make_layers`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/utils.py#L950-L983) 把这个 **1** 和 PP 组大小 **3** 传入 [`get_pp_indices`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/utils.py#L211-L256)。

先不设置 `VLLM_PP_LAYER_PARTITION`。整数除法确定每段的基础层数，余下的层从倒数第二段开始向前每段加一。最后按前缀和算起止下标。换几组输入，看看哪段先多拿一层。

| 层数 | PP | 余数 | 默认分法 | 组内 1 的区间 |
| ---: | ---: | ---: | --- | --- |
| 12 | 3 | 0 | `[4,4,4]` | `[4,8)` |
| 13 | 4 | 1 | `[3,3,4,3]` | `[3,6)` |
| 14 | 4 | 2 | `[3,4,4,3]` | `[3,7)` |
| 15 | 4 | 3 | `[4,4,4,3]` | `[4,8)` |

源码注释解释了留出首尾余量的考虑。这个函数没有读逐层耗时、各卡可用显存或请求长度。正文的 `[4,6,2]` 是教学模型按成本挑出的另一个方案，若要在这段源码中表达它，手动分层字符串应为 `4,6,2`，三个数分别表示层数。这里会检查格式、项数、总和及负值。整数 0 能过此处的非负检查，空段能否工作还要查具体模型及后端。[本节程序](../../../../zero2vllm/reference/pipeline_parallel.py)限定每段至少一层。

回到 `make_layers` 的返回值。在 `[4,6,2]` 下，全局 3 得到的列表由前面 4 个占位、实际构造的 6 层及后面 2 个占位组成。`PPMissingLayer` 使本地列表能继续按全局层号取下标。故列表长度仍为 12。要判断谁执行第 8 层，看 `start_layer <= 8 < end_layer`。默认分法是 PP 2，调整后是 PP 1。

## 2. 前向时，找真实边界

在 [`LlamaModel` 初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/llama.py#L374-L401)中能看到三个判断。首段建输入嵌入，末段建最终归一化，解码器块交给前面的 `make_layers`。若输入输出权重绑定，末段还可能建嵌入，并在 [`LlamaForCausalLM`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/llama.py#L502-L518) 中让输出头复用该权重。另有推测解码相关的构造条件。只按每层参数乘层数，容易漏掉这些差别。

跟着 A 微批读 [`LlamaModel.forward`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/llama.py#L406-L456)。

| 观察点 | 当前进程是 rank 3 时 |
| --- | --- |
| 输入分支 | 它不是首段，读取 `intermediate_tensors` 的 `hidden_states` 和 `residual` |
| 层循环 | `islice` 在指定区间内迭代。改用 `[4,6,2]` 时依次执行 4、5、6、7、8、9 |
| 返回分支 | 它不是末段，返回 `IntermediateTensors`。有辅助隐藏状态时打包内容还会增加 |

因此，层切分改变了某段边界处数值对应的层号，张量宽度却可以不变。排查一次结果偏差时，单卡也要取同一层结束后的输出。拿调整前第 7 层的输出和调整后第 9 层的输出比较，两者当然可能不同。

## 3. 发送时，为什么每人只发一半

从 GPU worker 的 [`Worker.execute_model`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu_worker.py#L1447-L1503) 按顺序往下读。

1. 先等之前保存的发送操作完成，再复用相关缓冲区。看到异步发送后，还要查下一次等待落在哪里。
2. 本次确有 token 调度且当前阶段不是首段时，PP 组调用 `irecv_tensor_dict`，把收到的数据、句柄和后处理封装到 `AsyncIntermediateTensors`，再交给 runner。
3. 若得到普通模型结果或 `None`，直接返回。走到中间张量分支时，检查执行器与阶段条件，调用 `isend_tensor_dict` 并保留设备发送句柄。收发两处都传入 TP 组。

为什么 PP 收发会用到 TP 组？先设两位 TP 成员手中各有**相同的完整张量** `[11,22,33,44]`。如果上下游 TP 度数都为 2，不必每人都跨 PP 边界发送四项。

| 跨 PP 的点对点路径 | 只传当前 TP 位置的部分 | 接收侧 TP 组 `[2,3]` 收集后 |
| --- | --- | --- |
| rank 0 → 2 | `[11,22]` | `[11,22,33,44]` |
| rank 1 → 3 | `[33,44]` | `[11,22,33,44]` |

在此路径，[判断函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1073-L1085)默认检查张量元素总数能否被收集组大小整除，调用方还可以逐个键覆盖选择。[发送侧](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1185-L1236)按 TP 大小重排，取自己编号的那份，目的地按 PP 组的下一位找。[接收侧](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1300-L1374)从上一位拿对应分片，在后处理中做 All-Gather 再恢复形状。这里的两份是拼接关系。若数值本来就是不同的部分和，直接取一半再拼起来就会丢失贡献。

对照[正文的两个 BF16 张量](README.md)。每个完整张量 1 MiB，每个发送方对每个张量只发 512 KiB，两个合计 1 MiB。两名发送方在这个边界合计发送 2 MiB。接收侧还要做两次组内收集。统计时把逻辑输入、PP 传输和 TP 传输分列，元数据与协议另计。形状、平台专用通信路径或上层张量布局改变时应重查调用点。

## 4. 调度时，谁让下一批先走

即使阶段间可以交接，若提交 A 后一直等最终结果，再提交 B，三段也无法重叠。V1 用批队列容纳多次提交。

- [`max_concurrent_batches`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L559-L577) 读取 PP 度数。PP 为 3 时，未启用异步调度返回 3，启用后返回 4。旁边的 `max_in_flight_tokens` 给出尚未结算 token 的上界。
- [`EngineCore` 创建队列](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L218-L228)时读这个值，大于 1 才分配限长队列，随后[选择 step 函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L250-L256)。
- [`step_with_batch_queue`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L758-L838)可非阻塞提交模型执行和采样，把 future 与调度结果放进队列。在满足条件时先返回，留出下一次调度机会。需要处理结果时从另一端取出较早的一批等待。结构化输出还可能要延迟采样。

正文的 $M=4$ 是整个观察区间完成的工作总数。队列大小限制的是**同时在途**的提交数。三个位置也可以先后完成四批。反过来，即使有四个位置，一条普通解码链仍需等到有效的下一枚 token 才能做相应计算。这个队列不承诺将一个批次自动等分为 $M$ 份，更不保证所有阶段始终繁忙。

## 5. 留下哪些证据

选同一调度步，记录请求和位置、PP 和 TP 成员、全局层区间、每个边界张量的键、形状、类型及切片范围。再从设备时间线上标出上游完成、发送与接收、下游真正开算的时刻。若中段没有工作，先查输入未到、缓冲未释放还是没有可提交请求。仅凭队列长度或某个 Python 调用返回时间，无法区分这三种原因。

这里核对的是固定源码中的控制流。CPU 实验没有加载模型，也没有测量 CUDA、MACA、真实网络或跨流重叠。
