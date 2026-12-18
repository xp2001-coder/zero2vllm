# 10.8 工程对照 · 换了执行方式，该和哪一次运行比？

[本节正文](README.md) · [缓存源码导读](source-walk.md) · [槽位演算](examples/trace_slots.py) · [单卡实验](gpu-lab.md)

一种常见的排查困境是同时打开推测、前缀复用和低精度缓存，然后发现第 37 个 token 变了。先把问题缩成两次运行。**固定同一个目标模型、相同输入和数值配置，只改变一个待验证的条件。** 先看首次分歧前发生了什么，再决定是否继续加开关。

以下依据上游 vLLM `v0.34.0` 的 GPU Model Runner V2。配置检查能排除一些明确不支持的组合。其余组合仍需核对模型、设备、后端和执行轨迹。本文的单卡脚本覆盖 Qwen3-4B 与 DSpark 的一部分组合，其他小节给出源码依据与验证设计。

## 1. 先判断是否能构造这组对照

| 想比较的变化 | 固定版本里的条件 | 遇到限制时怎么办 |
| --- | --- | --- |
| 固定宽度推测 → 自适应验证 | [配置检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3271-L3314)要求完整解码图，拒绝 LoRA 和 PP 大于 1。还要有能处理变长查询的后端 | 先在同一图模式下比较固定与自适应。需要 LoRA 的实验另走固定验证路径，单独核对适配器 |
| 同步 → 异步调度 | [显式开启与自动选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1591-L1638)的行为有别。执行器不支持时，前者可报错，后者可关闭异步 | 记录解析后的 `async_scheduling` 和取消时队列中的实际批次。未观察到在途批次时重做该项 |
| 固定 K → 按批大小动态调 K | 此版在 [DP 大于 1 时清除动态表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1032-L1048) | 先在 DP=1 观察传给 `propose` 的 K。跨副本对照另外记录回退后的值 |
| 短文本 → 图文输入 | [草稿加载](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L307-L316)会检查双方是否都支持外部多模态嵌入 | 选择已配对的多模态目标和草稿，检查是否真的收到了嵌入。保留同一图文目标的无推测输出 |
| 单卡 → 上下文并行 | 除了并行维度约束，还要过 [PCP 管理器检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L158-L216) | 单卡先演算槽位归属。多卡时按 rank 留存块表和验证边界，不能只看 rank 0 |

例如上一节打开了自适应验证，本节的单卡脚本却先关掉它。原因是第一组对照要从 eager 开始，而自适应验证要用完整图回放测成本。把两项同时改掉，既无法单独判断图的影响，又可能在启动时就报错。

## 2. LoRA 与多模态输入会改变哪些缓存键

### 同一串 ID，不同适配器

设两条请求都输入 `[41, 52, 63, 74]`。第一条挂载适配器 X，第二条挂载 Y。若两套权重改变了某层的投影，后续层算出的 K/V 也会改变。即使 token 全部相同，复用第一条的 KV 仍可能把第二条引向错误的续写。

普通 APC 块键把父块摘要、本块 token 和额外信息一起交给[哈希函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L703-L733)。本版的 [LoRA 附加键](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L586-L603)包括名字与路径。切换适配器时要记录它们，并固定权重版本。原地覆盖同名同路径的权重时，不能假定这两个字符串会跟着变。排查时可用独立进程建立各自的冷启动结果。

做一次 X → Y → X 的测试。同一份提示分别先在独立冷实例得到基线，再在支持切换的同一实例重放。第二次 X 对照第一次 X，Y 对照独立的 Y。若不同适配器恰好生成相同文本，仍要查命中块的所属信息，文本相同无法证明隔离正确。

再考虑自适应验证。CPU 暂时把六行均分成 `[3, 3]`，设备最终按 `[4, 2]` 执行。行号 3 在 CPU 看来属于 Y，在设备看来属于 X。若逐行适配器映射按前者建立，第四行就会使用错误权重。这是本版明确拒绝这个组合的原因。APC 键正确也修不了这类行归属错误。

### 图片替换以后，命中边界应当在哪里

准备两张内容不同的图，保持模板和图像占位范围不变。用实际预处理后的 token 位置做计算。以每块 4 项为例，假设前 4 个位置都是相同文本，图像嵌入覆盖半开区间 $[4,10)$。

| 块 | 与图像的关系 | 换图后应检查什么 |
| --- | --- | --- |
| $[0,4)$ | 纯文本 | 在普通块哈希、没有前看且其余条件相同时，可以复用 |
| $[4,8)$ | 图像从本块开头进入 | 图像标识应区分两份输入 |
| $[8,12)$ | 图像仍占前两位 | 图像起点相对本块为 $4-8=-4$，需保留跨块关系 |
| $[12,16)$ | 又回到相同文本 | 父块摘要已不同，不能脱离前文独立命中 |

核对 [图像标识与相对偏移](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L523-L583)以及[附加信息的拼接](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L650-L671)。在启用前看哈希的路径上，下一项还可能影响前一块的键，详见[源码导读](source-walk.md)。外部嵌入的传递是另一件事。[Runner](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2327-L2343)在双方支持时为草稿收集嵌入，考虑了 EAGLE/MTP 的一位偏移。不要用本节纯文本的 Qwen3-4B 样例推断图文兼容性。

## 3. 量化以后，哪一份结果应当一致

先把权重和缓存分成四栏记录。目标权重看实际加载的 checkpoint 与量化方法。草稿权重另查 [SpeculativeConfig.quantization](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L493-L502)，有些内置草稿还会[继承目标配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/config.py#L46-L75)。目标缓存看 `cache_config.cache_dtype`，草稿缓存看 [speculative_config.kv_cache_dtype](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L507-L510)，后者未指定时通常继承目标设置。最后以实际创建的层和缓存布局为准。

| 运行 | 目标权重 | 目标 KV | 推测 | 这一对比较回答什么 |
| --- | --- | --- | --- | --- |
| R0 | BF16 | BF16 | 关 | 保存原始模型输出 |
| R1 | 同一模型的 W4A16 版本 | BF16 | 关 | 与 R0 比较权重量化对模型的影响 |
| R2 | 与 R1 完全相同 | BF16 | 开 | 与 R1 比较加入草稿和验证后的变化 |
| R3 | 与 R1 完全相同 | 指定的低精度格式 | 关 | 与 R1 比较 KV 量化的影响 |
| R4 | 与 R3 完全相同 | 同 R3 | 开 | 与 R3 比较低精度缓存下的推测正确性 |

这是实验设计。每个推测组还要固定一套匹配的草稿和实际的草稿 KV 类型。若某后端无法同时实现这些格式，就把那一行记为不支持。R4 与 R0 的差异不能直接归因于 KV 回退。Greedy 首次不同也可能来自批形状改变后的数值舍入，先对齐输入前缀，再比较该位置的最高两项 logits、重复运行和无推测复算。

### 只覆盖低比特数据，忘了覆盖 scale

沿用 [9.11 的反量化关系](../../part-09-quantization/11-kv-cache-quantization-and-attention/README.md)，取零点为 0 的对称量化。某个头在位置 8 原有 $q=12,s=0.5$。这条分支被拒绝，重算时正确的新值是 $q=20,s=0.125$。若内核只更新整数，读出时会得到 $20\times0.5=10$，正确结果应为 $20\times0.125=2.5$。槽号和有效长度都对，读出的值仍然是正确值的四倍。

在 vLLM 的[逐 token、逐头写入示例](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py#L201-L275)中，负槽提前返回。真实槽由页号、页内偏移和头号定位，K 与 V 各写自己的 scale 和数据。检查覆写时要同时读取这几处。使用层级固定 scale 的后端没有每槽 scale 可改，排查项应换成层级参数和读写两端的数据类型。上面的数字用于展示一个分量，整头 scale 由整头的范围决定。

## 4. CP 下，哪个 rank 应当覆盖拒绝位置

PCP 讨论 prefill 阶段的上下文分工，DCP 讨论 decode 阶段 KV 的分布与读取。先只考虑一个被切分的 KV 组，两个 rank，每个 rank 的物理页大小 $B=4$，每连续 $I=2$ 个位置换一次写入方。每组 $P I=4$ 个位置中，两边各存 2 个。按[槽位映射内核](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/block_table.py#L385-L414)的逻辑，在 $I$ 整除 $B$ 时，可以把全局位置 $p$ 写成

$$
g=\lfloor p/I\rfloor,\qquad
r=g\bmod P,\qquad
p_{\rm local}=\lfloor g/P\rfloor I+(p\bmod I).
$$

先选拥有该项的 rank $r$，再用 $p_{\rm local}$ 查它自己的页表。其他 rank 在这行得到无效槽标记。对于复制的 KV 组，内核会走另一支，不套用这个切分公式。

| 全局位置 | rank 0 的本地位置 | rank 1 的本地位置 | 本节首次拒绝后 |
| ---: | ---: | ---: | --- |
| 6 | — | 2 | 保留锚点 |
| 7 | — | 3 | 保留第一项 |
| 8 | 4 | — | 旧值失效，纠正项仍写在 rank 0 的本地位置 4 |
| 9 | 5 | — | 等将来的有效输入再写 |

用 [trace_slots.py](examples/trace_slots.py) 的最后两行复算。回退依据是同一条全局序列的接受边界。若两个 rank 都把自己的本地长度减 2，rank 1 会把本来应该保留的两项丢掉。

实机要再检查三层限制。

1. [并行尺寸](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L634-L648)要求 PCP=1 时 TP 能被 DCP 整除。开启 PCP 时，本版允许的 DCP 值先限制为 1、PCP 或 TP×PCP。[草稿 DCP](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1553-L1564)只能为 1 或与目标 DCP 相同。DFlash/DSpark 还会按[草稿层结构](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/config.py#L32-L47)解析默认值。
2. 本版 [Runner V2 的 PCP 路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L158-L216)要求 MLA，拒绝多模态输入和 LoRA。PCP 与 DCP 同时大于 1 时还要求稀疏 MLA 和 `ag_rs`。继续核对[提案方法限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L142-L148)与 [DSpark 的附加条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/config.py#L143-L154)。本节的 Qwen3-4B 不适合直接改成这组 PCP 命令。
3. 各 rank 必须验证同一批候选。查看 [PCPManager.sync_drafts](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/pcp_manager.py#L870-L887)，它广播 rank 0 的草稿 ID，若保存了草稿 logits 也会同步。出现跨 rank 分歧时，先比较同一请求的候选、接受数与全局有效长度，再检查各自本地的槽号。

## 5. 出错时交付什么记录

先保存可以复现的最短输入、模型与草稿版本、采样参数、设备、解析后的配置。记录首个不一致的输出位置和它之前一轮的请求 ID、排入数、送验数、接受数、有效 KV 长度、块表、行边界和实际图模式。取消场景另记哪条请求还在执行、何时允许复用，以及新请求命中了哪些前缀。

若只在切换适配器后出错，隔离不同适配器的缓存重放。若只在图回放后出错，固定同一请求次序改回 eager，并检查填充槽。若只在异步取消后出错，关闭异步对照，再追调度队列与工作进程中的请求映射。每次只移除一个条件，保留失败样本，直到能指出第一次写错或读错的状态。
