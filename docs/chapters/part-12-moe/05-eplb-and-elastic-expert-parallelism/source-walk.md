# 12.5 源码导读 · 谁把逻辑专家号变成了物理槽号？

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

把阅读版本固定在 [vLLM v0.34.0，提交 62d4bc3](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)。先沿 BaseRouter 的 Triton 分支读一个 token，再沿 EPLB 状态机读一次更新。其他融合路径是否经过同一个入口，要回到运行时实际选中的 router 看。以下为静态源码分析。

## 1. 启动时，冗余专家数是全组的还是每卡的？

从 [`ParallelConfig` 的校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L601-L633)开始。开启 EPLB 要有专家并行，并且 TP、PCP、DP 的乘积大于 1。这里还查平台类型。某个设备通过此处的判断，仍然需要模型、量化方法与通信后端匹配。例如[这版 MoonEP 的限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L2036-L2042)会拒绝 EPLB。

接着把三个读取同一字段的位置连起来。

1. [`EPLBConfig`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L65-L138) 把 `num_redundant_experts` 的未指定状态留为 `None`。加载模型配置后，[`VllmConfig`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L1488-L1502)会用模型的专家数量计算默认值。
2. [`compute_eplb_num_redundant_experts`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L652-L680) 在未显式指定且开启 EPLB 时，取 $D=(R-E\bmod R)\bmod R$。E 是逻辑专家总数，R 是 EP 组大小。E=4、R=2 得 D=0，E=4、R=3 得 D=2。显式指定后这个函数直接返回，仍要自行核对整除。
3. 在 [Qwen3-MoE](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_moe.py#L158-L171) 里，先算 `n_physical_experts = n_logical_experts + n_redundant_experts`，再除以 EP 大小。四位逻辑专家、两个 rank、显式加两份，一层共有六槽，每人三槽。把冗余数乘上 rank 数会把本例多算两份。

这也解释了为什么默认 EPLB 不一定增加副本。E 已经整除 R 时可以只做重排。注意[部署页参数表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/expert_parallel_deployment.md#L203-L214)对默认值和粒度的简述与这些赋值存在差异。本节针对固定版本按实际执行的表达式计算。

## 2. 跟一次 t0，权重和编号分别去了哪里？

[初始槽表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L318-L336)先顺序放所有 routed experts，再从零开始循环填多余槽。上例初始为 `[0,1,2,3,0,1]`。实验的 `[0,3,2,2,1,0]` 是手工指定的候选布局，用来观察 E0 和 E2 各两份的行为。两者不能混作同一次调用的输入。

| 读取位置 | 要盯住的值 | 在实验候选布局上手算 |
| --- | --- | --- |
| [建立逆向索引](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L410-L432) | 逻辑专家对应的物理槽列表与有效长度 | E2 的前两项为 2、3，长度为 2。预留数组中的 −1 不能参与选择 |
| [BaseRouter 计算路由](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/router/base_router.py#L274-L291) | 回调在映射前读取 top-k 编号，随后替换编号并转换类型 | t0 的逻辑编号为 0、2，权重始终为 0.75、0.25 |
| [Triton 入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/router/base_router.py#L37-L67) | 展平偏移 `offs` 整除每行选中专家数 | t0 本地第 0 行的两个偏移 0、1 均得到 0 |
| [副本选择与记账](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/eplb_triton.py#L22-L47) | 对 token 行号做乘法哈希，余数索引副本表 | t0 选 E0 的槽 0 和 E2 的槽 2。换到本地第 1 行就选槽 5 和 3 |

再看最后一处的 `record` 条件。映射成功不代表一定计入统计。记录开关、合法槽号以及提供真实行数时的填充边界都会影响计数。真实模型多层重复调用时，最好把层号、路由前后编号、每段的有效行数一起记下。若只抓了映射前的回调，无法直接读出物理卡的负载。

## 3. 日志和重排策略读的是同一个量吗？

[日志分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L618-L664)先同步本轮计数，按每层、每个 rank 和本地槽重排后对槽求和。[统计函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L67-L72)分别将每层的 rank 平均值及最大值沿层求和，[日志输出](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L716-L736)再相除。

$$
B_{\text{log}}=
\frac{\sum_\ell \operatorname{mean}_r L_{\ell r}}
     {\sum_\ell \max_r L_{\ell r}}.
$$

例如两层分别为 (5,3)、(3,5)。每张卡合计都是 8，逐层的慢卡却各有 5 次工作，日志给 $8/10$。如果先跨层合计再找最大值，会得到 1，漏掉两层各自的等待。分母为 0 时这条日志分支返回 0。

重排要追踪每个逻辑专家的需求。看[窗口写入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L666-L685)和[记录条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L738-L759)。非 dummy 且需要记录的步才把本次计数写进环形窗口。dummy 步也推进重排计数，使各 rank 在集体调用上保持一致。到[聚合阶段](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L846-L870)，按物理到逻辑的表将计数加回逻辑专家，跳过无效槽，再按窗口和各来源 rank 汇总。

用实验中六槽的全组计数 `[2,0,2,1,1,2]` 检查。E0 得槽 0 与 5 的 2+2，E2 得槽 2 与 3 的 2+1，合起来还原为 `[4,1,3,0]`。拿每个副本各自的计数去决定谁最热，就可能把最繁忙的专家拆成几个看起来并不忙的专家。

**第一次触发要单算。** [初始化计数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L469-L485)为 $I-\lfloor I/4\rfloor$，I 为 `step_interval`。默认 I=3000 时从 2250 起步。若只按进入正常递增路径的次数算，750 次就到第一道阈值。后续间隔与默认大小为 1000 的窗口也不同。日志采样、预热、dummy 步和异步任务进度都会影响观测，不能把阈值直接换成 750 个用户请求。

## 4. 默认策略怎样挑副本，又怎样安全替换？

[策略入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/policy/default.py#L303-L332)先判断专家组能否按节点划分。不合适时按单组、单逻辑节点求全局方案。[分层路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/policy/default.py#L140-L188)先给节点分配专家组，然后在节点内复制专家，再给各卡分配物理槽。还可在[相同卡上尽量保留原槽](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/policy/default.py#L191-L224)。

[复制循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/policy/default.py#L90-L100)每轮给当前 `逻辑负载 / 已有份数` 最大的专家增加一份。假设单节点、负载 `[4,1,3,0]`，多给两个槽。第一轮选 E0，第二轮比较 `[2,1,3,0]` 后选 E2。这个算法按均分估算每份的负载。按本地行号选副本时，实际分配可能偏离均值。正文固定了槽序以便复算，默认装箱还会参考原有布局。

若启用异步模式，按先后顺序读这四处。

1. [后台逐层传输](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/async_worker.py#L168-L222)写中间缓冲，等待写入完成，发布 `pending_result` 后等消费事件。故障重置代次变化时会丢弃过期结果。
2. [前台检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L1076-L1092)归约失败与未准备好两个计数。有人失败就报错，有人尚未准备好就不能本轮切换。
3. [提交这一层](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L1462-L1487)先搬到工作区，再更新映射，最后通知缓冲可以复用。把前两步颠倒，就可能读到实验中的 `stale_weights`。
4. [重排计数到期](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L687-L714)时，若前一次仍在推进，则延后下一次重排。设置间隔不等于保证这个周期内完成搬运。

[通信器约束](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L95-L138)限制异步 EPLB 与显式 `torch_nccl`、`pynccl` 的组合。[自动选择逻辑](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1209-L1227)也要核对。这里是**迁移专家权重用的通信器**，另一个参数 `all2all_backend` 服务于 token 分发和合并，排错时请把两者分开记录。

## 5. 扩容、计划缩容、故障缩容各找哪一段？

[弹性 EP 的配置校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1067-L1089)要求 EPLB，排除 PP 大于 1 及混合 DP 负载均衡路径。该版本的异步 EPLB 搭配弹性 EP 还要求 NIXL。另查[最大 DP 预留配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1129-L1139)。以下缩容例子固定 PCP=1，与被跟踪函数中 `DP × TP` 的计算一致。

- **计划扩容**　[旧引擎和新引擎分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/elastic_ep/elastic_state.py#L166-L225)分别准备 worker、同步 KV 可用空间并协调切换。到[提交扩容](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/elastic_ep/elastic_execute.py#L620-L635)，旧成员广播映射，新成员接收并初始化，之后再重排。同步内存大小这个操作本身没有复制请求的 KV 内容。
- **计划缩容**　[提交缩容](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/elastic_ep/elastic_execute.py#L637-L662)先清理未完成的异步任务，把要退出的 rank 在映射中标为 −1，按[目标存活成员数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/eplb/eplb_state.py#L878-L889)重排。退出方仍在旧组内参与搬运。切换时[按本地槽数乘新 EP 大小](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/elastic_ep/elastic_execute.py#L535-L557)重新计算总槽数及冗余量。
- **突发故障**　从[同一提交的故障恢复文档](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/expert_parallel_deployment.md#L381-L420)核对前提。该版本要求故障容错和 EP，文档列出的通信后端为 `nixl_ep` 或 `deepep_low_latency`。若所有 worker 仍在，可评估 `retry`。移除故障 DP 成员的 `scale_down` 还依赖 EPLB、剩余槽容量、可访问的原始检查点和受支持的加载器。文档明确排除了这条重载路径上的 fused GPT-OSS MXFP4 加载器。外部编排器需协调参与者并核对所有相关引擎恢复健康，单个请求返回 202 只表示已接受。

最后比较两条缩容路径的权重来源。前者能向即将退出的成员取回权重，后者要按恢复后的放置重新加载。课程的 `slot_screen` 只检查容量必要条件，没有执行这些操作。
