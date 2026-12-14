# 10.6 源码导读 · 从 method 读到验证器

[本节正文](README.md) · [CPU 实验](lab.md) · [单卡实验](gpu-lab.md) · [静态检查记录](results/methods.json)

在 vLLM 里搜 `pard_token` 能找到读取它的函数。把 `method` 填成 `pard`，引擎能启动吗？再搜 `peagle`，这次连注册装饰器都找到了。沿函数体读下去，第一条语句就会抛错。这两个例子适合用来练习判断一份配置会走到哪一步。

本页固定上游 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）的 GPU Model Runner V2。默认没有第三方插件。以下演算采用单卡、单条纯文本请求、Greedy、标准验证、固定草稿长度，关闭自适应验证，生成预算和上下文空间充足。A100 与 C500 的实际执行结果要另外记录。

## 1. 哪些名字可以填进 method

先在 [SpeculativeMethod](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L53-L97) 中展开嵌套的 `Literal` 类型。再看 [字段校验器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1623-L1634)，它还会查询已经注册的自定义方法。最后打开 [GPU Runner 的内置方法表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L298-L314)，读每一项对应的配置类。三个位置回答的问题依次是「配置认可什么名字」「有无插件补充」「谁负责构造这类草稿」。

读[检查脚本](examples/inspect_methods.py)的输出时，`Literal`、`runner`、`converter` 三列分别对应类型声明、内置配置表和检查点转换装饰器。先找 `draft_model` 和 `peagle`。前者没有格式转换装饰器，却能找到独立草稿的执行入口。后者只有转换标记，下一节会追到它实际执行的语句。

| 查到的名字 | 在这一版本中如何解释 |
| --- | --- |
| `mlp_speculator`、`medusa` | MLP Speculator 与 Medusa 可以用来学习草稿头的设计。这两个字符串都不在本版内置方法表中，直接传入会在字段校验时失败。 |
| `pard`、`pard_token` | PARD 是算法名。`pard_token` 是[读取并行占位 ID](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/utils.py#L141-L163)时兼容的一种字段名。它只返回一个整数，没有创建 PARD 执行类。 |
| `dflash`、`dspark` | 均有方法入口。继续核对 [DFlash 配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/config.py#L14-L30)、[DSpark 配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/config.py#L20-L34)、实际模型架构和权重。 |
| `speculators` | [Speculators](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/speculators/) 提供草稿训练与导出工具。运行时会解析它的检查点格式，从中提取具体方法。 |
| `custom_proposer`、`custom_class` | 两者都不能在这里作为通用内置值。自定义实现使用插件注册的名字。 |

**做一次跨版本对照。** 打开 [v0.32.0 的类型声明](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/speculative.py#L73-L83)，其中确实列出了 `medusa`、`mlp_speculator`、`custom_class`。同一版本的 [GPU Runner V2 构造函数](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/spec_decode/__init__.py#L13-L86)里却没有这三个名字的专用分支，末尾还有 `NotImplementedError`。查条件分支时也要点进 [use_eagle 等辅助判断](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/speculative.py#L1944-L1980)。这个结论限定在所读的 Runner，不能直接推广到其他执行后端。

另一个常见尝试是给 `eagle3` 加 `parallel_drafting=True`。本版的[参数检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1688-L1698)会拒绝这种组合。DFlash 与 DSpark 本身就并行计算草稿块，旧开关已弃用。

## 2. 找到配置类后，谁真正产生 token

先把 `model` 的两种位置分清。以下用同一组目标和草稿做显式配置，方便打断点。

```python
target = "Qwen/Qwen3-4B"
speculative_config = {
    "method": "dspark",
    "model": "deepseek-ai/dspark_qwen3_4b_block7",
    "num_speculative_tokens": 7,
}
```

这里的 `target` 要传给引擎外层的 `model` 参数。内层 `model` 填草稿地址。复现时用[单卡实验](gpu-lab.md)固定的两个快照。接着依次看三个对象。

1. **配置类 `DSparkSpeculatorConfig`。** vLLM 为草稿建立 `runner="draft"` 的模型配置，继承目标 tokenizer 和 dtype。已指定方法时，若检查点声明的基础方法与之冲突，配置解析就会报错。省略方法时，优先看草稿声明，再尝试各配置类的 `matches`。 [构造草稿配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L178-L226) · [检查点识别](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L391-L438)
2. **执行类 `DSparkSpeculator`。** Runner 调用 `init_speculator`，解析配置里的 `speculator_class`，检查该类继承了 `BaseSpeculator` 再实例化。这个对象负责整理草稿输入、运行模型和选 token。 [Runner 入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L308-L319) · [构造与类型检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/__init__.py#L18-L49)
3. **神经网络 `Qwen3DSparkForCausalLM`。** 草稿的 `architectures` 填的是 `Qwen3DSparkModel`。从模型注册表追到实际的网络类，再回看它声明的 `speculator_config_class`。同一个 `dspark` 方法还可以配其他模型家族，权重来源和层结构可能改变。 [架构映射](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/registry.py#L702-L712) · [模型类](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dspark.py#L234-L261) · [内置在 DeepSeek-V4.1 权重中的情况](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/config.py#L46-L68)

实际排错时，`Unknown speculative method` 应从第 1 节查起。引擎已经进入 `load_weights` 后才报的参数名或维度错误，优先看第 3 个对象。把模型注册表中的 `Qwen3DSparkModel` 填进 `method` 会在走到权重加载之前就失败。

### 走 Speculators 格式时

若将 Speculators 格式的草稿仓库直接交给外层 `model`，`maybe_override_with_speculators` 读取 `speculators_config`，把草稿地址放入推测配置，按 `verifier.name_or_path` 找出目标模型和 tokenizer。这里要求 verifier 是远端仓库 ID。使用本地快照时，分别传入目标路径和草稿路径。 [入口与覆盖规则](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/transformers_utils/config.py#L870-L921)

- `proposal_methods[0].speculative_tokens` 提供草稿长度，`speculators_model_type` 决定方法。这个路径只读取数组第一项。`dflash2` 会转换成 `dflash`，具体网络架构仍能区分。 [字段提取](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/transformers_utils/configs/speculators/base.py#L112-L137) · [DFlash2 配置转换](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/transformers_utils/configs/speculators/algos.py#L97-L117)
- `@register_speculator("peagle")` 注册的是格式转换函数，函数体直接抛出 `ValueError`。另一个配置提取入口也会拒绝 `peagle`。搜到这个装饰器不能据此发布可运行的 P-EAGLE 命令。 [转换函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/transformers_utils/configs/speculators/algos.py#L53-L58) · [转换表如何被调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/transformers_utils/configs/speculators/base.py#L47-L63)

### 走自定义 proposer 时

本版[自定义 Speculator 文档](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/#custom-speculators-experimental)给出的入口是 `register_speculative_method`。以从 EAGLE3 扩展的插件为例，在每个相关进程注册 `my_spec`，配置类继承 `Eagle3SpeculatorConfig` 并指定执行类全名，执行类实现草稿接口。解析后 `custom_method` 保留 `my_spec`，`method` 为基础方法 `eagle3`。因此排查「加载了插件却还看到 eagle3」时，同时打印这两个字段和最终的 `speculator_class`。 [插件注册与配置类检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L317-L359) · [保留自定义名称](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1358-L1368) · [执行接口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L68-L112)

## 3. 盯住 Qwen3-4B 的 5 个采集点

先打开[目标配置](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json)和[草稿配置](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/blob/3457dff1417cb84927f6098a5fcb7cee85c934b7/config.json)。目标有 36 个 decoder block，草稿有 5 个。另一个恰好等于 5 的量是 `target_layer_ids` 的长度。如果只把草稿层数改为 6，采集点仍是原来的 5 个，融合投影的输入宽度由哪一个决定？

**捕获特征。** Runner 完成目标加载后会配置辅助输出。沿 `get_eagle3_aux_layers_from_config` 读到 dense DSpark 分支，`target_layer_ids=[1,9,17,25,33]` 各加一得到 `(2,10,18,26,34)`。Qwen3 的主干继承了 Qwen2 的层循环，完成零基编号为 `idx` 的块后用 `idx+1` 检查采集点。第一个采集点就是完成第 1 号块之后的残差流。这里复用 EAGLE3 的采集接口，草稿算法仍是 DSpark。DeepSeek-V4.1 取的是层入口，代码中单独处理其编号。 [注册辅助输出](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L425-L434) · [编号换算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py#L103-L140) · [Qwen3 主干](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3.py#L269-L281) · [采集时机](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen2.py#L417-L446) · [残差相加](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/interfaces.py#L1653-L1663)

**融合与写入缓存。** 用 `N` 表示参与此次融合的目标行数。每处采集得到 `[N, 2560]`，沿特征维拼成 `[N, 12800]`，再由 `fc` 变为 `[N, 2560]`。指定采集点时，输入宽度按采集点数量计算。随后草稿网络投影出自己的上下文 K、V，对 K 做归一化和旋转位置编码，按槽位写入各层。草稿复用了目标特征，仍然要支付自己的 KV 投影和存储成本。 [草稿主干继承关系](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dspark.py#L193-L209) · [输入宽度](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dflash.py#L125-L134) · [投影定义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dflash.py#L518-L529) · [拼接](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L417-L443) · [宽度检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dflash.py#L958-L979) · [上下文 KV](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dflash.py#L761-L812)

**检查权重。** 例如 `markov_head.markov_w1.weight` 会被草稿加载器加上 `model.` 前缀。`t2d` 属于训练侧，`d2t` 在缩词表路径用于还原目标 ID。若检查点没带词嵌入或输出头，再从加载函数查看哪些满足共享条件。此例的目标与草稿词表宽度均为 151,936，`map_draft_to_target` 在无映射表时直接返回原 ID。 [权重改名](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dspark.py#L321-L359) · [共享条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/utils.py#L124-L147) · [词表映射](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dspark.py#L263-L291)

## 4. 七个草稿要准备多少行输入

令主干最后一个有效位置为 39，刚选出的位置 40 的 token 为 `a`，称为锚点。本例草稿快照给出 `block_size=7`、`mask_token_id=151669`。用 `M` 表示一次填入该 ID，它告诉草稿模型「这里需要预测」。`M` 本身不会作为本次草稿的答案送去验证。

| 草稿路径，均请求 7 个候选 | 查询 token | 查询位置 | 从哪些查询行采样，行号从 0 起 | 候选对应的位置 |
| --- | --- | --- | --- | --- |
| 本例 DSpark，`sample_from_anchor=True` | `a M M M M M M` | 40…46 | 0…6 | 41…47 |
| DFlash，或 `sample_from_anchor=False` 的 DSpark | `a M M M M M M M` | 40…47 | 1…7 | 41…47 |

本例的原始配置省略了 `sample_from_anchor`，执行类缺省取真。经 Speculators 格式转换的 DSpark 若也省略这一项，转换函数会主动填入假。**先看配置如何进入引擎，再判断默认值。** 本版 DFlash 保持固定的填空布局，对 `dflash_config.sample_from_anchor=True` 会报错。 [DSpark 查询行数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L56-L69) · [格式转换默认值](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/transformers_utils/configs/speculators/algos.py#L154-L163) · [DFlash 布局检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L61-L86) · [草稿宽度的推断](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/config.py#L77-L86)

两个执行类共享 `_prepare_dflash_inputs_kernel`。先从当前上下文扣掉上一轮拒绝行，给失效行写入 `PAD_SLOT_ID`，避免它们污染草稿缓存。再以最后一个有效位置为基准，写锚点、占位 ID 和逻辑位置。上表两种排法的差异集中在 `sample_off` 和 `sample_pos`。锚点参与预测时，预测位置等于查询位置加一。填空时，跳过锚点，预测位置与查询位置相同。 [有效上下文和拒绝槽](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L800-L851) · [查询位置与输入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L853-L857) · [采样下标](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L884-L901)

再检查后端。本例五层均为 `full_attention`，且没有显式因果覆盖项，按照本版的层配置解析规则，草稿需要支持非因果注意力的实现。块内后面的占位符可见，但它们没有携带未来的真实答案。目标验证仍按因果顺序计算。本版还允许某些草稿配置指定因果性，换检查点后需重新核对。 [层级因果判断](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dflash.py#L86-L105) · [草稿后端选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/utils.py#L87-L104)

## 5. 哪一段并行，哪一段仍要等

在 `DFlashSpeculator._generate_draft` 中，草稿主干一次处理查询块，通过 `sample_indices` 选出需要采样的行，返回形如 `[请求数, K]` 的草稿 ID。DSpark 覆盖了这个方法，同样先执行一次主干，随后调用 `_sample_sequential`。下面限定单卡、未启用 `dspark_draft_topk` 的普通 Qwen3 路径。 [DFlash 采样](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L361-L393) · [DSpark 执行顺序](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L467-L488) · [取出基础分数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L259-L293)

一次查看 `_sample_markov_chain` 循环中的四个量。

| 名称 | 本例中可以观察到的内容 |
| --- | --- |
| `base_logits` | 一条请求的 7 行基础分数，含批维时为 `[1, 7, 151936]` |
| `prev` | 第一次取锚点 `a`，随后取上一次选出的目标词表 ID |
| `markov_embed` | 用 `prev` 查表得到 `[1, 256]`，宽度来自 `markov_rank` |
| `bias` | 把 256 维投影到草稿词表，得到 `[1, 151936]`，修正当前行的分数 |

把[CPU 实验](lab.md)第二行的数值代进去。上一个 ID 是 `1`，从表里取出的修正量为 `[3,0]`，基础分数 `[0,1]` 变成 `[3,1]`，本步选出 `0`。第三行要等这个 `0` 才知道如何修正。等待发生在轻量头内部，五层 Transformer 不必为第三个候选重新运行。 [低秩头的两组权重](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_dspark.py#L49-L94) · [前一项的反馈](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L312-L340) · [Greedy 取值](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L191-L205)

这也解释了一个优化的代价。如果先按基础分数只保留 top-1，第二行会只剩 ID `1`，修正量再大也选不回 ID `0`。上游可选的 `_sample_sequential_topk` 先选候选子集，再对这些候选做修正，其余分数设为负无穷。测量加速时要同时记录接受长度。另一方面，检查点中即使带了置信度头，也要看引擎是否启用了自适应验证，才知道这次是否会使用它。 [截断与修正](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L416-L456) · [置信度头启用条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L177-L185)

## 6. 回到目标验证器

Runner 通过 `idx_mapping` 把提议写回对应请求。假设下一轮排入全部 7 项，主干此时才读入真实的 `[a, d1, …, d7]`，产生 8 行因果验证分数。第 0 行检查 `d1`，第 6 行检查 `d7`，最后一行能在全部通过时给出 bonus。因此本例 **7 行草稿查询、7 个候选、8 行目标验证** 同时成立。若只排入前 $m$ 项，普通解码时目标只需 $m+1$ 行。 [草稿写回](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2358-L2394) · [拼接目标输入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L432-L472) · [选择拒绝采样器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1744-L1761)

再用 CPU 的三项反例做最后检查。锚点 `0` 和未修正草稿 `[1,1,0]` 对应目标选择 `[1,0,0,1]`。第二项被拒绝后，本轮提交 `[1,0]`。第三项看似与旧验证行都为 `0`，那一行却读过错误的第二项 `1`。在标准 Greedy 分支里，`verifying` 随首次失败变成假，后面的巧合不能再增加 `accepted_length`。以纠正后的 `[1,0]` 继续，下一项应该是 `1`。 [比较草稿与目标 argmax](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L600-L635) · [标准路径写入纠正项](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L725-L752) · [统计采样与拒绝数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L439-L478)

至此可以从一份配置指出具体执行类、草稿行数、序列依赖和目标提交边界。确认某张卡确实跑到了这条路径，还需要用[单卡实验](gpu-lab.md)保存实际后端、逐轮提议和输出记录。
