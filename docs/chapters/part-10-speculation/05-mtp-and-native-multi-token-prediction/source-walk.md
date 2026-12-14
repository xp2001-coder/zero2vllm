# 10.5 源码导读 · 同一份检查点怎样给目标模型和 MTP 加载权重

[本节正文](README.md) · [CPU 实验](lab.md) · [单卡实验](gpu-lab.md)

先猜两个数。Qwen3.5-0.8B 只有一个 MTP 模块，设 `num_speculative_tokens=2`，第二步草稿该找哪一层权重？两个草稿只接受第一个，下一轮该读哪一列递推状态？按下文的配置，两个从零开始的下标分别是 **0 和 1**。前者由模型结构决定，后者取决于刚刚通过验证的前缀。

以下沿上游 vLLM `v0.34.0` 的 GPU Model Runner V2 阅读，源码固定在 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。限定原生模型实现、单卡、纯文本、普通链式 decode。token ID 来自 CPU 教学例子。实际设备采用哪条内核路径，需核对镜像、平台和运行记录。 [该版本的 MTP 用法](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/mtp/)

## 1. 没填草稿模型地址，权重从哪来

从 `speculative_config={"method":"mtp","num_speculative_tokens":2}` 往下追。方法表把 `mtp` 指向 `MTPSpeculatorConfig`。这里显式给了深度 K，省略了草稿 `model`，配置类先找目标模型的 `model_weights`，空缺时取 `model`。随后 vLLM 另建一个 `runner="draft"` 的 `ModelConfig`，沿用目标 tokenizer 和 dtype，重写草稿的架构字段。同一份权重文件可以被两套加载逻辑分别筛选。 [方法表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L299-L311) · [调用顺序](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1383-L1392) · [默认权重源](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/mtp/config.py#L42-L55) · [构造草稿配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L186-L222)

| 要核对的字段 | DeepSeek-V3 | Qwen3.5-0.8B |
| --- | --- | --- |
| 原始配置 | `num_hidden_layers=61`，`num_nextn_predict_layers=1` | `text_config.num_hidden_layers=24`，`text_config.mtp_num_hidden_layers=1` |
| 草稿配置 | `n_predict=1`，`DeepSeekMTPModel` | `n_predict=1`，`Qwen3_5MTP` |
| 权重名线索 | 以 `model.layers.61.` 开头的参数名 | `mtp.fc.weight`、`mtp.layers.0.self_attn.o_proj.weight` 等 |
| 对应实现 | [架构转换](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L847-L862) · [类注册](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/registry.py#L745-L747) | [架构转换](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1104-L1124) · [类注册](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/registry.py#L773-L776) |

可直接打开 [DeepSeek-V3 权重说明](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/README_WEIGHTS.md#L17-L56)、[Qwen3.5-0.8B 配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json) 和 [张量索引](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors.index.json) 核对。只搜 `mtp.` 会漏掉 DeepSeek-V3，还可能错判 DeepSeek-V4.1。后者的同名前缀下存放 DSpark 阶段权重，这个版本会拒绝为它配置经典 `mtp`。 [V4.1 的显式检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/mtp/config.py#L79-L88)

## 2. 追一条权重名，再看共享发生在哪里

**DeepSeek-V3。** 主干有 61 层，编号 0 至 60。`get_spec_layer_idx_from_weight_name` 从编号 61 开始，按预测层数检查权重前缀。主干加载器跳过命中的参数，`DeepSeekMTP.load_weights` 对这些参数执行下表的重命名。这里先停在第一轮改名，后续投影合并、专家分片可能继续改写参数名。 [识别预测层](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/utils.py#L642-L668) · [主干跳过](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_v2.py#L1646-L1652) · [草稿筛选](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_mtp.py#L337-L358) · [重命名](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_mtp.py#L521-L550)

| 原始名称举例 | 交给后续加载逻辑的名称 | 原因 |
| --- | --- | --- |
| `model.layers.61.embed_tokens.weight` | `model.embed_tokens.weight` | 草稿模型内各预测层共用嵌入 |
| `model.layers.61.eh_proj.weight` | 名称保持原样 | 该投影直接属于预测层 |
| `model.layers.61.self_attn.o_proj.weight` | `model.layers.61.mtp_block.self_attn.o_proj.weight` | 注意力参数属于该层内部的 decoder block |

**Qwen3.5。** 先点开 [按平台分派的入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/__init__.py#L13-L37)。上游 CUDA 走 `vllm/models/qwen3_5/nvidia/`。目标模型的 mapper 排除 `mtp.`，草稿加载器挑出带这个前缀的参数以及嵌入和输出头相关参数，把 `mtp.fc.weight` 转成 `model.fc.weight`，把 `model.language_model.embed_tokens.weight` 转成 `model.embed_tokens.weight`。上游非 CUDA 分支另有实现。沐曦镜像可能对分派做了适配，需在实际构建中定位导入的类。 [CUDA 目标](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/model.py#L804-L810) · [CUDA 草稿](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/mtp.py#L285-L302) · [非 CUDA 草稿](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_5_mtp.py#L318-L335)

**再看对象是否共享。** 单模块 `MTPSpeculator` 复用了上一节的 `load_eagle_model`。这个函数先构造草稿，再检查能否借用目标嵌入和输出投影。单卡默认路径若安装了目标 head，DeepSeek 还要把每层 `shared_head.head` 指向它。该层自己的 `shared_head.norm` 仍然保留。若另设草稿 head 量化，还可能得到一份量化副本。核对显存时应把同路径加载、权重对象共享、请求的 KV 与递推状态分别记录。 [MTP 加载入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py#L12-L21) · [共享判定与量化副本](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/eagle/utils.py#L20-L72) · [嵌入与逐层输出头](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/eagle/utils.py#L112-L160)

## 3. K=2 时第二步究竟执行了什么

把引擎识别出的模块数 `n_predict` 记作 M，与正文中的训练深度 D 分开。通用配置校验在 K 超过 M 时要求 K 能被 M 整除。举例说，M=2、K=3 在此处报错，M=1、K=2 可以通过。对本页的两个单模块模型，后一个配置会提示反复调用同一层可能降低接受率。满足整除条件只是过了这道检查。多模块模型还要看 `use_multi_module_mtp()`，它会检查深度和稀疏索引复用等条件。专门的多模块路径会显式把步号交给模型和采样逻辑。 [深度校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L274-L291) · [重复调用警告](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/mtp/config.py#L89-L98) · [分流条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1813-L1827) · [多模块调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py#L437-L461)

单模块路径沿 `TargetDependentARSpeculator` 阅读。用 CPU 实验的 ID 代入下标，只追踪 token 和特征的来源。取目标模型刚处理完的末行特征，配上刚采样的锚点 token `2`。草稿首步中，输入 ID 向左移一格，末端补上 `2`，位置仍沿用目标行的位置。草稿第一个输出是 `0`。第二步拿这个 `0` 的嵌入和草稿自己的反馈特征再算一次，得到第二个 `0`。 [第二步的输入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L597-L615)

单模块的 `_run_model` 没有传入 `spec_step_idx`，这里使用模型默认值 0。代码中递增的 `current_draft_step` 管理采样和草稿写入位置。调试时，应能同时看到 **两列草稿、同一组层参数**。 [输入移位](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L463-L499) · [单模块调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L315-L337) · [首步采样与反馈](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L374-L389) · [后续循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py#L242-L274) · [草稿写回](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L642-L676)

接下来给模型返回值打断点。两种实现的调用者相同，返回值却不同。

- **DeepSeek-V3** 把 position 为 0 的嵌入清零，用 `enorm` 归一化嵌入，用 `hnorm` 归一化上一份特征，按嵌入在前、特征在后的顺序拼接。`eh_proj` 把宽度从 2H 压回 H，经过 `mtp_block` 并加回残差得到 `u`。实际返回 `(u, shared_head(u))`。前者在 `compute_logits` 内再过最终归一化和输出投影，后者已归一化，直接作为下一步的反馈特征。两条路径各做一次最终归一化。注意，CPU 实验没有模拟 DeepSeek 对位置 0 的特殊处理。 [层内前向](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_mtp.py#L110-L141) · [模块选择与输出投影](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_mtp.py#L204-L233) · [SharedHead 的定义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/deepseek_mtp.py#L48-L70)
- **Qwen3.5-0.8B** 的 H=1024。CUDA 实现用 `fused_pre_fc_norms` 生成 `[N,2048]`，两路归一化都用 `1 + weight` 作缩放，前 1024 列来自嵌入。`fc` 输出 `[N,1024]`，再过 `full_attention` 预测层和最终归一化。单卡时返回一个张量，采样和反馈共用它。非 CUDA 上游实现把两次归一化和拼接写成了单独几行，适合对照阅读。 [构造预测层](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/mtp.py#L80-L108) · [融合归一化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/kernels/triton/fused_pre_fc_norms.py#L31-L57) · [CUDA 前向](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/mtp.py#L132-L179) · [非 CUDA 前向](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_5_mtp.py#L159-L193) · [输出头](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/mtp.py#L270-L283)

这里的 N 表示参与这次调用的 token 行数。首步可能处理多行，但每个请求只从最后一个有效位置取出首个草稿。后续每一步，每个有效请求用一行。

## 4. 同一轮里，为什么输入是 `[2, 0, 0]`，输出却是 `[0, 4]`

对照 [CPU 实验](lab.md)，暂不考虑停止条件与分块预填充。锚点 `2` 上一轮已经采样，目标模型本轮才把它作为输入。Runner 把锚点和两个候选排在一起，得到三个预测位置。 [组装验证输入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L434-L472) · [验证规则](../01-drafting-verification-and-rejection-sampling/source-walk.md)

| 目标行 | 这一行读入 | 这一行预测 | 验证后保留的输入状态 |
| --- | --- | --- | --- |
| 0 | 锚点 `2` | 第一个候选 `0` 通过 | 保留 |
| 1 | 第一个 `0` | 目标选 `4`，第二个候选 `0` 被拒绝 | 保留，下一轮从此处继续 |
| 2 | 第二个 `0` | 基于已拒绝前缀的预测 | 舍弃 |

沿 `postprocess_sampled` 复算三笔数。`num_sampled=2`，包含通过的 `0` 和纠正 token `4`。`num_rejected=3-2=1`。已计算长度增加 `query_len - num_rejected = 2`，这两行消费的是 `[2,0]`。此时 `4` 已经写入输出，存入 `last_sampled_tokens`，要到下一次目标前向才会生成它的状态。 [拒绝数量](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L525-L542) · [输出与计算长度](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L597-L633) · [更新模型状态](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1797-L1814)

还有一个容易漏掉的下标。Runner 接着为下一轮提议，草稿准备函数先从 3 行里扣掉 1 行拒绝位置，再对有效的 `[2,0]` 做移位，得到 `[0,4]`。**这次采样读的是原验证行 1 的目标特征，配上纠正 token 4 的嵌入。** 为避免同步，缓冲中可能还保留三行的空间。只看张量形状会误以为拒绝行还有效。 [更新后再提议](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2350-L2382) · [缓冲与特征](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L142-L154) · [有效长度和末行下标](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L471-L492)

## 5. 混合模型的状态怎样回到正确的前缀

Qwen3.5 的 MTP 层用全注意力，但目标模型还有 Gated DeltaNet（GDN）层。目标前向已经沿着错误的第二个 `0` 多走了一步。如果只把 token 长度减一，却让下一次更新从错误递推状态出发，模型看到的历史仍会出错。沿上游 CUDA 的一种融合实现，限定本轮不跨缓存块、没有状态迁移，可把这件事拆成三步。 [目标模型的两类层](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/model.py#L305-L330) · [混合模型的状态类](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_states/__init__.py#L52-L55) · [融合路径选择条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2425-L2440)

1. **本轮先写多份中间状态。** 目标验证时还不知道会接受几项。CUDA 内核逐个处理输入，按列 `t` 查 `state_indices[request, t]`，将更新后的递推状态写到对应的有效物理槽。上例中，三列依次保存读完锚点、首个候选、第二个候选时的状态。 [状态索引表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/gdn_attn.py#L461-L465) · [CUDA 逐列写入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/gdn/fused_gdn_decode_kernel.cu#L348-L361)
2. **验证后记住推进量。** Runner 调用 `MambaHybridModelState.postprocess_state`。常规批次通过 `idx_mapping` 找回请求，将 `max(num_sampled,1)` 写进 `num_accepted_tokens_gpu`。这个名字很容易误读。本轮接受的草稿数 r 是 1，状态元数据却是 2，因为纠正 token 也计入了采样数。 [记录推进量](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L388-L412) · [写入公式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L490-L500)
3. **下轮再选择起点。** 构建注意力元数据时按请求取回这个数，卷积窗口偏移和递推起点都要对齐。卷积从偏移 `2-1=1` 开始读。CUDA 递推内核查第 1 列得到物理槽号，恢复读完 `[2,0]` 的状态，再消费 `4`。如果三列实际指向 `[17,42,73]`，本轮该取的是槽 **42**。列号 1 和物理槽号要分开记录。 [按请求取回](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L289-L321) · [两份状态的参数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2337-L2384) · [卷积窗口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/ops/causal_conv1d.py#L870-L887) · [CUDA 读取起点](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/gdn/fused_gdn_decode_kernel.cu#L194-L224)

可用 `K=2` 的另外两轮做自检。全部接受时 `num_sampled=3`，取第 2 列，bonus 留作下一个锚点。首个候选被拒绝时 `num_sampled=1`，取第 0 列，因为旧锚点仍然有效。即使下一轮没排入任何草稿，也仍需应用上轮的状态偏移。跨块时还有预拷贝和对齐逻辑，物理槽号可能改变。 [零草稿的解码行](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/gdn_attn.py#L359-L368) · [跨块预处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1927-L1937) · [跨块后处理](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L425-L439)

最后回到 [CPU 实验](lab.md) 的 `target_states=[4,3,1]`。用第 1 列的状态 3 消费纠正 token 4，下一次预测是 1。若误用最后一列的状态 1，同样消费 4，下一次预测会变成 2。排查实机差异时，除了对齐本轮输出，还要比较**拒绝后第一步**的目标预测，并检查当时使用的状态列号。
