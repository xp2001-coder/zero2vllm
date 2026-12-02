# 固定源码：从 Draft Model 配置追到两套 KV 和拒绝采样

[本节正文](README.md) · [CPU 实验](lab.md) · [单卡实验](gpu-lab.md)

固定上游 vLLM v0.34.0，提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。导读沿 GPU Runner V2 的 `standalone_ar` 路径。所用发行版的 runner 和支持条件需要在实验环境单独核对。

## 1. 从用户配置到模型实例

| 检查点 | 应该找到的内容 |
| --- | --- |
| 引擎输入 | target 走普通 `model`，`speculative_config` 显式填写 `method="draft_model"`、草稿 `model`、`num_speculative_tokens`。[官方示例](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/features/speculative_decoding/draft_model.md#L3-L20) |
| 注册与实例化 | `draft_model` 显式解析到 `StandaloneARSpeculatorConfig`。它使用独立位置，并创建对应的 `StandaloneARSpeculator`。 [注册表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L299-L310) · [独立配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/standalone_ar/config.py#L8-L26) |
| 词表与上下文 | 运行时构造 draft 模型配置时使用 target tokenizer 设置，并校验两侧模型 `vocab_size`。配置尺寸相同仍需在部署前检查实际映射。如果 draft 位置独立且可用上下文更短，此实现会下调有效 engine `max_model_len`。 [模型配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L159-L208) · [大小校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1722-L1740) · [引擎上限](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3102-L3121) |
| TP | 这版配置默认采用 target TP，允许显式填 1 或 target TP。继续检查设备/runner 实际加载路径。比如旧上游 v0.29.0 的 `DraftModelProposer` 还要求二者相等，源码注释给出了编译缓存的原因。当前单卡实验两侧均设为 1。 [v0.34.0 校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/speculative.py#L1530-L1551) · [v0.29.0 旧实现](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/spec_decode/draft_model.py#L63-L77) |

## 2. 区分独立权重、KV 槽位和概率缓冲

从 `standalone_ar/speculator.py` 的 `get_model` 调用开始看。该调用以 draft 模型配置、独立模型前缀加载模型。基类根据加载前后的 Attention 层找到新增的 draft 层，标记它们，并为对应层组构造 Attention backend。草稿和目标可以在同一引擎管理下进行，但缓存中的 K/V 内容属于各自的模型层。 [模型加载](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py#L106-L133) · [新增 Attention 层](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L286-L305) · [backend 层组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L390-L412)

Probabilistic draft 还会保存用于验收概率的 logits。先查分配开关，再查逻辑形状`[max_reqs, K, draft_vocab]`。物理分配可分批或分片。Greedy draft 路径只需要选出候选 ID，与同一个请求中独立占用的权重和 KV 一起计入预算。 [分配开关](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L244-L250) · [logits 形状](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L337-L361) · [草稿采样](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/speculator.py#L582-L629)

## 3. 追一轮输入与状态更新

1. **准备目标评分输入。** GPU input batch 将上次提交的 token 和候选放在同一请求的 packed 区间，构造行索引。读 `combine_sampled_and_draft_tokens` 附近时，画出长度为 $K+1$ 的因果输入片段，再标出只有第一个 token 会继承上轮已经确定的路径。 [输入拼接](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L415-L472)
2. **在目标侧选出有效输出。** Runner 把目标 logits 和可用的草稿 logits 传入 rejection sampler。它根据本 batch 的有效位置及采样条件决定实际提交长度，返回每请求 `num_sampled` 与 `num_rejected`。对照正文先接受 A 再补 Z 的情况，找出接受、补偿与 bonus 分别从哪一行得来。 [runner 入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1729-L1761) · [验收与返回](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L429-L478)
3. **更新已计算位置。** 目标侧按有效 query 长度扣除拒绝数推进 `num_computed_tokens`。随后 runner 根据 postprocess 产生的有效 token 与计数，把纠正或 bonus 一并交给下一轮独立 draft。`standalone_ar` 不依赖 target hidden states 来生成候选。 [推进公式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/input_batch.py#L620-L633) · [postprocess 到 propose](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2345-L2402) · [独立 draft 参数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py#L302-L370)
4. **草稿独立前向。** Draft 构造自身的 slot mapping 和 attention metadata，先做一次前向，再以单 token 推进其后续位置。输入整理可以给被拒绝尾部保留占位。区分缓冲中存在的值和 Attention 此刻可以访问的前缀。逻辑进度对齐后，由后续有效输入覆盖失效槽。 [输入槽位](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py#L474-L524) · [首步与后续循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py#L395-L453)

## 4. 和观测指标对上

prometheus 或离线统计的 draft 次数、提出 token 数、接受总数及分位置接受数分别记录。查看安装版实际输出的指标名和标签，并对正式负载前后的累计值做差。按位置接受数除以全部 draft 轮数，可描述整个系统每轮贡献。要计算「走到位置 i 以后接受多少」，还需要有效到达计数。不要直接用总接受率推导耗时，尤其是存在变长验证或长度截断的运行。 [v0.34.0 统计实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/spec_decode/metrics.py#L175-L195) · [单卡计数与性能采集](gpu-lab.md)

**源码验收。** 在纸上列出 A 被接受、B 被拒绝的一轮。表格写清目标评分位置、目标已计算长度、已提交 token、draft 下次要读取的有效历史。最后标出 K 增大时会变宽的 logits、候选数组或 KV 槽位。三个量用各自的分母估算，保留运行时版本和设备条件。
