# 6.5 源码导读 · 从 DP 协商找到真实切片

[正文](README.md) · [实验](lab.md) · [本节实现](../../../../zero2vllm/reference/microbatch_overlap.py)

以下 vLLM 链接固定在 v0.34.0（`62d4bc3`），核对日期 2026-12-19。

## 1. 门槛边界读哪一行

先看 [DBO 设计与部署前提](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/dbo.md#L30-L46)，再看 [ParallelConfig 的默认值](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L276-L290)。字段说明用了 greater than。真正决定等号的是 [check_ubatch_thresholds](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/ubatch_utils.py#L139-L147) 中的 `>=`。测试 31、32、33 足以鉴别这两种读法。

[各 rank 协商](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/dp_utils.py#L127-L168) 先收集是否允许、是否统一 decode，再把最小计数送进检查。通过后用最大计数尝试选图。若两倍最小计数还小于图要求的 token 数，会放弃该图，随后仍能构造带多个 ubatch 的 eager 描述符。检查 `num_ubatches` 与 `cg_mode` 两列才能区分“未切分”和“切分但未回放”。

## 2. 切在哪，怎样合并

[推测时抬高门槛](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3356-L3376) 保证统一多位置查询有机会按请求切开。[create_ubatch_slices](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/ubatch_utils.py#L54-L94) 解释了带 padding 的尾段，以及多位置查询怎样算切分点。沿 [prepare](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/ubatch_utils.py#L356-L393) 和 [执行与合并](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/ubatch_utils.py#L461-L566) 追踪线程、同步和输出顺序。

[UBatchContext 的协作方式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/dbo.md#L70-L86) 区分让出 CPU 线程与执行接收回调。对照 [设计中的操作序列](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/design/dbo.md#L13-L28)，找出共享专家与拆开的注意力阶段。实验 `sketch` 用更短的四段视图，只验证依赖、交集和开销。

## 3. 跨框架只比较共同问题

另查 [SGLang 专家并行文档的 TBO 与 SBO](https://github.com/sgl-project/sglang/blob/b40b17a012af5238d7d3712cbaecddd18e9e3c57/docs/docs/advanced_features/expert_parallelism.mdx#L220-L241)，同日核对，固定在 `b40b17a`。定位 `--enable-two-batch-overlap` 与 `--enable-single-batch-overlap`。前者观察跨微批次的让出位置，后者观察 dispatch、combine 前后的钩子。不要把 vLLM 的 32 与 512 填进 SGLang 的实验记录。

最后复核 [vLLM DBO 组合限制](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3378-L3406)。若应用还需要 LoRA、PP、部分图或多模态，先处理对应兼容性，再谈阈值调优。
