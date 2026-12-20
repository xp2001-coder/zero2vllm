# 0.2 源码导读 · 第一次模型生成

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/first_generation.py)

## 两条路径在哪里汇合

先在[教学模型](../../../../zero2vllm/reference/attention.py)搜索 `class TinyAttentionLM`，按顺序记录 embedding、position、wq、wk、wv 的构造。再看 `generate`，找到取最后一行的 `[-1]` 和选出编号的 `max`。最后一个向量有 16 个数，返回的编号只有一个。

服务侧从[实验入口](../../../../scripts/experiments/lesson0002.py)进入 `serve_once`。它用 [Exchange](../../../../scripts/experiments/http_probe.py) 构造客户端，调用 [StreamingApp](../../../../zero2vllm/serving/app.py)，再由 [StreamService](../../../../zero2vllm/serving/service.py) 逐轮驱动请求。[TinyCachedRunner.advance](../../../../zero2vllm/engine/runners.py) 和离线 generate 最终都调用 `forward_cached`。这里能解释为什么两边即使走不同代码，也应有一致的输出。

## 在 vLLM 里寻找对应位置

固定 v0.22.0，先看 [LLM.generate](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/llm.py#L422-L473)，再看 [LLM.chat](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/llm.py#L615-L680)。圈出聊天路径独有的参数，尤其是生成提示和模板选项。若目标服务版本不同，先把本地安装版本和阅读版本并列记录，再核对调用处。

[官方入门示例](https://docs.vllm.ai/en/v0.22.0/getting_started/quickstart/)可用于对照离线和服务入口。[SSE 事件流规范](https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation)解释空行与 data 的含义。事件里的字段名仍由应用约定。
