# 0.2 实验 · 从第一行分数到流式响应

[正文](README.md) · [代码](../../../../zero2vllm/reference/first_generation.py) · [实验入口](../../../../scripts/experiments/lesson0002.py) · [测试](../../../../tests/reference/test_first_generation.py) · [参考结果](results/cpu-summary.json)

## 1. 对照裸文本与聊天模板

在项目根目录使用 Python 3.11+。

```bash
python -m scripts.experiments.lesson0002
python -m scripts.experiments.lesson0002 --plain --output .local/first-plain.json
python -m scripts.experiments.lesson0002 --limit 1 --output .local/first-step.json
python -m scripts.experiments.lesson0002 --text 山水云 --output .local/first-river.json
python -m unittest tests.reference.test_first_generation -v
```

默认路径为 `.local/runs/part-00-orientation/02-your-first-model-generation/summary.json`。先比较两边的 `prompt`，再比较 `steps`。未加模板时得到 `[13,13,13,13]`，第二步开始不同。只生成一次时 `steps` 恰好一行，位置 4，选择 13。输入“山水云”得到 `[5,13,13,13]`。

脚本接受 1 到 16 个字，必须来自“春夏秋冬日月山水云风雨雪星”。前三枚模板标记不允许由正文提供。输出上限接受 1 到 12，超出返回 2。

## 2. 复现初始化差异

以下片段可在仓库根目录启动的 Python 解释器中运行。

```python
from zero2vllm.reference.attention import TinyAttentionLM, generate

ids = [0, 1, 3, 4, 2]
for n in (32, 128):
    model = TinyAttentionLM(max_context=n, seed=7)
    print(n, generate(model, ids, 4, use_cache=True).token_ids)
```

预期 32 行得到 `[1,5,13,1]`，128 行得到 `[13,5,13,13]`。继续比较两个实例的 `embedding[0]` 和 `wq[0]`，前者相同，后者不同。

## 3. 让请求真正通过应用

```bash
python -m scripts.experiments.lesson0002 --serve --output .local/first-stream.json
python -m scripts.experiments.lesson0002 --plain --serve --output .local/first-plain-stream.json
```

`service.status` 应为 200，`service.output` 应等于同一份报告的 `output`。最后一帧中 `reason=length`、`forward_calls=4`、`output_tokens=4`。可使用 [2.7 的协议实现](../../../../zero2vllm/serving/protocol.py)定位顺序与丢帧错误。若所在环境限制了 Python 事件循环，可先读[实测事件](results/asgi.json)。

## 4. 可选 · 已有模型与服务的读者

在装好配套软件、明确暴露一张完整卡的环境里，选可用的生成模型。示例假定已准备本地模型目录并设置环境变量 `MODEL_DIR`，模型有可用的聊天模板，vLLM 以 v0.22.0 接口为例。

```python
import os
from vllm import LLM, SamplingParams

llm = LLM(model=os.environ["MODEL_DIR"], enforce_eager=True,
          max_model_len=1024, max_num_seqs=4, gpu_memory_utilization=0.70)
messages = [{"role": "user", "content": "按季节顺序续写：春夏"}]
row = llm.chat(messages, sampling_params=SamplingParams(temperature=0, max_tokens=32))[0]
print(row.prompt_token_ids, row.outputs[0].token_ids, row.outputs[0].finish_reason)
```

结束离线进程、释放显存后再启动在线服务。以下 Linux 命令只对同一网络空间的回环地址提供访问。客户端命令在另一个终端运行。

```bash
vllm serve "$MODEL_DIR" --served-model-name demo --enforce-eager --max-model-len 1024 --max-num-seqs 4 --gpu-memory-utilization 0.70 --host 127.0.0.1 --port 8000
```

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"demo","messages":[{"role":"user","content":"按季节顺序续写：春夏"}],"temperature":0,"max_tokens":32,"stream":true}'
```

服务器响应采用 Chat Completions 格式。观察第一段可见内容、终止原因和 `[DONE]`。模型可能先生成思考内容，32 枚未必足够给出最终答案。对照时保留实际模板、dtype、引擎和采样默认值。此步骤未在目标 GPU 上执行，不能用进程内服务的数字代替。
