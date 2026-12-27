# 8.2 实验 · 给四个批次选择执行模式

[正文](README.md) · [代码](../../../../zero2vllm/reference/graph_dispatch.py) · [实验入口](../../../../scripts/experiments/lesson0802.py) · [测试](../../../../tests/reference/test_graph_dispatch.py) · [参考结果](results/cpu-summary.json)

```bash
python -m scripts.experiments.lesson0802
python -m scripts.experiments.lesson0802 --mode NONE --repeats 4 --output .local/no-graph.json
python -m scripts.experiments.lesson0802 --mode FULL_AND_PIECEWISE --repeats 4 --output .local/hybrid.json
python -m scripts.experiments.lesson0802 --cap 16 --output .local/cap16.json
python -m unittest tests.reference.test_graph_dispatch -v
```

所有模式都会计算，`--mode` 决定摘出哪一组 `selected_total`。默认文件 `.local/runs/part-08-compilation/02-cuda-graph-execution-modes/summary.json` 中展开 `modes.FULL_AND_PIECEWISE.first_cycle`，核对四行执行模式和填充数 `[1,0,0,0]`，以及所有 `matches=true`。上限为 16 后最后一批进入 PIECEWISE，新增 7 个填充槽。保留上一组结果，算出多一份输入要多少字节。

## 到真实服务上验证

在 [4.1](../../part-04-backends/01-the-cuda-path-and-a100-baseline/README.md) 已经核对过的单卡与权重基础上，为目标版本单独建环境。查 `vllm serve --help=all` 和 [v0.34.0 的图模式定义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/compilation.py#L129-L153)。固定模型、dtype、TP、序列预算和输入顺序。每种模式独立启动，记录以下各列。

| 组 | 只改变的因素 | 首先查什么 |
| --- | --- | --- |
| eager 参照 | 强制 eager | 记录输出 ID、启动到可服务、预热与峰值 |
| 编译但无回放 | 去掉强制 eager，CUDA Graph 为 NONE | 核对实际编译模式 |
| 分段或完整图 | 编译设置不变，改请求的图模式 | 记录降级原因、每个 shape 的实际命中与捕获耗时 |

按相同次序重放冷启动、预热和稳态窗口。用同一采样方式比较捕获前后的 allocated、reserved 和进程显存，不能把它们相加。记录请求总量、失败、完整 ID、端到端时长。C500 另查插件支持和设备轨迹。脚本输出没有任何实卡时间或真实捕获次数。
