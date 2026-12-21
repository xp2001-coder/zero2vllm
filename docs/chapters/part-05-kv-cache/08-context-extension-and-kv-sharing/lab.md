# 5.8 实验 · 把探针布点与真实评测分开

[正文](README.md) · [实现](../../../../zero2vllm/reference/context_coverage.py) · [入口](../../../../scripts/experiments/lesson0508.py) · [测试](../../../../tests/reference/test_context_coverage.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0508
python -m unittest tests.reference.test_context_coverage -v
```

默认写入 `.local/runs/part-05-kv-cache/08/summary.json`。可用 `--output` 另存。

## 1. 建立几何对照

`grid` 用总长度 32、64、96、128，均预留 4 个输出位置。输入长度 P 已包含末位置查询。布点公式为 `floor((P−1)×depth/100)`，三个深度各代表一个独立任务。默认 `--limit 128`、`--slots 96`，后者是全历史等价容量。`--window 24` 只改变单层直接访问范围。

前三行 `visible_count` 为 2、1、1。最后一行 over_budget，计数留空，`probes.direct` 仍给出几何假设。所有 `observed_exact_match` 均为 null，禁止将其填成 direct。总长 64 行的 `rows` 给出 240 个独立 KV 行和快速路径的 242 个查询行。

```bash
python -m scripts.experiments.lesson0508 --window 31 --output .local/58-edge.json
python -m scripts.experiments.lesson0508 --slots 128 --window 128 --output .local/58-fit.json
python -m scripts.experiments.lesson0508 --slots 128 --limit 64 --output .local/58-limit.json
```

第一份总长 64 的中间探针进入窗口，计数为 2。第二份四档均准入、均有三个直接可见位置。第三份后两档被长度上限挡住。三个参数都要求正整数，非法值退出 2。

## 2. 检查相位和查询行

`phases` 只混合一对通道，权重为 1、0.5、0，角度应为 4、2.5、1 弧度。不包含真实频带选择与幅度修正。用 `row_budget(60, selected=60)` 构造全行输出，快速查询行恢复到 360，独立 KV 行保持 240。若两者一起变化，检查是否把输出选择误用作生产层长度。

## 3. 扩大为真实质量评估，待实测

1. 固定模型与 tokenizer revision、模板、位置参数、采样、输出预算和并发。先在原生长度内测原参数与扩展参数，再测扩展区间。额外保留短上下文任务。
2. 每个长度和深度放置一条唯一编号与随机值，例如“档案 M17 的货架号为 6042”，另加近似编号和多条无关记录。每次打乱编号、货架与填充文本，保存种子。另设两段证据联合查询和无答案样本。不要让提问本身带出答案。
3. 渲染后重新分词，按真实证据起止和问题位置分桶。核对截断策略，确保答案仍在输入中。对每格重复多组独立样本，保存原始输出、预定义归一化、完全匹配数、分母及置信区间。
4. 将拒绝、超时、错误和成功分列。既报告完成请求的准确率，也报告所有提交样本的成功比例。另列 TTFT、峰值显存、实际窗口与每层共享关系。对 fast prefill 做同一输入的开关对照。

交付布点表、相位与行数核算，以及注明模型和阈值的质量矩阵。A100、C500 的实际长文本结果均待补，不能由几何模拟推断。
