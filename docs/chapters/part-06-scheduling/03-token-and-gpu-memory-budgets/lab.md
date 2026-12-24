# 6.3 实验 · 给每笔预算留下余额

[正文](README.md) · [命令入口](../../../../scripts/experiments/lesson0603.py) · [实现](../../../../zero2vllm/reference/admission_budget.py) · [单测](../../../../tests/reference/test_admission_budget.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，使用 Python 3.11+ 标准库。默认写入 `.local/runs/part-06-scheduling/03/summary.json`，可用 `--output` 指定独立文件。

```bash
python -m scripts.experiments.lesson0603
python -m unittest tests.reference.test_admission_budget -v
```

## 1. 先手算，再读 JSON

写出 D1、D2、P 的上下文长度、本轮需求、两本 token 余额和新增块。`cases.base.rows` 中每行都有 `before` 和 `after`。`caps` 列出请求需求和两项额度，`candidate` 是最小值，`issued` 是获批值。默认 P 行应为 4094、4094，剩余块为 $512-257=255$。

| 用例 | P 获批 | 核对处 |
| --- | ---: | --- |
| lower_issue | 3070 | 初始 scheduled 被限制到至多 3072 |
| spec | 4088 | 每条预留两个输入与两个 KV 位置 |
| slot / kv | 0 | 两槽已满 / 初始块只有 256 |
| encoder / length | 0 | 编码需求 65 / 模型上限 4096 |
| full | 0 | 初始 257 块且要求整段能放下 |

这些是独立构造的单轮输入。`--budget`、`--scheduled` 和 `--blocks` 设置基础用例，各对照会覆盖它正在研究的量。以每组的 `limits` 为准。

## 2. 反直觉的预算下降

```bash
python -m scripts.experiments.lesson0603 --blocks 256 --output .local/tight.json
python -m scripts.experiments.lesson0603 --blocks 256 --budget 4082 --output .local/fit.json
python -m scripts.experiments.lesson0603 --blocks 257 --output .local/enough.json
```

比较 `base` 的第三行。第一组要 256 块，只有 255，候选被推迟。第二组候选 4080，用完 255 块。第三组恢复默认预算，多了一块，4094 全部下发。这只证明一次候选的装箱结果，服务时间和整段完成率仍未知。

## 3. 检查失败是否留下副作用

```python
from zero2vllm.reference.admission_budget import run_lab

for name, case in run_lab()["cases"].items():
    for row in case["rows"]:
        if row["rejected"]:
            assert row["before"] == row["after"]
        else:
            delta = row["before"]["batched"] - row["after"]["batched"]
            assert delta == row["issued"] + case["limits"]["draft"]
    print(name, case["remaining"])
```

`python -m scripts.experiments.lesson0603 --budget 0` 以状态码 2 拒绝。空闲块允许为 0，此时 D1 仍可填尾格。输入是教学资源快照，极小预算可用于边界测试，未经过引擎全局配置校验。

## 4. 验收与复测

提交 4096 手算表、一个候选被拒案例和一个缩小候选后通过的案例。明确初始空闲与总容量的区别。

实机记录有效配置、实际 KV 分组与块数、命中前缀、草稿方法、编码区间、调度结果和抢占。按设备分别换算每块字节。要判断激活是否挤占 KV，可固定模型和精度，分两次启动改变 batch 上限，对比初始化后的空闲块总量和相同请求序列的轨迹。
