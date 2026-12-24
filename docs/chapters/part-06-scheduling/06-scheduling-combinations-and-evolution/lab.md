# 6.6 实验 · 同时提交兼容性表和排队证据

[正文](README.md) · [命令入口](../../../../scripts/experiments/lesson0606.py) · [实现](../../../../zero2vllm/reference/schedule_matrix.py) · [单测](../../../../tests/reference/test_schedule_matrix.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，使用 Python 3.11+ 标准库。默认写入 `.local/runs/part-06-scheduling/06/summary.json`，可用 `--output` 指定独立文件。

```bash
python -m scripts.experiments.lesson0606
python -m unittest tests.reference.test_schedule_matrix -v
```

## 1. 先检查配置结论的来源

打开 `matrix`。`requested` 保存请求值，`changes` 保存改写，`blocked` 保存阻断原因。`async_candidate` 和 `graph_candidate` 是所选规则推导的候选。拒绝行没有可运行配置，`concurrency_if_valid` 应为 null。`verify` 行不能改标为设备通过。

```python
from zero2vllm.reference.schedule_matrix import Plan, audit, matrix

for name, item in matrix().items():
    print(name, item["state"], item["changes"], item["blocked"])
print(audit(Plan(spec="dspark_adaptive", graph="FULL_DECODE_ONLY")))
```

默认 11 行，5 行拒绝、2 行回退、4 行待验证。额外一行在所选规则下待验证。若解码捕获尺寸被显式清空，还存在额外校验，离线表没有模拟这项。自定义组合可能命中多个条件，本实验列出命中的阻断项，真实初始化可能在首个错误就结束。

## 2. 查找空闲卡与积压

`runs[0]` 为混部。后面的下标是 P 卡数，D 卡数等于总卡数减下标。`trace` 按批次列出入队、每阶段 worker、等待和执行区间。只有完整批次，假定同一阶段各批时长相同，所以按原到达顺序推进可以保持阶段先后。

| 布局 | 最小阶段容量，条/秒 | 末批累计等待，毫秒 | 完成延迟 p95，毫秒 |
| --- | ---: | ---: | ---: |
| 混部 | 347.826 | 0 | 46 |
| 1P + 3D | 285.714 | 22 | 78 |
| 2P + 2D | 250 | 40 | 96 |
| 3P + 1D | 125 | 220 | 276 |

最近秩 p95 在十二批时等于最大值。最后一批完成时间减去其到达时刻，才能与表中延迟比较。阶段容量是长期服务上界，有限突发即便过载也可以排空。

## 3. 控制到达率再改批量

```bash
python -m scripts.experiments.lesson0606 --batch 2 --period 6 --output .local/small.json
python -m scripts.experiments.lesson0606 --batch 8 --period 24 --output .local/large.json
python -m scripts.experiments.lesson0606 --transfer 40 --output .local/link.json
python -m scripts.experiments.lesson0606 --gpus 6 --output .local/six.json
```

前两组仍是每秒 333.333 条。混部容量分别为 $8000/32=250$ 和 $32000/74$，固定开销被不同批量摊销。真实请求通常逐条到达，还要把等凑批的时间补进去。第三组的 1P+3D 受制于每秒 100 条的传输。第四组只比较相同六卡预算内的不同布局。

`--gpus` 为 2 至 32，`--batch` 为 1 至 256，`--period` 和 `--transfer` 为正整数毫秒。`python -m scripts.experiments.lesson0606 --gpus 0` 以状态码 2 退出。

## 4. 设备验收表

为每个目标组合保留版本、模型、适配器、推测方法、PP 和图模式等请求值，另填启动结果、最终配置、拒绝或改写日志、实际命中路径和未覆盖条件。先跑一个可核对输出的请求，再增加并发、取消请求与不同输入长度。推测场景同时记录提议数、接受数和回算。

对照混部与 PD 时使用相同总卡数、网络预算、输入输出长度、命中状态、到达轨迹和失败口径。分别提交 P 排队、传输排队、D 排队、各自服务时间、端到端分位数和未完成数。仅有本节 JSON 时，设备运行结果一栏保留待验证。
