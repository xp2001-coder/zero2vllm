# 13.3 实验 · 保存全部复测，再换一份 SLO

[正文](README.md) · [实现](../../../../zero2vllm/reference/pd_surface.py) · [命令入口](../../../../scripts/experiments/lesson1303.py) · [测试](../../../../tests/reference/test_pd_surface.py) · [默认结果](results/cpu-summary.json)

在仓库根目录使用 Python 3.11+ 标准库运行。无需安装推理框架或启动服务。

## 1. 生成可重放的原始输入

```bash
python -m scripts.experiments.lesson1303 --dump-trials .local/pd-trials.json
python -m scripts.experiments.lesson1303 --input .local/pd-trials.json --output .local/pd-table.json
python -m unittest tests.reference.test_pd_surface -v
```

默认写入 `.local/runs/part-13-disaggregation/03-surface/summary.json`。两次结果都应有 P=10、D=2，P 留出点的预测、观察和残差依次是 50、44、−6 ms。原始逐 token 时间表按需导出，仓库只附默认摘要。可把第二条命令的输出直接传给 [13.4](../04-pd-ratios-and-capacity-planning/README.md)。

| 目标 | 复测 | 要查的字段 |
| --- | ---: | --- |
| P 10 | 3 | `stages.P.points[2].trials` 中 P95 依次为 63、64、65 ms |
| P 12 | 3 | 第三轮 240 条中 24 条超时延预算，完成状态仍是 completed |
| P 14 | 1 | `too_few_repeats` 与时延不合格同时记录 |
| D 2.5 | 3 | 第三轮 `qualified=46`，两项 P95 却都达标 |
| D 3 | 3 | 每轮 57 条完成，另各有一条 timeout、rejected、error |

## 2. 不重跑压测，改变决策

```bash
python -m scripts.experiments.lesson1303 --input .local/pd-trials.json --first-ms 60 --output .local/strict-p.json
python -m scripts.experiments.lesson1303 --input .local/pd-trials.json --stall-ms 7 --output .local/loose-d.json
python -m scripts.experiments.lesson1303 --input .local/pd-trials.json --step-ms 0.1 --output .local/no-d.json
```

第一条将 P 的容量降到 8。第二条放宽单次停顿上限，D 侧 2.5 的第三轮还剩两例平均步长违规，48/50 达标，容量变为 2.5。第三条得不到 D 的合格容量，用 `null` 表示。三个报告的 `input_sha256` 应相同，`limits_ms` 不同。摘要使用排序键和紧凑 JSON 重编码后求哈希，方便比较输入对象，不能证明设备真的跑过。

## 3. 如何接自己的数据

先生成上面的示例，检查顶层 `schema_version=1`、`workload`、可选的 `scan_reference_rps` 和 `trials`。每个 trial 有唯一 `attempt_id`、每实例实际卡数 `gpus_per_instance`，以及一份 `record`。它沿用 [13.2 的原始运行记录](../02-isolated-measurement-and-workload-protocol/data/phase-protocol.json)，需要保留逐请求时刻。命令只读本地文件。不要把线上请求正文、凭据或内部地址写入公共仓库。

- `workload` 给出固定 `input_tokens`、业务 `output_tokens`，后者至少为 3。当前实现只接收 `arrival=fixed-gap` 和 `prefix=cold`。混合长度与突发需要另建查询和抽样规则。
- 每轮提供独立的 `provenance`、同一时钟和完整身份。P 为 `prefill_first_token`，D 可为 `decode_fake` 或 `decode_real`，同一查询不能混用两种 D 证据。D 的完成行必须明确提供过一枚首 token。
- 同一阶段的身份和并发上限一致。跨阶段核对模型、词表、数据集、生成配置、精度、KV 格式和缓存模式。允许分别测不同阶段的设备，但此处没有检查物理互传能力。单独提供一侧也能查询，另一侧容量为空。
- 计划间隔相对 `1000/r` 的绝对容差为 0.001 ms，作用于计划时刻，实际发送可以排队。实际采集如果只保留整数毫秒，应改进采集精度或重新规定误差，不能把错误点删除。
- 结构不合法、重复来源、混合证据或将输入路径用作输出会以退出码 2 拒绝。输入合法但容量为空是查询结果，进程正常结束。无人发出、启动失败等情况需结合独立任务台账核对，工具无法发现整轮日志缺失。

## 4. 做一次反证

在导出的副本中把第一轮 `load.request_rate_rps` 从 6 改成 20，保留原计划和时间戳。重新查询会看到 `plan_gap_mismatch` 和速率偏差，原先 6 的合格点也会因只剩两轮退出候选。将同一记录再追加一份只改试验号，应被重复来源检查拒绝。

[联合达标图](assets/joint.png)使用 D 侧 2.5 的第三轮事件。[测点图](assets/sweep.png)逐点标出本次默认查询的状态。
