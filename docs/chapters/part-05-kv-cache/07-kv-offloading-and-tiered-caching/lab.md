# 5.7 实验 · 找到远端读取值得发生的条件

[正文](README.md) · [实现](../../../../zero2vllm/reference/offload_prefix_cost.py) · [入口](../../../../scripts/experiments/lesson0507.py) · [测试](../../../../tests/reference/test_offload_prefix_cost.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0507
python -m unittest tests.reference.test_offload_prefix_cost -v
```

默认写入 `.local/runs/part-05-kv-cache/07/summary.json`。可用 `--output` 另存。

## 1. 反算默认结果

`objects` 给出合成清单，`lookup` 盘点全部对象。先将字节数除以 1048576，检查需求 17 MiB、找到 12 MiB。`plans` 三项 cold、local、tiered 分别允许冷算、只读主机、主机加远端。`network_bytes` 依次为 0、0、8 MiB，`h2d_bytes` 为 0、3、11 MiB。

默认 `total_us` 为 4250、3837.5、6637.5。检查 `choice=local`，`fits=true`。此选择只在给定三条策略中比较，不是自动配置建议。没有发起任何真实 I/O。

## 2. 改链路、重叠和容量

```bash
python -m scripts.experiments.lesson0507 --remote-rate 6 --output .local/57-near.json
python -m scripts.experiments.lesson0507 --remote-rate 7 --output .local/57-cross.json
python -m scripts.experiments.lesson0507 --hide-us 4000 --output .local/57-overlap.json
python -m scripts.experiments.lesson0507 --gpu-mib 16 --output .local/57-bounded.json
```

第一份两级方案约 3970.8333 微秒，仍选本机；第二份约 3780.3571 微秒，改选两级。第三份从两级总传输 5137.5 微秒中扣掉 4000，暴露 1137.5，再加 1500 的后缀。重叠不会改变字节数。此处只比较扣掉共同独立工作后的增量时间。

第四份 `fits=false`，`choice=null`。各路径仍列出假设能执行时的成本，不能当作可运行结果。速率为 1 到 100000 的整数，隐藏时间非负，显存预算为正整数，否则退出 2。

## 3. 实机验收单

交付三类命中分母、链路字节、转折点和不足预算的负例。补实测时固定版本、模型、TP、连接器、块粒度和请求轨迹。区分预先写入与读取窗口，采集 D2H、远端读写、H2D 实际字节，记录页分配峰值、主机锁页内存、传输完成事件和重算回退。A100、C500 及跨节点环境分别验证后端可用性和时延，当前均未测。
