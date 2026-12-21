# 5.4 实验 · 从引用计数还原一次抢占

[正文](README.md) · [实现](../../../../zero2vllm/reference/cache_lifecycle.py) · [入口](../../../../scripts/experiments/lesson0504.py) · [测试](../../../../tests/reference/test_cache_lifecycle.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0504
python -m unittest tests.reference.test_cache_lifecycle -v
```

默认写入 `.local/runs/part-05-kv-cache/04/summary.json`。可用 `--output` 另存。

## 1. 按顺序检查事件

`events` 是教学池每次动作后的完整快照。`refs` 中值为零的键仍可被查到，`idle` 从左向右选牺牲块。逐行验证零引用键集合恰好等于 idle，队列里没有重复项，键数不超过容量。

默认 11 行。下标 2 是失败的 reset，3 是 C 被阻挡，两行都与上一行持有关系相同。4 是抢占 B，5 的 `evicted` 只有 XB。8 是恢复 B，`hits` 为 X，`recompute` 为 XB。10 的成功 reset 清空索引。这里的动作名不是实际事件协议。

## 2. 分别放宽容量和到达间隔

```bash
python -m scripts.experiments.lesson0504 --capacity 4 --output .local/54-space.json
python -m scripts.experiments.lesson0504 --gap 2 --output .local/54-slow.json
python -m scripts.experiments.lesson0504 --gap 0 --output .local/54-burst.json
```

容量 4 时 C 可以直接进入，没有 blocked/preempt，B 无须重复入场。路由曲线不变，因为它是独立的小实验。容量小于 3 无法建立指定初始状态，间隔为负也无意义，两种输入都退出 2。

`routing` 下每行用 `finish - arrival - wait` 复核服务成本。默认 affinity 的等待序列是 0、1、2、3、4、5，earliest 是 0、1、2、3、0、3。慢到达时两者总等待均为 0。同时到达时 earliest 第三次选冷端，最后一次两个候选完成时刻相同，选副本 0，合计 5 次到达时命中。

## 3. 交付

提交容量 3 和 4 的事件差异表，画出默认两条副本时间线。若累计等待与整批耗时不同，检查是否把多个请求并行等待的区间相加。实机还需区分网关等待、引擎等待与 GPU 执行，保留重置结果和事件丢失窗口，A100、C500 均待测。
