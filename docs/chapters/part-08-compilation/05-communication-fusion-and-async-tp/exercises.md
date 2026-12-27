# 8.5 练习 · 通信融合与 Async TP

[正文](README.md) · [实验](lab.md)

### 1. 为何不能把两个 stream 的时间相加当墙钟？

<details><summary>参考解答</summary>

两者会重叠。本例串行和为 216，重叠 66，墙钟 150。多流情况下还要用区间并集去重。

</details>

### 2. 去掉全局屏障后是否还需要同步？

<details><summary>参考解答</summary>

需要。每个消费者仍要等对应块就绪；生产者复用同一地址时还要等旧读取结束。

</details>

### 3. 若每块通信 40、计算 50，为何重叠率不变？

<details><summary>参考解答</summary>

分块通信 160，总计算 200，流水结束 240，重叠 120。120/160 仍为 75%，但基线只有 200。

</details>

### 4. RMSNorm 能在部分和上随便提前吗？

<details><summary>参考解答</summary>

平方和含跨 rank 的交叉项，先对各自部分和归一化再相加通常不相等。融合必须保留依赖。

</details>
