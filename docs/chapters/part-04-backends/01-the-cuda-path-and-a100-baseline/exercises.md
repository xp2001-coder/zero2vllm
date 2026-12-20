# 4.1 练习 · CUDA 路径与 A100 基线

[正文](README.md) · [实验](lab.md)

### 1. 80 GB 卡跑不出 40 GB 卡两倍吞吐，证据矛盾吗？

<details><summary>参考解答</summary>

容量增加首先放宽驻留限制。短输入、并发 1 的生成未必受缓存容量限制。先看两边实际块占用、排队和单步耗时。

</details>

### 2. 并发为 2，两请求历时 20 和 24 ms，同时开始，共完成六个 ID，忽略调度开销，分母取多少？

<details><summary>参考解答</summary>

窗口是 24 ms，速率为 250 token/s。把两行耗时相加忽略了重叠。

</details>

### 3. 能把 3 个 ID 分两次交付的间隔除以 2 当成逐 token 的实测延迟吗？

<details><summary>参考解答</summary>

可以报告明确定义的摊销间隔，但后两枚 ID 的独立生成时刻不可辨认。保留原始交付列表，不给两个 token 编造时间。

</details>

### 4. 为什么还要查 MIG？

<details><summary>参考解答</summary>

逻辑设备数为 1 只说明进程能看见一个设备。检查宿主设备清单和分区状态，分区结果另建实验。

</details>
