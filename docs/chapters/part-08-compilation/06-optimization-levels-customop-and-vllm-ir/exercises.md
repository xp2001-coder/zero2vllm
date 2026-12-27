# 8.6 练习 · 优化级别、CustomOp 与 vLLM IR

[正文](README.md) · [实验](lab.md)

### 1. forward_native 就是逐元素 Python 计算吗？

<details><summary>参考解答</summary>

在这个层的固定版本实现里，普通路径仍然可进入 IR 分派。真正的执行代码要沿 provider 和后续编译继续看。

</details>

### 2. 把 native 放到第一位，为什么没有跳过原因？

<details><summary>参考解答</summary>

第一个候选已经覆盖所有教学输入，搜索随即结束。后面的实现没有被评估。

</details>

### 3. 能把 O3 的行为写成跨版本承诺吗？

<details><summary>参考解答</summary>

不能。这里仅核实了固定版本预设。平台校验和显式配置还会影响有效值。

</details>

### 4. 为什么 provider 名相同也要看真实 kernel？

<details><summary>参考解答</summary>

实现体本身可能按形状再选分支，后续编译还可能分解或融合。最终执行要由轨迹核实。

</details>
