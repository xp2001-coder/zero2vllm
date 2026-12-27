# 8.1 练习 · torch.compile 集成

[正文](README.md) · [实验](lab.md)

### 1. 输入长度始终相同，还会重新捕获吗？

<details><summary>参考解答</summary>

可能。dtype、stride、Python 常量、对象状态等都可能成为适用条件。用日志找失效的具体 guard。

</details>

### 2. 五次调用都经过边界，为什么只新建四份图？

<details><summary>参考解答</summary>

区间内外各有一个版本，每个版本分两段。后续复用避免重新建图，不能消除分段执行。

</details>

### 3. fullgraph=True 成功就能使用完整 CUDA Graph 吗？

<details><summary>参考解答</summary>

不能据此判断。前者检查 Dynamo 追踪，后者还要满足设备工作、地址和运行时元数据等约束。

</details>

### 4. 动态组第一次比静态组慢就应该关闭动态吗？

<details><summary>参考解答</summary>

先把启动成本摊到实际请求分布，再检查稳定态性能与新长度出现频率。一次首次调用包含多种开销。

</details>
