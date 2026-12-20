# 4.2 练习 · MACA 路径与 C500 基线

[正文](README.md) · [实验](lab.md)

### 1. 把 CUDA 模板里的 backend 改成 maca，就能用于 C500 吗？

<details><summary>参考解答</summary>

不能。两个模板的 runtime 字段不同，配置检查会拒绝不属于该平台的字段。用 C500 模板记录实际镜像和三项配套版本。

</details>

### 2. 为什么不能在版本字段中直接保留 3.8.0.x？

<details><summary>参考解答</summary>

发行行允许一个范围，重现实验需要实际补丁号。未知补丁与旧算子库都进入核对分支。

</details>

### 3. 平台名正确，模型首次运行报某 dtype 不支持，先做什么？

<details><summary>参考解答</summary>

保留失败的输入形状、调用栈和实际加载的库版本。先在同一镜像复现最小算子，核对支持范围。改 dtype 另起一组实验。

</details>

### 4. 服务能响应，怎样证明它在这张卡上运行？

<details><summary>参考解答</summary>

将监听端口对应的进程、启动日志、设备可见性和管理工具中的进程记录关联。客户端 JSON 本身无法完成这一步。

</details>
