# 8.2 练习 · CUDA Graph 执行模式

[正文](README.md) · [实验](lab.md)

### 1. NONE 和强制 eager 为什么要分两组？

<details><summary>参考解答</summary>

禁用 CUDA Graph 后仍可能使用编译结果。把两个开关同时改掉就分不开哪一步贡献了变化。

</details>

### 2. 四个 token 怎么会有四个请求，也可能只有两个？

<details><summary>参考解答</summary>

每个请求本轮贡献的查询长度可变。四个单步 decode 和 1+3 的混合批合计相同。

</details>

### 3. 输入缓冲区四槽都清零能否免去 mask？

<details><summary>参考解答</summary>

不能。示例中填充仍输出 1，Attention 的无效零分数也可能改变 softmax 分母。需要正确的长度约束或掩码。

</details>

### 4. 把上限扩到 16 后，混合策略额外付出多少输入空间？

<details><summary>参考解答</summary>

多一个容量 16 的分段键，示例增加 64 字节。真实峰值还涉及其他分配。

</details>
