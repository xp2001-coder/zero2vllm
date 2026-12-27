# 8.4 练习 · 计算融合 Pass

[正文](README.md) · [实验](lab.md)

### 1. 全零行为什么也要比较 scale？

<details><summary>参考解答</summary>

若两边都编码为零，任何有限 scale 反量化都得到零。但下游仍可能读取该元数据，约定不一致会被误差检查漏掉。

</details>

### 2. 升高 epsilon，为什么 q 没变？

<details><summary>参考解答</summary>

无权重、逐行同一归一化因子且未额外舍入时，该因子在 u/s 中约掉，scale 与还原值仍会变。

</details>

### 3. 另一个消费者读浮点结果，还能省 48 字节吗？

<details><summary>参考解答</summary>

本例还得保留 24 字节的写出，只能省掉量化侧一次读取。

</details>

### 4. pass 命中两处可以直接报告少两个 kernel 吗？

<details><summary>参考解答</summary>

不能。图替换和设备执行之间还有 lowering、编译器及库调用。按相同形状核对实际轨迹。

</details>
