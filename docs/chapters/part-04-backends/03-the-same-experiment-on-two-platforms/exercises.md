# 4.3 练习 · 两个平台上的同一个实验

[正文](README.md) · [实验](lab.md)

### 1. 参考端与候选端互换，误差结论一定不变吗？

<details><summary>参考解答</summary>

不一定。绝对误差不变，带相对项的容限基于参考端。报告需注明基准方向。

</details>

### 2. 一端 3 条成功、1 条超时，另一端 4 条成功。把慢样本剔除再比可以吗？

<details><summary>参考解答</summary>

会引入选择偏差。保留失败与全窗口，单列成功率，排查后重新做同条件对照。

</details>

### 3. 首位领先 0.03，每个候选绝对扰动不超过 0.01，还能换位吗？

<details><summary>参考解答</summary>

不能。最坏情况下差距仍有 0.01。若只知道平均误差，推导就不成立。

</details>

### 4. 同样叫 Qwen3-0.6B，挂载路径不一样，如何处理？

<details><summary>参考解答</summary>

检查 revision、权重分片和 tokenizer 的实际摘要，路径可不同。若同名目录下文件有改动，即使脚本判 aligned_records 也不能通过人工审核。

</details>
