# 9.7 真实产物的检查契约

[实验手册](../lab.md) · [公开产物的观测记录](../evidence/real-checkpoints.json)

两份契约用于 9.6 的本地 checkpoint 预检。它们核对发布配置中的 `quant_method` 和首层 `k_proj` 的关键张量。要检查实际数值和 kernel 需要后续的解包与执行实验。
