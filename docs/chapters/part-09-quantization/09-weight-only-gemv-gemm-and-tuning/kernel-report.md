# 9.9 W4A16 Kernel 调优报告

[正文](README.md) · [实验手册](lab.md) · [量化模型 Passport](../templates/model-passport.md)

每个平台独立保存一份报告。第一次运行填「基线」。后续每轮从原有基线改一个因素，保留失败项和下一步假设。当前仓库的 GPU 结果状态为待实测。

## 1. 环境与数值契约

| 字段 | 记录内容 |
| --- | --- |
| 设备 | 卡名、显存、功耗策略、是否有竞争任务 |
| 软件 | 镜像和版本，CUDA 驱动或 MACA、PyTorch、Triton 或 mcoplib、实际 vLLM/Fork |
| 数据 | 权重来源与 digest、seed、M/K/N、group size、输入 dtype |
| 格式 | 存储位宽、pack axis、scale、zero-point、尾部、重排和执行布局 |
| 运算 | 解包位置、DQ 操作数、乘法/累加 dtype、输出 dtype、路径与 kernel 名 |
| 计时 | 暖机次数、样本数、计时边界、缓存冷热、profile replay 选项 |
| 启动 | 权重加载、repack、JIT、workspace、是否复用中间权重 |

## 2. 三基线与正确性

固定同一批 X 和原始 W。从同一份 W 生成量化码，B 和 C 共享 code、scale、zero-point 与 group。

| 对照 | 记录内容 | 通过条件 |
| --- | --- | --- |
| B 对 A | 量化差的 max abs、RMSE、相对 L2 或任务指标 | 按任务误差预算预先指定 |
| C 对 B | 实现差的 max abs、RMSE、相对 L2 | 指定绝对和相对容差，首次按实验手册的阈值 |
| 边界输入 | 非对齐 M/K/N、尾组、zero-point、全零组或 one-hot | 每类有可复算样例 |
| 支持状态 | `passed / failed / unsupported / not_run` | 保留实际报错、来源和运行路径 |

## 3. 小 M 与大 M 分开记录

| M | K | N | G | 路线/实际 kernel | Median (ms) | 采样方式 | DRAM/L2 字节 | 显存/暂存 | 正确性 |
| ---: | ---: | ---: | ---: | --- | ---: | --- | --- | --- | --- |
| 待填 | | | | | | | | | |

对 B 单独记 DQ、GEMM 和整条路径，注明 timing 是一路端到端还是两次独立测量。若另加常驻 DQ 路线，记录用多大的 A16 权重换来了多少时延变化。加载时 repack 与 per-forward 权重解包分别记录。

## 4. 调优消融

| 单一变化 | 假设 | 数值复查 | profiler 证据 | 时延与开销变化 | 是否保留 |
| --- | --- | --- | --- | --- | --- |
| 例如 tile N 从 32 到 64 | 每个 CTA 复用更多数据或减少 CTA 数 | 固定输入逐项过同一门槛 | 检查 DRAM、L2、寄存器和实际 occupancy | 以真实报告填写 | 待验证 |

结论按实际 shape、设备及后端写，标明取到的 M 范围和计时方式。服务 TTFT 和 TPOT 需另做端到端实验。
