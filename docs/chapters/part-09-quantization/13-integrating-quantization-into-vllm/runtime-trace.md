# Runtime Trace · 量化层证据记录

[正文](README.md) · [CPU 实验](lab.md) · [实机流程](gpu-lab.md) · [模型 Passport](../templates/model-passport.md)

每张表填一张卡、一个环境、一个 checkpoint revision。从一个具体层开始，沿同一权重追到设备。保留失败记录及对应配置，便于重复验证。

## 环境和产物

| 字段 | 实验填写 |
| --- | --- |
| 设备卡型、数量、访问掩码 | |
| Driver、CUDA/MACA、PyTorch、vLLM 与插件版本 | |
| checkout commit 或容器 digest、扩展来源 | |
| 模型 ID、revision、config 和权重分片哈希 | |
| dtype、TP、enforce-eager、batch-invariant 与相关 env | |
| `--quantization`、`--linear-backend` 的原始请求及解析值 | |

## 同一层的配置、权重、分派与执行

| 阶段 | 要留的证据 | 实验填写 |
| --- | --- | --- |
| 配置 | 算法来源、磁盘 ABI、bits/group/zero-point、解析对象的完整类名 | |
| 建层 | 层 prefix、全局/局部 K/N、激活 dtype、候选与拒绝原因、参数槽 contract | |
| 加载 | 源分片、磁盘张量名、融合段、装载切片单位、实际 dtype 和 shape | |
| 预处理 | qweight/scale/qzeros 前后形状、stride、layout ID、顺序、padding、触发的 Repack op | |
| 前向 | 层方法、Kernel 类、Python op、设备事件与当时 M/K/N，注明数据采集方式 | |
| 正确性 | 输入、dequant 对照方式、分层误差、容差和超阈值位置 | |

CPU 样例可查看 [公开 trace](results/cpu-summary.json)。它有组、参数、偏移、位槽和输出证据，设备事件栏填“未执行”。在真机上，复用同一进程采集的消息可以用层名、rank、PID、时间戳和 NVTX range 对齐。

## 四级验收

| 层级 | 需要证明的问题 | 文件或运行编号 |
| --- | --- | --- |
| Layer | 固定输入的权重解码与 Linear 正确，能指认具体 operator 和设备 Kernel | |
| Model | 模型能正常构建与装载，目标层报告了实际的量化方法和后端 | |
| Offline | 固定 token 输入和采样策略能生成，保存 token IDs、复现命令和环境 | |
| Online | 固定请求可经服务入口返回，记录请求参数、HTTP 响应、worker 日志和请求 ID | |

如需比较未量化基线和量化版本，另记录启动、预热、prefill、decode 与在线时延。对应测试负载、内存、质量和吞吐需要走 [9.14 的验收](../14-from-kernel-gains-to-end-to-end-acceleration/README.md)。
