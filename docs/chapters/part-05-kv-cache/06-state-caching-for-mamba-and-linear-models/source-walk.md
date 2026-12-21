# 5.6 源码导读 · 区分卷积、主状态和验证记录

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 从状态元组开始

[Mamba1](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/mamba_mixer.py#L278-L293) 读取卷积状态并决定是否交换维度，再取另一个主状态。沿[卷积和状态更新](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/mamba_mixer.py#L326-L402) 查看两份状态的索引如何传递。再对比 [Mamba2 的维度设置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/mamba_mixer2.py#L323-L368) 与 [ReplaySSM 附加记录](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/mamba_mixer2.py#L534-L555)，开启相关路径后状态元组加入 x、dt、B 的环形记录。

在 [Qwen GDN](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1819-L1902) 中也可以找到卷积和递推两份内容。跟到[推测与非推测分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1969-L2073)，观察初始状态、索引和原地更新。共用缓存接口并不要求三种层采用同一种递推公式。

## 2. 跟踪 Mamba2 的解码写回

[CacheConfig](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/cache.py#L314-L340) 解释 align、缓冲长度和写回条件。到[卷积步骤](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/mamba_mixer2.py#L920-L937) 核对物理状态块数量与验证窗口长度，再读[内核分发](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/mamba_mixer2.py#L967-L1062)。对照两条分支传入的起点、接受数量和临时区。不要用物理块数推断本轮只处理一个输入。

## 3. 哪条路径按接受数提交

[配置校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L3596-L3648) 先判断启用开关、架构和推测数，再检查 KDA 路径的随机舍入、流水线并行和后端约束。接着看 [Kimi K3 RecoverSSM 提交公式](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/recoverssm/cutedsl/commit.py#L3-L20) 和[参数布局](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/recoverssm/cutedsl/commit.py#L82-L149)。核对起始状态、校正项、归一化键和累计衰减怎样只覆盖已接受部分。跨对齐边界还会保存中间状态。

课堂的 `restore` 从较早完整快照逐步执行。它没有复刻内核的并行折叠和精度控制，适合作为“只提交被接受部分”的小型正确性参照。
