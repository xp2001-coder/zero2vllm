# 9.11 Quantized KV Cache Report

[正文](README.md) · [实验手册](lab.md) · [模型 Passport](../templates/model-passport.md)

每张卡、每套版本单独保存一份。当前 GPU 延迟、并发和模型质量均待实测。

## 1. 状态与读取契约

| 字段 | 需记录 |
| --- | --- |
| 平台版本 | 卡、驱动、镜像摘要、vLLM/Fork、PyTorch、CUDA 或 MACA、库版本 |
| 模型配置 | 模型与 tokenizer revision、各层 Attention 类型、$L,H_q,H_{\rm kv},D$、TP 与复制 |
| KV 格式 | K/V dtype、scale/zero-point、粒度与 dtype、舍入、RoPE 前后、页/轴/stride |
| 写读路径 | writer、prefill 与 decode 的 backend、实际输入和计算 dtype、分页 mask、split-KV |
| 运行设置 | 页长、预算、实际可分配 slot、prefix caching、chunk size、最大活跃序列、SLO |

## 2. 量与时延

| 分项 | 记录口径 |
| --- | --- |
| 容量 | 有效 KV payload、scale 字节、分配页、尾部空间、唯一页和已实测峰值 |
| Prefill | prompt 长度、TTFT、cache 写入、Q 与 Attention 的阶段 |
| Decode | 上下文长度、并发、TPOT / ITL、cache 读取与 Attention、DQ 是否融合 |
| 压力 | 固定 KV 池、峰值驻留、抢占/重算、完成率、吞吐、使用联合 TTFT/TPOT 门槛的 goodput |
| 传输 | 有效字节、线上字节、发送/接收布局、通道与转换位置、实际临界路径 |

## 3. 质量

| 检验 | 需保留 |
| --- | --- |
| Attention 正确性 | 与同一重建 KV 的稠密参考比较，覆盖尾页和因果截止 |
| 局部量化影响 | 只量化 K、只量化 V、K/V 同时量化的输出差。记固定 Q 和长度 |
| 检索诊断 | 固定 prompt token ID 与位置，记录浮点基线、候选配对、失败、首 token 与答案 |
| 模型质量 | teacher-forced NLL/PPL 或真实任务，分长度/证据位置报告。列计分范围和样本数 |

结论指明实验控制的是相同 KV 池、相同逻辑 slot，还是相同低负载。分别说明出现了何种延迟或容量变化，证据来自模型、设备或分析估计。
