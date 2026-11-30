# 9.6 公开产物与生产证据

[实验手册](../lab.md) · [生产路线](../producer-runs.md)

这里保存可审阅的记录。模型文件留在原发布仓库，课程中只保留配置摘要、观察到的头字段及实际运行范围。

| 记录 | 已核对的内容 | 仍需要的证据 |
| --- | --- | --- |
| [LLM Compressor CPU 实际导出](llmcompressor-cpu.json) | 单层合成 Llama 的 W8A8 `datafree` 导出。保存前后的文件大小、配置、目标层和输出头张量均已核对 | 真实模型校准、数值质量与目标设备运行 |
| [RedHat Qwen3-8B](redhat-qwen3-8b.json) | 固定 revision 的模型卡、配置、recipe、索引。按 HTTP Range 读取第一个分片的 8 B 长度与完整头部，检查 q_proj 的四个张量 | 该模型的本地完整生产、解包数值与目标设备运行 |
| [LightCompress 与 LightLLM](lightcompress-lightllm.json) | 官方关联的历史 `save_lightllm` 产物。按 HTTP Range 读取第一个分片的 64 KiB 前缀，解析其中的头部。另外执行了固定版本的上游 `update_vllm_quant_config` 纯配置函数 | LightCompress 完整 CUDA `save_vllm` 导出和该产物的目标设备运行 |

对于远端 safetensors，先检查服务器返回 HTTP 206 与匹配的 `Content-Range`，再按限制长度读取。首 8 字节为头部长度，数据项的 offset 相对于 payload 起始处。只检查了表中指定分片，结论范围为记录的配置字段和所列张量头部。 [Safetensors 元数据读取规范](https://huggingface.co/docs/safetensors/metadata_parsing)
