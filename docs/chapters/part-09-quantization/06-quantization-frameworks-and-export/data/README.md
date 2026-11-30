# 9.6 导出预检输入

[本节正文](../README.md) · [预检结果](../results/README.md)

[`fixture.json`](fixture.json) 明确列出示例配置、三份张量的形状与逐字节输入，以及单独的核对约定。运行 9.6 脚本会在自己的临时目录生成 safetensors 文件，按同样的路径读取文件头。所有数据均为合成示例，`teaching-packed-int4-v1` 是这一课的自定义标识。

拿实际导出的模型做检查时，可以用不同的 `--contract` JSON。结构沿用此文件中的 `contract` 对象。记录发布时要保留所用 recipe 或命令及生产工具版本来支撑 `provenance`。预检器会原样报告这些声明。它会核对 `quantization` 中明确指定的配置字段，以及 `roles` 给定的张量名称、形状和 dtype。

`config_key` 指定查哪一个顶层配置对象。只有一个对象时可以省略。若同时存在 `quantization_config` 和 `compression_config`，报告会分别列出两份声明。要比对方法或格式，此时必须显式指定配置入口。
