# 9.6 离线预检基线

[本节正文](../README.md) · [固定输入](../data/fixture.json) · [完整报告](summary.json)

```bash
python -m scripts.experiments.lesson0906
```

基线使用合成小样，共 3 个张量。报告列出 `config.json` 的声明、一个模型文件的头部和载荷尺寸，以及契约中 3 个张量角色的匹配结果。偏移量相对于 safetensors 的载荷起点。校验和覆盖固定输入、模型配置与文件头。模型权重的数值、量化误差、运行时加载及实际 kernel 仍需要分别验证。
