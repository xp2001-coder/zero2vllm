# 8.7 实验 · 找出只有连续请求才会出现的视觉错误

[正文](README.md) · [代码](../../../../zero2vllm/reference/vision_replay.py) · [实验入口](../../../../scripts/experiments/lesson0807.py) · [测试](../../../../tests/reference/test_vision_replay.py) · [参考结果](results/cpu-summary.json)

```bash
python -m scripts.experiments.lesson0807
python -m scripts.experiments.lesson0807 --fault none --output .local/vision-fixed.json
python -m scripts.experiments.lesson0807 --budgets 3,4,8 --output .local/vision-separate.json
python -m scripts.experiments.lesson0807 --items 1 --output .local/vision-one.json
python -m unittest tests.reference.test_vision_replay -v
```

先读 `.local/runs/part-08-compilation/07-multimodal-graphs-and-compilation-debugging/summary.json`。默认 `shortest_failing_indices=[0,2]`，复现第二行的 `tail=[2]`、`output=5`、`reference=3`。默认命令成功退出，表示完成了故障复现。要判断结果正确，必须查看 `match`。

第二组只改规约范围，尾槽仍有 2，但所有结果正确。第三组增加容量 3 后，原两批不再共享桶，当前输入不触发故障。第四组把媒体数量压到 1，先前负责污染的双图批次回退。后两组都没有修复错误规约。把 `--budgets 8,4` 传入应被拒绝。

## 真实模型的最小复现清单

- 固定环境、模型和处理器版本，保存可公开的最小媒体或构造脚本，记录处理后的像素尺寸、网格、帧数、各项 token 和文本占位。
- 按顺序保存前序批和失败批，逐层对齐预处理输出、编码器特征、合并结果、输入 ID 与首个不同的生成位置。浮点张量先约定容限。
- 分别记录请求的设置、实际命中的模式和桶、回退原因、缓冲区有效范围及同步事件。每次只改一项，保持相同的复现顺序。
- 回归要同时跑单批、污染序列、修复后的同桶路径和超限回退。若某版本不支持某组合，附原始配置诊断，性能栏留空。

作业提交两份 JSON 与一张有顺序的时间线。证明修复保留了原本触发错误的执行路线。
