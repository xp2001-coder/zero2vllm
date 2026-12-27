# 8.6 实验 · 沿 RMSNorm 追踪三次实现选择

[正文](README.md) · [代码](../../../../zero2vllm/reference/ir_dispatch.py) · [实验入口](../../../../scripts/experiments/lesson0806.py) · [测试](../../../../tests/reference/test_ir_dispatch.py) · [参考结果](results/cpu-summary.json)

```bash
python -m scripts.experiments.lesson0806
python -m scripts.experiments.lesson0806 --level 2 --override NONE --output .local/explicit.json
python -m scripts.experiments.lesson0806 --native-first --output .local/native.json
python -m scripts.experiments.lesson0806 --width 7 --output .local/seven.json
python -m unittest tests.reference.test_ir_dispatch -v
```

在 `.local/runs/part-08-compilation/06-optimization-levels-customop-and-vllm-ir/summary.json` 找 `nodes`。默认选择依次为 `demo4, native, native`，跳过原因分别是空、`unaligned_width` 和 `stride`。输出最大绝对误差应为 0。输入是小整数，本例平方和可精确表示，不能据此保证 FP16 归约顺序变化也逐位一致。

显式设置 NONE 后，检查 `graph_default` 与 `before_platform_checks` 的差别。换成通用实现优先，预测 `skipped` 还会不会出现。把基础宽度改为 7 后，第二个节点的宽度为 8，应成为唯一命中向量候选的节点。

## 复查真实路径

选定一个无残差和一个带残差的调用。锁定模型、运行版本与输入，先看 `VllmConfig` 实际输出。按源码导读查执行器和 pass，保留第一次编译的实现选择日志与稳态轨迹。查不到 IR 节点时依次排除未编译、未包装、被融合和日志级别不足。不能用 `demo4` 代替真实 provider 名。

验收表每行对应一个调用点，至少包含模型层名、形状、stride、优先级、跳过原因、最终实现、输出误差与证据位置。再列一个未覆盖场景，例如不同卡型、混合 dtype 或残差别名。
