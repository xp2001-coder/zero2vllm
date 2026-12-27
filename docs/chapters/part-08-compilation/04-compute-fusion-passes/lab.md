# 8.4 实验 · 逐项核对 RMSNorm 和量化融合

[正文](README.md) · [代码](../../../../zero2vllm/reference/norm_fusion.py) · [实验入口](../../../../scripts/experiments/lesson0804.py) · [测试](../../../../tests/reference/test_norm_fusion.py) · [参考结果](results/cpu-summary.json)

```bash
python -m scripts.experiments.lesson0804
python -m scripts.experiments.lesson0804 --keep --output .local/norm-keep.json
python -m scripts.experiments.lesson0804 --fault tensor --output .local/norm-axis.json
python -m scripts.experiments.lesson0804 --fault truncate --output .local/norm-round.json
python -m scripts.experiments.lesson0804 --eps 0.001 --output .local/norm-eps.json
python -m unittest tests.reference.test_norm_fusion -v
```

打开 `.local/runs/part-08-compilation/04-compute-fusion-passes/summary.json`，先遮住 `candidate`，手算第二行的编码，再核对 `split.scale[1]` 约为 0.012555，最大反量化误差约 0.004185，落在半个量化步长内。

- 加 `--keep` 后，逻辑节省从 48 降为 24 字节，数值仍应一致。
- 加 `--fault tensor` 后，先查零行的 scale，再查第三行编码。零行的反量化值仍是零，单查误差无法发现它的 scale 已变。
- 加 `--fault truncate` 后，两边 scale 相同，负数向零截断会让第二行首项从 -85 变成 -84。
- 改 epsilon 后对照第三行的 scale 和 q。检查 `eligible` 只比较本次配置内的两个实现，无法代替与旧模型的跨版本比较。

## 真实 pass 验收

选择实际部署中能命中模式的表示与输入尺寸。固定版本、模型、输入、编译范围和图策略，分别启用和禁用目标 pass。保留生效配置、匹配计数、优化前后子图。冷启动与稳态分开。逐个形状采集 kernel 数、耗时和误差，至少包括对齐尺寸、尾部、旁路消费者。将结果填进下表。没有设备记录时保留空项。

| 输入形状与 dtype | pass 命中 | 基线/候选 kernel 数 | scale、q 与旁路误差 | 稳态时间 |
| --- | --- | --- | --- | --- |
| 待设备采集 | — | — | — | — |

若没有匹配，沿源码导读找第一个不满足的条件。不要通过手改计数来替代实际轨迹。
