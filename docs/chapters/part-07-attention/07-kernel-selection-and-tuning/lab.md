# 7.7 实验 · 复核量化布局、切分形状与调优成本

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/kernel_dispatch.py) · [命令入口](../../../../scripts/experiments/lesson0707.py) · [单元测试](../../../../tests/reference/test_kernel_dispatch.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，默认路径只用 Python 3.11+ 标准库。

```bash
python -m scripts.experiments.lesson0707
python -m unittest tests.reference.test_kernel_dispatch -v
```

默认写入 `.local/runs/part-07-attention/07-kernel-selection-and-tuning/summary.json`。用 `--output` 指定单独文件，保留各组结果。非法输入如 `--tokens 0` 应以退出码 2 结束。

## 1. 重建筛选顺序

默认 `shape_mkn` 为 [1,1024,384]。`trace` 只包含量化家族与偏好筛选后进入检查的类，`reasons` 为空才会出现在 `eligible`。`group=0` 在候选声明里表示接受两种合法组长，用户输入只接受 64 和 128。

```bash
python -m scripts.experiments.lesson0707 --tp 4 --output .local/tp4.json
python -m scripts.experiments.lesson0707 --tp 4 --arch 80 --group 64 --output .local/three.json
python -m scripts.experiments.lesson0707 --width 400 --tp 4 --output .local/no-fit.json
```

第一组本地 N 为 96，wide 因 `local_n` 淘汰。第二组同时出现 `arch`、`local_n`、`group`。第三组本地 N 为 100，无候选，`schedule=null`。`--width` 与 `--tp` 必须为正且全局宽度可以均分，架构只取 80、90、100。

## 2. 两种容易混淆的回退

```bash
python -m scripts.experiments.lesson0707 --prefer wide --quant fp8 --output .local/no-family.json
python -m scripts.experiments.lesson0707 --prefer wide --quant int4 --tp 4 --output .local/no-shape.json
```

第一组偏好不在 fp8 家族，`preference_absent=true`，恢复该家族自动列表，默认 block。第二组偏好在 int4 家族，过滤后只剩 wide，形状不合时无解。与参数错误区分，合法无解仍会输出解释记录。

## 3. 找到首次严格获益的一次调用

```bash
python -m scripts.experiments.lesson0707 --calls 101 --output .local/profit.json
python -m scripts.experiments.lesson0707 --tokens 9 --calls 1000 --output .local/large.json
python -m scripts.experiments.lesson0707 --setup 0 --calls 1 --output .local/warm.json
```

`--tokens` 是 M，`--calls` 是同形状调用次数，两者均为正整数。`--setup` 是调优方案额外一次性微秒数，允许为零。第一组比较 1212 与 1208。第二组首选已最快，不存在严格获益次数。第三组假设无需额外成本，第一次就节省 4。只有一个合法项时实验关闭搜索成本。

## 4. 交付与上机

提交各组本地形状、筛选表、成本等式与结论。所有 `us` 字段均为假设值。上机另存构建版本、设备、量化布局、实际类、首次与热缓存多轮样本，先通过固定输入的误差检查再代入实测差值。接近临界点时，若样本波动高于节省量，应记录结果不确定。
