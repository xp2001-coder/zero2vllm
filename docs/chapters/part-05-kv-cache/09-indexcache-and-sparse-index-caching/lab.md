# 5.9 实验 · 替换刷新层，观察局部误差

[正文](README.md) · [实现](../../../../zero2vllm/reference/sparse_index_reuse.py) · [入口](../../../../scripts/experiments/lesson0509.py) · [测试](../../../../tests/reference/test_sparse_index_reuse.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0509
python -m unittest tests.reference.test_sparse_index_reuse -v
```

默认写入 `.local/runs/part-05-kv-cache/09/summary.json`。可用 `--output` 另存。

## 1. 核对三个对照

`baseline` 每层重选，`candidate` 默认频率 3，`stress` 用频率 8，在八层中只有开头两层重新选择。`rows` 中的 fresh 是用课堂已知排序额外算出的参照，线上跳过选择时未必能拿到它。`source` 是实际生产层，`selected` 是复用位置。`common` 按集合计数。

检查默认候选只有第 3、6 层的 `abs_error` 非零。8 层共选择 16 个位置，14 个与参照重合。`index_bits=64` 仅表示一行两个 int32 编号。`cost` 是合成工作量。记录 64、44、34 和对应误差，不要写成毫秒。

## 2. 切换四个控制条件

```bash
python -m scripts.experiments.lesson0509 --frequency 1 --output .local/59-fresh.json
python -m scripts.experiments.lesson0509 --frequency 2 --output .local/59-period.json
python -m scripts.experiments.lesson0509 --frequency 2 --pattern FSSFSSFS --output .local/59-custom.json
python -m scripts.experiments.lesson0509 --k 6 --output .local/59-all.json
```

第一份候选与参照逐项相同。第二份模式为 FFSFSFSF。第三份显式模式覆盖频率，刷新层为 0、3、6。第四份每层选齐六个位置，次序可能改变，集合和输出完全一致。

再使用同样四次新选的模式比较刷新位置。

```bash
python -m scripts.experiments.lesson0509 --pattern FSSFFSFS --output .local/59-shift.json
```

刷新层为 0、3、4、6，总成本仍为 44。第 3、6 层回到参照值，但第 7 层改为使用第 6 层的选择。先读该行 `common` 与 `abs_error`，再看全局平均。注意第 7 层并未刷新。

## 3. 交付

提交一个八行来源表、两组同成本模式、首个偏差层的手算和误差最大的层。频率必须为正，k 为 1 到 6，显式模式为首字母 F 的八位大写 F/S 字符串，非法参数退出 2。这些长度约束对应本实验。

专项实测须先确认架构和后端支持。在同一固定输入下核对实际执行层、有效 k、请求行映射和内核计时，再对独立长文检索、推理和短文回归集采集质量指标。A100、C500 的适用性与实测结论仍待验证。
