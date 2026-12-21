# 5.1 实验 · 从块表写入，再按逻辑位置读回

[正文](README.md) · [实现](../../../../zero2vllm/reference/paged_layout.py) · [入口](../../../../scripts/experiments/lesson0501.py) · [测试](../../../../tests/reference/test_paged_layout.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0501
python -m unittest tests.reference.test_paged_layout -v
```

默认写入 `.local/runs/part-05-kv-cache/01/summary.json`。可用 `--output` 另存。

## 1. 分开读两组几何参数

`mapping` 固定 P=4，存储只有 1280 字节，用来验证地址。`capacity` 用 128 KiB/token 做预算，`--block` 只改变容量表的起始页大小，后两行按两倍、四倍扫描。`--lengths` 是同一时刻驻留的请求长度，使用英文逗号分隔。

先看默认的 `mapping.logical/page/offset/slot` 是否依次为 1、2、2、10。`layouts` 每行给出五轴字节步长。逐位置写入 `1 + 2*t + h`，只在 C=0 设置标记。回读头 1 应得到 2、4、…、24。六行 `matches` 都要成立，探针地址则依次为 816、808、1040、368、360、368。最后两个相同值不证明两种布局相同。

## 2. 构造最坏碎片和零碎片

```bash
python -m scripts.experiments.lesson0501 --block 8 --lengths 1,9,17,25 --output .local/51-tails.json
python -m scripts.experiments.lesson0501 --block 8 --lengths 8,16,24,32 --output .local/51-aligned.json
```

只比较每份报告第一行。两组页数同为 1、2、3、4，第一组空出 28 个位置（3.5 MiB），第二组没有空槽。把 `tails` 求和，检查它加上所有输入长度是否等于 `slots`。第二组换成 16 个位置一页也会出现尾部浪费。

## 3. 验证可写性

调用 `audit_layout("LBHNC", [3,3], 6)`。逻辑两页写到了同一个物理页，后四个位置覆盖前四个，`matches` 变为假。这是刻意注入的别名故障。多人引用只读前缀时应禁止这种写入。单测还穷举全部坐标，确保每个布局恰好覆盖 1280 个不同地址。

长度含零、页大小为零或无效列表会退出 2。若用自己的长度组合，先检查容量表与固定地址实验是否读混，再检查字节与 KiB 的换算。

## 4. 交付

提交两份报告、一行地址展开和一张浪费表。设备验证时分别在 A100、C500 保存版本、后端、真实 shape/stride、有效序列长度、KV 预算及首个不一致的逻辑坐标，另测窗口内的读写耗时。这里没有运行 GPU 内核。
