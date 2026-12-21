# 5.5 实验 · 把 188 字节的有效内容放进 336 字节的页池

[正文](README.md) · [实现](../../../../zero2vllm/reference/hybrid_pages.py) · [入口](../../../../scripts/experiments/lesson0505.py) · [测试](../../../../tests/reference/test_hybrid_pages.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0505
python -m unittest tests.reference.test_hybrid_pages -v
```

默认写入 `.local/runs/part-05-kv-cache/05/summary.json`。可用 `--output` 另存。

## 1. 对账

`length` 为已完成长度，`window` 包含下一位置，`block` 为每个注意力页的位置数。`groups` 给出逻辑范围、页号或检查点、物理编号和三类字节。逐行断言 `live + slack + padding == allocated`。默认物理编号无交集，`alias` 只指向 Full，不产生新页。

`recovery` 是独立的历史索引，`joint.steps` 应依次记录 ssm 将 12 降到 8、swa 将 8 降到 4。对三个集合手工求交，再取不超过上限的最大值。切换下列参数不会修改这份历史。

## 2. 单变量改变页边界

```bash
python -m scripts.experiments.lesson0505 --length 16 --output .local/55-aligned.json
python -m scripts.experiments.lesson0505 --window 1 --output .local/55-current.json
python -m scripts.experiments.lesson0505 --block 8 --output .local/55-wide.json
```

第一份 SWA 仅保留逻辑页 3，总分配为 6×48=288 字节，长度增加却少用一页。第二份 SWA 历史区间为空，总分配 5×48=240 字节，仍须计算当前查询。第三份统一页增至 96，Full 两页、SWA 一页、SSM 一页，总分配 384。先检查页大小，再比页数。

允许长度 1 到 2048，块和窗口必须为正，否则返回 2。若 SWA 比预期多一页，检查末端是否半开，以及窗口左端是否落在页中间。

## 3. 交付

画出默认与长度 16 时的两张分配图，注明共享层、状态边界、有效区间与空隙。另写出一次共同命中的回退过程。实际混合模型待在 A100、C500 各自记录模型结构、组规格、页大小、逻辑表项、保留策略及峰值显存，不能外推课堂的统一页算法。
