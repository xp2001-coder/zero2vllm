# 5.3 实验 · 将相同 ID 拆成八组身份对照

[正文](README.md) · [实现](../../../../zero2vllm/reference/prefix_identity.py) · [入口](../../../../scripts/experiments/lesson0503.py) · [测试](../../../../tests/reference/test_prefix_identity.py) · [默认报告](results/cpu-summary.json)

在仓库根目录运行，使用 Python 3.11+ 标准库。固定输入随代码提供，无需下载模型。

```bash
python -m scripts.experiments.lesson0503
python -m unittest tests.reference.test_prefix_identity -v
```

默认写入 `.local/runs/part-05-kv-cache/03/summary.json`。可用 `--output` 另存。

## 1. 看清两个比较层次

参考 ID 是 1 至 4、八个 0、5 至 8。图长 4，默认从位置 5 开始。`trace` 记录每块半开区间、附加字段、教学摘要和组号。salt 和路径均是虚构占位符。不要用此示例输出真实用户字段。

| cases | 默认 shared_tokens | 判据 |
| --- | --- | --- |
| repeat | 16 | 所有键一致 |
| first_id / last_id | 0 / 12 | 从所在块起分开 |
| media_id / media_shift | 4 / 4 | 图片标识或相对起点变化 |
| adapter_path / domain | 0 / 0 | 首块已经不同 |
| group | 0 | same_digest 全真，keys_equal 全假 |

`shared_tokens` 在首个不等键处停止，不计入容量和末 token 约束。若只比较首尾摘要，无法定位失配发生在哪一块。

## 2. 将左边界移到页首

```bash
python -m scripts.experiments.lesson0503 --offset 8 --output .local/53-edge.json
python -m scripts.experiments.lesson0503 --offset 12 --output .local/53-last.json
python -m scripts.experiments.lesson0503 --block 6 --output .local/53-partial.json
```

第一份 `media_id` 可共享 8，检查第二块 `extra` 没有媒体项。第二份把图放在最后四个位置，改变媒体可共享 12，移动实验必须向左移到 11，可共享 8。后两种移动是键字段的独立扰动，不模拟处理器生成合法图片输入。

第三份只建立两个完整块，末 ID 位于未入索引的尾部，因此 `last_id` 两个摘要相同，仍只覆盖 12 个位置。`--block` 范围为 1 到 16，`--offset` 范围为 0 到 12，越界返回 2。

## 3. 验收

提交八组数组、首个不同的块号和对齐解释。课堂用 JSON 紧凑编码和固定示例初值，不应把其摘要与引擎逐字比对。实机分别在 A100、C500 核对同域热请求和跨域负对照，记录处理器产出的占位区间、适配器版本、可见命中及相同输入下的冷路径输出。该组合仍待实测。
