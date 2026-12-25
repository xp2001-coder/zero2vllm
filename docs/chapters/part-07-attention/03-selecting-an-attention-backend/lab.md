# 7.3 实验 · 构造能力矩阵并追踪自动选择与显式拒绝

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/attention_capabilities.py) · [命令入口](../../../../scripts/experiments/lesson0703.py) · [单元测试](../../../../tests/reference/test_attention_capabilities.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，默认路径只用 Python 3.11+ 标准库。

```bash
python -m scripts.experiments.lesson0703
python -m unittest tests.reference.test_attention_capabilities -v
```

默认写入 `.local/runs/part-07-attention/03-selecting-an-attention-backend/summary.json`。用 `--output` 指定单独文件，保留各组结果。非法输入如 `--head 0` 应以退出码 2 结束。

## 1. 读懂一行

默认 `rows[0].rejected_by` 为空，`selected.name` 为 A，`graph_shape_ok` 为 false。第三行 `both` 为 true。脚本按算子条件筛选，图形状单列评估。若看到 `graph_shape_ok=true` 而 `both=false`，优先查算子条件。

## 2. 自动与显式各运行一次

```bash
python -m scripts.experiments.lesson0703 --block 32 --output .local/auto32.json
python -m scripts.experiments.lesson0703 --block 32 --force A --output .local/force32.json
python -m scripts.experiments.lesson0703 --head 192 --dtype fp32 --kv fp8 --block 32 --output .local/none.json
```

第一组自动选 B。第二组 `status=rejected`，A 的原因只有 `block`。第三组全被拒绝，A 一次列出四项失败。被评估的合法组合即使无解，也会正常写出 JSON；负长度、未知代号或拼错格式则是命令错误。

## 3. 控制总查询数

```bash
python -m scripts.experiments.lesson0703 --force B --lengths 2 2 --output .local/uniform.json
python -m scripts.experiments.lesson0703 --force B --lengths 1 3 --output .local/mixed.json
python -m scripts.experiments.lesson0703 --force C --lengths 1 3 --output .local/mixed-c.json
```

三组选择依次为 B、B、C，形状通过情况为真、假、真。`--lengths` 传本轮新增查询数，不含过去的 KV 长度。`--head`、`--block` 接受任意正整数以便测试无解场景，枚举字段见正文表格。

## 4. 交付真实能力表时

每行绑定版本 SHA、平台、已加载扩展、层名与完整输入。给每个拒绝格写出失败函数或消息，合格格记录实际类、数值基准、图模式及捕获和重放证据。对同一配置先做纯解码，再做混合批。若使用外部 KV，补充布局和块表一致性检查。这里 A 到 D 的运行不能作为任何厂商的支持证明。
