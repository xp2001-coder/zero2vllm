# 7.2 实验 · 校验变长因果边界并区分包、后端与内核证据

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/flash_integration.py) · [命令入口](../../../../scripts/experiments/lesson0702.py) · [单元测试](../../../../tests/reference/test_flash_integration.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，默认路径只用 Python 3.11+ 标准库。

```bash
python -m scripts.experiments.lesson0702
python -m unittest tests.reference.test_flash_integration -v
```

默认写入 `.local/runs/part-07-attention/02-flashattention-versions-and-integration/summary.json`。用 `--output` 指定单独文件，保留各组结果。非法输入如 `--query 0` 应以退出码 2 结束。

## 1. 从输出倒推边界

`packed.rows` 按拼接 Q 顺序输出，`position` 是请求内部的绝对位置，`keys` 为连续逻辑 KV 的左闭右开区间。默认逐行输出 0、0.5、1、5、9、9.5。`wrong_top_left` 故意错误，后三行依次为 3、8、8.5。输入 V 是跨请求连续编号，拆成单请求重跑时编号从零重新开始。

```bash
python -m scripts.experiments.lesson0702 --query 3 --kv 3 --output .local/prefill.json
python -m scripts.experiments.lesson0702 --query 1 --kv 5 --output .local/decode.json
python -m scripts.experiments.lesson0702 --query 2 --kv 4 --output .local/chunk.json
```

单独跑 B 应得到 2，加上原偏移 3 后才与合批结果相等。C 同理加 8。`--query`、`--kv` 为等长正整数列表，单项不超过 4096，KV 合计不超过 32768。尝试 `--query 4 --kv 3` 检查右对齐前提。

## 2. 保留输入，只变版本条件

```bash
python -m scripts.experiments.lesson0702 --major 10 --output .local/cc10.json
python -m scripts.experiments.lesson0702 --major 10 --alibi --output .local/bias.json
python -m scripts.experiments.lesson0702 --major 9 --dtype fp32 --output .local/reject.json
```

`candidate` 依次为 4、2、null。主版本仅取 8、9、10，计算类型取 fp16、bf16、fp32。这里只模拟正文限定的版本条件，`--alibi` 不改变数值参照中的分数，`--dtype` 也不做浮点转换。`evidence` 是四条独立合成记录，与 `candidate` 没有因果关系。按每条已知字段写出最多能确认的事实。

## 3. 设备验收

在目标进程记录平台能力和扩展导入结果，再按一次完整预填充、带缓存解码和分块预填充分别保存后端类、最终版本、Q/KV 长度、块表、dtype 与代表性调用轨迹。用固定输入先核对逐行误差和越界，再按相同图模式、预热方式与重复次数测量。保留不支持的组合及具体拒绝原因。脚本既不加载 vLLM，也没有证明任何设备实际执行了 FA。
