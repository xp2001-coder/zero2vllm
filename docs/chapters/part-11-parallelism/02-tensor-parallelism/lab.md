# 11.2 CPU 实验 · 找到形状检查会漏掉的错误

[正文](README.md) · [模拟器](../../../../zero2vllm/reference/tensor_parallel.py) · [实验入口](../../../../scripts/experiments/lesson1102.py) · [结果样本](results/cpu-summary.json) · [测试](../../../../tests/reference/test_tensor_parallel.py)

在仓库根目录运行，使用 Python 标准库即可。一个进程内的列表模拟多个 rank，整型前向便于逐项核对。报告中的 BF16 只用于换算字节。

## 1. 跑基线，分清两套参数

```bash
python -m scripts.experiments.lesson1102
python -m unittest tests.reference.test_tensor_parallel -v
```

默认写入 `.local/runs/part-11-parallelism/02-tp/summary.json`。

```text
MLP: [[10, 50], [10, 50]] embedding: [-1, -1]
TP   KV/rank(B)  KV/group(B)  send/rank(B)
 1    268435456    268435456             0
 2    134217728    268435456          8192
 4     67108864    268435456         12288
 8     67108864    536870912         14336
```

`--tp` 只改四通道 MLP 和词表，可选 1、2、4。下面的大模型预算固定对比四档 TP，`--kv-heads` 指定逻辑 KV 头数，`--context` 指一条序列已占用的位置数，`--tokens` 指这次归约的行数。所有头区间采用左闭右开写法，如 `[4,8]` 表示头 4 到 7。

## 2. 给一个形状正确的错误找证据

把下面的代码存成仓库根目录的临时 Python 文件运行，或在 Python 交互环境执行。

```python
from zero2vllm.reference.tensor_parallel import mlp
r = mlp()
for k, v in r.items():
    print(k, v)
assert r["dense"] == [10, 50]
assert r["bias_on_every_rank"] == [11, 49]
assert r["reversed_down_shards"] == [8, 12]
```

先查 `pre_activation` 和 `local_relu`，再查 `partial_outputs`。若输入全零时仍多出恰好一份 b，优先查偏置次数。若零输入通过而普通输入失败，手动追一项全局通道号。交换两个 B 分片后，本来乘 `[1,2]` 的 11 改乘了 `[-2,1]`。`debug_gather` 是为对照单独构造的观察值，前向用的是 `local_relu`。

## 3. 从词 3 走到词 4

```bash
python -m scripts.experiments.lesson1102 --token 3 --output .local/tp3.json
python -m scripts.experiments.lesson1102 --token 4 --output .local/tp4.json
```

对比 `vocabulary.owner`、`offset` 和 `contributions`。归属从 rank 0 的本地第 3 行变为 rank 1 的本地第 0 行。后者是合法数据。检查 `padded_argmax` 和 `real_argmax`，解释为什么两次值都分别为 5 和 0。再用 `--token 5`，期待参数错误，填充行没有合法输入 ID。

## 4. 分别改变缓存和通信

```bash
python -m scripts.experiments.lesson1102 --context 8192 --output .local/long.json
python -m scripts.experiments.lesson1102 --tokens 128 --output .local/wide.json
python -m scripts.experiments.lesson1102 --kv-heads 8 --output .local/kv8.json
```

逐次只动一个量。TP=8 时，第一份的每卡 KV 变为 128 MiB，发送仍为 14336 B。第二份的每次发送变为 1835008 B，缓存仍为 64 MiB。第三份的每卡 KV 依旧为 64 MiB，但 `copies_per_kv_head` 从 2 降为 1，整组缓存装的是八个不同的头。

最后试 `--kv-heads 3`，32 个查询头不能按等宽分成三组，预计命令报错。这里不做自动补头，也不模拟不同注意力后端的兼容性。提交实验时写明每个数的单位、计数对象（单卡或全组）和时间范围（一次归约或完整前向）。
