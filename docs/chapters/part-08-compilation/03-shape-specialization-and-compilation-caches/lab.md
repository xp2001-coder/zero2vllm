# 8.3 实验 · 分开测首次编译、进程重启与稳态

[正文](README.md) · [代码](../../../../zero2vllm/reference/shape_cache.py) · [实验入口](../../../../scripts/experiments/lesson0803.py) · [测试](../../../../tests/reference/test_shape_cache.py) · [参考结果](results/cpu-summary.json)

```bash
python -m scripts.experiments.lesson0803
python -m scripts.experiments.lesson0803 --change dtype --output .local/dtype.json
python -m scripts.experiments.lesson0803 --buckets 3,4,5,8,9 --output .local/dense.json
python -m scripts.experiments.lesson0803 --sizes 9,10,11 --output .local/overflow.json
python -m unittest tests.reference.test_shape_cache -v
```

1. 打开 `.local/runs/part-08-compilation/03-shape-specialization-and-compilation-caches/summary.json`，找出 `cold_process.units=191`、`new_process.units=71` 与 `same_process_next_cycle=47`。逐行相加核对，不把下一轮开销重复计入当前轮。
2. 换 dtype 后，第二个进程的 `compiled` 应回到 3，持久化条目合计 6。试换成 `source` 或 `layout`。程序按假设把这些字段列入键。
3. 密桶首轮为 298，后续稳态每轮 38。最后一组全部超限，编译一次、捕获零次。把 `--buckets 8,4` 传入时程序拒绝顺序错误。

## 实机采样单

选固定模型和单个工作进程。查实际版本的缓存设置与启动日志，给此次实验一个从未使用过的可写目录，记下实际生效路径。记录服务启动、权重就绪、图编译起止、捕获起止、首响应、首轮结束、第二轮结束。跨进程比较用各自持续时间。

保留缓存重启一次，保持代码、模型和请求顺序不变。再单独改变一个配置，另存日志。每组检查分词后长度、调度 token、输出 ID、编译缓存命中、捕获尺寸、首请求等待及显存峰值。完成时画出三条时间线，把无法单独测量的开销标为合并项。默认 JSON 只包含成本单位，不含设备用时。
