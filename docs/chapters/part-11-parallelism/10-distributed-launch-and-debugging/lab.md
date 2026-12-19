# 11.10 CPU 实验 · 把退出记录拿掉，还能定位到哪一步？

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/distributed_launch.py) · [实验入口](../../../../scripts/experiments/lesson1110.py) · [默认 JSON](results/cpu-summary.json) · [测试](../../../../tests/reference/test_distributed_launch.py) · [实机命令](source-walk.md)

实验使用 Python 3.11 及以上的标准库，样例用 Python 3.12.10 生成。在仓库根目录执行。单个 Python 进程构造两节点的事件，不启动 worker，不打开端口，不使用 vLLM、PyTorch 或 GPU。要用真实 CPU 进程复现参数不一致并检查点对点收发，见[本节四进程 Gloo 实验](gloo.md)。

## 1. 先跑全套，再单独看一轮

```bash
python -m scripts.experiments.lesson1110
python -m unittest tests.reference.test_distributed_launch -v
```

默认运行八个场景，写入 `.local/runs/part-11-parallelism/10-launch/summary.json`。每个场景包含 `events` 事件数组和 `diagnosis` 诊断结果。注入故障属于预期输入，脚本正常退出。错误的命令行参数才报错退出。

| `--case` | 默认的 `finding` | 支持判断的记录 |
| --- | --- | --- |
| `ok` | `passed` | 两轮各有四条正确的 `done` |
| `capacity` | `insufficient_slots` | 两机可用数 3、1，各需 2，未进入会合 |
| `split` | `different_endpoints` | 甲找 `a:29501`，乙找 `other:29501`，均未完成会合 |
| `exit` | `worker_exited` | 有退出记录，随后同组伙伴超时 |
| `mismatch` | `signature_mismatch` | 同组同轮一个报 1 个元素，另一个报 2 个 |
| `transport` | `link_error_reported` | 一端报 `link_error`，另一端超时。报错端未必是故障源 |
| `stall` | `completion_unconfirmed` | 两端都进入同一操作，未见完成记录 |
| `delay` | `missing_entry` | 等待结束前没看到 rank 3 进入，没有退出记录 |

`--case` 默认 `all`。用 `--target 0` 到 `--target 3` 选择故障进程，默认 3。`capacity` 和 `split` 影响它所在的节点，`stall` 影响整个 TP 组。`--timeout` 是正整数，默认 4 拍，`--delay` 是非负整数，仅在迟到场景生效，默认 5 拍。每个实验可以单独用 `--output` 保存。

```bash
python -m scripts.experiments.lesson1110 --case exit --target 0 --output .local/exit-0.json
```

先预测哪个 rank 报超时，再打开结果。`worker_exit` 的 `rank` 应为 0，`timeout` 的 `rank` 应为 1。另一组照常得到 7。模拟器允许两组独立完成探针，以便分辨影响范围。真实服务可能在监控线程发现异常时就终止整个执行器。

## 2. 检查结果值，不只数进程

打开 Python 解释器。下面几段可以连续执行。`simulate` 用 [11.1 的 RankGrid](../../../../zero2vllm/reference/parallel_groups.py) 得到组成员，`diagnose` 只读取事件和约定的布局。

```python
from zero2vllm.reference.distributed_launch import simulate, diagnose

events = simulate("ok")
print([(e["rank"], e["node"], e["local_rank"])
       for e in events if e["event"] == "join"])
print([(e["seq"], e["rank"], e["result"])
       for e in events if e["event"] == "done"])
```

`join` 表示带着参数来报到，`joined` 表示会合成功。两个词只差一个后缀，中间却可能隔着一整次等待。`enter` 记录调用前的操作签名，`done` 记录确认完成并读出的数值。本例每个 rank 只参加一个 TP 组，所以能根据编号反查该组。多组实机日志还需要显式记录组标识。

```text
[(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)]
[(0, 0, 3), (0, 1, 3), (0, 2, 7), (0, 3, 7), (1, 0, 3), (1, 1, 3), (1, 2, 7), (1, 3, 7)]
```

把最后一个结果改成全局求和的 10。操作都返回了，诊断仍应给出 `wrong_sum`，并指出组 `[2,3]`、序号 1。

```python
events[-1]["result"] = 10
print(diagnose(events))
```

## 3. 做一次盲判

先把退出事件拿掉。比较剩下的**所有事件**，包括正常完成的另一组。下面两行断言应同时通过。

```python
from zero2vllm.reference.distributed_launch import simulate, diagnose

raw = simulate("exit")
kept = [e for e in raw if e["event"] != "worker_exit"]
assert kept == simulate("delay")
assert diagnose(kept)["finding"] == "missing_entry"
print(diagnose(raw))
print(diagnose(kept))
```

再对 `transport` 做相同操作，拿掉 `link_error`。诊断应降为 `completion_unconfirmed`。这不能区分网络不通、设备异常、主机线程卡住和日志缺失。下一项实验应收集对端的退出状态、设备同步结果或传输日志。诊断函数只检查本课的两轮约定，按阶段、轮次和组顺序给出首个发现，不能直接解析实际日志或裁定多故障的根因。

## 4. 只改等待预算，比较三种结果

```bash
python -m scripts.experiments.lesson1110 --case delay --timeout 4 --output .local/delay-4.json
python -m scripts.experiments.lesson1110 --case delay --timeout 5 --output .local/delay-5.json
python -m scripts.experiments.lesson1110 --case delay --timeout 6 --output .local/delay-6.json
python -m scripts.experiments.lesson1110 --case mismatch --timeout 100 --output .local/count.json
```

第二轮从第 6 拍开始，rank 3 晚 5 拍，在第 11 拍进入。两人到齐后还需 1 拍完成。观察在首个等待者的截止拍结束，同拍先记进入和完成，再决定是否超时。

| 预算 | 截止拍 | 截止时的证据 | 结论 |
| ---: | ---: | --- | --- |
| 4 | 10 | 只看到 rank 2 进入 | `missing_entry` |
| 5 | 11 | 两人都进入，还没有结果 | `completion_unconfirmed` |
| 6 | 12 | 两人均读到 7 | `passed` |

最后一条命令等待 100 拍仍为 `signature_mismatch`。用 `--timeout 1 --delay 0 --case delay` 检查最小成功边界。再试 `--timeout 0`、`--delay -1`、`--target 4`，三者应分别被拒绝。这些拍数只用于构造确定性反例，不能转换成真实超时秒数。

## 5. 交付和复核

给同学一份删去场景名及诊断的记录，请对方填四列，分别是最后共同完成的步骤、首个分歧、仍缺的证据和下一项复测。交换后用 `diagnose` 对照。若一个结论依赖于拿到注入脚本里的 `case` 名，说明现有证据还不够。

两张图均为本节原创示意图。进程图（[SVG](assets/rank-map.svg) · [PNG](assets/rank-map.png)）按 `tp_groups`、`ok` 的进程映射和结果绘制，虚线表示根据 PP 坐标推导的传输方向。时间图（[SVG](assets/timeout.svg) · [PNG](assets/timeout.png)）取自 `exit` 和 `delay` 两组事件。第 11 拍的空心圆由输入参数推算，超出了实际保留的事件窗口。
