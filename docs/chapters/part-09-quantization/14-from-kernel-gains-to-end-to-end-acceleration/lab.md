# CPU 实验 · 量化收益怎样传到服务

[正文](README.md) · [PD 容量配比](pd-capacity.md) · [A100 / C500 实验](gpu-lab.md)

脚本使用 Python 3.11+ 标准库，离线计算阶段预算、权重和 KV 字节、同负载请求轨迹和整数配比。四组场景的输入均为教学设定，各自验证一条计算关系。尤其是 96-token 串行摊销、5-token 服务轨迹和 150 个 decode 工作 token 的配比，使用不同的工作负载。

## 1. 命令与输入

在课程仓库根目录执行。

```bash
python -m scripts.experiments.lesson0914 --output .local/runs/part-09-quantization/14-end-to-end/summary.json
python -m unittest tests.quantization.test_acceleration -v
```

命令生成一个可审计的 JSON，预期与 [公开 CPU 结果](results/cpu-summary.json) 一致。输入在实验脚本中，用常量固定。输出不含环境时钟和设备名，适合直接对比。

| JSON 入口 | 输入 | 输出 |
| --- | --- | --- |
| `phases` | prefill 40 ms 可加速、40 ms 其余；decode 每步 4 ms 可加速、12 ms 其余 | 阶段耗时、节省率和加速比 |
| `startup` | 4.2 s 额外启动，96 个输出 token 的串行请求 | 持平和严格胜出的最小请求数 |
| `storage` | 70 亿可量化、10 亿保持 16-bit 的参数，8 个活跃序列 | 权重、scale、zero-point、KV 页内 payload |
| `request_trace` / `serving` | 相同到达时间、长度和门限，基线与候选的客户端 token 事件 | 完成、违约、P50/P95/P99、tok/s、Goodput |
| `pd_capacity` | 固定八卡预算和同负载的假定 P/D 每卡容量 | 枚举 7 个整数切分、瓶颈和上界 |

实现复用 9.11 的 KV 字节核算与 Part 13 的请求轨迹分析器。phase 预算和配比的算法在量化模块里，供读者更换参数。 [实验入口](../../../../scripts/experiments/lesson0914.py) · [参考实现](../../../../zero2vllm/quantization/acceleration.py) · [轨迹分析器](../../../../zero2vllm/reference/disaggregation.py)

## 2. 复算阶段收益和重启的代价

prefill 每请求为 80 → 60 ms，首 token 已包含在内。后续 95 步各为 16 → 14 ms。串行模型的基线为 $80 + 95\cdot16=1600$ ms、候选为 $60 + 95\cdot14=1390$ ms。额外启动为 4200 ms，所以 20 个请求持平，21 个严格加速。查看 `startup.slower_steady_example`，候选如果每请求多 10 ms，两种跨越条件都为空。

修改候选独有开销，观察单步收益越过零点。

```python
from zero2vllm.quantization.acceleration import phase_cost, startup_break_even

for overhead_ms in (0, 2, 3):
    result = phase_cost(4, 12, 2, overhead_ms=overhead_ms)
    print(overhead_ms, result["candidate_ms"], result["phase_speedup"])
print(startup_break_even(4200, 1600, 1390))
```

候选 decode 步分别为 14、16、17 ms。当阶段加速比小于 1，先把退化带入整个请求，再计算阶段节省是否能覆盖额外启动。

## 3. 复算模型保存的内存

首先算权重。70 亿个 W4 码占 3,500,000,000 B，54,687,500 个 G128 分组有 109,375,000 B 的 FP16 scales 与 27,343,750 B 的打包零点。保持 FP16 的 10 亿参数占 2,000,000,000 B。权重 payload 从 16,000,000,000 B 降到 **5,636,718,750 B**，约 2.84 倍。该计数假定权重均按完整组对齐。

KV 形状取 36 层、8 个 KV heads、head dim 128、16-token block。每个 2051-token 序列占 129 blocks、2064 个物理槽。8 个序列的 16-bit KV payload 为

$$
36\times8\times2064\times 2_{K,V}\times8\times128\times2_{\rm bytes}=2{,}434{,}793{,}472\ \mathrm B.
$$

| 配置 | 权重 B | 16-bit KV B | 两项总计 B |
| --- | ---: | ---: | ---: |
| FP16 | 16,000,000,000 | 2,434,793,472 | 18,434,793,472 |
| W4A16 | 5,636,718,750 | 2,434,793,472 | 8,071,512,222 |

可选的 INT8 KV 敏感度加上 per-token、per-head FP16 scale，共 1,236,418,560 B。它是另设的 KV 配置。日志中的总数还应包括 workspace、框架保留与实际分页策略。一个活跃序列的页内 payload 与调度器预留的总 KV 池要分别记录。

## 4. 逐请求找出尾延迟退化

服务轨迹的窗口固定为 2 s。两组的 offered cohort 均为 8 个，成功完成的请求均为 7 个，所有请求都要求输出 5 token。统计完整请求的分位数采用 nearest rank，小样本里 P99 就是最大值。输出 token 吞吐 `observed_output_tokens_per_second` 计入窗口内失败请求已输出的 token，服务有效请求吞吐按完整且达标的请求计数。

| 指标 | FP16 基线 | W4A16 候选 |
| --- | ---: | ---: |
| 完成请求吞吐 | 3.5 req/s | 3.5 req/s |
| 窗口内实际输出的 token | 18.5 tok/s | 18.5 tok/s |
| TTFT P50 | 79 ms | 69 ms |
| TPOT P50 | 16 ms | 14 ms |
| 每请求 max ITL 的 P99 | 18 ms | 35 ms |
| 联合达标数 / 所有到达 | 6 / 8 | 4 / 8 |
| Goodput | 3 req/s | 2 req/s |

门限为 TTFT ≤100 ms、TPOT ≤18 ms、请求内 max ITL ≤30 ms。候选 `req-5` 的间隔是 `[9,9,35,9]` ms，TPOT 为 15.5 ms，但单次间隔超过 30 ms。候选 `req-6` 也因一次 32 ms 的间隔违约。`req-7` 两次都首 token 超时限。`req-8` 的两次终态分别为 timeout 和 incomplete，两个已输出 token 仍进入观察吞吐，两个尝试各自留在 offered 分母。

只改变一条业务门限来验证归因。下面把 max ITL 门限放宽到 35 ms，其他输入完全复用，两组 Goodput 都回到 3 req/s。需要单独讨论是否能放宽业务约束。

```python
from scripts.experiments.lesson0914 import run_lab
from zero2vllm.reference.disaggregation import analyze

trace = run_lab()["request_trace"]
for run in analyze(trace, slo_override={"max_itl_ms": 35})["runs"]:
    print(run["name"], run["qualified"], run["goodput_rps"])
```

## 5. 固定卡数重新配比

从 `pd_capacity.baseline.candidates` 和 `pd_capacity.quantized.candidates` 读每种分法。预填的等价每卡容量为 3 → 5 req/s，decode 为 2 → 1.8 req/s。原配比 3P+5D 的上界是 9 req/s，量化后保留该分法仍为 9，但瓶颈转到 D。改为 2P+6D 的上界变成 10 req/s。附加 9.5 req/s 的交接门限后，上界随之降到 9.5 req/s。推导和现场量法见 [PD 容量配比](pd-capacity.md)。

## 交付

提交 JSON、一次独立手算和至少一个反例说明。先画出新模型在哪个阶段节省，再说明给定负载下为什么相同输出 tok/s 可以对应不同 Goodput。真实 GPU 的正确性、PPL、时延、内存和曲线填到 [设备验收报告](acceptance-report.md)。
