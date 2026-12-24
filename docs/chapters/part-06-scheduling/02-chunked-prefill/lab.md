# 6.2 实验 · 扫描两个预算，再改变竞争者

[正文](README.md) · [命令入口](../../../../scripts/experiments/lesson0602.py) · [实现](../../../../zero2vllm/reference/prefill_sweep.py) · [单测](../../../../tests/reference/test_prefill_sweep.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，使用 Python 3.11+ 标准库。默认写入 `.local/runs/part-06-scheduling/02/summary.json`，可用 `--output` 指定独立文件。

```bash
python -m scripts.experiments.lesson0602
python -m unittest tests.reference.test_prefill_sweep -v
```

## 1. 读完九个格子

输入是两条常驻流和两个提示。`summary` 依次列出预算 8、16、32 与阈值 4、12、0 的笛卡尔积，`cases` 中相同下标保存逐轮轨迹。键 `"0"`、`"1"` 分别表示 L、S，每轮只写实际分到位置的提示。时间单位完全合成。

先核对 `cases[5]`。L 的四轮时长应为 40、40、40、24，S 再用 24。输出 `ttft=[144,168]`。逐轮累加 `unused` 得 16。比较 `cases[4]`，空余总量相同，最慢的一轮却缩短 4 个单位。

## 2. 让短文提早完成

```bash
python -m scripts.experiments.lesson0602 --partial 2 --output .local/two.json
python -m scripts.experiments.lesson0602 --partial 2 --adaptive --output .local/adapt.json
```

查看预算 16、阈值 4。第一条的前两轮各给 L 四个，给 S 四个和两个。时长 28、24，S 在 52 完成。L 的 TTFT 从 240 变成 252。第二条第一轮竞争者四个，有效上限仍为 4。S 完成后只剩三个，上限变为 5。检查 `timeline` 的 `cap` 变化。

## 3. 检查尾块与统计量

```bash
python -m scripts.experiments.lesson0602 --prompt 49 --decode 7 --output .local/tail.json
```

预算 8 时每次只能做 1 个提示位置，合计 55 轮。首个提示在 $49\times19=931$ 完成。将一条流从时刻 0 开始的间隔升序排列，取第 53 项作 p95。两条流在默认案例时共享完全相同的间隔，按一条计算即可。检查极端停顿仍须另看最大值。

```python
from zero2vllm.reference.prefill_sweep import run_lab

for case in run_lab()["cases"]:
    rows = case["timeline"]
    print(case["summary"]["ttft"], [r["duration"] for r in rows])
    for k, length in enumerate((48, 6)):
        assert sum(r["chunks"].get(str(k), 0) for r in rows) == length
```

`--prompt` 支持 1 到 512，`--decode` 支持 1 到 7，`--partial` 只能为 1 或 2。`python -m scripts.experiments.lesson0602 --decode 8` 退出码为 2，避免最小预算下永远无法推进。

## 4. 验收与设备复核

交一张九行表，筛出同时满足正文两项上限的组合。附一段预算增大但性能不变的轨迹，说明究竟是哪项限制生效。

设备复测时固定并发、输入 token 序列和输出长度，分别预热目标形状，记录每轮实际新增位置与客户端可见 token 时间。只收到合并的流式片段时只能测事件间隔。分别报告长短组 TTFT、在途流 ITL 与抢占，记录开关解析后的最终值。线上请求完结后会释放 decode 压力，需同时保留活动请求数。
