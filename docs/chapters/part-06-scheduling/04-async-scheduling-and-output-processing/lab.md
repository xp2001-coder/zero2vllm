# 6.4 实验 · 定位第一个设备空洞

[正文](README.md) · [命令入口](../../../../scripts/experiments/lesson0604.py) · [实现](../../../../zero2vllm/reference/feedback_pipeline.py) · [单测](../../../../tests/reference/test_feedback_pipeline.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，使用 Python 3.11+ 标准库。默认写入 `.local/runs/part-06-scheduling/04/summary.json`，可用 `--output` 指定独立文件。

```bash
python -m scripts.experiments.lesson0604
python -m unittest tests.reference.test_feedback_pipeline -v
```

## 1. 先检查邻接关系

`cases` 分为 sync、overlap、barrier、cancel。每个 `rows` 元素的 `id` 从 0 开始，四个区间均为左闭右开。`gap` 不计启动阶段。`gate` 描述当前直接阻塞项，`input` 还可能由等待可用槽、等待前一次输出间接造成。

```python
from zero2vllm.reference.feedback_pipeline import run_lab

for name, case in run_lab()["cases"].items():
    rows = case["rows"]
    gaps = [b["device"][0] - a["device"][1] for a, b in zip(rows, rows[1:])]
    assert sum(gaps) == case["summary"]["gaps"]
    print(name, gaps, case["summary"]["visible"])
```

同步模式得到三个 8，重叠模式三个 0，反馈屏障模式三个 2。取消模式仅有三次提交，不能把第四次未执行算进空洞。

## 2. 有选择地放慢一条通道

```bash
python -m scripts.experiments.lesson0604 --prepare 12 --output .local/prepare.json
python -m scripts.experiments.lesson0604 --feedback 13 --output .local/feedback.json
python -m scripts.experiments.lesson0604 --delivery 20 --output .local/delivery.json
```

第一条在 overlap 下第二步输入到 24 才准备好，第一步设备结束于 20，首个空洞为 4。第二条将反馈拖慢，第一步反馈到 24 才结束，第三步最早在 27 上设备，第二步结束于 19。第三条的设备空洞仍为 0，最终输出在 93。依次报告直接阻塞和更早的上游原因。

## 3. 检查取消边缘

```bash
python -m scripts.experiments.lesson0604 --cancel 0 --output .local/none.json
python -m scripts.experiments.lesson0604 --cancel 24 --output .local/tie.json
python -m scripts.experiments.lesson0604 --cancel 25 --output .local/after.json
```

`cancel` 对照中的可见列表依次为空、[16]、[16,24]。检查 `submitted = late + len(visible)`，不要把 `prepared_only` 加入已提交数。取消只影响最后一组。`--steps` 允许 1 到 256，阶段耗时为正整数，取消时间非负。`python -m scripts.experiments.lesson0604 --steps 0` 返回状态码 2。

## 4. 如何移到真实 trace

提交一张附四类时段的手绘图，指出一次准备受阻、一次用户输出积压及一次取消竞争。时间以合成单位表示，禁止按毫秒解释。

实机先用短固定输出、相同采样和贪心请求分别打开和关闭异步配置，核对最终解析设置和输出 ID。再采设备流、主机提交、等待 Future、采样和输出处理的区间。对齐时钟前不要直接用不同机器的时间戳相减。按请求与迭代关联，最后再用结构化输出、慢消费者和主动取消做独立对照。避免为逐步读回而添加设备全局同步，否则会消除待观察的重叠。
