# 0.3 实验 · 亲手留下一次可以重放的实验

[正文](README.md) · [代码](../../../../zero2vllm/reference/experiment_record.py) · [实验入口](../../../../scripts/experiments/lesson0003.py) · [测试](../../../../tests/reference/test_experiment_record.py) · [参考结果](results/cpu-summary.json)

## 1. 保存基线

在仓库根目录执行。下面的 `trial-a` 和 `trial-b` 应为尚不存在的新目录。如果已经使用过这两个名字，请在各条命令中一起替换。

```bash
python -m scripts.experiments.lesson0003
python -m scripts.experiments.lesson0003 --create .local/trial-a --output .local/trial-a-summary.json
python -m scripts.experiments.lesson0003 --check .local/trial-a --output .local/checked-a.json
python -m unittest tests.reference.test_experiment_record -v
```

第一条默认结果在 `.local/runs/part-00-orientation/03-working-with-experiments-and-source-code/summary.json`。第二条另外保存试验材料。第三条从证据目录读回原来的种子，检查原始记录是否改变，使用当前代码重放。预期 `source_equal` 与 `python_equal` 均为真，`edited` 和 `replay_diff` 均为空。

在有 Git 的工作区执行 `git rev-parse HEAD` 和 `git status --short`。把提交 ID、影响本实验的改动、实际命令和观察填进自己的 `notes.md`。不要把个人路径、凭据或内部服务地址贴入公开课程。

## 2. 只换种子

```bash
python -m scripts.experiments.lesson0003 --seed 13 --create .local/trial-b --output .local/trial-b-summary.json
python -m scripts.experiments.lesson0003 --check .local/trial-b --output .local/checked-b.json
```

比较 A、B 两次生成的输入和观测。种子改变会影响权重，输出可能改变。只要长度与停止规则相同，两次的 18、6、52、21 应保持一致。`--check` 只重放课程约定的三枚输入和四枚输出，不会从文件中读取要执行的命令。

## 3. 从副本复现一次误改

在项目根目录的 Python 解释器执行。选择未使用过的目录名，保留 A、B 原文件。

```python
from pathlib import Path
from shutil import copytree
from zero2vllm.reference.experiment_record import audit

copy = copytree(".local/trial-a", ".local/trial-edited")
path = Path(copy) / "observations.jsonl"
lines = path.read_text(encoding="utf-8").splitlines()
path.write_text(lines[0] + "\n", encoding="utf-8")
print(audit(Path(copy)))
```

副本少了缓存那一行。`edited` 与 `replay_diff` 都应列出 `observations.jsonl`。换成只编辑笔记则两项仍为空。`--check` 正常完成时，差异保存在报告中，自动验收必须读取这些字段。文件缺失、非法种子、重复创建已有目录属于输入错误，退出码为 2。

## 4. 验收

提交个人笔记、两组清单和对应原始数据，标出唯一改变的自变量。若使用设备计时，另附预热轮数、计时起止、同步点、并发、输入长度分布和失败记录。未测项明确留空，第三方才能选择可复现的部分。
