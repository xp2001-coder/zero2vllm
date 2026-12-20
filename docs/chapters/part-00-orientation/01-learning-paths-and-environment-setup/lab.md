# 0.1 实验 · 给自己的环境做一次可复查的体检

[正文](README.md) · [代码](../../../../zero2vllm/reference/readiness.py) · [实验入口](../../../../scripts/experiments/lesson0001.py) · [测试](../../../../tests/reference/test_readiness.py) · [参考结果](results/cpu-summary.json)

在仓库根目录执行。`python` 代表同一个 Python 3.11+ 解释器，Windows 也可以用 `py -3.12`，Linux 常见的是 `python3`。先统一解释器，再复制下面的命令。

## 1. 排除目录和解释器问题

```bash
python -V
python -c "from pathlib import Path; import sys; print(sys.executable, Path('scripts/experiments').is_dir())"
```

末尾应为 `True`。`sys.executable` 打印的文件名可以用来比较 IDE 和终端是否一致，公开报告中省略个人路径。若需要单独环境，可运行 `python -m venv .venv`。Linux 直接使用 `.venv/bin/python`，Windows 使用 `.venv\Scripts\python.exe`。这次不需要 pip 安装。

## 2. 用一轮和三轮做对照

```bash
python -m scripts.experiments.lesson0001
python -m scripts.experiments.lesson0001 --tokens 1 --output .local/first-one.json
python -m scripts.experiments.lesson0001 --tokens 3 --inventory --output .local/first-env.json
python -m unittest tests.reference.test_readiness -v
```

第一条默认保存到 `.local/runs/part-00-orientation/01-learning-paths-and-environment-setup/summary.json`。第二条只生成 10，两条路径均投影 3 个位置。第三条将当前 Python、系统、包元数据和工具是否在 PATH 上写入报告，未执行设备命令。`collected_at_utc` 随采集改变，验收时逐项看含义，不要要求整个环境文件与课程样例相同。

## 3. 检查两套模板

```bash
python -m scripts.experiments.lesson0001 --route cuda --output .local/first-cuda.json
python -m scripts.experiments.lesson0001 --route maca --output .local/first-maca.json
```

两条命令的 CPU 输出应一致。打开 `template.missing`，观察 CUDA 一侧的 `runtime.cuda` 和 MACA 一侧的 `runtime.maca`、`runtime.vllm_metax`、`runtime.mcoplib`。实际卡的显存容量、主机系统、镜像摘要和模型版本都由运行者填写。这里读取的是仓库模板，即使你已在别处准备好自己的配置也不会自动套用。自定义配置请按[环境说明](../../../platforms/README.md)检查。

## 4. 留下一份自己的清单

复制下表到个人实验目录。分别给开发电脑和目标容器编号，不要混填。在 Linux 容器内可使用 `python -m scripts.environment.collect --output .local/environment/container.json`。若容器仅有 Python 3.10，可单独运行此采集入口，主课程仍使用 3.11+。

| 项目 | 实际观察 | 缺失时的下一步 |
| --- | --- | --- |
| 编号、采集位置、时间 |  | 区分电脑、服务器和容器 |
| Python、平台、CPU 架构 |  | 核对解释器 |
| GPU 型号、驱动、分区情况 |  | 取目标环境设备报告 |
| 镜像摘要与运行时 |  | 取部署清单，查容器内工具 |
| torch、vLLM、扩展 |  | 保留包清单及导入错误 |
| CPU 结果和 GPU 验证状态 |  | 区分未运行和已失败 |

出现 `ModuleNotFoundError: scripts` 就回到第一步。`tomllib` 导入失败先查 Python 版本。`--tokens 0` 会返回 2，表示本实验需要至少一次预测。先把这组小实验做对，再去改设备配置。
