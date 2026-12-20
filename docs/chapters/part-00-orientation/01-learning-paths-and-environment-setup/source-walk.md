# 0.1 源码导读 · 读者路线与环境准备

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/readiness.py)

## 1. 从命令入口找到模型

打开[入口](../../../../scripts/experiments/lesson0001.py)找到 `run_lab` 的实参。`--route` 只改变需要查看的模板，真正执行前向的是[教学模型](../../../../zero2vllm/reference/attention.py)的 `generate`。依次定位第一轮选用的输入、后续输入、`argmax` 对应的 `max(..., key=...)` 和停止位置。

`forward_full` 直接给投影位置计数器累加输入长度。`forward_cached` 在追加每一个位置时累加 1。将这两处和报告里的 12、5 对上。若要追概率计算，接着读 [1.1](../../part-01-inference/01-next-token/README.md)。

## 2. 为什么检查时没有启动 GPU

[环境采集器](../../../../zero2vllm/environment.py) 使用 `importlib.metadata.version`。它读取发行包的元数据，不导入 GPU 扩展。[profile 检查器](../../../../zero2vllm/profiles.py) 对字段类型、镜像摘要和必填项做静态检查。找到返回值 `gpu_execution_tested`，仔细看它由什么设置。将这一字段改成真也不会产生任何设备证据。

## 3. 进入目标平台前阅读

[Python 3.12 的虚拟环境说明](https://docs.python.org/3.12/library/venv.html)解释解释器和包的隔离范围。[vLLM GPU 安装说明](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)和 [MetaX 安装说明](https://vllm-metax.readthedocs.io/en/stable/getting_started/installation/maca.html)分别用于核对软件栈。后者的版本组合另见 [4.2](../../part-04-backends/02-the-maca-path-and-c500-baseline/README.md)。这里不要求两个后端使用同一个安装包。
