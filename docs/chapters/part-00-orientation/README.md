# Part 0 · 开始之前

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：基础 Python。

先用一条小请求练习预测、缓存和重放。三节都能离线完成。0.1 检查环境，0.2 对齐消息模板与生成事件，0.3 把过程保存成别人可以复查的实验。第一次学习时可先做前两节，读过第 1 篇后再回来整理记录。

从仓库根目录运行 `python -m scripts.experiments.lesson0001`。默认实验只用 Python 3.11+ 标准库。

## 按问题选实验

| 小节 | 实验与产出 | 对照阅读 |
| --- | --- | --- |
| [0.1 读者路线与环境准备](01-learning-paths-and-environment-setup/README.md) | [核对执行环境，手算缓存前后的前向位置数](01-learning-paths-and-environment-setup/lab.md) | [源码](01-learning-paths-and-environment-setup/source-walk.md) · [解答](01-learning-paths-and-environment-setup/exercises.md) |
| [0.2 第一次模型生成](02-your-first-model-generation/README.md) | [比较文本与消息的输入 ID，重放离线和 ASGI 生成](02-your-first-model-generation/lab.md) | [源码](02-your-first-model-generation/source-walk.md) · [解答](02-your-first-model-generation/exercises.md) |
| [0.3 实验与源码工作方法](03-working-with-experiments-and-source-code/README.md) | [保存并重放一次实验，核对原始记录与文件摘要](03-working-with-experiments-and-source-code/lab.md) | [源码](03-working-with-experiments-and-source-code/source-walk.md) · [解答](03-working-with-experiments-and-source-code/exercises.md) |

下表把正文与实验验收分开。✅ 表示所列实验已验收，🧩 表示已有可复现结果，仍有设备或扩展路径待验。

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 0.1 | [读者路线与环境准备](01-learning-paths-and-environment-setup/README.md) | 核对执行环境，手算缓存前后的前向位置数 | 🧩 | 完整课程 |
| 0.2 | [第一次模型生成](02-your-first-model-generation/README.md) | 比较文本与消息的输入 ID，重放离线和 ASGI 生成 | ✅ | 完整课程 |
| 0.3 | [实验与源码工作方法](03-working-with-experiments-and-source-code/README.md) | 保存并重放一次实验，核对原始记录与文件摘要 | ✅ | 完整课程 |

<!-- END part-index -->
