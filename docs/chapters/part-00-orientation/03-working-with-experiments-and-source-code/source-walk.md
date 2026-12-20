# 0.3 源码导读 · 实验与源码工作方法

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/experiment_record.py)

## 从计数器回到分支

在 [attention.py](../../../../zero2vllm/reference/attention.py) 中找 `WorkCounter`。`forward_full` 的内层循环对每个查询只访问当前位置及之前的键。`forward_cached` 每次先追加新 K/V，再对当前查询遍历缓存。查清“长度是在追加前还是追加后读的”，就能解释手算为什么没有差一。

[记录模块](../../../../zero2vllm/reference/experiment_record.py) 中 `observe` 做计算，`snapshot` 将结果确定性序列化，`capture` 写到新目录，`audit` 再做两组独立比较。读到 `audit` 时注意它只读取固定的两个数据文件，源码也取当前导入的实现。报告里记录的函数名仅供阅读。

## 把同样方法用在 vLLM

打开 [v0.22.0 参数入口](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/engine/arg_utils.py#L804-L817)，查 `--enforce-eager` 由哪个对象接收。对照 [LLM 的 Python 构造函数](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/entrypoints/llm.py#L176-L235)。把最初的 CLI 命令、解析后的配置和真正执行的模式分别留一栏。后两栏缺少日志时不要猜。

[第 3 篇](../../part-03-vllm/README.md)有另一套固定版本的源码阅读练习。切换版本时保留原记录，重新核对符号和路径。[Git rev-parse 手册](https://git-scm.com/docs/git-rev-parse)可用来核对当前提交的解析方式。
