# 8.1 实验 · 从五次调用数清 FX 图和断点

[正文](README.md) · [代码](../../../../zero2vllm/reference/compile_guards.py) · [实验入口](../../../../scripts/experiments/lesson0801.py) · [测试](../../../../tests/reference/test_compile_guards.py) · [参考结果](results/cpu-summary.json)

## 1. 无依赖重放

```bash
python -m scripts.experiments.lesson0801
python -m scripts.experiments.lesson0801 --limit 9 --output .local/guards9.json
python -m scripts.experiments.lesson0801 --sizes 8,9,8,10 --limit 8 --output .local/guards-edge.json
python -m unittest tests.reference.test_compile_guards -v
```

默认报告在 `.local/runs/part-08-compilation/01-torch-compile-integration/summary.json`。按列核对 `specializations` 为 3、2、4。每种策略的 `checksum` 都应为 4、25、4、81、25。提高上界后第二列只需一份。最后一组中 9 和 10 都在范围外，各留独立版本。

## 2. 真实 CPU 捕获

使用 [2.1 的 CPU 环境](../../part-02-engine/01-pytorch-model/README.md)，安装匹配的 torch。探针不加载 vLLM，不调用 Inductor 或 CUDA。

```bash
python -m scripts.experiments.lesson0801 --torch --output .local/fx-run.json
```

Linux 上需要更多日志时，在新进程里运行下面的命令。日志只留在自己的实验目录里。

```bash
TORCH_LOGS="guards,recompiles,graph_breaks" python -m scripts.experiments.lesson0801 --torch --output .local/fx-log.json 2> .local/fx-log.txt
```

查看 `torch_cpu_fx` 两组，找出各图的 `placeholder` 和 `call_function`。静态组的 `new_graphs` 记录为 1、1、0、1、0，动态组为 1、0、0、0、0。`wall_ns` 包含 Python 调用和首次追踪，输入创建与逐元素校验在计时之外。不同构建可产生不同符号名或图数。解释差别时保留版本和日志。

## 3. 设备扩展

在独立的 Linux 编译环境中另写一个脚本，复用 `scale_add` 并将后端改为 `"inductor"`。用 `TORCH_LOGS="output_code,recompiles"` 启动。确认输入和执行设备，在每个测量窗口前后同步，分别记录首次编译、新 shape 和稳态的样本。若生成代码调用库，记录符号名；若生成 Triton，记录 launcher、网格、元参数和目标设备。不要把这里的 CPU 时间填入这张表。

**验收**　提交五次输入的 guard、图数、输出校验和一段解释。再让函数中出现依赖张量值的 Python 分支，在隔离脚本试 `fullgraph=True`，记录能否捕获及具体失败节点。教材探针保留纯张量版，保证可重放。
