# 4.1 实验 · 从 A100 离线生成到首个流式 ID

[正文](README.md) · [代码](../../../../zero2vllm/reference/cuda_baseline.py) · [实验入口](../../../../scripts/experiments/lesson0401.py) · [测试](../../../../tests/reference/test_cuda_baseline.py) · [参考结果](results/cpu-summary.json)

## A. 在仓库根目录练一次断流

```bash
python -m scripts.experiments.lesson0401
python -m scripts.experiments.lesson0401 --fault cut --output .local/a100-cut.json
python -m unittest tests.reference.test_cuda_baseline -v
```

默认写入 `.local/runs/part-04-backends/01-the-cuda-path-and-a100-baseline/summary.json`。确认 `execution.status=not_run`，`practice.summary.complete=2`，平均首 ID 为 14 ms。第二份的 `failed=1`，平均首 ID 为 12 ms，只剩第一条完整。`practice` 的输入固定为两个三步样例；调整 `--tokens` 修改的是将来实跑的 `workload`，不会改写样例。`--requests 1 --concurrency 2` 应在运行前报错。

## B. 可选，Linux A100 容器里采集

选用相互匹配的上游 vLLM、PyTorch、CUDA 和宿主驱动，参照 [v0.22.0 快速入门](https://docs.vllm.ai/en/v0.22.0/getting_started/quickstart/)。以下命令假设仓库和已下载的只读快照在容器内可见，单卡独占。先在宿主确认整卡与镜像 digest，再在容器内执行。

```bash
nvidia-smi -L
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
python -c "import sys,torch,vllm; print(sys.version, torch.__version__, torch.version.cuda, vllm.__version__); print(torch.cuda.device_count(), torch.cuda.get_device_name(0))"
mkdir -p .local/configs
cp -n configs/platforms/cuda/a100.toml .local/configs/a100.toml
```

将实际结果写入[模板](../../../../configs/platforms/cuda/a100.toml)的本地副本，`runtime.image` 要有 `@sha256:` 和 64 位十六进制摘要，显存字段写数字字符串。`model.path_in_container` 用容器绝对路径。工具输出见 [nvidia-smi 手册](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。驱动可支持的 CUDA 版本与 PyTorch 构建版本分列记录。

```bash
python -m zero2vllm profile .local/configs/a100.toml --require-complete
python -m scripts.experiments.lesson0401 --profile .local/configs/a100.toml --mode offline --output .local/a100-offline.json
```

检查 `device`、`init_ms`、预热和 4 行请求。离线 `mean_first_ids_ms` 应为空。等离线进程退出释放显存，再用上一步的 `command_argv` 启服务。下面按模板默认值展开，若更改模板请使用实际参数。

```bash
MODEL_DIR=$(python -c "import tomllib; print(tomllib.load(open('.local/configs/a100.toml','rb'))['model']['path_in_container'])")
vllm serve "$MODEL_DIR" --served-model-name zero2vllm --dtype float16 --tensor-parallel-size 1 --max-model-len 1024 --max-num-seqs 4 --gpu-memory-utilization 0.70 --host 127.0.0.1 --port 8000 --enforce-eager
```

在同一网络命名空间的另一个终端，等服务就绪再执行。

```bash
python -m scripts.experiments.lesson0401 --profile .local/configs/a100.toml --mode stream --output .local/a100-stream.json
python -m scripts.experiments.lesson0401 --profile .local/configs/a100.toml --mode stream --requests 16 --concurrency 4 --output .local/a100-c4.json
```

## C. 验收与留档

预热提前结束会中止本组采集。正式请求提前停止时，离线报告保留原始 ID 与结束原因，标为失败。只有完整交付的请求能贡献吞吐分子，窗口仍包括失败耗时。

1. 将启动日志、实卡清单、配置副本、模型摘要和三份输出按运行编号放在一起。流客户端只认本机端口，不能证明对端硬件身份。
2. 正式请求数量与 `complete` 一致，每条输出 8 个 ID，`reason=length`，与预热一致。用总 ID 数除以 `window_ms/1000` 复算速率。
3. 若非零退出，先看输出里是初始化异常、预热失败还是某行不同。缺配置在运行前就拒绝，保留标准错误。流不回 ID 时检查服务版本、接口名与请求字段，不要改成数文本片段。
4. 配置检查中的 `gpu_execution_tested=false` 仅描述静态检查。提交报告时另列真实执行状态，不覆盖原始记录。
