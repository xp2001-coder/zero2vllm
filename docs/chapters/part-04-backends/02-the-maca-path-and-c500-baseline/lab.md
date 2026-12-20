# 4.2 实验 · 查清插件、版本配套与 C500 的实际执行

[正文](README.md) · [代码](../../../../zero2vllm/reference/maca_baseline.py) · [实验入口](../../../../scripts/experiments/lesson0402.py) · [测试](../../../../tests/reference/test_maca_baseline.py) · [参考结果](results/cpu-summary.json)

## 1. CPU 上练版本配套

```bash
python -m scripts.experiments.lesson0402
python -m scripts.experiments.lesson0402 --fault cut --output .local/c500-cut.json
python -m unittest tests.reference.test_maca_baseline -v
```

默认报告位于 `.local/runs/part-04-backends/02-the-maca-path-and-c500-baseline/summary.json`。打开 `pairing_cases` 查看四个独立输入。示例行应为 `matches_release_row`，旧 mcoplib 和未落定的 `x` 应为 `check_release_row`，另一版本对返回 `review_other_release`。本机空模板对应 `release_check.decision=incomplete`。断流后两条合成请求中有一条失败。

## 2. 可选，在配套的 C500 Linux 环境检查

先在宿主查看 `mx-smi` 的设备与驱动清单。按厂商说明使用已获准的镜像和设备映射，确保容器可见一张完整 C500。保留实际镜像摘要。容器内运行以下探针，若镜像内无管理工具，宿主记录仍要保留。

```bash
python -V
python -m pip show torch vllm vllm-metax mcoplib
python -c "import torch; print(torch.__version__, torch.cuda.device_count()); print(torch.cuda.get_device_name(0))"
python -c "from vllm.platforms import current_platform as p; print(type(p), p.device_name, p.device_type)"
mkdir -p .local/configs
cp -n configs/platforms/maca/c500.toml .local/configs/c500.toml
```

按[模板](../../../../configs/platforms/maca/c500.toml)填写副本。包元数据若未暴露某个版本，查对应交付清单和实际库路径，保留缺项原因，别用教材数字补齐。`runtime.image` 用实际的 `仓库@sha256:摘要`。权重放在只读目录，核对与 A100 侧同一 revision 和分片。默认并发 1，最多同时发 4 条。

```bash
python -m zero2vllm profile .local/configs/c500.toml --require-complete
python -m scripts.experiments.lesson0402 --profile .local/configs/c500.toml --mode offline --output .local/c500-offline.json
```

若设备名没有标出 C500，保留探针和清单，脚本会保守拒绝离线路径。若加载失败，在 `execution.error` 与终端里找第一处错误。离线成功后等进程退出，再按检查器的 `command_argv` 在容器启动服务。模板默认参数对应下面的命令。

```bash
MODEL_DIR=$(python -c "import tomllib; print(tomllib.load(open('.local/configs/c500.toml','rb'))['model']['path_in_container'])")
vllm serve "$MODEL_DIR" --served-model-name zero2vllm --dtype float16 --tensor-parallel-size 1 --max-model-len 1024 --max-num-seqs 4 --gpu-memory-utilization 0.70 --host 127.0.0.1 --port 8000 --enforce-eager
```

同一网络命名空间另开终端，服务就绪后运行。

```bash
python -m scripts.experiments.lesson0402 --profile .local/configs/c500.toml --mode stream --output .local/c500-stream.json
python -m scripts.experiments.lesson0402 --profile .local/configs/c500.toml --mode stream --requests 16 --concurrency 4 --output .local/c500-c4.json
```

## 3. 验收

分别填写镜像与版本检查结果、平台探针、离线四条 ID、在线四条 ID 与并发四时的完整请求数。`configuration_complete` 只说明配置项齐全。`execution.status=consistent` 表示这批输出符合脚本的重复性要求。流客户端不检查远端卡名，必须附同一服务进程的引擎日志。失败也保留退出码和原始报告，转入 4.3 做对照。
