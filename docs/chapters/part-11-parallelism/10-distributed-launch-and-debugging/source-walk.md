# 11.10 源码导读 · 从启动参数追到第一个失败的 worker

[正文](README.md) · [CPU 实验](lab.md) · [练习](exercises.md)

以下 vLLM 链接固定到 [v0.34.0 对应提交](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)，核对日期为 2026-12-19。只追踪 V1、单副本、非弹性路径。实机命令是 Linux Bash 模板，没有在 A100、C500 或多机环境执行。CUDA、NCCL 和 `nvidia-smi` 部分仅面向 NVIDIA 示例。其他平台请分别核对设备枚举、互连工具、通信后端和插件版本。

## 1. 先看选择分支，再决定每台机器运行几条命令

[ParallelConfig 计算进程数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1057-L1066)时先乘 PP、TP、PCP，外部启动器还乘 DP。普通多机配置在[解析节点选项](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L2424-L2455)时用含 DP 的总数检查能否均分、节点编号是否越界。`W=4` 时把 `--nnodes` 写成 3 会在这里失败。两台机器都写 `--node-rank 0` 却可能各自通过范围检查，仍须把两份配置放在一起查重。

[默认后端选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L1143-L1207)值得逐行读。CUDA 路径显式给出多个节点时可选到 `mp`。没给出多节点布局、单机设备数小于需求时，默认选择逻辑可能直接抛错。即使安装了 Ray，也要确认后端与集群。向下跟到 [Executor.get_class](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/abstract.py#L65-L92)，核对最终是 `MultiprocExecutor`、`RayExecutorV2` 还是 `ExecutorWithExternalLauncher`。下面三套示例独立使用。

### 路线 A · 两台机器各启动一次 mp

先在两边准备同一镜像、依赖与模型文件。示例假设 `/models/demo` 是两边都已存在、支持 TP=2 与 PP=2 且能装下的本地模型目录。甲乙分别有两张空闲且分配给本作业的可见 GPU。把示例私网 IP 和端口换成实际值，内部网络需要隔离且双向可达。先在两边的工作容器内记录以下信息。

```bash
vllm --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
nvidia-smi -L
nvidia-smi topo -m
ip -br addr
df -h /dev/shm
```

甲机启动 API 和本地 worker。这里 HTTP 仅监听甲机回环地址。

```bash
VLLM_HOST_IP=10.0.0.10 vllm serve /models/demo \
  --host 127.0.0.1 --port 8000 --distributed-executor-backend mp \
  --tensor-parallel-size 2 --pipeline-parallel-size 2 \
  --nnodes 2 --node-rank 0 --master-addr 10.0.0.10 --master-port 29501
```

甲机启动后就到乙机运行下面这条。若等到甲的模型就绪才去启动乙，甲可能一直在等乙。

```bash
VLLM_HOST_IP=10.0.0.11 vllm serve /models/demo \
  --headless --distributed-executor-backend mp \
  --tensor-parallel-size 2 --pipeline-parallel-size 2 \
  --nnodes 2 --node-rank 1 --master-addr 10.0.0.10 --master-port 29501
```

对照[上游多机示例](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/parallelism_scaling.md#L139-L159)和 [run_headless](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/cli/serve.py#L218-L233)。乙机启动执行器并在当前线程监控本地 worker。核对[进程编号计算](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L212-L243)，乙机起始编号为 `2×1=2`，再加本地编号 0、1 得到全局 2、3。

服务就绪后，在甲机用另一个终端发一条短请求。先取模型名，再提交生成请求。检查 HTTP 成功、输出数组非空、生成结果与该模型基线相符。这里只用于本地冒烟测试。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/models/demo","prompt":"1, 2, 3,","temperature":0,"max_tokens":4}'
```

若第一条返回的服务模型名有变化，按 `data` 中对应模型的 `id` 修改第二条。API 可访问但一发请求就挂起时，把首次请求的所有进程日志与初始化日志分开保留。

### 路线 B · 一个已建好的 Ray 集群，提交一次服务

按[上游集群说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/parallelism_scaling.md#L79-L128)准备同一受信任私网内的两节点集群。这里假定当前容器已连接到目标 Ray 集群，具备 Ray 状态查询依赖。集群启动时分别设置每台机器的 `VLLM_HOST_IP`，确认与 Ray 记录的地址一致。见[多网卡排查说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/serving/distributed_troubleshooting.md#L5-L11)。

```bash
ray status
ray list nodes
vllm serve /models/demo --host 127.0.0.1 --port 8000 \
  --distributed-executor-backend ray \
  --tensor-parallel-size 2 --pipeline-parallel-size 2
```

这里不传 `--nnodes 2`。先用前两条命令确认节点和 GPU 资源，再执行第三条。若一直在等 placement group（一次申请的一组资源包），读 [initialize_ray_cluster](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/ray_utils.py#L329-L384)。已有资源组时会核对可用设备包数。新建时按 `world_size` 申请，默认用 `PACK`，进入[资源等待循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/ray_utils.py#L201-L237)。此时还没开始用模型做 TP 求和。

在 [RayExecutorV2](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/ray_executor_v2.py#L410-L448) 中，先发现每个 actor 在哪台机器、获配哪些物理卡，再算本地编号。由第一个 actor [建立 TCPStore 并取得端口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/ray_executor_v2.py#L130-L142)。所以不能拿路线 A 的 `29501` 去推定 Ray 作业的会合点，也不能假设 Ray 调度恰好复现正文的两两布局。

### 路线 C · torchrun 启动离线推理

下面切换为**单节点四卡**，在对应版本的 vLLM 源码根目录运行。先读[上游示例](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/examples/features/torchrun/torchrun_example_offline.py#L3-L45)。它使用指定模型，需预先具备这份权重和相应访问权限，或在示例副本中改为兼容的本地模型并核对长度和显存。

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 torchrun --standalone --nproc-per-node=4 \
  examples/features/torchrun/torchrun_example_offline.py
```

[外部执行器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/uniproc_executor.py#L161-L207)用 `env://`，读取 `RANK` 与 `LOCAL_RANK`。同时核对启动器给的 `MASTER_ADDR`、`MASTER_PORT` 与 `WORLD_SIZE`。本例四份脚本都调用 `generate`，使用相同的提示词、采样设置和种子，只有打印按 rank 筛选。若只让 rank 0 调用 `generate`，其他三个进程便可能缺席接下来的通信。不要在这里给每个进程再启动一套四卡 `mp`。

## 2. 两个容易误读的初始化日志

需要复现时，按[上游日志说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/usage/troubleshooting.md#L33-L41)，在两边的启动命令前临时加 `VLLM_LOGGING_LEVEL=DEBUG`。记录同一次启动的节点、PID、全局与本地编号，保留出错前后的上下文。日志可能包含内部地址和请求信息，分享前先脱敏。

**看到初始化地址，先查打印的位置。** [mp 初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L176-L201)准备了初始方法以及消息队列地址。进入 [init_distributed_environment](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1843-L1885) 时先打印参数，随后普通多机 `mp` 分支才用 `master_addr` 和 `master_port` 改写会合方法。若前一行显示文件地址，仍要核对后一分支和[实际进程组初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L1961-L1989)的入参。还要检查队列公布的 `mq_connect_ip` 对远端是否可达。

**看到一个 READY，先查谁准备好了。** [GPU worker 选择设备并初始化分布式环境](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu_worker.py#L451-L512)后，继续[加载权重和准备消息队列](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L813-L840)。[子进程发送 READY](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L1062-L1097)后还有队列握手。[父进程等待本地 worker](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L920-L955)报初始化失败时，向前找子进程的首条异常。稳定运行后再断开，分别读 [mp 的存活监控](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L388-L414)或 [Ray 的监控](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/ray_executor_v2.py#L487-L531)，从死亡进程编号回到它的日志。

## 3. 确认超时属于哪一层

沿 [worker 环境初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu_worker.py#L1842-L1864) 看世界组，再按 [TP 分组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2155-L2187)与 [PP 分组](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L2294-L2315)核对伙伴。本例 TP 是 `[0,1] [2,3]`，PP 是 `[0,2] [1,3]`。普通 [new_group 分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/parallel_state.py#L499-L519)为一组成员分别创建设备组和 CPU 组。相同的成员名单可以对应不同后端。

| 等待对象 | 对应设置与证据 |
| --- | --- |
| Ray 分配资源 | 查上面的 placement group 循环与集群状态 |
| 初始化、设备进程组操作 | [CLI](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/engine/arg_utils.py#L1190-L1201) 中的 `--distributed-timeout-seconds`，从秒转换成 `timedelta`。检查当前使用的进程组和调用路径 |
| CPU 协调组 | `--cpu-distributed-timeout-seconds`，见[两个读取函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/utils.py#L652-L672)与[配置默认值](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/parallel.py#L402-L410)。未指定时核对实际 PyTorch 版本的默认值 |
| mp 执行器等模型调用返回 | [execute_model](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L430-L441)传入 `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`，在[读取回复队列](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/multiproc_executor.py#L522-L534)时可能抛出 RPC 超时 |
| 客户端等首字节 | 看请求排队、首次编译、预填充进度、代理及客户端的超时时间，不能从 HTTP 错误反推具体集合通信 |

调大某一层的等待时间前，先确认对应进程还在推进、进入同一组操作且只是耗时超预算。记录调整前后的完成时间和结果。即使延长进程组等待，执行器或客户端也可能更早退出。

## 4. 用最小通信程序缩小范围

以下是独立的可选探针。将代码保存到两机相同工作目录的 `probe.py`，在独立测试作业中运行。由 [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) 分配进程。先用 Gloo 在 CPU 求和，再单独换成 PyTorch NCCL 在 GPU 求和。每次只测一种后端。探针不初始化 vLLM。

```python
import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist

backend = sys.argv[-1]
local = int(os.environ["LOCAL_RANK"])
device = "cpu"
if backend == "nccl":
    torch.cuda.set_device(local)
    device = f"cuda:{local}"
dist.init_process_group(backend, timeout=timedelta(seconds=90))
rank, size = dist.get_rank(), dist.get_world_size()
try:
    for seq in range(2):
        x = torch.tensor([rank + 1], dtype=torch.int32, device=device)
        print(rank, local, backend, seq, "enter", flush=True)
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        value = x.item()
        expected = size * (size + 1) // 2
        if value != expected:
            raise RuntimeError(f"rank {rank}: expected {expected}, got {value}")
        print(rank, local, backend, seq, "done", value, flush=True)
finally:
    dist.destroy_process_group()
```

先在各自单机运行，每次两个进程，两轮都应输出 3。

```bash
torchrun --standalone --nproc-per-node=2 probe.py gloo
NCCL_DEBUG=INFO torchrun --standalone --nproc-per-node=2 probe.py nccl
```

再改为两节点各一个进程。甲设置 `NODE_RANK=0`，乙设置 `NODE_RANK=1`，两边使用相同且空闲的主端口。各自执行下列命令，依然期望两轮都得到 3。把最后的 `nccl` 同时改成 `gloo` 可测跨机 CPU。这里算的是**整个探针进程组**的和，若两机各改成两个进程，应得到 10，与正文的两个 TP 子组有别。90 秒是本次探针的进程组示例预算，启动器本身的会合另有等待机制。

```bash
NCCL_DEBUG=INFO torchrun --nnodes=2 --nproc-per-node=1 \
  --node-rank="$NODE_RANK" --master-addr=10.0.0.10 --master-port=29601 \
  probe.py nccl
```

进一步按[上游通信自检](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/usage/troubleshooting.md#L85-L177)分别验证 vLLM 通信器和 CUDA Graph。多网卡时比对[网络配置说明](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docs/usage/troubleshooting.md#L73-L78)与实际日志。确认接口名后才考虑分别指定 `GLOO_SOCKET_IFNAME` 和 `NCCL_SOCKET_IFNAME`。例如 Bash 中 `NCCL_SOCKET_IFNAME='=eth0'` 精确选择该接口，前提是容器确实应使用它。网卡选择要在相关 worker 中生效。参阅 [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

最后分清两个开关。[自定义归约做拓扑与 P2P 检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/custom_all_reduce.py#L254-L291)时可能打印禁用警告。这条警告本身不足以判定 NCCL 失败。看 [CUDA 通信器的多条归约路径](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L389-L473)，禁用自定义归约也不能保证每个张量都走同一个替代实现。若隔离单机 NCCL 路径，可临时对照 `NCCL_P2P_DISABLE=1 NCCL_DEBUG=INFO torchrun --standalone --nproc-per-node=2 probe.py nccl`。保留同一设备对和消息大小，检查输出与实际选择的路径，调试完成后恢复原设置。
