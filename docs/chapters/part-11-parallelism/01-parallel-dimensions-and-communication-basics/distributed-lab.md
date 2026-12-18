# 11.1 多进程实验 · 同样四个数，为什么求和得到了两份答案

[本节正文](README.md) · [集合通信手算](collectives.md) · [实验代码](examples/check_groups.py) · [vLLM 源码导读](source-walk.md)

一条请求有两个分片，分别贡献 `[1, 2, 3, 4]` 和 `[10, 20, 30, 40]`。它们相加应当得到 `[11, 22, 33, 44]`。可另一段程序把同一条 `all_reduce` 跑完，结果却是 `[30, 60, 90, 120]`。两次通信都成功，连形状和数据类型都完全相同。究竟换了哪一个参与者？

这个实验用一台有 Python 的电脑，启动两个或四个独立进程。Gloo 在 CPU 张量之间真正交换数据。每个进程从已经算好的线性层部分和出发，不下载模型，不要求 GPU。

**验证范围**　本地在 Windows、Python 3.12.10、PyTorch 2.11.0+cpu 上用独立子进程设置各自的 rank 和会合地址，跑通了 2 进程与 4 进程两组 Gloo 通信。下文给出 Linux 上使用课程固定版本的启动方法，检查相同的组内编号与张量结果。

## 1. 先跑两个进程

以下以 Linux、Python 3.11 和 PyTorch 2.7.1 CPU 为例。在仓库根目录执行。已有支持 Gloo 的 PyTorch 环境可以跳过创建环境和安装步骤。[官方历史版本页](https://pytorch.org/get-started/previous-versions/#v271)列出了 CPU 包对应的索引。

```bash
python3.11 -m venv .local/gloo-1101
source .local/gloo-1101/bin/activate
python -m pip install torch==2.7.1 numpy==2.2.6 --index-url https://download.pytorch.org/whl/cpu
python -c "import torch, torch.distributed as d; print(torch.__version__, d.is_available(), d.is_gloo_available())"
```

最后两项都应为 `True`。接下来在同一个终端执行。

```bash
PROBE=docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/examples/check_groups.py
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 "$PROBE"
```

[`python -m torch.distributed.run` 与 `torchrun`](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/distributed/run.py#L9-L68) 都会启动工作进程。`--standalone` 为这次单机运行安排会合地址，`--nnodes=1` 指一台主机，`--nproc-per-node=2` 让脚本在这台主机上执行两次。启动器给两个进程不同的 `RANK`，两个进程读到的 `WORLD_SIZE` 都是 2。

忽略启动器日志，预期看到下面两行。按 `rank` 读，进程的打印先后不固定。

```text
rank=0 tp_rank=0 dp_rank=0 tp_sum=[11, 22, 33, 44] dp_sum=[1, 2, 3, 4] PASS
rank=1 tp_rank=1 dp_rank=0 tp_sum=[11, 22, 33, 44] dp_sum=[10, 20, 30, 40] PASS
```

只有一份请求副本，两个 rank 共同算这一份。TP 组为 `[0, 1]`，两个 DP 组分别为 `[0]`、`[1]`。单成员组内的 SUM 保留原值。单看两进程实验容易把「所有 rank 相加」当作 TP 的定义，因为这里 TP 组刚好覆盖整个世界组。多加一份副本就能分清。

## 2. 再给另一份请求分配两个进程

从正文的八个 rank 中选出一个流水线阶段，保留全局 rank 0、1、4、5。这里独立启动一项四进程作业，按顺序重新编号为 0、1、2、3。前面的两进程实验只取原来的 4 和 5，独立编为 0 和 1。一次作业中的全局编号只在该作业内解释。

| 正文 rank | 四进程 rank | 请求副本 | 持有的部分和 | TP 组 | DP 组 |
| ---: | ---: | ---: | --- | --- | --- |
| 0 | 0 | 0 | `[3, 6, 9, 12]` | `[0, 1]` | `[0, 2]` |
| 1 | 1 | 0 | `[20, 40, 60, 80]` | `[0, 1]` | `[1, 3]` |
| 4 | 2 | 1 | `[1, 2, 3, 4]` | `[2, 3]` | `[0, 2]` |
| 5 | 3 | 1 | `[10, 20, 30, 40]` | `[2, 3]` | `[1, 3]` |

先把手指放在 rank 3 的这一行。沿 TP 组找到 rank 2，第一列相加是 $10+1=11$。沿 DP 组找到 rank 1，第一列变成 $10+20=30$。开头多出来的 19 源于把参与者 2 换成了 1。两次都恰好有两个进程参与。

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 "$PROBE"
```

若单机上一直停在会合阶段，可以用下面的 Linux 命令限定为本机回环接口，明确指定空闲端口。课程的 [Linux 自动检查](../../../../.github/workflows/reference-tests.yml)也采用这种方式，两进程用 29502，四进程用 29504。

```bash
GLOO_SOCKET_IFNAME=lo python -m torch.distributed.run --nnodes=1 --nproc-per-node=4 \
  --master-addr=127.0.0.1 --master-port=29504 "$PROBE"
```

这里有两项独立设置。[启动器的会合地址和端口](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/distributed/run.py#L571-L590)让进程找到彼此，[`GLOO_SOCKET_IFNAME`](https://docs.pytorch.org/docs/2.7/distributed.html#choosing-the-network-interface-to-use)选择 Gloo 传输使用的接口。同一台机器上并发运行多组实验时，各组应使用不同的空闲端口。跨主机运行时，其他机器无法通过本机的 `127.0.0.1` 连接进来。

```text
rank=0 tp_rank=0 dp_rank=0 tp_sum=[23, 46, 69, 92] dp_sum=[4, 8, 12, 16] PASS
rank=1 tp_rank=1 dp_rank=0 tp_sum=[23, 46, 69, 92] dp_sum=[30, 60, 90, 120] PASS
rank=2 tp_rank=0 dp_rank=1 tp_sum=[11, 22, 33, 44] dp_sum=[4, 8, 12, 16] PASS
rank=3 tp_rank=1 dp_rank=1 tp_sum=[11, 22, 33, 44] dp_sum=[30, 60, 90, 120] PASS
```

`PASS` 表示脚本验证了两组数各自符合预期。**这层需要的是 `tp_sum`**。`dp_sum` 是特意保留的反例，把两个不同请求的同一个分片相加了。真实推理中这一步没有理由把两个请求混在一起。脚本让每个组的所有成员都执行相同操作，可以安全复现数值错误，无需故意让某个进程缺席。

## 3. 跟 rank 2 读代码

### 同一个进程有几个编号

`dist.init_process_group("gloo")` 先建默认世界组。四进程这次运行中，`dist.get_rank()` 在 rank 2 返回 2。调用 [`get_rank(group)`](https://docs.pytorch.org/docs/2.7/distributed.html#torch.distributed.get_rank) 时，返回它在指定组内的位置。

| rank 2 查哪个组 | 有序成员 | 返回值 |
| --- | --- | ---: |
| 世界组 | `[0, 1, 2, 3]` | 2 |
| TP | `[2, 3]` | 0 |
| DP | `[0, 2]` | 1 |

`LOCAL_RANK` 表示启动器分配的节点内进程编号。本次单机作业中 rank 2 的 `LOCAL_RANK` 也是 2，不能拿它直接索引长度为 2 的 TP 输入列表。

### 谁需要参加建组

按脚本使用的 [`new_group` 默认同步规则](https://docs.pytorch.org/docs/2.7/distributed.html#torch.distributed.new_group)，世界组内所有进程按相同顺序调用建组函数。即使 rank 2 不属于第一个组，也要进入第一次调用。每个进程保留自己用到的句柄。

```text
全体进程的建组顺序    TP [0,1] → TP [2,3] → DP [0,2] → DP [1,3]
rank 2 保存的句柄        跳过        保存        保存        跳过
```

这里的「跳过」仅指不保存返回的句柄。把 `if rank in members` 移到 `new_group` 调用外面，会破坏所有进程一致的建组顺序。做代码审查时对照上表即可，不要用遗漏参与进程的方法来测试。

### 两个原语分别写到了哪里

```python
gathered = [torch.empty_like(x) for _ in range(dist.get_world_size(tp))]
dist.all_gather(gathered, x, group=tp)

correct = x.clone()
dist.all_reduce(correct, op=dist.ReduceOp.SUM, group=tp)
```

1. [`all_gather`](https://docs.pytorch.org/docs/2.7/distributed.html#torch.distributed.all_gather) 把同组各自的向量放进列表。rank 2 和 rank 3 同时得到 `[[1,2,3,4], [10,20,30,40]]`，下标取的是组内编号。需要一条长度为 8 的向量时，可以再调用 `torch.cat(gathered)`。
2. [`all_reduce`](https://docs.pytorch.org/docs/2.7/distributed.html#torch.distributed.all_reduce) 逐项求和，原地改写 `correct`。每个进程的结果仍只有四项。脚本先做 `clone()`，确保后面用于 DP 对照的输入没有被 TP 归约覆盖。
3. 省略 `group=tp` 会选择默认世界组。若四个进程都这样写，第一项会变成 $3+20+1+10=34$。两进程时这个错误恰好被掩盖了。仅检查长度为 4 也找不出来。

**再算一次容量。** 脚本选用 64 位整数，4 个元素在每个进程占 32 字节。`gathered` 两条输出的张量数据合计 64 字节，`correct` 的数据占 32 字节。这里算的是输出张量存储量。要算发送字节，还需要知道通信算法、组大小，以及是否包含本地拷贝与协议开销。对照[集合通信手算](collectives.md)逐项填表，切勿把本实验的运行时间换算成 GPU 链路带宽。

### 为什么最后还要等一次

四个进程算出正确结果时，最后一组通信已经返回，但各个进程可能还在释放不同的组。这个小实验让所有进程先在世界组会合，再依次释放自己参加的 DP、TP 子组。每一阶段都用世界组的 `barrier()` 等待其余进程，最后才[释放默认进程组](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/distributed/distributed_c10d.py#L2094-L2161)。这是演示程序的收尾顺序，无需在模型每一层中加屏障。

看到 `PASS` 代表该进程通过数值检查，且已从销毁通信组的调用返回。还要检查启动器的退出码为 0。若长时间没有返回，脚本会在 90 秒时打印调用栈，先看是卡在建组、交换数据、等待其他成员还是释放资源。

## 4. 复核与排查

| 现象 | 从哪里开始查 |
| --- | --- |
| 直接运行脚本就退出 | 让 `torchrun` 启动 2 或 4 个进程。单独设置 `WORLD_SIZE` 不会启动其余进程 |
| Gloo 不可用 | 回到安装步骤检查 Python 解释器与 `is_gloo_available()`。标准库实验仍可独立完成 |
| 初始化阶段超时 | 先排查工作进程是否都成功导入 PyTorch，同机进程是否能建立本地 TCP 连接。记录最早失败的进程及其错误 |
| 建组后超时 | 列出各 rank 调用 `new_group` 的完整顺序，再在同一组内逐项比对通信原语、顺序、张量形状和类型 |
| 所有通信完成，某行数值不一致 | 反查组成员、输入归属、是否误用世界组、是否原地覆盖了下一次通信的输入 |

验收时保留版本、启动命令、进程退出状态与每个 rank 的 `PASS` 行。再写出 rank 2 在两组里的位置，并解释 rank 3 的第一项为什么可能出现 11、30 或 34。

若只有单张 A100 或单张 C500，完成上面两组 CPU 实验即可。验证跨卡路径需要同一软件栈下的多张卡，分别记录设备、通信库、实际后端、进程与设备的映射，再复核张量结果和时间线。这里没有调用 NCCL 或 MACA 平台的设备通信库，也没有跨卡性能数据。
