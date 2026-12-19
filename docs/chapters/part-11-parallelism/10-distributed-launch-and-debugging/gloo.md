# 11.10 四进程实验 · 在发起归约前发现元素个数不一致

[正文](README.md) · [离线故障记录](lab.md) · [完整程序](examples/check_launch.py) · [多机命令](source-walk.md)

离线实验已经给出一个线索，rank 2 准备求和的张量长度是 1，rank 3 却报了 2。如何证明两个真实进程也能在进入错误的归约之前发现分歧？这次让四个 CPU 进程真的交换数据。

## 一台机器，两个组，三轮探测

在仓库根目录使用带 Gloo 的 CPU 版 PyTorch。可沿用 [11.1 的安装步骤](../01-parallel-dimensions-and-communication-basics/distributed-lab.md)。本课自动检查使用 Linux、Python 3.11 和 PyTorch 2.7.1 CPU。下面的 Bash 命令只在本机回环网络上启动四个进程，确保主端口空闲。

```bash
GLOO_SOCKET_IFNAME=lo python -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29510 \
  docs/chapters/part-11-parallelism/10-distributed-launch-and-debugging/examples/check_launch.py
```

实际启动只有一台机器，四个进程的本地编号为 0、1、2、3。用全局编号把它们分成两个逻辑流水线阶段。多进程输出次序可能不同，按 rank 抄回表格。

| rank | TP 伙伴 | 第 0、1、2 轮结果 | PP 标记 |
| --- | --- | --- | --- |
| 0 | 1 | [3, 3, 3] | 发送 100 给 2 |
| 1 | 0 | [3, 3, 3] | 发送 101 给 3 |
| 2 | 3 | [7, None, 7] | 从 0 收到 100 |
| 3 | 2 | [7, None, 7] | 从 1 收到 101 |

四人都应打印 `PASS`。把第二轮的 `None` 和第三轮的 7 连起来看。第二轮双方发现参数不一致，共同跳过了有问题的操作。没有向 Gloo 提交不等长的求和，也没有让一个成员自行离开，第三轮才得以继续。

## 对照代码检查四个细节

1. **建组顺序。** 所有人都依次调用 `new_group([0,1])` 和 `new_group([2,3])`，只保存自己所在组的句柄。若每个 rank 只调用自己参加的那次建组，已经违背[默认建组约定](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/distributed/distributed_c10d.py#L4987-L5006)。
2. **先交换等长描述。** `guarded_sum` 固定为 int32 SUM。每人把 `[轮次, 元素数]` 编成两个 int64，先做[组内 All-Gather](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/distributed/distributed_c10d.py#L3642-L3678)。rank 2 和 3 在第二轮都看到 `[1,1]` 和 `[1,2]`，因此两边能做出相同决定。描述本身必须遵循同一通信约定。
3. **单独验证点对点关系。** 两个 TP 组都结束后，全局同步，再让阶段 0 的成员发送各自的编号标记。阶段 1 指定对应的全局源 rank。若只发两份相同的 3，即使把两个来源认反了，也很难从值看出来。这里传的是检查标记，没有运行真实模型层。
4. **退出也有次序。** 所有人完成传输后再释放 TP 子组，最后释放默认组。一次成功要检查各个 worker 的结果、进程退出码与启动命令是否返回。

这种检查能发现**已经到场的成员**之间的描述分歧。若 rank 3 提早退出，rank 2 可能直接停在描述交换。拿掉离线记录中的退出事件，重做[盲判实验](lab.md)，就能说明为什么还要查 worker 退出码。这种额外集合通信适合调试，不宜直接加进每层的正常解码路径。

两个实验的证据边界也不同。这里可以验证真实的单机进程组、组内求和以及 0→2、1→3 两条消息的配对。跨节点地址、RDMA、GPU P2P 与 NCCL 仍需在实际部署环境分开检查。
