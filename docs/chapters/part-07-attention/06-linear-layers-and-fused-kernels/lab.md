# 7.6 实验 · 从向量加到注意力逐级检查尾块与步长，计时小算子

[正文](README.md) · [参考实现](../../../../zero2vllm/reference/kernel_primitives.py) · [命令入口](../../../../scripts/experiments/lesson0706.py) · [单元测试](../../../../tests/reference/test_kernel_primitives.py) · [默认结果](results/cpu-summary.json)

从仓库根目录运行，默认路径只用 Python 3.11+ 标准库。

```bash
python -m scripts.experiments.lesson0706
python -m unittest tests.reference.test_kernel_primitives -v
```

默认写入 `.local/runs/part-07-attention/06-linear-layers-and-fused-kernels/summary.json`。用 `--output` 指定单独文件，保留各组结果。非法输入如 `--tile 0` 应以退出码 2 结束。

## 1. 分级验收

| 检查 | 默认结果 | 若失败先看 |
| --- | --- | --- |
| 向量加 | `checksum=12297`，`untouched=4099`，`masked_lanes=1` | 逻辑长度与步长 |
| 归约 | [0.5,0.5,0] | 掩码何时生效 |
| 点积 | 两行为 [4,4]、[2,5] | 收缩轴尾部与转置 |
| 注意力 | 首行约 [1.644924,−0.644924] | 右对齐掩码与缩放 |

```bash
python -m scripts.experiments.lesson0706 --tile 1 --stride 1 --output .local/unit.json
python -m scripts.experiments.lesson0706 --tile 8 --stride 3 --output .local/stride.json
python -m scripts.experiments.lesson0706 --tile 128 --stride 2 --output .local/wide.json
```

CPU 的 `--tile` 范围 1 到 256，`--stride` 范围 1 到 16，仅作用于向量加。第二组应遮掉 5 个尾部位置，留空 8198 个物理槽。矩阵和注意力结果不随块宽改变。注意力对照在舍入前检查绝对误差 $10^{-12}$，JSON 保留 9 位小数。

## 2. 只计时一个算子

```bash
python -m scripts.experiments.lesson0706 --repeats 21 --output .local/add-time.json
```

`--repeats` 为 0 到 100，0 时只做数值验证。向量加先预热一次，随后用 `perf_counter_ns` 计入列表分配、按步长读写及返回对象释放，输入构造和写文件在区间外。[一次 CPU 样本](results/cpu-timing.json) 在 Windows、Python 3.12.10、Intel64 Family 6 Model 181 上取 21 次中位数 491.6 微秒。Python 对象与解释器循环占用时间，不能据此估算 GPU 访存带宽。

## 3. 可选设备练习

在已有匹配设备、PyTorch 与 Triton 的环境中，把以下代码保存为独立 Python 文件运行。默认标准库实验不导入这些包。这里采用正步长的一维视图，基础数组均从第 0 个元素开始。

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add(x, y, z, n, sx, sy, sz, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < n
    a = tl.load(x + i * sx, mask=live, other=0.0)
    b = tl.load(y + i * sy, mask=live, other=0.0)
    tl.store(z + i * sz, a + b, mask=live)


n = 4099
x = torch.arange(2 * n, device="cuda", dtype=torch.float32)[::2]
y = torch.ones(n, device="cuda")
storage = torch.full((2 * n,), float("nan"), device="cuda")
z = storage[::2]
grid = (triton.cdiv(n, 128),)


def launch():
    add[grid](x, y, z, n, x.stride(0), y.stride(0), z.stride(0), BLOCK=128)


launch()
torch.testing.assert_close(z, x + y)
assert torch.isnan(storage[1::2]).all().item()
for _ in range(20):
    launch()
torch.cuda.synchronize()
start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
start.record()
for _ in range(200):
    launch()
stop.record()
stop.synchronize()
print("ms per launch", start.elapsed_time(stop) / 200)
```

记录设备与软件版本、步长、块宽和多组时间。事件包围同一流中的 200 次发射，可能含发射间空隙，排除了初次编译。若比较框架原语，也预分配同样步长的输出。先过逐项和空隙检查，再扫 4096、4099 与大数组。此处未执行设备代码。

## 4. 延伸

依次对照 [Triton 向量加](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)、[行 softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)、[矩阵乘](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) 和[融合注意力](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)。每一级交付一个正常输入、一个不整除的输入、参考误差和失效掩码的反例。
