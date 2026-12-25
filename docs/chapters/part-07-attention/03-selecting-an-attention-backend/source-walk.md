# 7.3 源码导读 · 找到决定去留的那一行

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/attention_capabilities.py)

以下链接固定到 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）。

## 1. 区分注册和选中

[后端注册名](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/registry.py#L41-L76) 把若干枚举映射到实现路径。另看 [FlexAttention 与 CPU 入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/registry.py#L147-L165)。声明一个名称不会立即导入并执行该类。[选择参数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/selector.py#L109-L141) 中，用户显式指定块长时才把对应数值传给这段筛选。`None` 和恰好等于后续默认值的显式输入要分栏记录。

[按层类型覆盖和平台调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/selector.py#L180-L228) 允许按类型覆盖全局设置。留意缓存选择入口与解析后的类。遇到混合架构时取实际层类型逐一核对，不能只用第一层日志。

## 2. 为什么显式失败，自动能跑

[公共配置校验](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backend.py#L282-L353) 返回多条原因。除实验的四列，还看 MLA、稀疏、滑窗、每头量化、设备能力和上下文并行等。[CUDA 候选循环与显式分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/cuda.py#L428-L492) 在自动路径收集失败候选，显式无效时抛错。[自动决策](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/cuda.py#L494-L550) 对有效候选按优先级选择，并处理显式块大小排除更高优先级候选的情况。

[AttentionCGSupport](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backend.py#L550-L562) 描述四种图支持等级。将其与实验的 always、uniform、single、never 一一对应。它不提供已经发生图重放的证据。

## 3. 不要把 CUDA 分支复制到其它平台

- [CPU 平台](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/cpu.py#L148-L197) 先拒绝稀疏请求，MLA 还会检查 AMX 条件，普通路径对部分显式选择会记录日志再走 CPU 实现。
- [ROCm 初始列表](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/rocm.py#L536-L575) 根据稀疏、MLA、AITER 和连接器组织候选。继续查 [后续调整](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/rocm.py#L746-L797)，初始列表仍可能变化。
- [XPU 平台](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/xpu.py#L144-L178) 先查特殊 KV 格式，再分流稀疏与 MLA。先确定哪条提前返回，再追后面的校验。

交付一张调用表，至少写出请求的名字、最后的类、淘汰原因、形状等级和本批图状态。
