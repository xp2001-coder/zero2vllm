# 7.7 源码导读 · 候选为空时到底会不会回退

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/kernel_dispatch.py)

以下链接固定到 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）。

## 1. 先找到配置作用域

[线性后端名称](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/kernel.py#L245-L267) 包含 humming、b12x、flashinfer_b12x 等独立取值。[配置说明与按量化方案覆盖](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/kernel.py#L379-L413) 显示更细的配置可以覆盖全局偏好。[预热调优选项](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/kernel.py#L286-L291) 描述 FlashInfer 和 ROCm 特定功能，各自有作用范围。不能把其中一个当成所有线性内核统一使用的开关。

## 2. 不同量化进入不同列表

[分块 FP8](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/kernels/linear/__init__.py#L494-L520) 中可查到 FlashInfer 与 DeepGEMM 组合类、直接 DeepGEMM、CUTLASS、B12x、Marlin、Humming 等。[混合精度](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/kernels/linear/__init__.py#L539-L549) 列表里另有 Machete。再看 [NVFP4 的候选](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/kernels/linear/__init__.py#L592-L611)。比较具体类与平台键，不要从某一张表抄出全模型排名。

## 3. 三个需要区别的失败点

1. [后端过滤](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/kernels/linear/__init__.py#L394-L443) 若请求的后端没有对应层类型的实现，会发出警告并恢复列表。这里还可看到对 Humming 优先级的调整。实验中的 `preference_absent` 模拟第一种分支。
2. [支持检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/kernels/linear/__init__.py#L651-L673) 先检查禁用列表和设备，再调用 `can_implement` 看具体配置。[scaled-mm 选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/kernels/linear/__init__.py#L710-L745) 中尝试的强制类不满足时还可能继续搜索。已筛出的某个类失败，与该类型没有任何映射含义不同。
3. [混合精度循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/kernels/linear/__init__.py#L919-L959) 按顺序检查禁用、最低能力与实现条件，返回首个通过者。全部失败会把原因带进错误。本实验为了教学会展示同一类的多个原因，真实循环可能已提前跳过。

## 4. 再找一条例外

[NVFP4 初始化](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/kernels/linear/__init__.py#L1200-L1262) 区分 W4A16、W4A4，批不变性设置还可能覆盖后端偏好。强制类不支持时有直接抛错的分支。诊断报告要标明进入的是哪一个初始化函数，避免把一种回退规则推广到所有格式。
