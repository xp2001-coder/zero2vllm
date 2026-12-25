# 7.6 源码导读 · 融合算子的输入和副作用

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/kernel_primitives.py)

以下链接固定到 vLLM `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）。

## 1. 从最短的激活开始

[SiluAndMul](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/activation.py#L116-L151) 给出输入末轴宽 2d、输出宽 d 的约定。`forward_native` 对前半做 SiLU，再乘后半。`forward_cuda` 先分配减半后的输出再调用注册算子。若模型权重合并顺序与这个切分相反，应在装载或布局转换时解决，不能靠放宽误差掩盖。

## 2. 沿残差分支追踪 RMSNorm

[RMSNorm 的原生入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/layernorm.py#L79-L106) 在没有残差时调用普通归一化，存在残差时进入带 `maybe_inplace` 的融合路径。核对 epsilon、可选权重和方差宽度，检查调用方使用了哪些返回值。测试前复制原始输入与残差，测试后同时比较归一化结果和应保留的残差和。

## 3. 旋转位置编码可能修改谁

[位置索引与旋转范围](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/rotary_embedding/base.py#L165-L201) 拆开参与旋转的前缀通道与直通尾部，键允许为空。[原生和 CUDA 分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/rotary_embedding/base.py#L203-L248) 还要匹配 sin/cos 缓存与 dtype。原位更新会改变传入的 Q、K。若把同一张量先交给原位实现再交给参考，后者可能多旋转一次。建立两份独立输入后再比较。

## 4. 返回线性层

[线性层后端配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/kernel.py#L379-L408) 同时列出 CUTLASS、FlashInfer、CuTe DSL、Triton 等实现入口。激活融合的类名不足以证明相邻投影也用了同一实现。分别保存投影、尾部处理和后续读者的调用关系，再用设备轨迹检查中间写回是否真的消失。
