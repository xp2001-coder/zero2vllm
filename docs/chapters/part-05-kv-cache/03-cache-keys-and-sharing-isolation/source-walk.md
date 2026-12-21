# 5.3 源码导读 · 从附加字段追到组内查找

[正文](README.md) · [实验](lab.md) · [练习](exercises.md)

以下链接固定到 vLLM v0.34.0。

## 1. 先圈出参与比较的字段

在[多模态遍历](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L542-L583) 追踪 `start_mm_idx`。当媒体结束位置等于块首，当前块无需该媒体。当媒体跨到后一个块时，索引不能提前递增。给起点 5、长度 4 的媒体代入两次，记录 `offset - start_token_idx`。

[LoRA 与嵌入](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L586-L630) 分别取适配器名称和路径、块范围内的张量内容摘要。核对[额外键组装](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L633-L671) 中盐值的条件。空值不注入，首块才直接携带。事件输出和构造查询键属于不同路径，不要反推事件一定包含所有原始字段。

## 2. 哪个初值传给第一块

[种子选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L121-L162) 先看环境配置，未提供时区分哈希类型。[hash_block_tokens](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L703-L733) 给空父键补初值，把 token 序列转成元组，再和附加键一起传入函数。对照[算法配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/cache.py#L267-L284) 核对序列化格式和可选依赖。

## 3. 分清内容与物理对象

在[组键构造](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_utils.py#L64-L84) 找到组号进入索引的位置，再读 [BlockPool.get_cached_block](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/block_pool.py#L175-L202)。传入多个组时要逐组检查，缺一个就不能返回整组命中。实验使用二元比较表达组隔离，只比较同长度的两条轨迹。课程中的 `trace` 主动拒绝空域，便于保证负对照明确，这一限制由实验自行设定。
