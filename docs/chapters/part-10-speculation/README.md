# Part 10 · Speculative Decoding 推测解码

[课程总目录](../README.md) · [学习路线](../learning-paths.md)

前置知识：Part 1、3、5、6。

**正文已发布 9/9 节。** 本篇提供 CPU 实验、固定版本源码导读与单卡实验步骤。表中「进度」包含设备验收，A100、C500 的性能结论仍待实测。

从 10.1 学习推测解码的概率和提交规则。三词表 CPU 实验、固定源码导读和参考答案已完成。 [10.1 正文](01-drafting-verification-and-rejection-sampling/README.md) · [CPU 实验](01-drafting-verification-and-rejection-sampling/lab.md)

10.2 比较 N-gram 与 Suffix 的候选选择、命中率和实际推进。CPU 实验已验证，A100 和 C500 的设备结果待实测。 [10.2 正文](02-n-gram-and-suffix-methods/README.md) · [单卡实验](02-n-gram-and-suffix-methods/gpu-lab.md)

10.3 以 Qwen3-8B 和 Qwen3-0.6B 为例，介绍独立草稿、词表对齐、显存账本及 K 的成本折中。已验证 CPU 对照，A100 和 C500 的实验步骤已给出。 [10.3 正文](03-separate-draft-models/README.md) · [单卡实验](03-separate-draft-models/gpu-lab.md)

10.4 从 EAGLE 的移位特征讲到 EAGLE3 的多层融合和 training-time test。用 CPU 复算树验证，用固定 vLLM 源码核对实际执行的候选链。 [10.4 正文](04-eagle-and-eagle3/README.md) · [单卡实验](04-eagle-and-eagle3/gpu-lab.md)

10.5 用 DeepSeek-V3 讲 MTP 如何训练，再打开 Qwen3.5 的权重索引，找出一个模块如何接连提议两个 token。CPU 实验展示保留错误状态后，输出从哪一步开始分叉。 [10.5 正文](05-mtp-and-native-multi-token-prediction/README.md) · [CPU 实验](05-mtp-and-native-multi-token-prediction/lab.md) · [单卡实验](05-mtp-and-native-multi-token-prediction/gpu-lab.md)

10.6 比较 MLP、Medusa、PARD、DFlash 与 DSpark。用同一张分数表观察前一项怎样影响后一项，再查 vLLM 的配置和执行类。 [10.6 正文](06-other-draft-methods-and-parallel-proposals/README.md) · [CPU 实验](06-other-draft-methods-and-parallel-proposals/lab.md) · [源码导读](06-other-draft-methods-and-parallel-proposals/source-walk.md)

10.7 从七个候选中选出值得验证的前缀。先手算两条请求如何分享四个名额，再改变到达率，观察排队时间和 P99。 [10.7 正文](07-dynamic-speculation-and-adaptive-verification/README.md) · [CPU 实验](07-dynamic-speculation-and-adaptive-verification/lab.md) · [单卡实验](07-dynamic-speculation-and-adaptive-verification/gpu-lab.md)

10.8 用一次拒绝追踪下一轮的 KV 写入，再用两条请求定位图回放中的错误槽号。单卡实验按取消、复用、重试的顺序检查输出。 [10.8 正文](08-speculation-caching-and-execution-combinations/README.md) · [CPU 实验](08-speculation-caching-and-execution-combinations/lab.md) · [源码导读](08-speculation-caching-and-execution-combinations/source-walk.md) · [单卡实验](08-speculation-caching-and-execution-combinations/gpu-lab.md)

10.9 用两条请求解释接受率从 85% 提高到 100% 后为何反而慢了 36 ms。再用请求日志核对 vLLM 计数，从交付时间算出达标吞吐。 [10.9 正文](09-acceptance-rates-and-actual-gains/README.md) · [CPU 实验](09-acceptance-rates-and-actual-gains/lab.md) · [源码导读](09-acceptance-rates-and-actual-gains/source-walk.md) · [消融报告](09-acceptance-rates-and-actual-gains/ablation.md)

## 本篇章节

<!-- BEGIN part-index -->

| 节 | 课程 | 验收产出 | 实验验收 | 正文 |
| --- | --- | --- | --- | --- |
| 10.1 | [Draft、Verify 与拒绝采样](01-drafting-verification-and-rejection-sampling/README.md) | 三词表精确分解、六条固定轨迹、两 token 联合分布与 vLLM v0.34.0 源码追踪 | ✅ | 完整课程 |
| 10.2 | [N-gram 与 Suffix](02-n-gram-and-suffix-methods/README.md) | 复算三窗口提议，比较重复与开放负载的命中、接受和提交，核对 vLLM v0.34.0 源码 | 🧩 | 完整课程 |
| 10.3 | [独立 Draft Model](03-separate-draft-models/README.md) | 复算 K=1/2/4/8 的 Greedy 对照，核对 vLLM v0.34.0 调用链与单卡实验 | 🧩 | 完整课程 |
| 10.4 | [EAGLE 与 EAGLE3](04-eagle-and-eagle3/README.md) | 复算五节点树的因果掩码与 Greedy 提交，追踪 vLLM v0.34.0 特征采集和 draft 映射 | 🧩 | 完整课程 |
| 10.5 | [MTP 与模型原生多 token 预测](05-mtp-and-native-multi-token-prediction/README.md) | 手算三轮 MTP 验证，复现拒绝后的状态错误，核对 vLLM v0.34.0 和 Qwen3.5 权重索引 | 🧩 | 完整课程 |
| 10.6 | [其他草稿与并行提案](06-other-draft-methods-and-parallel-proposals/README.md) | 复算并行草稿的首次拒绝，核对 vLLM v0.34.0 方法注册和 Qwen3-4B 的 DSpark 配置 | 🧩 | 完整课程 |
| 10.7 | [动态推测与自适应验证](07-dynamic-speculation-and-adaptive-verification/README.md) | 手算两条请求的验证预算，改变 QPS 对照起草量、送验量、接受数与 P95/P99 | 🧩 | 完整课程 |
| 10.8 | [推测的缓存与执行组合](08-speculation-caching-and-execution-combinations/README.md) | 复现回退错误和迟到回调，核对两次图回放的槽号，设计取消、复用与重试对照 | 🧩 | 完整课程 |
| 10.9 | [接受率与真实收益](09-acceptance-rates-and-actual-gains/README.md) | 复算七轮验证的接受率，找出起草成本临界点，按同一负载提交消融报告 | 🧩 | 完整课程 |

<!-- END part-index -->
