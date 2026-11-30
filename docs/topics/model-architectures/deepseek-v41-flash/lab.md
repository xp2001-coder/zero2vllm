# CPU 实验：跟踪 CSA2 缓存与索引

[返回模型解读](README.md) · [查看实验代码](examples/inspect_cache.py)

这份实验给两个常见的数字找到来源。**890 B/token**描述逻辑全局缓存的大小。**512**描述一层、一个 query 最多选中多少条全局记录。前者用于估算容量，后者用于分析 Attention 的输入。用 Python 3.11+ 标准库即可运行。

## 1. 从层号找到共享关系

在仓库根目录运行这一行命令，查看每层的缓存和索引来源。

```bash
python docs/topics/model-architectures/deepseek-v41-flash/examples/inspect_cache.py --layers
```

先看表中的几行。层号从 0 开始，范围只覆盖 40 层语言主干。

| 层号 | 模式 | 全局 KV / indexer K 来源 | Top-K 来源 |
| --- | --- | --- | --- |
| 0、1 | SWA | — | — |
| 2 | Full | 2 | 2 |
| 3 | Reuse | 2 | 2 |
| 20 | Full | 20 | 20 |
| 24 | Reindex | 20 | 24 |
| 25 | Reuse | 20 | 24 |

第 24 层用自己的 indexer Q 重打分，因此可以换一批全局位置。第 25 层继承这批位置。两层的主 Attention Q 和 SWA KV 仍由各自计算。脚本根据发布配置中的来源层和压缩率重建此表。[技术报告 §2.3.1、§4.2.1](https://arxiv.org/html/2609.19969v1) · [固定版本模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/config.json)

## 2. 数一条记录的字节

全局记录由 main KV latent 和 indexer K 组成。主 Attention 共用一份 512 通道 latent。Indexer 有 32 个 query head，每个全局位置存放一份共享的 128 通道 key。以下账目按每两项 FP4 打包为一个字节计，并计入每组的 scale。 [技术报告 §2.4.4、§4.2.1](https://arxiv.org/html/2609.19969v1) · [官方参考实现中的 Indexer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/model.py)

| 每条记录中的对象 | FP4 数据 | 分组 scale | 合计 |
| --- | ---: | ---: | ---: |
| main KV | 512 × 4 ÷ 8 = 256 B | 每 16 通道 1 字节 E4M3，共 32 B | 288 B |
| indexer K | 128 × 4 ÷ 8 = 64 B | 每 32 通道 1 字节 E8M0，共 4 B | 68 B |

Indexer 使用 MXFP4，main KV 采用独立的 E2M1 + E4M3 布局。第 2、8、14 层每 2 个序列 token 产生一条记录，第 20 层每个 token 产生一条。[OCP MX 规范 §5.2](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [技术报告 §2.4.4](https://arxiv.org/html/2609.19969v1)

设序列长度为 $N$，把四个来源的完整组数乘以每条记录的字节数，得到全局载荷。

$$
B_{global}(N)=(288+68)\bigl(3\lfloor N/2\rfloor+N\bigr).
$$

对于偶数长度，每 token 的逻辑字节数是 $(3/2+1)\times356=890$，与报告口径一致。默认 $N=131072$，输出 `116,654,080 B (111.25 MiB)`。这份账目覆盖完整组的全局载荷。SWA、尚未组成完整组的压缩状态、分页和分配器开销、并行副本及模型权重需要另算。[技术报告 §1、§2.4.4](https://arxiv.org/html/2609.19969v1)

## 3. 候选池与最终选择

`--visible-entries` 指一个 Decoder query 因果可见的全局记录数。这个参数可以独立变化，以便观察索引的搜索范围。第 20 层同时做两项选择，一项选出自己的 Attention Top-512，另一项从打分结果选出最多 2048 个块。每块有 8 个位置，合起来最多 16384 个位置供后续层搜索。每层 Reindex 用自己的分数在池内再选最多 512 个位置。

| 可见全局记录 | 第 20 层搜索域 | 后续 Reindex 搜索域上限 | 每层全局选中数上限 |
| ---: | ---: | ---: | ---: |
| 500 | 500 | 500 | 500 |
| 8192 | 8192 | 8192 | 512 |
| 131072 | 131072 | 16384 | 512 |

表里是逻辑范围，SWA 最多 128 个位置走独立分支。公开的 PyTorch 参考路径会先生成分数张量，再在后续层屏蔽候选池外的分数。要测量是否减少计算及访存，应检查实际后端的候选索引、kernel 输入和 profiler 记录。 [技术报告 §2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2) · [官方参考实现中的分数与掩码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/inference/model.py)

## 练习与答案

1. **当序列只有 5 个 token 时，为什么不能直接乘 890？**

   编码器的三个来源各完成 2 组，Decoder 完成 5 组，总共 11 条记录，即 $11\times356=3916$ B。可用 `--tokens 5` 验证。剩下的编码器 token 留在尚未完成的组中。
2. **第 36 层、37 层分别读哪份 K 和 Top-K？**

   两层均读第 20 层的 indexer K 和 main KV。第 36 层重建自己的 Top-K，第 37 层复用它。用 `--layers` 查看两个来源列。
3. **把可见全局记录从 131072 减到 8192 后，哪些数量变了？**

   加上 `--visible-entries 8192` 复算。Full 的搜索域缩到 8192，Reindex 的候选上限也缩到 8192，Attention 的选中数上限仍为 512。脚本的容量计算只随 `--tokens` 变化，因为它统计整段序列的缓存。
