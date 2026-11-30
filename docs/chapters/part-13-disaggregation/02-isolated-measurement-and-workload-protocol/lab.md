# 13.2 实验手册：回放客户端门限，审计P/D协议

[正文](README.md) · [练习与答案](exercises.md) · [输入](data/phase-protocol.json) · [基线结果](results/baseline.json)

## 1. 直接运行的离线实验

Python 3.11+，仅标准库。在仓库根目录执行：

```bash
python -m scripts.experiments.lesson1302
python -m unittest tests.reference.test_benchmark_protocol -v
```

默认结果写到`.local/runs/part-13-disaggregation/02-phase-protocol/report.json`，不会覆盖输入或公开结果。无需安装推理框架、联网或连接GPU。

| 案例 | contract_valid | 应观察的结果 |
| --- | --- | --- |
| decode_fake_valid | true | 声明的上下文和计数内部一致，仍不是实机证据 |
| prefill_output_one | true | 输出共5token，完成请求的输入工作量为5120token |
| short_context | false | decode_context_mismatch |
| missing_query_slot | false | insufficient_first_step_kv_slots |
| double_count_first_token | false | decode_token_accounting_mismatch |
| tokenizer_length_drift | false | tokenized_input_length_mismatch |
| incomplete_retained | true | 5个offered，4个完成，1个incomplete；通过契约不代表容量合格 |
| warm_cache_in_cold_baseline | false | baseline_prefix_cache_not_disabled |

默认模式包含预设反例，因此全部成功分析后的退出码是0，而不是要求8个案例都valid。测试用独立手算和预期问题码检查结果，当前共24项。

## 2. 先读正常报告的哪几个字段

`results.decode_fake_valid`中：

```text
requested_rate_rps                  10
planned_window_rps                  10
sent_window_rps                      8
completed_window_rps                 4
completed_observation_rps            5
peak_client_inflight                 2
client_wait_ms.p95                 200
dispatch_relative_first_token_ms.p95 150
schedule_relative_first_token_ms.p95 350
```

三个时间字段单位是ms，其余速率字段是req/s。窗口内速率以500ms为分母；观察期完成速率以1000ms为分母。`requested_rate_rps`是配置值，不是由结果反推的吞吐。

本例5个完成请求各返回4token，其中1个已由外部提供、3个是D新生成。因此：

- `returned_tokens_observation=20`。
- `completed_new_decode_tokens=15`。
- `completed_decode_to_decode_intervals=10`。

最后一个字段是计数，不是时间测量；它没有从合成日志中识别GPU执行阶段。前两个字段在有失败时还可能覆盖不同总体：returned包括已观察到的部分输出，completed_new只对完成请求汇总，不能不对齐总体就相除。

首token分位数覆盖**所有已发送且至少观察到一个token的请求**，包括之后失败或未完成的请求。无首token的请求不参与这个分位数，但仍保留在状态统计中。方法为nearest-rank，小样本P95不构成尾延迟可靠性证据。

## 3. 回放并发门限

报告的`client_replays`包含并发上限1、2、5三组。计划速率都是10req/s，每请求假设服务时长300ms：

| 上限 | 实际发送时刻（ms） |
| --- | --- |
| 1 | 0、300、600、900、1200 |
| 2 | 0、100、300、400、600 |
| 5 | 0、100、200、300、400 |

`saturation_replay`将所有请求的计划时刻设为0，上限为2，发送时刻是0、0、300、300、600。不要将其命名为“10req/s下的到达分布”。

回放不含网络、服务端队列、连续批处理或GPU算力。它只回答“给定终态时长，客户端门限如何改变发送轨迹”，不能根据它选生产batch大小。

## 4. 自定义单次测点

复制公开输入到`.local/`，修改后运行：

```bash
python -m scripts.experiments.lesson1302 --input .local/my-phase-run.json --output .local/my-phase-audit.json
```

| 退出码 | 含义 |
| --- | --- |
| 0 | 自定义输入通过声明的契约，或内置案例成功生成报告 |
| 1 | 自定义输入结构可解析，但存在阶段/负载契约问题；报告仍保存 |
| 2 | 字段缺失、时间顺序不可能、数据格式错误或文件无法读写 |

不要根据退出码0自动宣布测点“质量合格”或“达到SLO”。工具没有执行质量评测，也没有输入SLO阈值。

### 输入字段说明

| 分组 | 必须保留的内容 |
| --- | --- |
| source_kind / provenance | synthetic或measured及来源；手工推测值标synthetic |
| phase | prefill_first_token、decode_fake或decode_real |
| identity | 模型/tokenizer/runtime、设备/驱动、精度、并行布局、Graph、prefix cache、KV dtype、Attention、生成规则与数据版本 |
| load | request_rate_rps（null表示饱和供压）、request_count、max_concurrency |
| window | start_ms、end_ms、observation_end_ms，均为同一客户端时钟的相对ms |
| requests | 唯一ID、planned_ms/sent_ms/end_ms、状态、输入/输出要求、实际输入长度与逐token到达记录 |
| decode_evidence | 完成D请求的cached_tokens/query_position/attention_tokens/allocated_slots，以及supplied_output_tokens/new_decode_tokens/evidence_ref |

所有计划请求必须出现一次，`request_count`与记录数一致。计划时刻在[start,end)，发送可以因门限延迟到end之后，但不能晚于本条终态。观察截止允许恰好发生终态；窗口内速率采用[start,end)的半开区间。

`not_sent`要求`sent_ms=null`、无token、end_ms等于观察截止；`incomplete`要求已经发送并在截止时仍无终态。拒绝请求不能有token。成功请求必须满足本节固定输出长度；EOS提前结束需采用另外的协议，不能补造token。

本节D上下文检查限定标准全注意力单query契约：cached=S、query_position=S、attention_tokens=S+1、allocated_slots≥S+1；这里只检查首步最低槽位，不证明整个生成过程容量足够，也不覆盖滑窗/MLA/Mamba/CP。实际采集要继续检查后续步和多rank状态。

`evidence_ref`是证据说明字段，本工具不读取该路径或验证证据真伪。公开课程引用只能使用可公开访问的资料，个人原始日志留在本地区。

## 5. 实机采集模板：先确认版本再执行

以下为**未在本课程设备上执行的Linux shell模板**，用于已有可用vLLM服务的环境。基础参数按vLLM v0.12.0文档核对；当前平台若使用不同版本，先看该版本help，不能照搬不支持的开关。

```bash
vllm --version
vllm bench serve --help
```

在已经启动服务、模型与tokenizer匹配的前提下设置变量。模型路径、URL、并行布局和server启动命令由实机环境记录，本模板不会自动部署服务。

```bash
MODEL=/path/to/validated/model
BASE_URL=http://127.0.0.1:8000
vllm bench serve --model "$MODEL" --backend openai \
  --base-url "$BASE_URL" --endpoint /v1/completions \
  --dataset-name random --random-input-len 1024 --random-output-len 1 \
  --num-prompts 5 --request-rate 1 --max-concurrency 1 \
  --ignore-eos --seed 7 --save-result --save-detailed \
  --result-dir .local/runs/part-13-disaggregation/02-phase-protocol/p-smoke
```

这是输出1token的P服务smoke模板，5个请求只检查路径和采集，不估算容量。保存实际token长度、版本与命令。随机数据参数控制的是工具输入配置，还须核对tokenization后的长度分布。

`vllm bench`输出不是本课审计器的同一schema，本节未提供通用转换器。要导入，需要结合详细结果和新增采集的计划/实际发送时间，显式转换并保留原始文件；没有某个字段就标证据不足，不得用最终吞吐倒推全部时间戳。

D-only需要固定版本的可验证接管路径。没有相应fake后端时，可以用真实P产生的状态采D阶段trace，或者记录缺少条件；**不能把完整服务的长输出结果直接重命名为D-only**。SGLang的fake-prefill示例是框架对照资料，不是vLLM/C500的通用部署命令。

## 6. 采集完成前的逐项验收

1. smoke：实际ISL/OSL、首token归属、上下文和输出语义是否符合协议？
2. 稳定性：预热和测量是否分开，Graph/缓存模式是否记录？
3. 负载：实际发送是否跟上计划，客户端是否成为瓶颈？
4. 证据：所有请求状态是否齐全，时间戳是否同一时钟，token是否被SSE chunk混淆？
5. 复测：独立attempt是否完整保留，失败/超时是否被排除在结果之外？
6. 结论：本次只证明协议、阶段能力，还是具备真实端到端证据？

通过这些检查后才进入13.3的性能表。协议通过并不替代足够时长、SLO和模型质量验证。
