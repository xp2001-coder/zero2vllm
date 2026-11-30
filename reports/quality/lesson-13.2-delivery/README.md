# 13.2 交付与验证

[正文](../../../docs/chapters/part-13-disaggregation/02-isolated-measurement-and-workload-protocol/README.md) · [实验手册](../../../docs/chapters/part-13-disaggregation/02-isolated-measurement-and-workload-protocol/lab.md)

2026-11-30：交付P-only/D-only测量合同、有效上下文与首token计数、计划/实际发送与双窗口统计。包含2张原创中文Mermaid图、8组协议案例、客户端并发门限回放和10组练习答案。

- [定向回归](regression.json)：本节24项测试，加13.1与第一篇相关参考测试；实际数量与结果见记录，未声称全仓库回归。
- [目录/双语/链接检查](course.json)和[层级检查](layout.json)：按待发布文件快照检查，本地outputs与ZIP不进入公开范围。
- [离线基线](../../../docs/chapters/part-13-disaggregation/02-isolated-measurement-and-workload-protocol/results/baseline.json)：包含明确的正常记录和反例，问题码不代表程序执行失败。

本轮使用Python 3.12.10标准库。未执行vLLM/SGLang实机模板、GPU、fake传输后端、质量评测或集群实验。协议字段是已提供的证据声明，检查通过不证明真实执行。首步KV检查仅覆盖教学定义的全注意力单query契约。
