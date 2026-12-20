# 4.2 MACA 路径与 C500 基线

[本篇目录](../README.md) · [全部课程](../../README.md) · [上一节 4.1](../01-the-cuda-path-and-a100-baseline/README.md) · [下一节 4.3](../03-the-same-experiment-on-two-platforms/README.md)

[动手实验](lab.md) · [源码导读](source-walk.md) · [练习与解答](exercises.md) · [CPU 记录](results/cpu-summary.json)

迁移到 C500，第一条诊断命令仍然写着 `torch.cuda.get_device_name(0)`。同事说“看起来又走了 NVIDIA 的路径”，你会拿哪几条记录去核实？只搜 API 名容易误判。沿着 **宿主设备 → 容器里的软件包 → vLLM 选择的平台 → 一次真实请求** 查，才能解释哪一层已经工作。

## 1. 把四种版本拆开

先看 [MetaX 官方安装说明](https://vllm-metax.readthedocs.io/en/stable/getting_started/installation/maca.html) 与[快速入门](https://vllm-metax.readthedocs.io/en/stable/getting_started/quickstart.html)。实际部署用与你拿到的驱动、交付清单配套的官方镜像。链接中的 stable 会更新，本课复盘的是 [v0.22.0 的版本表](https://github.com/MetaX-MACA/vLLM-metax/blob/eda1e4107f73e24e0a983745b7921d254b06c1c5/docs/getting_started/quickstart.md#L3-L42)。

| 先查哪一层 | 需要记下的证据 | 如果只看上一层会漏掉什么 |
| --- | --- | --- |
| 宿主 | 卡名、整卡显存、驱动、占用、操作系统 | 同一型号也可能有别的任务在用 |
| 容器 | 官方镜像仓库和不可变摘要、设备可见性、MACA 补丁版本 | 有镜像不代表设备已经映射 |
| Python | 解释器、PyTorch 构建、vLLM 和 vLLM-MetaX、mcoplib | 复制环境后可能加载到另一份包 |
| 引擎 | 选中的平台、注意力实现、dtype、预热、首批 ID | 能导入插件仍可能在加载算子或执行时报错 |

`vllm` 管引擎与通用接口，`vllm-metax` 把平台实现挂进这些接口。MACA 提供运行环境，mcoplib 的版本也有对应要求。为便于定位，本节只把一行配套关系写成程序中的检查项。vLLM 和插件均为 0.22.0 时，检查 MACA 3.8.0.x 与 mcoplib 0.4.7。`x` 表示这一行覆盖的补丁系列，清单中仍须填查到的实际补丁。练习造的 `3.8.0.1` 只演示格式。

![不同信息沿宿主、容器、插件、真实请求汇合，右侧标出每层还不知道什么](assets/platform.png)

## 2. 为什么平台叫 maca，张量却走 cuda 接口

想象一次张量创建。模型代码需要表达“把这个张量放到第 0 张设备上”。平台插件还要决定后端类、设备控制和算子分发。让模型层复用已有的设备接口，就不必把每处调用都改成卡厂名字。

在本节固定的插件源码里，能同时读到 `device_name="maca"` 和 `device_type="cuda"`。前者用于辨认平台实现，后者反映这版适配的设备接口。只在终端看到 `cuda:0` 不能断定物理卡厂商。反过来，容器里能看到 C500 也无法证明某个特定的 Attention kernel 已经被调用。检查启动日志、设备名，并在需要时用对应工具采集算子轨迹。

一次真实迁移里，最便宜的排查顺序通常是先运行无权重的探针，再构造模型，再送第一条请求。假设 Python 显示设备数 1，但 `current_platform` 与预期不符，继续下载另一个模型不会帮助确认插件发现。若平台正确、预热阶段才失败，回头查第一条失败算子的 dtype、形状和依赖库。

## 3. 哪些异常应该拦下来

![配套校验分为缺字段、版本冲突、已知行与其他发行版四类](assets/release.png)

模板默认有空字段。脚本会打印缺口，并允许执行 CPU 练习。切到 `offline` 或 `stream` 后，缺失的配置会被拒绝。两包版本冲突由通用配置检查先拦截。即使同为 0.22.0，mcoplib 或 MACA 不在教学行里，仍应停下核对。

如果拿到更新的交付，`review_other_release` 只说教材没有编码那一行。它不会自动判失败，也不会替你通过兼容性审核。运行前把对应发行说明、实际镜像、驱动、环境探针一起归档，遇到格式后缀差异保留安装包原始字符串。

## 4. 用一次生成缩小问题范围

沿用 4.1 的裸文本和采样参数。离线一条预热，四条正式请求。若四条各得到八个 ID，先确认这一张卡内部的重复性，再考虑跨平台。若在线收到 HTTP 200，却缺 `token_ids` 或 `usage`，将它当成响应契约不满足，单独查服务版本。不要把它写成 C500 数值精度失败。

随课结果包含版本判读和合成流，**没有 C500 实测速率**。后续加图模式、低比特或算子替换时，保留这份 eager 配置和完整原始失败记录，才知道哪一步引入差别。
