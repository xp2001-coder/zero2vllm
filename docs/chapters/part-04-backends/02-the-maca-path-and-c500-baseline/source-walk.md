# 4.2 源码导读 · MACA 路径与 C500 基线

[正文](README.md) · [实验](lab.md) · [参考实现](../../../../zero2vllm/reference/maca_baseline.py)

## 插件怎样进入 Python 进程

只看这次固定的 vLLM-MetaX v0.22.0。先预测“安装后由谁找到插件”，再到代码里找能推翻预测的行。

1. [pyproject.toml 的入口](https://github.com/MetaX-MACA/vLLM-metax/blob/eda1e4107f73e24e0a983745b7921d254b06c1c5/pyproject.toml#L42-L47) 把平台插件和通用插件分开注册。分别记下各自指向的 Python 函数。安装的包名、入口点名与运行时模块名是三列。
2. [注册函数](https://github.com/MetaX-MACA/vLLM-metax/blob/eda1e4107f73e24e0a983745b7921d254b06c1c5/vllm_metax/__init__.py#L13-L41) 里找平台类的选择分支。沿着返回的限定名打开实现，再与实验打印的 `type(current_platform)` 对照。能列出安装包并不能说明实际选中了它。
3. [平台属性](https://github.com/MetaX-MACA/vLLM-metax/blob/eda1e4107f73e24e0a983745b7921d254b06c1c5/vllm_metax/platform.py#L138-L148) 中把设备名、设备类型、dispatch key、可见设备变量逐项记录。翻到[另一条设备查询路径](https://github.com/MetaX-MACA/vLLM-metax/blob/eda1e4107f73e24e0a983745b7921d254b06c1c5/vllm_metax/platform.py#L744-L760)，解释为什么探针里可以出现 `torch.cuda`。
4. 依次查 [check_and_update_config](https://github.com/MetaX-MACA/vLLM-metax/blob/eda1e4107f73e24e0a983745b7921d254b06c1c5/vllm_metax/platform.py#L258) 和 [get_attn_backend_cls](https://github.com/MetaX-MACA/vLLM-metax/blob/eda1e4107f73e24e0a983745b7921d254b06c1c5/vllm_metax/platform.py#L375)。选一个条件分支，写下传入配置、返回类或被修改的字段。把源代码推断与日志实际值分开，想确认具体 kernel 还要看设备轨迹。

## 回到课程代码

`maca_baseline.run_lab` 先检查平台和 C500 名称，再做发行行核对。通用检查器在[profiles.py](../../../../zero2vllm/profiles.py)里拒绝版本冲突。因此直接调用 `pairing` 能看到 `plugin_mismatch`，从 CLI 输入同样冲突却可能先得到参数错误。检查顺序能解释这两个现象。

[共享采集器](../../../../zero2vllm/reference/single_device.py)在 `collect` 内区分 plan、offline 与 stream。逐条标注哪些步骤只读声明、哪些真正导入框架、哪些只发 HTTP。试着找出为何流报告还需要服务侧的设备凭据。
