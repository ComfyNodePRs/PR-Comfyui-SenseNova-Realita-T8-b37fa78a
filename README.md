# SenseNova Realita for ComfyUI

**简体中文** · [English](README.en.md)　|　**By T8star**

[ComfyUI Registry](https://registry.comfy.org/nodes/comfyui-sensenova-realita-t8) · [模型下载](https://huggingface.co/t8star/Comfy-SenseNova-Realita) · [示例工作流](example_workflows) · [Windows 工作台](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest)

一张参考图，三种有声视频生成方式。8 个原生节点在 ComfyUI 进程内执行推理，支持实时预览、分段动作、批量生成和中途停止。也可以独立运行粉白色的 Realita Studio。

| 工作流 | 需要准备 | 生成结果 |
| --- | --- | --- |
| [Ref2VA](example_workflows/Ref2VA.json) | 图片、动作与台词 | 同步生成画面和声音 |
| [RefA2V](example_workflows/RefA2V.json) | 图片、驱动录音 | 角色按原录音说话 |
| [RefA2VA](example_workflows/RefA2VA.json) | 图片、音色参考、新台词 | 用参考音色说新台词 |

## 在 ComfyUI 中使用

1. 在节点管理器搜索 `comfyui-sensenova-realita-t8`，确认发布者为 `t8star`，安装后重启。需要 NVIDIA CUDA、匹配的 PyTorch 和 torchvision，以及支持 VIDEO 的 ComfyUI。
2. 在节点目录用 ComfyUI 的 Python 执行以下命令。先在 [Hugging Face](https://huggingface.co/t8star/Comfy-SenseNova-Realita) 申请模型访问，获批后登录。Q4_0 约需 41.12 GB 磁盘空间。

```shell
hf auth login
python install_models.py --source t8star --precision Q4_0
```

3. 打开上表中的工作流，换成自己的图片和录音。选择模型，填写动作和台词，运行后用 `SaveVideo` 保存 24 fps 有声视频。

<details><summary>手动安装和模型目录</summary>

在 ComfyUI 根目录执行，便携版请换成自带的 Python。

```shell
git clone https://github.com/T8mars/Comfyui-SenseNova-Realita-T8.git custom_nodes/Comfyui-SenseNova-Realita-T8
cd custom_nodes/Comfyui-SenseNova-Realita-T8
python -m pip install -r requirements.txt
```

默认下载到 `ComfyUI/models/sensenova_realita/`。已有权重可直接选择含 `transformer_realita` 的基础目录，量化目录与之并列。下载脚本支持 `Q4_0`、`Q6_K`、`Q8_0`、`FP8`、`BF16`，默认来源为上游。用 `--check` 查看缺失文件，`--verify` 校验并修复。详见[使用指南](docs/guide.zh.md)。

</details>

## 独立工作台

首次使用请获取 **T8star 单独分发的完整 Windows 整合包**，完整解压后双击「启动工作台.cmd」。在「模型与设置」选择已有模型或下载权重，再点「快速试片」。

[GitHub Releases](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest) 仅提供节点和工作台程序更新，不含 Python 运行环境或模型。点击工作台左上角「By T8star」即可检查更新。自动更新会在下次启动时生效，保留模型、草稿和输出。旧版工作台可在退出后将 `Realita-Studio-Windows-App.zip` 内的文件覆盖到已有整合包根目录，保留 `runtime`、`models` 和 `data`。

在 RTX 5090 Laptop 24 GiB 上实测 Q4_0 与 Triton。显存紧张时可将 `resident_gib` 设为 0，改用逐块加载。

## 来源与许可

基于 [OpenSenseNova](https://github.com/OpenSenseNova/SenseNova-Realita) 的推理实现，兼容 [LightX2V](https://huggingface.co/lightx2v) 量化权重。代码遵循 [Apache-2.0](LICENSE) 和 [NOTICE](NOTICE)。模型另受 [MiniMax H3 社区许可](MiniMax-H3-LICENSE.txt) 约束，许可地域排除欧盟、英国、韩国和美国。使用前请阅读第 V 节及附件 A。请仅使用获授权的肖像与声音，公开发布时明确标注 AI 生成。[反馈问题](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/issues)

## T8star

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线AI应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)

API 和在线应用链接含推广参数。
