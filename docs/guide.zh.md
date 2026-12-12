# SenseNova Realita · ComfyUI 原生节点

解压到 ComfyUI/custom_nodes，Windows 下双击「安装节点依赖.cmd」，完成后重启 ComfyUI。也可使用启动 ComfyUI 的 Python 执行 `python -m pip install -r requirements.txt`。宿主需要支持 NVIDIA CUDA 的 PyTorch 和对应版本的 torchvision。音频重采样优先使用 torchaudio，缺少时用 PyTorch 执行相同的窗化 sinc 滤波。节点在 ComfyUI 进程内执行 Realita 推理。

将官方基础权重放在 ComfyUI/models/sensenova_realita/SenseNova-Realita-V1.0，或在「Realita · 加载模型」填写本机目录。也可在 extra_model_paths.yaml 注册 sensenova_realita。FP8 和 GGUF 目录与基础目录同级，使用 Hugging Face 官方仓库名。Auto 依次检查 Q4_0、FP8、Q6_K、Q8_0，最后使用 BF16。

在节点目录使用宿主 Python 执行以下命令，可以下载当前精度需要的全部组件。加上 `--check` 查看缺少的文件，`--verify` 校验并修复已有权重，`--models` 指定其他存放目录。

```shell
python install_models.py --precision Q4_0
```

打开 example_workflows 中对应的图，选择自己的图片与音频即可运行。以下命令可安装图中预置的官方素材。

```shell
python install_examples.py --input /path/to/ComfyUI/input
```

示例图中的「动作片段」直接填写动作、台词与持续帧数。将下一段的 previous 接到上一段输出即可串联动作。已有 JSON 可以使用「动作时间线」，其中 end_frame 是源帧率下的包含式末帧。输出为 24 fps。

三个生成节点输出带声 VIDEO，可接内置 SaveVideo。录音驱动模式接 driving_audio，参考音色模式接 voice_reference，文字模式直接生成声音。批量清单节点可读取 UTF-8 编码的官方 manifest。动作字段 `segments` 支持 JSON 数组，也兼容把整个动作数组存为 JSON 字符串的清单。工作台导出的条目带有 `literal_text: true`，人物描述和动作按原文读取。其他清单仍支持用文件路径引用描述和动作。生成时可通过节点内预览查看音视频、替换下一块动作，ComfyUI 中断按钮可停止计算。「Realita · 释放模型」可接在输出链上归还显存。

生成完成后可以直接在节点里回放成片。output_frames 填 0 保留全片，填正整数导出指定长度的开头。单卡运行会在音视频均已写足时提前结束。运行信息中的 planned_frames 是原计划帧数，generated_frames 是解码帧数，frames 是实际写入帧数。关闭实时预览只会跳过中间片段。进入导出范围的动作都已开始采样后，动作输入区会锁定。批量清单按成功顺序输出视频和对应的运行信息。如果部分任务失败，首条运行信息中的 batch_errors 会列出具体条目。实时修改不会写回工作流，每次执行均按当前输入生成。

Windows 上自动预算会参考驱动报告的可用显存。其他程序同时使用显卡时可能自动改为逐块加载，也可手动将 resident_gib 设为 0。调整预算后请重新执行加载节点。

在 ComfyUI 中途停止生成时，已经封装的视频会保留在 output/Realita 下，文件名以 .partial.mp4 结尾，可在节点中直接播放。未形成有效片段时不显示视频。成功完成后的运行信息内，motion_edits 记录实际应用的动作、块序号和起始帧。

加载节点的显存预算 -1 会在保留解码空间后自动缓存 DiT 权重，0 逐块加载。GGUF 融合解码使用宿主兼容的 Triton，缺少时自动使用标准解码。FP8 张量核矩阵乘为可选实验模式，启用后会量化激活。整合包内置适配的 Triton。

原生推理代码及改动随包提供。详见 LICENSE 和 NOTICE。权重适用模型卡列明的单独协议。
