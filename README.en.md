# SenseNova Realita for ComfyUI

[简体中文](README.md) · **English**　|　**By T8star**

[ComfyUI Registry](https://registry.comfy.org/nodes/comfyui-sensenova-realita-t8) · [Model files](https://huggingface.co/t8star/Comfy-SenseNova-Realita) · [Example workflows](example_workflows) · [Windows Studio](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest)

Animate a reference image with speech and motion. Eight native nodes run inference inside ComfyUI with live previews, editable motion segments, batch generation and interruption support. Realita Studio also runs independently on Windows.

| Workflow | Inputs | Result |
| --- | --- | --- |
| [Ref2VA](example_workflows/Ref2VA.json) | Image, motion and dialogue | Generate video and audio together |
| [RefA2V](example_workflows/RefA2V.json) | Image and driving audio | Animate the speaker to the original recording |
| [RefA2VA](example_workflows/RefA2VA.json) | Image, reference voice and new lines | Speak new lines in the reference voice |

## Quick start

1. In ComfyUI Manager, search for `comfyui-sensenova-realita-t8` by `t8star`. Install it and restart ComfyUI. Use a VIDEO-capable ComfyUI build with an NVIDIA GPU and matching CUDA builds of PyTorch and torchvision.
2. Request access on [Hugging Face](https://huggingface.co/t8star/Comfy-SenseNova-Realita). After approval, run these commands in the node directory using ComfyUI’s Python. Allow 41.12 GB of disk space for Q4_0.

```shell
hf auth login
python install_models.py --source t8star --precision Q4_0
```

3. Load an example from the table, select your image and any audio, choose the model and edit the motion and dialogue. Run the graph and connect the VIDEO output to `SaveVideo` for a 24 fps video with sound.

<details><summary>Manual installation and model paths</summary>

From the ComfyUI root, using the Python interpreter that runs ComfyUI, run

```shell
git clone https://github.com/T8mars/Comfyui-SenseNova-Realita-T8.git custom_nodes/Comfyui-SenseNova-Realita-T8
cd custom_nodes/Comfyui-SenseNova-Realita-T8
python -m pip install -r requirements.txt
```

The installer writes to `ComfyUI/models/sensenova_realita/`. For existing weights, point the loader to the base folder containing `transformer_realita`. Keep the quantized folders beside it. The installer supports Q4_0, Q6_K, Q8_0, FP8 and BF16. The default source is upstream. Use `--check` to list missing files or `--verify` to verify and repair them.

</details>

## Standalone Studio

For a first installation, obtain the **full Windows bundle distributed separately by T8star**. Extract it and run `启动工作台.cmd`. Select or download weights in **模型与设置** (Models & settings), then click **快速试片** (Quick preview).

[GitHub Releases](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest) contains the nodes and application updates only. Python runtime and weights are excluded. Click **By T8star** in Studio to check for an update. Automatic updates take effect on the next launch and keep models, drafts and outputs. To upgrade an older installation, close Studio, extract the contents of `Realita-Studio-Windows-App.zip` into its root and keep `runtime`, `models` and `data`.

Q4_0 with Triton was tested on an RTX 5090 Laptop GPU with 24 GiB of VRAM. Set `resident_gib` to 0 to load weights block by block when VRAM is tight.

## Credits and terms

Based on [OpenSenseNova](https://github.com/OpenSenseNova/SenseNova-Realita) with [LightX2V](https://huggingface.co/lightx2v) quantization support. See [Apache-2.0](LICENSE) and [NOTICE](NOTICE) for code. Model files are governed separately by the [MiniMax H3 Community License](MiniMax-H3-LICENSE.txt), including Section V and Exhibit A. The EU, UK, Republic of Korea and USA are outside its licensed territory. Use authorized likenesses and voices and clearly label public AI-generated content. [Report an issue](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/issues)

## T8star

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [Free gallery](https://www.openzhenzhen.com) · [Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)

API and online app links include referral codes.
