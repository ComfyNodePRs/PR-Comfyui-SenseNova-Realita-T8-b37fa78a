import json
import logging
import sys
import threading
import uuid
from pathlib import Path

import folder_paths

FAMILY = "SenseNova Realita"
MODES = ["Auto", "FP8", "Q4_0", "Q6_K", "Q8_0", "BF16"]
DEFAULT_MOTION = '[{"end_frame": 38, "motion_text": "Static shot. The person smiles and waves."}]'
folder_paths.add_model_folder_path("sensenova_realita", str(Path(folder_paths.models_dir) / "sensenova_realita"))
_engine = None
_sessions = {}
_sessions_lock = threading.Lock()


def _models():
    found = {}
    for base in folder_paths.get_folder_paths("sensenova_realita"):
        base = Path(base)
        if base.is_dir():
            for directory in [base, *sorted(base.iterdir())]:
                if (directory / "transformer_realita/config.json").is_file():
                    found[str(directory.resolve())] = directory
    return found


class ModelLoader:
    CATEGORY = FAMILY
    FUNCTION = "load"
    RETURN_TYPES = ("REALITA_MODEL",)
    RETURN_NAMES = ("模型",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": (["自动发现", *list(_models())],),
                             "precision": (MODES,), "model_directory": ("STRING", {"default": ""}),
                             "resident_gib": ("FLOAT", {"default": -1, "min": -1, "max": 256, "step": 0.5,
                                "tooltip": "-1 自动按当前空闲显存分配，0 逐块加载。其余数值为 GiB。"})},
                "optional": {"fast_weights": ("BOOLEAN", {"default": True}),
                             "fp8_gemm": ("BOOLEAN", {"default": False})}}

    def load(self, model, precision, model_directory, resident_gib, fast_weights=True, fp8_gemm=False):
        if resident_gib != -1 and not 0 <= resident_gib <= 256:
            raise ValueError("常驻显存预算请填 -1（自动）或 0 到 256 GiB")
        selection = model_directory.strip().strip('"').strip() or (next(iter(_models()), "") if model == "自动发现" else model)
        if not selection:
            raise ValueError("未自动发现模型，请在加载节点填写模型目录")
        root = Path(selection).expanduser()
        if root.is_dir() and not (root / "transformer_realita/config.json").is_file():
            candidates = [p for p in root.iterdir() if (p / "transformer_realita/config.json").is_file()]
            if len(candidates) > 1:
                raise ValueError("此目录包含多个模型，请选择具体的模型子目录")
            if candidates:
                root = candidates[0]
        if not (root / "transformer_realita/config.json").is_file():
            raise ValueError("模型目录需要包含 transformer_realita/config.json。可在模型加载节点填写本机路径。")
        return ({"root": str(root.resolve()), "precision": precision, "resident_gib": resident_gib,
                 "fast_weights": fast_weights, "fp8_gemm": fp8_gemm},)


class Timeline:
    CATEGORY = FAMILY
    FUNCTION = "make"
    RETURN_TYPES = ("REALITA_TIMELINE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"segments": ("STRING", {"multiline": True, "default": DEFAULT_MOTION}),
                             "source_fps": ("FLOAT", {"min": 0.01, "max": 1000, "default": 24})}}

    def make(self, segments, source_fps):
        from .realita_native.timeline import build_segment_schedule, parse_timeline
        rows = parse_timeline(segments)
        build_segment_schedule([r.get("end_frame") for r in rows], source_fps)
        return ((rows, source_fps),)


class MotionSegment:
    CATEGORY = FAMILY
    FUNCTION = "append"
    RETURN_TYPES = ("REALITA_TIMELINE",)
    RETURN_NAMES = ("动作时间线",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "motion_text": ("STRING", {"multiline": True, "default": "Static shot. The person smiles and waves."}),
            "duration_frames": ("INT", {"default": 39, "min": 1, "max": 2073600,
                "tooltip": "本段占用的源帧数。24 fps 下普通段至少 17 帧，末段至少 22 帧。"})},
            "optional": {"previous": ("REALITA_TIMELINE", {"tooltip": "连接上一段可依次编排多个动作。"})}}

    def append(self, motion_text, duration_frames, previous=None):
        if not motion_text.strip():
            raise ValueError("请填写这一段的动作或台词")
        if type(duration_frames) is not int or duration_frames <= 0:
            raise ValueError("片段长度必须为正整数帧")
        rows, fps = previous if previous is not None else ([], 24.0)
        if int(duration_frames * 24 / fps) < 17:
            raise ValueError("每个动作段需要至少 17 个输出帧")
        end = (rows[-1]["end_frame"] if rows else -1) + duration_frames
        return (([*rows, {"motion_text": motion_text.strip(), "end_frame": end}], fps),)


class Generate:
    CATEGORY = FAMILY
    FUNCTION = "generate"
    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("有声视频", "运行信息")
    task = "Ref2VA"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # A prior invocation may contain live edits absent from the graph.
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls):
        fields = {"model": ("REALITA_MODEL",), "image": ("IMAGE",), "timeline": ("REALITA_TIMELINE",)}
        if cls.task != "Ref2VA":
            fields["driving_audio" if cls.task == "RefA2V" else "voice_reference"] = ("AUDIO",)
        fields.update(prompt=("STRING", {"multiline": True, "default": "Static shot. A person looks at the camera."}),
                      width=("INT", {"default": 960, "min": 32, "max": 4096, "step": 32}),
                      height=("INT", {"default": 544, "min": 32, "max": 4096, "step": 32}),
                      seed=("INT", {"default": 42, "min": 0, "max": 0x7fffffffffffffff}),
                      output_frames=("INT", {"default": 0, "min": 0, "max": 2073600}),
                      preview=("BOOLEAN", {"default": True}))
        return {"required": fields, "hidden": {"unique_id": "UNIQUE_ID"}}

    def generate(self, model, image, timeline, prompt, width, height, seed, output_frames,
                 preview, unique_id="", driving_audio=None, voice_reference=None):
        from .realita_native.engine import tensor_batch
        rows, fps = timeline
        batch = tensor_batch(self.task, image, prompt, rows, width, height, fps,
                             driving_audio if self.task == "RefA2V" else voice_reference,
                             audio_cache=folder_paths.get_temp_directory())
        return _render(model, batch, seed, output_frames, preview, unique_id)


class DrivingVideo(Generate):
    task = "RefA2V"


class VoiceVideo(Generate):
    task = "RefA2VA"


def _render(model, batch, seed, output_frames, preview, unique_id):
    global _engine
    import torch
    import comfy.model_management as mm
    from comfy.utils import ProgressBar
    from comfy_api.latest import InputImpl
    from server import PromptServer
    from .realita_native.engine import Engine, LiveCues
    if _engine is None:
        _engine = Engine()
    device = mm.get_torch_device()
    key = uuid.uuid4().hex
    folder = Path(folder_paths.get_output_directory()) / "Realita"
    output = folder / f"Realita-{key}.mp4"
    frames = int(batch["video_shape"][0, 0])
    if type(output_frames) is not int or not 0 <= output_frames <= frames:
        raise ValueError(f"导出帧数请填 0 到 {frames} 的整数")
    cues = LiveCues((min(frames, output_frames or frames) + 16) // 17)
    client = PromptServer.instance.client_id
    bar = ProgressBar(1)
    async_pool = (sys.platform == "win32" and device.type == "cuda"
                  and torch.cuda.get_allocator_backend() == "cudaMallocAsync")
    check_count = 0

    def interrupt():
        nonlocal check_count
        mm.throw_exception_if_processing_interrupted()
        # Bound outstanding uploads and deallocations on WDDM. The async pool
        # can otherwise grow across many streamed blocks before recycling them.
        if async_pool:
            check_count += 1
            if check_count % 16 == 0:
                torch.cuda.current_stream(device).synchronize()

    def progress(done, total):
        bar.update_absolute(done, total)
        if preview or client:
            notify("progress", done=done, total=total, can_edit=done < cues.total)
        if async_pool:
            with torch.cuda.device(device):
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()

    def notify(event, **data):
        nonlocal client
        if not client:
            return
        try:
            PromptServer.instance.send_sync("realita.event",
                {"node": str(unique_id), "session": key, "event": event, **data}, client)
        except (OSError, RuntimeError) as exc:
            # Delivery to the optional widget must not abort or mask a render.
            # ComfyUI broadcasts if called with a missing client ID.
            client = None
            logging.getLogger(__name__).warning("实时控件连接已断开，将继续生成：%s", exc)

    def preview_chunk(path, frames):
        notify("preview", frames=frames, filename=path.name,
               subfolder=path.parent.relative_to(folder.parent).as_posix())

    with _sessions_lock:
        _sessions[key] = cues
    end = {"message": "生成失败，请查看节点报错"}
    try:
        def reclaim():
            budget = int(mm.get_total_memory(device) * .85)
            if model["resident_gib"] != -1:
                budget = min(budget, int((12 + model["resident_gib"]) * 2**30))
            mm.free_memory(budget, device)
        notify("start", preview=preview)
        result = _engine.render(model["root"], model["precision"], batch, output, seed=seed,
            output_frames=output_frames, resident_gib=model["resident_gib"], device=device,
            fast_weights=model.get("fast_weights", True),
            fp8_gemm=model.get("fp8_gemm", False),
            prepare_device=reclaim,
            status=lambda msg: notify("status", message=msg), interrupt=interrupt,
            progress=progress,
            preview=preview_chunk if preview else None, cues=cues)
        video = InputImpl.VideoFromFile(str(output))
        result["motion_edits"] = list(cues.applied)
        end = {"message": f"已完成 · {result['frames']} 帧"}
        if result.get("preview_warning"):
            end["message"] += " · 实时预览写入失败，成片已保存"
        end.update(filename=output.name, subfolder=folder.name, edits=len(cues.applied))
        return video, json.dumps(result, ensure_ascii=False)
    except mm.InterruptProcessingException:
        from .realita_native.recording import partial_frames
        end["message"] = "已停止生成"
        saved = partial_frames(output)
        if saved:
            end.update(message=f"已停止 · 已保存 {saved} 帧", filename=output.with_suffix(".partial.mp4").name,
                       subfolder=folder.name, edits=len(cues.applied))
        raise
    finally:
        with _sessions_lock:
            _sessions.pop(key, None)
        notify("end", **end)


class Manifest:
    CATEGORY = FAMILY
    FUNCTION = "run"
    RETURN_TYPES = ("VIDEO", "STRING")
    OUTPUT_IS_LIST = (True, True)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Referenced media and text can change at the same path.
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("REALITA_MODEL",), "manifest": ("STRING", {"default": ""}),
                             "seed": ("INT", {"default": 42, "min": 0, "max": 0x7fffffffffffffff})},
                "hidden": {"unique_id": "UNIQUE_ID"}}

    def run(self, model, manifest, seed, unique_id=""):
        from .realita_native.data import build_batch, load_manifests
        from .realita_native.config import InputConfig
        import comfy.model_management as mm
        if not manifest.strip():
            raise ValueError("请填写本机 JSON 清单路径")
        paths = [Path(manifest.strip().strip('"')).expanduser()]
        settings = InputConfig(manifests=paths)
        videos, receipts, errors = [], [], []
        for item in load_manifests(paths, keep_errors=True):
            mm.throw_exception_if_processing_interrupted()
            try:
                if item.error:
                    raise ValueError(item.error)
                batch = build_batch(item, settings, audio_cache=folder_paths.get_temp_directory())
                video, info = _render(model, batch, item.value.get("seed", seed), item.value.get("output_frames", 0), False, unique_id)
                receipts.append(dict(json.loads(info), source=item.location))
                videos.append(video)
            except mm.InterruptProcessingException:
                raise
            except Exception as exc:
                detail = str(exc).removeprefix(item.location).lstrip(": ")
                detail = detail.replace("requires integer height/width", "请填写整数宽度和高度")
                errors.append(f"清单第 {item.index + 1} 项（{item.source.name}）：{detail}")
        if not videos:
            raise RuntimeError("批量任务全部失败：" + "\n".join(errors))
        if errors:
            receipts[0]["batch_errors"] = errors
        return videos, [json.dumps(r, ensure_ascii=False) for r in receipts]


class Release:
    CATEGORY = FAMILY
    FUNCTION = "release"
    RETURN_TYPES = ("VIDEO",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",)}}

    def release(self, video):
        if _engine:
            _engine.unload()
        return (video,)


from aiohttp import web
from server import PromptServer


@PromptServer.instance.routes.post("/realita/cues/{session}")
async def update_cue(request):
    with _sessions_lock:
        control = _sessions.get(request.match_info["session"])
    if not control:
        raise web.HTTPNotFound(text="生成已结束")
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("动作请求需要 JSON 对象")
        index = control.put(data.get("text", ""), data.get("chunk"))
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    return web.json_response({"chunk": index, "frame": 17 * index})


NODE_CLASS_MAPPINGS = {"RealitaModel": ModelLoader, "RealitaTimeline": Timeline, "RealitaMotionSegment": MotionSegment,
    "RealitaTextAV": Generate, "RealitaDrivenVideo": DrivingVideo,
    "RealitaVoiceAV": VoiceVideo, "RealitaManifest": Manifest, "RealitaRelease": Release}
NODE_DISPLAY_NAME_MAPPINGS = {"RealitaModel": "Realita · 加载模型", "RealitaTimeline": "Realita · 动作时间线",
    "RealitaMotionSegment": "Realita · 动作片段",
    "RealitaTextAV": "Realita · 文字生音视频", "RealitaDrivenVideo": "Realita · 录音驱动视频",
    "RealitaVoiceAV": "Realita · 参考音色说新台词", "RealitaManifest": "Realita · 批量清单",
    "RealitaRelease": "Realita · 释放模型"}
