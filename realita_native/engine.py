from __future__ import annotations

import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import H3Task, _audio_target_frames, _input_limit, _mapped_pcm, _resampled_blocks, build_segment_schedule, driving_sample_limit, resample_audio
from .models.reference_image import prepare_reference_image
from .scheduler import RenoiseScheduler
from .timeline import PRECISIONS, LiveCues, parse_timeline
from .weights import find_quantized

def resolve_precision(root, precision):
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown model precision {precision}")
    from .download import selected, CATALOG
    root = Path(root)
    errors = []
    choices = ("Q4_0", "FP8", "Q6_K", "Q8_0", "BF16") if precision == "Auto" else (precision,)
    for candidate in choices:
        try:
            quantized = {}
            if candidate != "BF16":
                for component in ("dit", "text_encoder", "video_vae"):
                    path = find_quantized(root, candidate, component)
                    quantized[path.name] = path
            for repo, item in selected(candidate):
                name = item["path"]
                if repo is CATALOG["base"]:
                    if not name.endswith(".safetensors"):
                        continue
                    path = root / name
                else:
                    path = quantized[Path(name).name]
                if (not path.is_file() or path.stat().st_size != item["bytes"]
                        or path.with_name(path.name + ".unverified").exists()):
                    raise FileNotFoundError(f"{candidate} 权重缺失或大小不符：{path}")
            return candidate
        except FileNotFoundError as exc:
            errors.append(str(exc))
    raise FileNotFoundError("请检查模型目录或校验并修复权重。\n" + "\n".join(errors))


def tensor_batch(task, image, prompt, timeline, width, height, source_fps, audio=None, audio_cache=None):
    task = H3Task(task)
    if not prompt.strip():
        raise ValueError("请填写全局人物和场景描述")
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("输出宽高必须为 32 的正整数倍")
    if (not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1
            or image.shape[-1] != 3 or image.numel() == 0):
        raise ValueError("参考图需要一张 RGB 图像")
    if not torch.isfinite(image).all():
        raise ValueError("参考图含无效像素，请检查上游图片节点")
    segments = parse_timeline(timeline)
    _, starts, frames = build_segment_schedule([s.get("end_frame") for s in segments], source_fps)
    pixels = image[0].detach().float().mul(255).round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    ref = prepare_reference_image(Image.fromarray(pixels), width, height)
    batch = {"prompt": [prompt.strip()], "reference_image": [
        torch.from_numpy(np.array(ref)).permute(2, 0, 1).contiguous()[None]],
        "task": [task.value], "video_name": ["realita"]}
    if task != H3Task.ref2va:
        if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")):
            raise ValueError("请为当前模式连接音频")
        wave = audio["waveform"].detach().float().cpu()
        if wave.ndim != 3 or wave.shape[0] != 1 or wave.shape[1] not in (1, 2) or not wave.shape[2]:
            raise ValueError("需要非空、单条、单声道或立体声音频")
        source_rate = audio.get("sample_rate")
        if type(source_rate) is not int or source_rate <= 0:
            raise ValueError("音频采样率需要为正整数")
        limit = driving_sample_limit(frames, 32000) if task == H3Task.refa2v else None
        if limit is not None:
            wave = wave[..., :_input_limit(limit, source_rate, 32000)]
        if any(not torch.isfinite(part).all() for part in wave.split(131072,dim=-1)):
            raise ValueError("音频含无效采样")
        if source_rate != 32000 and limit is not None and wave.shape[-1] > source_rate * 120:
            import av
            def decoded():
                layout = "mono" if wave.shape[1] == 1 else "stereo"
                for part in wave[0].split(65536, dim=-1):
                    frame = av.AudioFrame.from_ndarray(part.contiguous().numpy(), format="fltp", layout=layout)
                    frame.sample_rate = source_rate
                    yield frame
            wave = _mapped_pcm(_resampled_blocks(decoded(), 32000), audio_cache, limit)[None]
        elif source_rate != 32000:
            wave = resample_audio(wave, source_rate, 32000)
        wave = wave[..., :limit]
        if task == H3Task.refa2v:
            frames = min(frames, _audio_target_frames(wave.shape[-1], 32000))
            batch["audio_array"] = wave
        else:
            batch["ref_audio_array"] = wave
    count = sum(start < (frames - 5) // 17 for start in starts)
    batch.update(video_shape=torch.tensor([[frames, height, width]]),
                 motion_prompts=[s["motion_text"].strip() for s in segments[:count]],
                 motion_segment_starts=torch.tensor(starts[:count], dtype=torch.long))
    return batch


class Engine:
    def __init__(self):
        self.model = None
        self.key = None
        self.lock = threading.RLock()

    def unload(self):
        with self.lock:
            if self.model is not None:
                self.model.close()
            self.model = self.key = None

    def _release_after_oom(self, error_type, error, traceback):
        if isinstance(error, torch.OutOfMemoryError):
            self.unload()

    @torch.inference_mode()
    def render(self, root, precision, batch, destination, *, seed=42, output_frames=0,
               device="cuda", resident_gib=0, status=None, progress=None, interrupt=None,
               preview=None, cues=None, fast_weights=True, prepare_device=None, fp8_gemm=False):
        from .local import LocalPipeline
        from .media import AVSink
        status = status or (lambda _: None)
        planned, height, width = batch["video_shape"][0].tolist()
        if type(seed) is not int or not 0 <= seed <= 0x7fffffffffffffff:
            raise ValueError("随机种子须为 0 到 2⁶³−1 之间的整数")
        frames = planned if type(output_frames) is int and output_frames == 0 else output_frames
        if type(frames) is not int or not 1 <= frames <= planned:
            raise ValueError(f"此时间线与音频可生成 {planned} 帧。导出帧数应为 0 到 {planned}。")
        root = Path(root).expanduser().resolve()
        if not (root / "transformer_realita" / "config.json").is_file():
            raise FileNotFoundError(f"请选含 transformer_realita 的完整模型目录：{root}")
        precision = resolve_precision(root, precision)
        if resident_gib != -1 and not 0 <= resident_gib <= 256:
            raise ValueError("常驻显存预算应为 -1（自动）或 0 到 256 GiB")
        fp8_gemm = bool(fp8_gemm and precision == "FP8")
        key = (str(root), precision, str(device), resident_gib, fast_weights, fp8_gemm)
        with self.lock, ExitStack() as cleanup:
            started = time.monotonic()
            cleanup.push(self._release_after_oom)
            if self.key != key:
                self.unload()
                if prepare_device:
                    prepare_device()
                self.model = LocalPipeline(root, precision, device, resident_gib, status, fast_weights,
                                           interrupt, fp8_gemm)
                self.key = key
            self.model.interrupt = interrupt
            transfers = [p.prefetch for p in self.model.placements if p.prefetch]
            previous_bytes = sum(p.used_bytes for p in transfers)
            cleanup.callback(setattr, self.model, "interrupt", None)
            if interrupt:
                interrupt()
            status("编码人物、场景与动作条件")
            prepared = self.model.preprocess(batch)
            prepared_at = time.monotonic()
            first_preview = None
            def publish(path, count):
                nonlocal first_preview
                if first_preview is None:
                    first_preview = time.monotonic() - started
                preview(path, count)
            sink = AVSink(destination, width, height, frames, publish if preview else None)
            try:
                status(f"{precision} · 生成音视频")
                # Keep the reference RNG layout on ordinary clips. Long streams use
                # a repeatable chunk-at-a-time sequence to bound initialization memory.
                nlf, lh, lw, _ = prepared.geometry.tolist()
                bounded_noise = nlf * lh * lw * 24 * 4 > 256 * 2**20
                self.model.generate(prepared, RenoiseScheduler(), int(seed),
                                    sink=sink, on_chunk=progress, interrupt=interrupt,
                                    motion_update=cues.take if cues else None, chunk_noise=bounded_noise)
                sink.close(True)
            except BaseException:
                sink.close(False)
                raise
            return {"path": str(destination), "precision": precision, "frames": frames,
                    "initial_free_bytes": self.model.initial_free, "resident_gib": self.model.budget,
                    "planned_frames": prepared.num_frames, "generated_frames": sink.decoded_frames,
                    "preview_warning": sink.preview_warning, "seed": int(seed),
                    "weight_kernels": sorted(set().union(*(p.source.backends for p in self.model.placements))),
                    "resident_packed_bytes": sum(p.source.packed_bytes for p in self.model.placements),
                    "resident_weight_bytes": sum(p.source.packed_bytes + p.resident_bytes for p in self.model.placements),
                    "prefetched_weight_bytes": sum(p.used_bytes for p in transfers) - previous_bytes,
                    "preparation_seconds": prepared_at - started, "first_preview_seconds": first_preview,
                    "elapsed_seconds": time.monotonic() - started,
                    "noise_layout": "chunk" if bounded_noise else "reference"}
