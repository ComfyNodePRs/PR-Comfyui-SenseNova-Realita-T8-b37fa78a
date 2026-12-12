from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from PIL import Image

from .timeline import FPS, FRAMES_PER_CHUNK, TAIL_FRAMES, H3Task, build_segment_schedule, parse_timeline
from .timeline import audio_target_frames as _audio_target_frames
from .config import InputConfig
from .models.reference_image import prepare_reference_image

def driving_sample_limit(frames, rate):
    # Keep one audio latent beyond the timeline for the reference rounding rule.
    return math.ceil(frames * rate / FPS) + math.ceil(rate / 40)


def _input_limit(samples, source_rate, target_rate):
    guard = math.ceil(6 * source_rate / (0.99 * min(source_rate, target_rate))) + 1
    return math.ceil(samples * source_rate / target_rate) + guard


@dataclass(frozen=True)
class ManifestItem:
    value: dict[str, Any]
    source: Path
    index: int
    error: str | None = None

    @property
    def location(self) -> str:
        return f"item {self.index} in {self.source}"


def load_manifests(paths: list[Path], *, keep_errors=False) -> list[ManifestItem]:
    items: list[ManifestItem] = []
    for path in paths:
        manifest_path = path.expanduser().resolve()
        with manifest_path.open(encoding="utf-8-sig") as handle:
            try:
                payload = json.load(handle)
            except UnicodeDecodeError as exc:
                raise ValueError("清单编码无法读取，请将 JSON 文件另存为 UTF-8") from exc
            except json.JSONDecodeError as exc:
                raise ValueError(f"清单格式错误，第 {exc.lineno} 行第 {exc.colno} 列，请检查 JSON") from exc
        if not isinstance(payload, list):
            raise ValueError(f"任务清单应为 JSON 数组：{manifest_path}")
        for index, value in enumerate(payload):
            error = None
            if not isinstance(value, dict):
                error = "必须是 JSON 对象"
            else:
                try:
                    json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
                except UnicodeEncodeError:
                    error = "包含无效的 Unicode 字符，请检查文字和路径"
                except ValueError:
                    error = "包含无效数字，请移除 NaN 或无穷大"
            if error and not keep_errors:
                raise ValueError(f"任务清单的第 {index + 1} 项{error}")
            items.append(ManifestItem({} if error else value, manifest_path, index, error))
    if not items:
        raise ValueError("任务清单为空")
    return items


def _resolve_path(item: ManifestItem, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{item.location} requires nonempty '{field}'")
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (item.source.parent / path).resolve()


def _read_text(item: ManifestItem, value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{item.location} requires nonempty '{field}'")
    # Editor exports contain text already expanded at import time. A prompt
    # may coincidentally name a file beside the new copy of the manifest.
    literal = item.value.get("literal_text", False)
    if type(literal) is not bool:
        raise ValueError("清单中的 literal_text 必须为 true 或 false")
    if literal:
        return value.strip()
    try:
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = item.source.parent / candidate
        is_file = candidate.is_file()
    except (OSError, RuntimeError, ValueError):
        is_file = False
    text = candidate.read_text(encoding="utf-8-sig") if is_file else value
    text = text.strip()
    if not text:
        raise ValueError(f"{item.location} has empty '{field}'")
    return text


def _reference_paths(item: ManifestItem) -> list[Path]:
    references = item.value.get("reference_image")
    if isinstance(references, str):
        references = [references]
    if not isinstance(references, list) or len(references) != 1:
        raise ValueError(f"{item.location} requires exactly one reference_image path")
    return [_resolve_path(item, path, "reference_image") for path in references]


def resample_audio(wave: torch.Tensor, source_rate: int, rate: int) -> torch.Tensor:
    if source_rate == rate:
        return wave
    gcd = math.gcd(source_rate, rate)
    # Unusual co-prime rates can make a dense polyphase kernel several GB.
    # Evaluate only the taps needed for each output sample in that case.
    if (source_rate // gcd) * (rate // gcd) > 2**20:
        return _resample_by_position(wave, source_rate, rate)
    try:
        from torchaudio.functional import resample
    except (ImportError, OSError):
        return _sinc_resample(wave, source_rate, rate)
    return resample(wave, source_rate, rate)


def _resample_by_position(wave, source_rate, rate):
    cutoff = min(1.0, rate / source_rate) * .99
    radius = math.ceil(6 / cutoff)
    count = (wave.shape[-1] * rate + source_rate - 1) // source_rate
    result = wave.new_empty((*wave.shape[:-1], count))
    offsets = torch.arange(-radius, radius + 1, device=wave.device)
    step = max(1, 262144 // offsets.numel())
    padded = torch.nn.functional.pad(wave, (radius, radius))
    for first in range(0, count, step):
        ticks = torch.arange(first, min(first+step, count), device=wave.device) * source_rate
        center = ticks // rate
        frac = (ticks % rate).to(wave.dtype) / rate
        distance = ((offsets - frac[:, None]) * cutoff).clamp(-6, 6)
        weights = cutoff * torch.sinc(distance) * torch.cos(distance * (math.pi / 12)).square()
        samples = padded[..., center[:, None] + offsets + radius]
        result[..., first:first+step] = (samples * weights).sum(dim=-1)
    return result


def _sinc_resample(wave, source_rate, rate):
    # Match torchaudio's default six-lobe Hann-windowed lowpass filter.
    gcd = math.gcd(source_rate, rate)
    step, phases = source_rate // gcd, rate // gcd
    cutoff = min(step, phases) * 0.99
    radius = math.ceil(6 * step / cutoff)
    sample = torch.arange(-radius, radius + step, dtype=wave.dtype, device=wave.device) / step
    phase = torch.arange(0, -phases, -1, dtype=wave.dtype, device=wave.device) / phases
    t = ((phase[:, None] + sample) * cutoff).clamp(-6, 6)
    window = (t * math.pi / 6 / 2).cos().square()
    angle = t * math.pi
    sinc = torch.where(angle == 0, torch.ones_like(angle), angle.sin() / angle)
    kernel = (sinc * (window * (cutoff / step)))[:, None]
    flat = wave.reshape(-1, 1, wave.shape[-1])
    padded = torch.nn.functional.pad(flat, (radius, radius + step))
    result = torch.nn.functional.conv1d(padded, kernel, stride=step).transpose(1,2).flatten(1)
    length = (wave.shape[-1] * phases + step - 1) // step
    return result[:, :length].reshape(*wave.shape[:-1], length)


def _resampled_blocks(frames, rate):
    parts = []
    retained = base = emitted = 0
    source_rate = None
    def drain(final):
        nonlocal parts, retained, base, emitted
        wave = torch.cat(parts, dim=1)
        gcd = math.gcd(source_rate, rate)
        stride, phases = source_rate // gcd, rate // gcd
        radius = math.ceil(6 * source_rate / (0.99 * min(rate, source_rate)))
        guard = math.ceil(radius / stride) * stride
        end = base + wave.shape[-1]
        stop = (end*rate + source_rate-1)//source_rate if final else max(emitted, (end-guard)//stride*phases)
        converted = resample_audio(wave, source_rate, rate)
        origin = base//stride*phases
        result = converted[:, emitted-origin:stop-origin].numpy()
        emitted = stop
        keep = max(base, stop//phases*stride-guard)
        parts = [wave[:, keep-base:].clone()] if not final else []
        retained, base = end-keep, keep
        return result
    for frame in frames:
        block = frame.to_ndarray()
        if not np.isfinite(block).all():
            raise ValueError("Audio contains invalid samples")
        if source_rate is not None and source_rate != frame.sample_rate:
            raise ValueError("Audio sample rate changed within the file")
        source_rate = frame.sample_rate
        if source_rate == rate:
            yield block
            continue
        parts.append(torch.from_numpy(block))
        retained += block.shape[-1]
        if retained >= 131072:
            yield drain(False)
    if parts:
        yield drain(True)


def _decoded_frames(container, stream):
    signature = None
    for frame in container.decode(stream):
        channels = len(frame.layout.channels)
        if channels not in (1, 2) or not frame.sample_rate:
            raise ValueError("请使用采样率有效的单声道或双声道录音")
        if signature and signature != (channels, frame.sample_rate):
            raise ValueError("录音中途改变了声道数或采样率，请先转换为统一格式")
        signature = (channels, frame.sample_rate)
        yield frame


def _mapped_audio(container, stream, sample_rate, cache_dir, sample_limit=None):
    converter = av.AudioResampler(format="fltp")
    def converted():
        for frame in _decoded_frames(container, stream):
            yield from converter.resample(frame)
        yield from converter.resample(None)
    return _mapped_pcm(_resampled_blocks(converted(), sample_rate), cache_dir, sample_limit)


def _mapped_pcm(blocks, cache_dir, sample_limit=None):
    """Store interleaved PCM on disk. The mapping lives as long as its tensor."""
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    samples = channels = 0
    with tempfile.TemporaryFile(dir=cache_dir) as pcm:
        for block in blocks:
            if sample_limit is not None:
                block = block[:, :sample_limit-samples]
            if channels and block.shape[0] != channels:
                raise ValueError("Audio channel count changed within the file")
            channels, count = block.shape
            pcm.write(block.T.tobytes())
            samples += count
            if samples == sample_limit:
                break
        if not samples:
            raise ValueError("Audio contains no samples")
        pcm.flush()
        mapped = np.memmap(pcm, dtype=np.float32, mode="c", shape=(samples, channels))
        return torch.from_numpy(mapped.T)


def _load_audio(path: Path, sample_rate: int, *, driving=False, cache_dir=None, sample_limit=None) -> torch.Tensor:
    converter = av.AudioResampler(format="fltp")
    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"no audio stream: {path}")
        stream = container.streams.audio[0]
        seconds = (float(stream.duration * stream.time_base) if stream.duration is not None
                   else container.duration / av.time_base if container.duration is not None else None)
        if driving and (seconds is None or seconds > 120) and (
                sample_limit is None or sample_limit > 120 * sample_rate):
            return _mapped_audio(container, stream, sample_rate, cache_dir, sample_limit)
        received = 0
        for frame in _decoded_frames(container, stream):
            for output in converter.resample(frame):
                chunks.append(output.to_ndarray())
                received += output.samples
            if sample_limit is not None and received >= _input_limit(sample_limit, frame.sample_rate, sample_rate):
                break
        chunks.extend(output.to_ndarray() for output in converter.resample(None))
    if not chunks:
        raise ValueError(f"no audio samples: {path}")

    audio = torch.from_numpy(np.concatenate(chunks, axis=1))
    if audio.numel() == 0 or not torch.isfinite(audio).all():
        raise ValueError(f"invalid audio: {path}")
    if converter.rate != sample_rate:
        audio = resample_audio(audio, converter.rate, sample_rate)
    return audio[..., :sample_limit]


def _task(value: dict[str, Any], item: ManifestItem) -> H3Task:
    raw = value.get("task")
    if not isinstance(raw, str):
        raise ValueError(f"{item.location} requires nonempty 'task'")
    try:
        task = H3Task(raw)
    except ValueError as error:
        raise ValueError(f"{item.location} has unsupported task {raw!r}") from error
    return task


def build_batch(item: ManifestItem, config: InputConfig, *, audio_cache=None, literal_text=False) -> dict[str, Any]:
    value = item.value
    height, width = value.get("height"), value.get("width")
    if type(height) is not int or type(width) is not int:
        raise ValueError(f"{item.location} requires integer height/width")
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError(
            f"{item.location} canvas must be positive and 32-aligned, "
            f"got {height}x{width}"
        )

    try:
        segments = parse_timeline(value.get("segments"))
    except ValueError as exc:
        raise ValueError(f"{item.location}: {exc}") from exc
    task = _task(value, item)
    source_fps = value.get("fps", FPS)
    _, segment_starts, target_frames = build_segment_schedule(
        [segment.get("end_frame") for segment in segments],
        source_fps,
    )
    def prompt(record, key):
        # The editor already expands manifest text files at import time.
        if literal_text:
            return record[key].strip()
        return _read_text(item, record.get(key), key)
    global_prompt = prompt(value, "global_text")
    motion_prompts = [prompt(segment, "motion_text") for segment in segments]

    target_audio = None
    reference_audio = None
    if task == H3Task.refa2v:
        target_audio = _load_audio(
            _resolve_path(item, value.get("audio_path"), "audio_path"),
            config.audio_sample_rate,
            driving=True, cache_dir=audio_cache, sample_limit=driving_sample_limit(target_frames, config.audio_sample_rate),
        )
        target_frames = min(
            target_frames,
            _audio_target_frames(target_audio.shape[-1], config.audio_sample_rate),
        )
    elif task == H3Task.refa2va:
        reference_audio = _load_audio(
            _resolve_path(
                item,
                value.get("ref_audio_path"),
                "ref_audio_path",
            ),
            config.audio_sample_rate,
        )

    target_chunks = (target_frames - TAIL_FRAMES) // FRAMES_PER_CHUNK
    active = [start < target_chunks for start in segment_starts]
    segment_starts = [start for start, keep in zip(segment_starts, active) if keep]
    motion_prompts = [text for text, keep in zip(motion_prompts, active) if keep]
    if not segment_starts or segment_starts[0] != 0:
        raise ValueError(f"{item.location} has no motion prompt for generated chunks")

    references = []
    reference_paths = _reference_paths(item)
    for path in reference_paths:
        with Image.open(path) as image:
            prepared = prepare_reference_image(image, width, height)
            pixels = torch.from_numpy(np.asarray(prepared, dtype=np.uint8).copy())
        references.append(pixels.permute(2, 0, 1).contiguous())

    sample_id = value.get("sample_id", reference_paths[0].stem)
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError(f"{item.location} has invalid sample_id")
    batch: dict[str, Any] = {
        "prompt": [global_prompt],
        "video_shape": torch.tensor([[target_frames, height, width]]),
        "reference_image": [image.unsqueeze(0) for image in references],
        "video_name": [sample_id],
        "task": [task.value],
        "motion_prompts": motion_prompts,
        "motion_segment_starts": torch.tensor(segment_starts, dtype=torch.long),
    }
    if target_audio is not None:
        batch["audio_array"] = target_audio.unsqueeze(0)
    if reference_audio is not None:
        batch["ref_audio_array"] = reference_audio.unsqueeze(0)
    return batch
