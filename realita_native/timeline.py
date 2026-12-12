"""Timeline validation and live controls shared by the queue and the inference engine."""
import json
import math
import threading
from enum import StrEnum


FPS = 24
FRAMES_PER_CHUNK = 17
TAIL_FRAMES = 5
DRIVING_RATE = 32000
PRECISIONS = ("Auto", "FP8", "Q4_0", "Q6_K", "Q8_0", "BF16")


def audio_target_frames(num_samples: int, sample_rate: int) -> int:
    audio_frames = (num_samples * FPS + sample_rate - 1) // sample_rate
    chunks = max(1, (audio_frames - TAIL_FRAMES + FRAMES_PER_CHUNK - 1) // FRAMES_PER_CHUNK)
    return chunks * FRAMES_PER_CHUNK + TAIL_FRAMES


class H3Task(StrEnum):
    ref2va = "Ref2VA"
    refa2v = "RefA2V"
    refa2va = "RefA2VA"


def parse_timeline(value):
    try:
        segments = json.loads(value.lstrip("\ufeff")) if isinstance(value, str) else value
        if isinstance(value, str):
            # A JSON string can itself contain escaped, invalid input.
            json.dumps(segments, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except json.JSONDecodeError as exc:
        raise ValueError(f"动作时间线 JSON 格式错误，第 {exc.lineno} 行第 {exc.colno} 列") from exc
    except UnicodeEncodeError as exc:
        raise ValueError("时间线中包含无效的 Unicode 字符") from exc
    except ValueError as exc:
        raise ValueError("时间线中包含无效数字，请检查各段末帧") from exc
    if not isinstance(segments, list) or not segments:
        raise ValueError("时间线至少需要一段动作")
    for n, segment in enumerate(segments, 1):
        if not isinstance(segment, dict) or not isinstance(segment.get("motion_text"), str) or not segment["motion_text"].strip():
            raise ValueError(f"第 {n} 段需要动作描述")
        if type(segment.get("end_frame")) is not int:
            raise ValueError(f"第 {n} 段需要整数末帧 end_frame")
        if any(key in segment for key in ("start_frame", "task", "global_text")):
            raise ValueError(f"第 {n} 段请只指定末帧和动作，起始帧由上一段决定")
    return segments


def build_segment_schedule(
    segment_ends: list[int], source_fps: float
) -> tuple[list[int], list[int], int]:
    if type(source_fps) not in (int, float) or not 0.01 <= source_fps <= 1000:
        raise ValueError("源帧率应在 0.01 到 1000 之间")
    if not segment_ends:
        raise ValueError("时间线至少需要一段动作")
    segment_frames: list[int] = []
    segment_starts: list[int] = []
    chunk_count = 0
    previous_end = -1
    for index, end in enumerate(segment_ends):
        if type(end) is not int or end <= previous_end or end > 2**53 - 1:
            raise ValueError(
                f"第 {index + 1} 段末帧应为大于 {previous_end} 的有效整数"
            )
        start = previous_end + 1
        scaled = (end - start + 1) * FPS / source_fps
        if not math.isfinite(scaled):
            raise ValueError("源帧率过小，请检查时间线")
        available = math.floor(scaled)
        tail = TAIL_FRAMES if index == len(segment_ends) - 1 else 0
        chunks = (available - tail) // FRAMES_PER_CHUNK
        if chunks < 1:
            raise ValueError(
                f"第 {index + 1} 段换算后只有 {available} 帧，"
                f"至少需要 {FRAMES_PER_CHUNK + tail} 帧"
            )
        segment_starts.append(chunk_count)
        chunk_count += chunks
        if chunk_count * FRAMES_PER_CHUNK + TAIL_FRAMES > 2**53 - 1:
            raise ValueError("换算后的帧数超出可精确表示的范围，请检查帧率与末帧")
        segment_frames.append(chunks * FRAMES_PER_CHUNK + tail)
        previous_end = end
    return (
        segment_frames,
        segment_starts,
        chunk_count * FRAMES_PER_CHUNK + TAIL_FRAMES,
    )


class LiveCues:
    """Acknowledge changes only for a chunk that has not started sampling."""
    def __init__(self, total=None):
        self.lock = threading.Lock()
        self.next_chunk = 0
        self.total = total
        self.pending = {}
        self.applied = []

    def put(self, text, index=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("动作描述不能为空")
        with self.lock:
            index = self.next_chunk if index is None else index
            if type(index) is not int or index < self.next_chunk or (self.total is not None and index >= self.total):
                raise ValueError("该块已经开始或超出时间线")
            if index in self.pending:
                raise ValueError("这一块已有待执行动作，请等待下一块")
            self.pending[index] = text.strip()
            return index

    def take(self, index, count):
        with self.lock:
            self.next_chunk = index + 1
            self.total = min(self.total, count) if self.total is not None else count
            text = self.pending.pop(index, None)
            if text is not None:
                self.applied.append({"chunk":index, "frame":index*FRAMES_PER_CHUNK, "text":text})
            return text
