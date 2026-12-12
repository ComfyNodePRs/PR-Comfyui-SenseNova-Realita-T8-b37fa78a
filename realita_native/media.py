"""Incremental audio/video muxing shared by the desktop and ComfyUI."""
from __future__ import annotations

from collections import deque
from contextlib import suppress
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

FPS, RATE = 24, 32000


class MP4:
    def __init__(self, path: Path, width, height):
        # A normal MP4 edit list removes AAC priming. Independently closed
        # preview clips provide playback while the final file is being written.
        self.container = av.open(str(path), "w", format="mp4",
                                 options={"movie_timescale": "96000"})
        self.container.metadata["comment"] = "AI-generated with SenseNova Realita · Powered by MiniMax H3"
        self.video = self.container.add_stream("libx264", rate=FPS)
        self.video.width, self.video.height = width, height
        self.video.pix_fmt = "yuv420p"
        self.video.options = {"preset": "veryfast", "crf": "18", "tune": "zerolatency"}
        self.video.codec_context.gop_size = 17
        self.audio = self.container.add_stream("aac", rate=RATE)
        self.audio.layout = "stereo"
        self.audio.bit_rate = 160000
        self.frames = self.samples = 0

    def append(self, pictures, samples):
        for rgb in pictures:
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = self.frames, Fraction(1, FPS)
            self.frames += 1
            self.container.mux(self.video.encode(frame))
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples), format="fltp", layout="stereo")
        frame.sample_rate = RATE
        frame.pts, frame.time_base = self.samples, Fraction(1, RATE)
        self.samples += frame.samples
        self.container.mux(self.audio.encode(frame))

    def close(self):
        try:
            self.container.mux(self.video.encode(None))
            self.container.mux(self.audio.encode(None))
        finally:
            self.container.close()


class AVSink:
    def __init__(self, destination, width, height, frames, on_preview=None):
        self.destination = Path(destination)
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.partial = self.destination.with_suffix(".partial.mp4")
        self.writer = MP4(self.partial, width, height)
        self.width, self.height = width, height
        self.limit = frames
        self.video = deque()
        self.audio = np.empty((2, 0), dtype=np.float32)
        self.received_samples = 0
        self.decoded_frames = 0
        self.preview = on_preview
        self.preview_warning = None
        self.recent_clips = deque()
        self.closed = False

    @property
    def complete(self):
        # MP4.append writes synchronized audio and video together. Merely
        # receiving enough decoded video is insufficient when audio is delayed.
        return self.writer.frames == self.limit

    def push(self, frames, sound):
        if self.complete:
            return
        for video in frames:
            self.decoded_frames += video.shape[2]
            rgb = (video[0].permute(1, 2, 3, 0).mul(255).round()
                   .clamp_(0, 255).to(dtype=torch.uint8, device="cpu").numpy())
            self.video.append(rgb)
        for start, waveform in sound:
            if start != self.received_samples:
                raise ValueError(f"Audio timestamp gap at sample {start}")
            samples = waveform[0].detach().float().cpu().numpy()
            self.received_samples += samples.shape[1]
            self.audio = np.concatenate((self.audio, samples), axis=1)
        self._drain(False)

    def _drain(self, final):
        while self.video:
            available = self.limit - self.writer.frames
            if available <= 0:
                self.video.clear()
                self.audio = self.audio[:, :0]
                return
            pictures = self.video[0][:available]
            total_samples = round((self.writer.frames + len(pictures)) * RATE / FPS)
            needed = total_samples - self.writer.samples
            if needed > self.audio.shape[1]:
                if not final:
                    return
                self.audio = np.pad(self.audio, ((0, 0), (0, needed - self.audio.shape[1])))
            samples = self.audio[:, :needed]
            self.writer.append(pictures, samples)
            if self.preview:
                try:
                    path = self._write_preview(pictures, samples)
                except (OSError, av.FFmpegError) as exc:
                    # An optional clip must never discard the main recording.
                    self.preview = None
                    self.preview_warning = f"预览片段写入失败，已停用实时预览：{exc}"
                else:
                    self.preview(path, self.writer.frames)
            self.video.popleft()
            self.audio = self.audio[:, needed:]

    def _write_preview(self, pictures, samples):
        folder = self.destination.parent / ".preview" / self.destination.stem
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.writer.frames:09d}.mp4"
        part = path.with_suffix(".tmp")
        try:
            clip = MP4(part, self.width, self.height)
            try:
                clip.append(pictures, samples)
            finally:
                clip.close()
            part.replace(path)
        finally:
            with suppress(OSError):
                part.unlink(missing_ok=True)
        self.recent_clips.append(path)
        if len(self.recent_clips) > 256:
            old = self.recent_clips.popleft()
            with suppress(OSError):
                old.unlink(missing_ok=True)
        return path

    def close(self, success):
        if self.closed:
            return
        self.closed = True
        try:
            if success:
                self._drain(True)
                if self.writer.frames != self.limit:
                    raise ValueError(f"Expected {self.limit} frames, encoded {self.writer.frames}")
        finally:
            self.writer.close()
            if not self.writer.frames:
                self.partial.unlink(missing_ok=True)
        if success:
            self.partial.replace(self.destination)
