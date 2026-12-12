"""Inspect recordings and rescue closed preview clips without loading the GPU stack."""
from fractions import Fraction
from pathlib import Path
import uuid


def partial_frames(destination):
    if not destination:
        return 0
    return recorded_frames(Path(destination).with_suffix(".partial.mp4"))


def _intact(container, count, interrupt):
    """An intact MP4 index alone does not guarantee decodable video or AAC."""
    if not count or not container.streams.audio:
        return False
    video = container.streams.video[0]
    audio = container.streams.audio[0]
    if video.average_rate != 24 or audio.rate != 32000 or audio.channels != 2:
        return False
    video.codec_context.options = {"err_detect": "explode"}
    frames = samples = 0
    for packet in container.demux(video=0, audio=0):
        if interrupt:
            interrupt()
        for frame in packet.decode():
            if frame.is_corrupt:
                return False
            if packet.stream.type == "video":
                frames += 1
            else:
                samples += frame.samples
    return frames == count and samples >= round(count * 32000 / 24) - 1


def recorded_frames(path, *, verify=False, interrupt=None):
    import av
    try:
        if not path.is_file():
            return 0
        with av.open(str(path)) as container:
            count = int(container.streams.video[0].frames or 0) if container.streams.video else 0
            if verify and not _intact(container, count, interrupt):
                return 0
            return count
    except (av.FFmpegError, OSError, ValueError):
        return 0


def _continuous_clips(folder, interrupt=None):
    """Select the longest intact run. The rolling cache may lack its beginning."""
    import av
    runs = []
    signature = None
    for path in sorted(folder.glob("*.mp4"), key=lambda p: (len(p.stem), p.stem)):
        if interrupt:
            interrupt()
        if not path.stem.isascii() or not path.stem.isdigit() or len(path.stem) > 16:
            continue
        end = int(path.stem)
        try:
            with av.open(str(path)) as src:
                video, audio = src.streams.video[0], src.streams.audio[0]
                count = int(video.frames or 0)
                if not (0 < count <= min(end, 17) and video.average_rate == 24
                        and video.codec_context.name == "h264" and audio.rate == 32000
                        and audio.channels == 2 and _intact(src, count, interrupt)):
                    continue
                shape = (video.width, video.height, video.codec_context.extradata)
        except (IndexError, av.FFmpegError, OSError, ValueError):
            continue
        if not runs or runs[-1][-1][1] != end - count or shape != signature:
            runs.append([])
        runs[-1].append((path, end, count))
        signature = shape
    return max(runs, key=lambda run: (sum(c for _, _, c in run), run[-1][1]), default=[])


def recover_previews(destination, *, interrupt=None):
    """Remux H.264 packets and join decoded AAC after removing each clip's padding."""
    import av
    import numpy as np
    destination = Path(destination)
    clips = _continuous_clips(destination.parent / ".preview" / destination.stem, interrupt)
    if not clips:
        return None
    first = clips[0][1] - clips[0][2]
    output = destination.with_suffix(f".recovered-{uuid.uuid4().hex[:12]}.mp4")
    temp = output.with_suffix(".tmp")
    frames = samples = 0
    try:
        with av.open(str(temp), "w", format="mp4", options={"movie_timescale":"96000"}) as dst:
            dst.metadata["comment"] = "AI-generated with SenseNova Realita · Powered by MiniMax H3"
            for path, _, count in clips:
                if interrupt:
                    interrupt()
                with av.open(str(path)) as src:
                    if not frames:
                        video = dst.add_stream_from_template(src.streams.video[0])
                        audio = dst.add_stream("aac", rate=32000)
                        audio.layout = "stereo"
                        audio.bit_rate = 160000
                    blocks = []
                    start = frames
                    for packet in src.demux(video=0, audio=0):
                        if interrupt:
                            interrupt()
                        if packet.stream.type == "audio":
                            blocks.extend(f.to_ndarray() for f in packet.decode())
                        elif packet.size:
                            # The preview encoder runs with zerolatency (no B frames).
                            packet.pts = packet.dts = frames
                            packet.duration = 1
                            packet.time_base = Fraction(1, 24)
                            packet.stream = video
                            dst.mux(packet)
                            frames += 1
                    if frames - start != count or not blocks:
                        raise ValueError("预览片段不完整")
                    needed = round(frames * 32000 / 24) - samples
                    pcm = np.concatenate(blocks, axis=1)[:, :needed]
                    if pcm.shape[1] < needed - 1:
                        raise ValueError("预览片段的音轨不完整")
                    if pcm.shape[1] < needed:
                        pcm = np.pad(pcm, ((0, 0), (0, 1)))
                    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(pcm), format="fltp", layout="stereo")
                    frame.sample_rate = 32000
                    frame.pts, frame.time_base = samples, Fraction(1, 32000)
                    dst.mux(audio.encode(frame))
                    samples += needed
            dst.mux(audio.encode(None))
        if recorded_frames(temp) != frames:
            raise ValueError("恢复文件校验失败")
        if interrupt:
            interrupt()
        temp.rename(output)
        return output, first, frames
    finally:
        temp.unlink(missing_ok=True)
