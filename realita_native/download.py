"""Pinned model downloads. The same file list drives preflight and repair."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name("catalog.json").read_text("utf-8"))
MIRROR = "t8star/Comfy-SenseNova-Realita"
MIRROR_REVISION = "8fd86bc8603eda2babb73d85224082bf63c20150"


def selected(precision):
    if precision not in ("BF16", "FP8", "Q4_0", "Q6_K", "Q8_0"):
        raise ValueError("请选择具体权重格式")
    for entry in CATALOG["base"]["files"]:
        # Quantized DiT and video VAE files cover every key in both indexes.
        # The 50-layer quantized text prefix uses vision weights from shard 14.
        path = entry["path"]
        if precision != "BF16" and path.endswith(".safetensors") and not (
            path.startswith("audio_vae/") or path == "text_encoder/model-00014-of-00014.safetensors"
        ):
            continue
        yield CATALOG["base"], entry
    if precision != "BF16":
        repo = CATALOG["fp8" if precision == "FP8" else "gguf"]
        for entry in repo["files"]:
            if precision == "FP8" or entry["path"].endswith(f"-{precision}.gguf"):
                yield repo, entry


def scan(directory, precision):
    summary = {"bytes": 0, "missing_bytes": 0, "staged_bytes": 0, "pending_bytes": 0,
               "required_bytes": 0, "missing": [], "files": 0}
    for repo, item in selected(precision):
        root = Path(directory) / repo["repo"].split("/")[1]
        path = root / item["path"]
        marker = path.with_name(path.name + ".unverified")
        for file in (path, marker):
            if file.is_dir():
                raise ValueError(f"模型文件位置已被目录占用，请检查：{file}")
        summary["bytes"] += item["bytes"]
        summary["files"] += 1
        try:
            existing = path.is_file() and path.stat().st_size == item["bytes"]
        except FileNotFoundError:
            existing = False
        if existing and not marker.exists():
            continue
        summary["missing_bytes"] += item["bytes"]
        summary["missing"].append(str(path))
        if existing:
            # A complete file awaiting verification needs no extra space unless
            # the hash fails. Recheck free space before forcing a replacement.
            summary["pending_bytes"] += item["bytes"]
            continue
        summary["required_bytes"] += item["bytes"]
        cache = root / ".cache/huggingface/download" / Path(item["path"]).parent
        # The bundled Hub client creates a fresh temporary file per attempt.
        # Leftover parts are informational only, not guaranteed reusable bytes.
        for partial in cache.glob(f"*.{item['hash']}*.incomplete"):
            try:
                if partial.is_file():
                    summary["staged_bytes"] += partial.stat().st_size
            except FileNotFoundError:
                continue
    return summary


def _matches(path, item, interrupt=lambda: None, progress=None):
    if item["algorithm"] == "git-sha1":
        digest = hashlib.sha1(f"blob {item['bytes']}\0".encode())
    else:
        digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024**2):
            interrupt()
            digest.update(block)
            if progress:
                progress(handle.tell())
    return digest.hexdigest() == item["hash"]


def download(directory, precision, *, verify=False, report=lambda *_: None, interrupt=lambda: None,
             source="upstream"):
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm
    if source not in ("upstream", "t8star"):
        raise ValueError("未知模型来源")
    base = Path(directory).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    info = scan(base, precision)
    if info["required_bytes"] > shutil.disk_usage(base).free:
        raise OSError("磁盘可用空间不足，请更换模型存放盘")
    complete = 0
    for repo, item in selected(precision):
        interrupt()
        dest = base / repo["repo"].split("/")[1]
        path = dest / item["path"]
        report(item["path"], complete, info["bytes"])
        existing = path.is_file() and path.stat().st_size == item["bytes"]
        marker = path.with_name(path.name + ".unverified")
        if existing and (verify or marker.exists()):
            # Cancelling a read-only recheck must not invalidate a trusted file.
            def checked(done):
                report("校验 " + item["path"], complete + done, info["bytes"])
            existing = _matches(path, item, interrupt, checked)
            if existing:
                marker.unlink(missing_ok=True)
        if not existing:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            # Forced repair writes a new temporary file alongside the old one.
            if shutil.disk_usage(base).free < item["bytes"]:
                raise OSError(f"磁盘空间不足，无法重新下载：{item['path']}")
            high_water = 0
            class Progress(tqdm):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **dict(kwargs, disable=True))

                def update(self, n=1):
                    nonlocal high_water
                    interrupt()
                    self.n += n
                    high_water = min(item["bytes"], max(high_water, self.n))
                    report(item["path"], complete + high_water, info["bytes"])

            if source == "t8star":
                hf_hub_download(MIRROR, dest.name + "/" + item["path"], revision=MIRROR_REVISION,
                                local_dir=base, force_download=path.exists(), tqdm_class=Progress)
            else:
                hf_hub_download(repo["repo"], item["path"], revision=repo["revision"],
                                local_dir=dest, force_download=path.exists(), tqdm_class=Progress)
            interrupt()
            report("校验 " + item["path"], complete + item["bytes"], info["bytes"])
            if path.stat().st_size != item["bytes"] or not _matches(path, item, interrupt):
                raise OSError(f"下载校验失败：{item['path']}")
            marker.unlink(missing_ok=True)
        complete += item["bytes"]
    report("权重已就绪", complete, complete)
    return str(base / "SenseNova-Realita-V1.0")
