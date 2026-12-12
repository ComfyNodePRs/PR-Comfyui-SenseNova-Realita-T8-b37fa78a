"""Install a pinned upstream example into a user-owned media directory."""
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/a1441c2c15a4f2fae312bacb2f58ed23d1605ebc/examples/"
IDS = {"Ref2VA":"04_ref2va", "RefA2V":"02_refa2v", "RefA2VA":"01_refa2va"}


def fetch(name, destination):
    if destination.is_file() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=destination.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out, urlopen(URL+name, timeout=60) as response:
            while block := response.read(1024**2):
                out.write(block)
        os.replace(temp, destination)
    finally:
        Path(temp).unlink(missing_ok=True)


def example(task, root):
    root = Path(root).resolve()
    key = IDS[task]
    manifest = root / "realita-official-examples.json"
    fetch("examples.json", manifest)
    item = next(x for x in json.loads(manifest.read_text("utf-8")) if x["sample_id"] == key)
    for field in ("reference_image", "audio_path", "ref_audio_path"):
        if field not in item:
            continue
        source = item[field][0] if field == "reference_image" else item[field]
        if not source.startswith(key + "/") or ".." in source.split("/"):
            raise ValueError("Invalid upstream example path")
        destination = root / ("Realita-" + key + "-" + Path(source).name)
        fetch(source, destination)
        item[field] = [str(destination)] if field == "reference_image" else str(destination)
    item["segments"] = [dict(item["segments"][0], end_frame=38)]
    item.pop("output_frames", None)
    return item
