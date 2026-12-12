"""Build independent Windows desktop and ComfyUI distributions from an allowlist."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "ComfyUI-SenseNova-Realita"
if not NODE.is_dir():
    NODE = ROOT
DIST = ROOT / "dist"


def publish_zip(name, paths):
    target = DIST / (name + ".zip")
    temp = target.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as bundle:
            for file, destination in paths:
                if file.name.casefold() == "roadmap.md":
                    raise ValueError("Local roadmap cannot be published")
                bundle.write(file, (Path(name) / destination).as_posix())
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def files(path):
    for file in sorted(path.rglob("*")):
        if file.is_file() and not any(part in {"__pycache__", ".git", ".pytest_cache"} for part in file.parts) and file.suffix != ".pyc":
            yield file


def application_files():
    desktop = ROOT / "desktop"
    app = [(desktop/n, Path(n)) for n in ("app.py","start.py","workspace.py","studio_update.py","version.json")]
    app += [(p,Path("ui")/p.relative_to(desktop/"ui")) for p in files(desktop/"ui")]
    app += [(p,p.relative_to(NODE)) for p in files(NODE/"realita_native")]
    return app


def windows_files():
    desktop = ROOT / "desktop"
    app = [(p,Path("app")/dest) for p,dest in application_files()]
    app += [(NODE/n,Path(n)) for n in ("LICENSE","NOTICE","MiniMax-H3-LICENSE.txt")]
    return app + [(desktop/n,Path(n)) for n in ("启动工作台.cmd","README.md","launcher.py")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--node-only", action="store_true")
    parser.add_argument("--runtime", type=Path, default=ROOT/".build/runtime")
    args = parser.parse_args()
    DIST.mkdir(exist_ok=True)
    inputs = [NODE/n for n in ("LICENSE","NOTICE","MiniMax-H3-LICENSE.txt","README.md","README.en.md",
                              "requirements.txt","pyproject.toml","安装节点依赖.cmd","install_examples.py",
                              "install_models.py","__init__.py","nodes.py")]
    for folder in ("realita_native","docs","locales","web","example_workflows"):
        inputs.extend(files(NODE/folder))
    archives = [publish_zip("ComfyUI-SenseNova-Realita", ((p,p.relative_to(NODE)) for p in inputs))]
    if not args.node_only:
        runtime = args.runtime.resolve()
        if not (runtime/"python.exe").is_file():
            raise FileNotFoundError("Prepare a Windows CUDA Python runtime before building")
        app = windows_files()
        app += [(p,Path("runtime")/p.relative_to(runtime)) for p in files(runtime)]
        archives.append(publish_zip("Realita-Studio-Windows",app))
    for archive in archives:
        with archive.open("rb") as inp:
            digest = hashlib.file_digest(inp, "sha256").hexdigest()
        print(f"{archive.name}  {archive.stat().st_size:,} bytes  {digest}",flush=True)
        archive.with_suffix(".sha256").write_text(digest+"  "+archive.name+"\n","utf-8")


if __name__ == "__main__":
    main()
