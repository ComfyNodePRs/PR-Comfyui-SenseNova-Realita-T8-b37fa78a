"""Stable portable launcher. Keep the shipped app and all user data in place."""
import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parent
REQUIRED = {"start.py", "workspace.py", "app.py", "studio_update.py", "version.json",
            "ui/index.html", "ui/studio.js", "ui/studio.css", "realita_native/__init__.py",
            "realita_native/catalog.json", "realita_native/engine.py"}


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:0|[1-9]\d{0,6})(?:\.(?:0|[1-9]\d{0,6})){2}", value, flags=re.ASCII):
        raise ValueError("更新版本号不正确")
    return tuple(map(int, value.split(".")))


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def app_info(folder):
    data = json.loads((folder / "version.json").read_text("utf8"))
    version(data["version"])
    if data["runtime"] != 1:
        raise ValueError("需要新版运行环境，请从 GitHub 下载完整工作台")
    return data["version"]


def unpack(package, meta, directory, current):
    if version(meta["version"]) <= version(current):
        raise ValueError("更新版本不高于当前版本")
    if package.stat().st_size != meta["size"] or not 0 < meta["size"] <= 16 * 1024**2:
        raise ValueError("更新包大小异常")
    with package.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("更新包校验失败")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            if len(entries) > 500 or sum(f.file_size for f in entries) > 64 * 1024**2:
                raise ValueError("更新包解压大小异常")
            names = set()
            for entry in entries:
                name = entry.filename
                if not (name in REQUIRED or re.fullmatch(
                        r"realita_native/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.(?:py|json)", name)
                        or re.fullmatch(r"ui/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.(?:json|css|js|html|svg)", name)):
                    raise ValueError("更新包包含未知文件")
                path = directory / name
                if (name.lower() in names or path.is_reserved()
                        or (entry.external_attr >> 16) & 0o170000 == 0o120000):
                    raise ValueError("更新包包含异常文件")
                names.add(name.lower())
                path.parent.mkdir(parents=True, exist_ok=True)
                data = archive.read(entry)
                if name.endswith(".py"):
                    compile(data, name, "exec")
                path.write_bytes(data)
            if not REQUIRED.issubset(names) or app_info(directory) != meta["version"]:
                raise ValueError("更新包缺少必要文件或版本不匹配")


def select_app(root, store):
    original = root / "app"
    current = original
    active = store / "active.json"
    trial = store / "trial.json"
    pending = store / "pending.json"
    failed = store / "failed.json"

    def report(message):
        write_json(failed, {"message":message})

    if active.exists():
        try:
            name = json.loads(active.read_text("utf8"))["folder"]
            if not re.fullmatch(r"release-[a-z0-9_]+", name):
                raise ValueError("更新目录无效")
            chosen = store / name
            if not all((chosen / n).is_file() for n in REQUIRED):
                raise ValueError("更新目录不完整")
            if version(app_info(chosen)) > version(app_info(original)):
                current = chosen
        except (KeyError, ValueError, TypeError, OSError):
            report("已恢复随包版本，请重新检查更新")
    if trial.exists():
        # A startup which never reached ready() leaves the last good pointer intact.
        if current.name != trial.read_text("utf8"):
            report("上次更新未能启动，已恢复原版本")
        trial.unlink()
    if not pending.is_file():
        return current, lambda: None
    package = store / "pending.zip"
    candidate = Path(tempfile.mkdtemp(prefix="release-", dir=store))
    try:
        meta = json.loads(pending.read_text(encoding="utf8"))
        unpack(package, meta, candidate, app_info(current))
        trial.write_text(candidate.name, "utf8")
    except Exception as exc:
        report("更新校验未通过，继续使用原版本。" + str(exc)[:100])
        return current, lambda: None
    finally:
        pending.unlink(missing_ok=True)
        package.unlink(missing_ok=True)

    def ready():
        write_json(active, {"folder":candidate.name})
        trial.unlink(missing_ok=True)
        failed.unlink(missing_ok=True)

    return candidate, ready


def launch():
    store = ROOT / ".studio-update"
    store.mkdir(exist_ok=True)
    os.environ["REALITA_STUDIO_ROOT"] = str(ROOT)
    os.environ.setdefault("REALITA_DATA_DIR", str(ROOT / "data"))
    os.environ.setdefault("REALITA_MODEL_HOME", str(ROOT / "models"))
    with FileLock(store / "launcher.lock", timeout=0):
        folder, ready = select_app(ROOT, store)
        sys.path.insert(0, str(folder))
        from start import main
        main(ready=ready)


if __name__ == "__main__":
    try:
        launch()
    except Timeout:
        if sys.platform == "win32":
            import ctypes
            win = ctypes.windll.user32
            hwnd = win.FindWindowW(None, "Realita Studio · 音视频工作台")
            if hwnd:
                win.ShowWindow(hwnd, 9)
                win.SetForegroundWindow(hwnd)
            else:
                win.MessageBoxW(None, "工作台已启动，请稍候或检查浏览器。", "Realita Studio", 0x40)
    except Exception as exc:
        import traceback
        log = Path(os.environ.get("REALITA_DATA_DIR", ROOT / "data")) / "studio.log"
        try:
            with log.open("a", encoding="utf8") as output:
                traceback.print_exc(file=output)
        finally:
            if sys.platform == "win32" and "--headless" not in sys.argv:
                import ctypes
                ctypes.windll.user32.MessageBoxW(None, f"{exc}\n请重新启动工作台。日志见 {log}", "Realita Studio", 0x10)
            else:
                raise
