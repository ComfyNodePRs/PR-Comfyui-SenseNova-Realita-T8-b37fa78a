"""Check stable GitHub releases in the background. Never update running code."""
import hashlib
import json
import os
import re
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "T8mars/Comfyui-SenseNova-Realita-T8"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
ASSET = "Realita-Studio-update-v1.zip"
VERSION = json.loads((HERE / "version.json").read_text("utf8"))["version"]
LIMIT = 16 * 1024**2


def release(data, current):
    from launcher import version
    tag = data.get("tag_name", "")
    if not tag.startswith("v") or data.get("draft") or data.get("prerelease"):
        raise ValueError("未找到稳定版本")
    if version(tag[1:]) <= version(current):
        return None
    url = f"https://github.com/{REPO}/releases/download/{tag}/{ASSET}"
    for asset in data.get("assets", []):
        if asset.get("name") != ASSET:
            continue
        digest = asset.get("digest") or ""
        if (not re.fullmatch("sha256:[0-9a-f]{64}", digest)
                or asset.get("browser_download_url") != url or asset.get("state") != "uploaded"
                or not 0 < asset["size"] <= LIMIT):
            raise ValueError("发布文件缺少有效校验信息")
        return dict(version=tag[1:], url=url, sha256=digest[7:], size=asset["size"])
    raise ValueError("此版本需要完整安装包，请查看 GitHub 发布页")


def fetch(client, meta, destination):
    digest = hashlib.sha256()
    count = 0
    with client.stream("GET", meta["url"]) as response:
        response.raise_for_status()
        if response.url.scheme != "https":
            raise ValueError("更新服务连接异常")
        with destination.open("wb") as output:
            for chunk in response.iter_bytes(65536):
                count += len(chunk)
                if count > meta["size"]:
                    raise ValueError("更新包大小异常")
                digest.update(chunk)
                output.write(chunk)
    if count != meta["size"] or digest.hexdigest() != meta["sha256"]:
        raise ValueError("更新包校验失败，仍使用当前版本")


class Updates:
    def __init__(self, root=None):
        self.lock = threading.RLock()
        self.store = Path(root) / ".studio-update" if root else None
        self.info = dict(version=VERSION, portable=bool(root), auto=False, state="idle",
                         message="可手动检查新版" if root else "请通过启动工作台.cmd 使用自动更新")
        if not root:
            return
        self.store.mkdir(exist_ok=True)
        config = self.store / "preferences.json"
        self.info["auto"] = not (Path(root) / "models/manifest.json").is_file()
        try:
            if config.exists():
                self.info["auto"] = json.loads(config.read_text("utf8"))["auto"] is True
            if (self.store / "failed.json").exists():
                report = json.loads((self.store / "failed.json").read_text("utf8"))
                self.info.update(state="error", message=report["message"])
        except (OSError, ValueError, KeyError, TypeError):
            self.info.update(state="error", auto=False, message="更新配置读取失败，请重新设置")

    def status(self):
        with self.lock:
            return self.info.copy()

    def configure(self, enabled):
        with self.lock:
            if type(enabled) is not bool or not self.store:
                raise ValueError("无法更改自动更新选项")
            from launcher import write_json
            write_json(self.store / "preferences.json", {"auto":enabled})
            self.info["auto"] = enabled
            return self.status()

    def check(self, manual=False):
        with self.lock:
            if (not self.store or self.info["state"] in ("checking", "ready")
                    or (not manual and (not self.info["auto"] or self.info["state"] == "error"))):
                return self.status()
            self.info.update(state="checking", message="正在检查 GitHub 稳定版…")
            threading.Thread(target=self._worker, args=(manual,), daemon=True, name="Studio update").start()
            return self.status()

    def _worker(self, manual):
        temp = self.store / "download.part"
        try:
            from launcher import write_json
            import httpx
            with httpx.Client(timeout=12, follow_redirects=True, headers={"User-Agent":"Realita-Studio/" + VERSION}) as client:
                response = client.get(API)
                response.raise_for_status()
                if response.url.scheme != "https" or len(response.content) > 1024**2:
                    raise ValueError("无法验证 GitHub 版本信息")
                meta = release(response.json(), VERSION)
                if meta:
                    with self.lock:
                        self.info["message"] = "正在下载并校验 v" + meta["version"] + "…"
                    fetch(client, meta, temp)
            with self.lock:
                if not manual and not self.info["auto"]:
                    self.info.update(state="idle", message="自动更新已关闭")
                    return
                if meta:
                    temp.replace(self.store / "pending.zip")
                    write_json(self.store / "pending.json", meta)
                    self.info.update(state="ready", message=f"v{meta['version']} 已就绪，退出后再次启动即生效")
                else:
                    self.info.update(state="current", message="已是最新稳定版")
                (self.store / "failed.json").unlink(missing_ok=True)
        except Exception as exc:
            msg = str(exc) if isinstance(exc, ValueError) and str(exc)[:1] in "更未发此无" else "暂时无法检查更新，请稍后重试"
            with self.lock:
                self.info.update(state="error", message=msg)
        finally:
            temp.unlink(missing_ok=True)
