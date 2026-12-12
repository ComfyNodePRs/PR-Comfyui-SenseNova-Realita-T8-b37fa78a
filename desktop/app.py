from __future__ import annotations

import json
import hashlib
import math
import io
import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
if not (HERE / "realita_native").is_dir():
    node_dir = HERE.parent / "ComfyUI-SenseNova-Realita"
    sys.path.insert(0, str(node_dir if node_dir.is_dir() else HERE.parent))
from studio_update import Updates
from workspace import Workspace, directory, input_hashes, recording_path, validate_media


def create_app(home):
    work = Workspace(home)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.workspace = work
    updates = app.state.updates = Updates(os.environ.get("REALITA_STUDIO_ROOT"))
    queue_instance = uuid.uuid4().hex
    transfers = {"state":"idle", "file":"", "done":0, "total":0}
    download_lock = threading.Lock()
    media_lock = threading.Lock()
    stop_download = threading.Event()
    app.state.transfers = transfers
    asset_paths = {}
    # Keep broken references from local history editable without exposing a preview URL.
    unavailable_assets = set()
    def attach_previews(task, *, media=None):
        # Imported tasks have just been validated together. Drafts and job
        # history can refer to files edited since they were last opened.
        refresh = media is None
        if refresh:
            media = {}
        urls, hashes, durations = {}, {}, {}
        for field in ("reference_image", "ref_audio_path", "audio_path"):
            source = task.get(field)
            if isinstance(source, list):
                source = source[0] if source else None
            if not source:
                continue
            try:
                path = Path(source).resolve()
                if refresh:
                    unavailable_assets.add((field, path))
                if not path.is_file():
                    continue
                if refresh:
                    duration = validate_media(path, field, media=media)
                else:
                    duration = task.get("audio_duration")
                digest = input_hashes({field: str(path)}, media)[field]
            except (OSError, ValueError):
                # A damaged asset must not prevent recovering the other inputs.
                continue
            token = hashlib.sha256(str(path).encode("utf-8")).hexdigest()
            asset_paths[token] = path
            unavailable_assets.discard((field, path))
            hashes[field] = digest
            if field != "reference_image":
                durations[field] = duration
            urls[field] = f"/api/assets/{token}?v={digest}"
        return dict(task, asset_urls=urls, asset_hashes=hashes, asset_durations=durations)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.url.hostname
        origin = request.headers.get("origin")
        if host not in {"127.0.0.1", "localhost", "::1"} or (origin and urlparse(origin).netloc != request.url.netloc):
            return JSONResponse({"detail":"仅限本机工作台访问"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return JSONResponse({"detail":str(exc)}, status_code=400)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail":"未找到记录"}, status_code=404)

    @app.exception_handler(OSError)
    async def filesystem_error(request, exc):
        return JSONResponse({"detail":f"无法访问文件或目录：{exc}"}, status_code=400)

    @app.get("/api/update")
    def update_status():
        return updates.status()

    @app.put("/api/update")
    def update_preference(options: dict):
        return updates.configure(options.get("auto"))

    @app.post("/api/update")
    def update_check():
        return updates.check(manual=True)

    @app.get("/api/settings")
    def settings():
        return work.settings()

    @app.get("/api/model-status")
    def model_status():
        root = Path(work.settings()["model_dir"])
        return {"has_config":(root / "transformer_realita/config.json").is_file()}

    def invalidate_download():
        # Called under download_lock only for the same completed transfer.
        transfers.update(state="invalid", path=None, done=0,
                         file="模型文件已变动，请重新下载缺少文件或校验并修复")

    @app.put("/api/settings")
    def save_settings(values: dict):
        if "activate_download" not in values:
            return work.save_settings(values)
        from realita_native.download import scan
        with download_lock:
            if (transfers["state"] != "done" or not values["activate_download"]
                    or values["activate_download"] != transfers["id"]
                    or values.get("model_dir") != transfers["path"]
                    or values.get("download_dir") != transfers["destination"]
                    or values.get("precision") != transfers["precision"]):
                raise ValueError("下载任务已变化，请重新确认要使用的模型")
            try:
                info = scan(transfers["destination"], transfers["precision"])
            except (OSError, ValueError):
                invalidate_download()
                raise
            if info["missing"]:
                invalidate_download()
                raise ValueError(transfers["file"])
            return work.save_settings(values)

    @app.get("/api/draft")
    def draft():
        data = work.draft()
        if data["draft"]:
            assets = data["draft"]["assets"]
            preview = attach_previews({k:v["path"] for k,v in assets.items()})
            for key, asset in assets.items():
                asset["url"] = preview["asset_urls"].get(key)
                asset["sha256"] = preview["asset_hashes"].get(key)
                if key in ("audio_path", "ref_audio_path"):
                    asset["duration"] = preview["asset_durations"].get(key)
        return data

    @app.put("/api/draft")
    def save_draft(data: dict):
        if "draft" not in data:
            raise ValueError("未收到草稿内容，原草稿已保留")
        value = data.get("draft")
        if value is not None:
            if (not isinstance(value, dict) or value.get("mode") not in ("Ref2VA","RefA2V","RefA2VA")
                    or not isinstance(value.get("assets"), dict) or not isinstance(value.get("values"), dict)
                    or type(value.get("preview")) is not bool
                    or type(value.get("seconds",False)) is not bool
                    or ("sample_id" in value and (not isinstance(value["sample_id"],str) or not value["sample_id"].strip()))
                    or any(k not in {"prompt","width","height","seed","trim","fps"} or type(v) not in (str,int,float)
                           for k,v in value["values"].items())
                    or not isinstance(value.get("rows"), list) or not value["rows"]
                    or not all(isinstance(r, dict) and isinstance(r.get("motion_text"), str)
                               and type(r.get("end_frame")) in (int, float, type(None)) for r in value["rows"])):
                raise ValueError("草稿格式不正确，当前编辑内容仍在本窗口中")
            if "unfinished" in value:
                incomplete = value["unfinished"]
                if (not isinstance(incomplete, list) or len(incomplete) != len(value["rows"])
                        or not all(v is None or isinstance(v, str) for v in incomplete)):
                    raise ValueError("草稿中的时长格式不正确")
            for k, asset in value["assets"].items():
                if (k not in ("reference_image","audio_path","ref_audio_path") or not isinstance(asset, dict)
                        or not isinstance(asset.get("path"), str) or not asset["path"].strip()
                        or not isinstance(asset.get("name",""), str)):
                    raise ValueError("草稿素材格式错误")
                duration = asset.get("duration")
                if duration is not None and (type(duration) not in (int,float) or not 0 < duration < math.inf):
                    raise ValueError("草稿音频时长无效")
                path = Path(asset["path"]).resolve()
                if (path.is_file() and path.parent != work.media and path not in asset_paths.values()
                        and (k, path) not in unavailable_assets):
                    raise ValueError("请从工作台重新选择草稿素材")
                asset.pop("url", None)
                asset.pop("sha256", None)
        return {"revision":work.save_draft(value, data.get("revision"))}

    @app.get("/api/device")
    def device():
        # Avoid importing the entire inference stack just to paint the header.
        # With more than one adapter or an explicit mask, CUDA decides device 0.
        if os.name == "nt" and "CUDA_VISIBLE_DEVICES" not in os.environ and "torch" not in sys.modules:
            try:
                tool = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
                info = subprocess.run(
                    [str(tool), "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True, timeout=3, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
                lines = info.stdout.decode("utf-8").strip().splitlines()
                if len(lines) == 1:
                    name, free, total = lines[0].rsplit(",", 2)
                    if name.strip() and 0 <= int(free) <= int(total) and int(total) > 0:
                        return {"name":name.strip(), "free":int(free)*2**20, "total":int(total)*2**20}
            except (OSError, KeyError, ValueError, subprocess.SubprocessError):
                pass
        import torch
        if not torch.cuda.is_available():
            return {"name":"未检测到 CUDA 显卡","free":0,"total":0}
        from realita_native.memory import device_memory
        free,total = device_memory(0)
        return {"name":torch.cuda.get_device_name(0),"free":free,"total":total}

    @app.post("/api/choose")
    def choose(values: dict):
        import tkinter as tk
        from tkinter import filedialog
        dialog = tk.Tk()
        dialog.withdraw()
        dialog.attributes("-topmost", True)
        try:
            if values.get("kind") == "manifest":
                path = filedialog.askopenfilename(parent=dialog,filetypes=[("Realita manifest","*.json")])
            else:
                path = filedialog.askdirectory(parent=dialog)
            return {"path":path or ""}
        finally:
            dialog.destroy()

    @app.post("/api/media")
    def upload(file: UploadFile = File(...), kind: str = ""):
        suffix = Path(file.filename or "").suffix.lower()
        images = {".png",".jpg",".jpeg",".webp",".bmp"}
        kind = kind or ("reference_image" if suffix in images else "audio_path")
        if kind == "reference_image":
            if suffix not in images:
                raise ValueError("请选择 PNG、JPG、WebP 或 BMP 图片")
        elif kind not in ("audio_path","ref_audio_path") or suffix not in {".wav",".mp3",".flac",".ogg",".m4a",".aac",".mp4",".opus"}:
            raise ValueError("请选择可解码的音频或含音轨的 MP4")
        part = work.media / (uuid.uuid4().hex + ".part")
        digest = hashlib.sha256()
        try:
            with part.open("xb") as out:
                while chunk := file.file.read(1024**2):
                    digest.update(chunk)
                    out.write(chunk)
            duration = validate_media(part, kind)
            dest = work.media / (digest.hexdigest() + suffix)
            with media_lock:
                if dest.exists():
                    with dest.open("rb") as existing:
                        if hashlib.file_digest(existing, "sha256").digest() != digest.digest():
                            # A user may have edited the previously uploaded file in place.
                            dest = work.media / (uuid.uuid4().hex + suffix)
                if not dest.exists():
                    part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
        return {"name":file.filename,"path":str(dest),"url":"/api/media/" + dest.name,"duration":duration,"sha256":digest.hexdigest()}

    @app.get("/api/media/{name}")
    def media(name: str):
        path = (work.media / name).resolve()
        if path.parent != work.media or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/api/jobs")
    def jobs(request: Request, response: Response):
        tag = f'"{queue_instance}-{work.jobs_revision()}-{len(work.recovering)}"'
        headers = {"ETag":tag, "Cache-Control":"private, no-cache"}
        if request.headers.get("if-none-match") == tag:
            return Response(status_code=304, headers=headers)
        response.headers.update(headers)
        return work.jobs()

    @app.get("/api/assets/{token}")
    def preview_asset(token: str):
        path = asset_paths.get(token)
        if path is None or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path)

    @app.post("/api/example")
    def official_example(values: dict):
        from realita_native.examples import IDS, example
        if values.get("task") not in ("Ref2VA","RefA2V","RefA2VA"):
            raise ValueError("请选择生成方式")
        try:
            # The offline bundle holds only the pinned examples. Keep the draft
            # references inside the workspace when a user later moves the app.
            package = Path(os.environ.get("REALITA_STUDIO_ROOT", HERE.parent)) / "models" / "examples"
            key = IDS[values["task"]]
            if package.is_dir():
                for name in ["realita-official-examples.json",f"Realita-{key}-reference.jpg",f"Realita-{key}-audio.wav"]:
                    src, dest = package/name, work.media/name
                    with media_lock:
                        if src.is_file() and not dest.exists():
                            temp = dest.with_suffix(".part")
                            try:
                                shutil.copyfile(src, temp)
                                temp.replace(dest)
                            finally:
                                temp.unlink(missing_ok=True)
            media = {}
            task = next(work.validate_tasks([example(values["task"], work.media)], media=media))
            return attach_previews(task, media=media)
        except OSError as exc:
            raise ValueError("示例素材暂不可用。首次载入需要联网，也可以直接选择本机素材。") from exc

    @app.post("/api/jobs")
    def enqueue(task: dict):
        task.pop("settings", None)
        return {"id":work.enqueue([task])[0]}

    @app.get("/api/jobs/{key}")
    def job(key: str):
        row = work.job(key)
        row["input"] = attach_previews(row["input"])
        return row

    @app.post("/api/jobs/{key}/cancel")
    def cancel(key: str):
        work.cancel(key)
        return {"ok":True}

    @app.post("/api/jobs/{key}/cue")
    def cue(key: str, values: dict):
        index = work.edit_cue(key, values.get("text",""), values.get("chunk"))
        return {"chunk":index, "frame":17*index}

    def preview_files(output, after=0):
        path = Path(output)
        folder = path.parent / ".preview" / path.stem
        for clip in folder.glob("*.mp4"):
            stem = clip.stem
            if not (9 <= len(stem) <= 16 and stem.isascii() and stem.isdigit()):
                continue
            frame = int(stem)
            if not max(0, after) < frame <= 2**53 - 1 or stem != f"{frame:09d}":
                continue
            try:
                if clip.is_file() and clip.stat().st_size:
                    yield frame, clip
            except FileNotFoundError:
                # A rolling preview can expire between enumeration and stat.
                continue

    @app.get("/api/jobs/{key}/clips")
    def clips(key: str, after: int = 0):
        output = work.job(key)["output"]
        return sorted(n for n, _ in preview_files(output, after)) if output else []

    @app.api_route("/api/jobs/{key}/video", methods=["GET", "HEAD"])
    def video(key: str, frame: int | None = None):
        row = work.job(key)
        output = row["output"]
        if not output:
            raise HTTPException(404)
        if frame is None:
            path = recording_path(row)
            if not path:
                raise HTTPException(404)
        else:
            if not 1 <= frame <= 2**53 - 1:
                raise HTTPException(404)
            target = Path(output)
            path = target.parent / ".preview" / target.stem / f"{frame:09d}.mp4"
            if not path.is_file() or not path.stat().st_size:
                raise HTTPException(404)
        return FileResponse(path, media_type="video/mp4", filename=path.name, content_disposition_type="inline")

    @app.get("/api/jobs/{key}/poster")
    def poster(key: str):
        import av
        from PIL import Image
        row = work.job(key)
        if not row["output"]:
            raise HTTPException(404)
        running = row["status"] == "running"
        if running:
            path = min(preview_files(row["output"]), default=(0, None))[1]
        else:
            path = recording_path(row)
        if not path:
            raise HTTPException(404)
        try:
            with av.open(str(path)) as container:
                if not container.streams.video:
                    raise HTTPException(404)
                image = next(container.decode(video=0)).to_image()
        except (av.FFmpegError, StopIteration, OSError, ValueError, IndexError):
            raise HTTPException(404)
        image.thumbnail((768,768), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=86)
        cache = "no-store" if running else "private, max-age=86400"
        return Response(encoded.getvalue(), media_type="image/jpeg", headers={"Cache-Control":cache})

    @app.post("/api/manifest/export")
    def export_manifest(values: dict):
        task = next(work.prepare_tasks([values]))
        fields = ("task", "sample_id", "reference_image", "audio_path", "ref_audio_path",
                  "global_text", "width", "height", "seed", "fps", "output_frames", "preview")
        entry = {k: task[k] for k in fields if k in task}
        entry["segments"] = [{"end_frame": r["end_frame"], "motion_text": r["motion_text"]}
                             for r in task["segments"]]
        entry["literal_text"] = True
        return entry

    @app.post("/api/manifest")
    def import_manifest(values: dict):
        from realita_native.data import load_manifests, _read_text, _resolve_path, _reference_paths
        from realita_native.timeline import parse_timeline
        tasks = []
        media = {}
        enqueue = values.get("enqueue", False)
        if type(enqueue) is not bool:
            raise ValueError("加入队列选项须为 true 或 false")
        if not isinstance(values.get("path"), str) or not values["path"].strip():
            raise ValueError("请选择 JSON 清单")
        for i, item in enumerate(load_manifests([Path(values["path"])]), 1):
            task = dict(item.value)
            task.pop("settings", None)
            task.pop("asset_names", None)
            task.pop("_input_hashes", None)
            task.pop("asset_hashes", None)
            task.pop("asset_durations", None)
            try:
                task["global_text"] = _read_text(item, task.get("global_text"), "global_text")
                task["segments"] = [dict(s, motion_text=_read_text(item,s["motion_text"],"motion_text"))
                                    for s in parse_timeline(task.get("segments"))]
                task["reference_image"] = [str(p) for p in _reference_paths(item)]
                for field in ("audio_path","ref_audio_path"):
                    if task.get(field):
                        task[field] = str(_resolve_path(item,task[field],field))
                tasks.append(next(work.validate_tasks([task], media=media)))
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                raise ValueError(f"清单第 {i} 项：{exc}") from exc
        # External media may be replaced without changing its name, duration
        # or byte count. Hash a shared file only once per confirmation pass.
        for task in tasks:
            input_hashes(task, media)
        snapshot = hashlib.sha256(json.dumps([tasks, media], sort_keys=True, allow_nan=False).encode()).hexdigest()
        if enqueue:
            if "snapshot" in values and values["snapshot"] != snapshot:
                raise ValueError("清单、文字或素材已更改，请重新导入后确认。未添加任务。")
            return {"ids":work.enqueue(tasks, media=media)}
        return {"tasks":[attach_previews(task, media=media) for task in tasks],"snapshot":snapshot}

    @app.post("/api/unload")
    def unload():
        work.unload()
        return {"ok":True}

    @app.post("/api/quit")
    def quit_studio():
        work.request_shutdown()
        with download_lock:
            stop_download.set()
        threading.Timer(.3, app.state.request_exit).start()
        return {"ok":True}

    @app.post("/api/open")
    def open_folder(values: dict):
        dest = Path(work.settings()["output_dir"]) if values.get("folder") == "output" else work.home
        if values.get("job"):
            row = work.job(values["job"])
            dest = Path(row["output"]).parent if row["output"] else Path(row["input"]["settings"]["output_dir"])
        dest.mkdir(parents=True,exist_ok=True)
        if os.name == "nt":
            os.startfile(dest)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(dest)])
        return {"ok":True}

    @app.get("/api/download")
    def transfer():
        with download_lock:
            return dict(transfers)

    @app.post("/api/download/check")
    def check(values: dict):
        from realita_native.download import scan
        dest = directory(values.get("directory", work.settings()["download_dir"]))
        precision = values.get("precision", "Q4_0")
        with download_lock:
            prior = transfers.get("id") if transfers["state"] == "done" else None
        info = scan(dest, precision)
        if prior and info["missing"]:
            with download_lock:
                if (transfers.get("id") == prior and transfers["state"] == "done"
                        and transfers["precision"] == precision and Path(transfers["destination"]) == dest):
                    invalidate_download()
        disk = next((path for path in (dest,*dest.parents) if path.exists()), None)
        if disk is not None:
            info["disk_free"] = shutil.disk_usage(disk).free
        return info

    @app.post("/api/download")
    def start_download(values: dict):
        from realita_native.download import download, selected
        dest = directory(values.get("directory", work.settings()["download_dir"]))
        precision = values.get("precision", "Q4_0")
        next(selected(precision))
        verify = values.get("verify", False)
        if type(verify) is not bool:
            raise ValueError("校验选项须为 true 或 false")
        with download_lock:
            if work.quit:
                raise ValueError("工作台正在退出，未开始下载")
            if transfers["state"] in ("running", "pausing"):
                raise ValueError("已有下载正在运行")
            transfer_id = uuid.uuid4().hex
            transfers.update(id=transfer_id,state="running",file="核对清单",done=0,total=0,precision=precision,
                             destination=str(dest),verify=verify,path=None)
            stop_download.clear()

        def report(name,done,total):
            with download_lock:
                if transfers["state"] == "running":
                    transfers.update(file=name,done=done,total=total)

        def interrupt():
            if stop_download.is_set():
                raise InterruptedError("已暂停，可继续下载")

        def worker():
            path = None
            try:
                path = download(dest, precision, verify=verify, report=report, interrupt=interrupt)
                state, message = "done", "校验完成" if verify else "下载完成"
            except InterruptedError as exc:
                state, message = "paused", str(exc)
            except Exception as exc:
                state, message = ("paused", "已暂停，可继续下载") if stop_download.is_set() else ("failed", str(exc))
            with download_lock:
                if stop_download.is_set():
                    state, path = "paused", None
                    message = "已暂停，可继续校验" if verify else "已暂停，可继续下载"
                transfers.update(state=state,file=message,path=path)
        threading.Thread(target=worker,daemon=True,name="Realita model download").start()
        return {"ok":True, "id":transfer_id, "destination":str(dest)}

    @app.post("/api/download/pause")
    def pause_download():
        with download_lock:
            if transfers["state"] != "running":
                return {"ok":True}
            stop_download.set()
            transfers.update(state="pausing", file="正在暂停下载")
        try:
            from huggingface_hub.utils._xet import abort_xet_session
        except ImportError:
            pass
        else:
            abort_xet_session()
        return {"ok":True}

    app.mount("/", StaticFiles(directory=HERE/"ui", html=True), name="ui")
    return app
