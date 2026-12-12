"""Persistent local workspace and a serial GPU generation queue."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import traceback
import uuid
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from filelock import FileLock


class Cancelled(Exception):
    pass


def directory(value):
    if not isinstance(value, str) or not value.strip().strip('"').strip():
        raise ValueError("目录不能为空")
    raw = Path(value.strip().strip('"')).expanduser()
    if os.name == "nt":
        parts = raw.parts[1:] if raw.anchor else raw.parts
        if any(p not in (".", "..") and (p.endswith((" ", ".")) or Path(p).is_reserved()
               or any(ch in '<>:"|?*' or ord(ch)<32 for ch in p)) for p in parts):
            raise ValueError("目录名含 Windows 不支持的字符或保留名称")
        if raw.drive and (not raw.root or not Path(raw.anchor).exists()):
            raise ValueError("请选择可用磁盘上的完整路径")
    path = raw.resolve()
    if any(p.exists() and not p.is_dir() for p in (path, *path.parents)):
        raise ValueError(f"请选择目录，不能选择文件：{path}")
    return path


def recording_path(row):
    """Use the same completed or partial recording for playback and Save As."""
    status, output = row["status"], row["output"]
    if not output or status not in ("done", "interrupted", "cancelled", "failed"):
        return None
    if status != "done" and (row.get("saved_frames") == 0 or
                             (status == "interrupted" and row.get("saved_frames") is None)):
        return None
    path = Path(output)
    if status != "done" and not path.is_file() and not path.name.endswith(".partial.mp4"):
        path = path.with_suffix(".partial.mp4")
    try:
        return path if path.is_file() and path.stat().st_size else None
    except FileNotFoundError:
        return None


def validate_media(path, kind, *, media=None):
    if kind == "reference_image":
        from PIL import Image
        try:
            with Image.open(path) as img:
                img.load()
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError("无法读取参考图，请重新选择有效的图片") from exc
        return None
    count, rate = audio_info(path, media=media)
    return count / rate


def audio_info(path, *, media=None):
    path = Path(path).resolve()
    stat = path.stat()
    # Reuse the digest already needed for preview or enqueue. File attributes
    # alone can survive an edit (e.g. a new sample rate in the same WAV).
    digest = None if media is None else input_hashes({"audio_path": str(path)}, media)["audio_path"]
    return _audio_info(path, stat.st_size, stat.st_mtime_ns, stat.st_ino, digest)


@lru_cache(maxsize=128)
def _audio_info(path, size, modified_ns, inode, digest):
    """Count actual decoded samples, including codec trim, without retaining PCM."""
    import av
    import numpy as np
    count = 0
    signature = None
    try:
        with av.open(str(path)) as media:
            if not media.streams.audio:
                raise ValueError("文件中没有音轨")
            for frame in media.decode(audio=0):
                channels = len(frame.layout.channels)
                if channels not in (1, 2) or not frame.sample_rate:
                    raise ValueError("请使用采样率有效的单声道或双声道录音")
                if signature and signature != (channels, frame.sample_rate):
                    raise ValueError("录音中途改变了声道数或采样率，请先转换为统一格式")
                signature = channels, frame.sample_rate
                if frame.format.name.startswith(("flt", "dbl")) and not np.isfinite(frame.to_ndarray()).all():
                    raise ValueError("音频包含无效采样，请转换或重新选择录音")
                count += frame.samples
    except (OSError, av.FFmpegError) as exc:
        raise ValueError("无法解码音频，请选择有效的录音文件") from exc
    if not count:
        raise ValueError("录音中没有可用的音频采样")
    return count, signature[1]


def input_hashes(task, cache=None, interrupt=None):
    """Bind queued media by content, independently of portable file paths."""
    cache = {} if cache is None else cache
    hashes = {}
    for field in ("reference_image", "audio_path", "ref_audio_path"):
        name = task.get(field)
        if not name:
            continue
        if isinstance(name, list):
            name = name[0]
        if name not in cache:
            with Path(name).open("rb") as handle:
                if interrupt is None:
                    digest = hashlib.file_digest(handle, "sha256")
                else:
                    digest = hashlib.sha256()
                    while block := handle.read(4 * 1024**2):
                        interrupt()
                        digest.update(block)
            cache[name] = digest.hexdigest()
        hashes[field] = cache[name]
    return hashes


class Workspace:
    def __init__(self, home):
        self.home = Path(home).resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.instance_lock = FileLock(self.home/"studio.lock", timeout=0, thread_local=False)
        self.instance_lock.acquire()
        self.media = self.home / "media"
        self.media.mkdir(exist_ok=True)
        self.db = self.home / "workspace.sqlite"
        self.condition = threading.Condition(threading.RLock())
        self.active = None
        self.engine = None
        self.quit = False
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY,value TEXT);
                CREATE TABLE IF NOT EXISTS location (id INTEGER PRIMARY KEY, home TEXT);
                CREATE TABLE IF NOT EXISTS draft (id INTEGER PRIMARY KEY, revision INTEGER, value TEXT);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, created REAL, status TEXT, input TEXT,
                    message TEXT, done INTEGER DEFAULT 0, total INTEGER DEFAULT 0,
                    output TEXT, receipt TEXT, elapsed REAL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS queue_version (id INTEGER PRIMARY KEY, revision INTEGER);
                INSERT OR IGNORE INTO queue_version VALUES (1,0);
                CREATE TRIGGER IF NOT EXISTS jobs_added AFTER INSERT ON jobs
                    BEGIN UPDATE queue_version SET revision=revision+1 WHERE id=1; END;
                CREATE TRIGGER IF NOT EXISTS jobs_edited AFTER UPDATE ON jobs
                    BEGIN UPDATE queue_version SET revision=revision+1 WHERE id=1; END;
                CREATE TRIGGER IF NOT EXISTS jobs_removed AFTER DELETE ON jobs
                    BEGIN UPDATE queue_version SET revision=revision+1 WHERE id=1; END;
                UPDATE jobs SET status='interrupted',message='上次运行中断，可复用参数重新生成'
                    WHERE status='running';
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            if "playable" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN playable INTEGER DEFAULT 0")
            if "started" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN started REAL")
            if "saved_frames" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN saved_frames INTEGER")
            prior = db.execute("SELECT home FROM location WHERE id=1").fetchone()
            if prior and Path(prior[0]) != self.home:
                self._relocate(db, Path(prior[0]))
            db.execute("INSERT OR REPLACE INTO location VALUES (1,?)", (str(self.home),))
            self.recovering = {row[0] for row in db.execute(
                """SELECT id FROM jobs WHERE status='interrupted' AND output IS NOT NULL
                   AND (saved_frames IS NULL OR (saved_frames=0
                        AND (message='上次运行中断，可复用参数重新生成' OR message LIKE '录像恢复失败%')))""")}
        self.thread = threading.Thread(target=self._work, name="Realita GPU queue", daemon=True)
        self.thread.start()

    def connect(self):
        db = sqlite3.connect(self.db, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def _relocate(self, db, old):
        """Rebase managed paths only when the recorded workspace itself moved."""
        folders = {"media": (old/"media", self.media), "output_dir": (old/"outputs", self.home/"outputs")}
        if old.name == self.home.name == "data":
            folders["model_dir"] = folders["download_dir"] = (old.parent/"models", self.home.parent/"models")

        def moved(value, kind):
            if kind not in folders or not isinstance(value, str) or not value:
                return value
            previous, current = folders[kind]
            path = Path(value)
            if not path.is_relative_to(previous) or ".." in path.parts:
                return value
            return str(current / path.relative_to(previous))

        def settings(values):
            for key in ("model_dir", "output_dir", "download_dir"):
                if key in values:
                    values[key] = moved(values[key], key)

        for row in db.execute("SELECT key,value FROM settings").fetchall():
            value = json.loads(row["value"])
            updated = moved(value, row["key"])
            if updated != value:
                db.execute("UPDATE settings SET value=? WHERE key=?", (json.dumps(updated), row["key"]))
        row = db.execute("SELECT value FROM draft WHERE id=1").fetchone()
        if row and (draft := json.loads(row[0])):
            for asset in draft.get("assets", {}).values():
                asset["path"] = moved(asset.get("path"), "media")
            db.execute("UPDATE draft SET value=? WHERE id=1", (json.dumps(draft, ensure_ascii=False),))
        for row in db.execute("SELECT id,input,output,receipt FROM jobs"):
            task = json.loads(row["input"])
            for key in ("reference_image","audio_path","ref_audio_path"):
                if key in task:
                    value = task[key]
                    task[key] = [moved(p, "media") for p in value] if isinstance(value, list) else moved(value, "media")
            settings(task.get("settings", {}))
            receipt = row["receipt"]
            if receipt:
                info = json.loads(receipt)
                if isinstance(info, dict) and "path" in info:
                    info["path"] = moved(info["path"], "output_dir")
                    receipt = json.dumps(info, ensure_ascii=False)
            db.execute("UPDATE jobs SET input=?,output=?,receipt=? WHERE id=?",
                       (json.dumps(task, ensure_ascii=False), moved(row["output"], "output_dir"), receipt, row["id"]))

    def settings(self):
        with closing(self.connect()) as db:
            return self._read_settings(db)

    def _read_settings(self, db):
        base = Path(os.environ.get("REALITA_MODEL_HOME", self.home.parent / "models")).resolve()
        values = {"model_dir": str(base / "SenseNova-Realita-V1.0"),
                  "output_dir": str(self.home / "outputs"), "precision": "Auto", "resident_gib": -1,
                  "fast_weights": True, "fp8_gemm": False}
        values.update((row["key"], json.loads(row["value"])) for row in db.execute("SELECT * FROM settings"))
        values.setdefault("download_dir", str(Path(values["model_dir"]).parent))
        return values

    def draft(self):
        with closing(self.connect()) as db:
            row = db.execute("SELECT revision,value FROM draft WHERE id=1").fetchone()
        return {"revision": row["revision"], "draft": json.loads(row["value"])} if row else {"revision":0,"draft":None}

    def save_draft(self, draft, revision):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT revision,value FROM draft WHERE id=1").fetchone()
            if type(revision) is int and row and row["revision"] == revision + 1:
                # A PUT may have committed just before its HTTP response was lost.
                if json.loads(row["value"]) == draft:
                    return row["revision"]
            if type(revision) is not int or revision != (row["revision"] if row else 0):
                raise ValueError("另一窗口已更新草稿，本窗口暂停自动保存。请先导出需要保留的内容。")
            db.execute("INSERT OR REPLACE INTO draft VALUES (1,?,?)",
                       (revision+1, json.dumps(draft, ensure_ascii=False, allow_nan=False)))
        return revision+1

    def save_settings(self, values):
        from realita_native.timeline import PRECISIONS
        previous = values.get("previous")
        if "previous" in values and not isinstance(previous, dict):
            raise ValueError("设置版本格式有误，请重新读取")
        approved = {k: values[k] for k in self.settings() if k in values}
        for key in ("model_dir", "output_dir", "download_dir"):
            if key in approved:
                approved[key] = str(directory(approved[key]))
        for key in ("fast_weights", "fp8_gemm"):
            if key in approved and type(approved[key]) != bool:
                raise ValueError("优化开关须为 true 或 false")
        if "precision" in approved and approved["precision"] not in PRECISIONS:
            raise ValueError("无效精度")
        if "resident_gib" in approved:
            budget = approved["resident_gib"]
            if type(budget) not in (int, float):
                raise ValueError("请填写显存预算")
            if budget != -1 and not 0 <= budget <= 256:
                raise ValueError("显存预算应为 -1（自动）或 0 到 256 GiB")
            approved["resident_gib"] = budget
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = self._read_settings(db)
            if previous is not None and any(current[k] != previous.get(k) and current[k] != v
                                            for k, v in approved.items()):
                raise ValueError("另一窗口已修改相同设置，请载入最新设置后再编辑")
            db.executemany("INSERT OR REPLACE INTO settings VALUES (?,?)",
                           [(k,json.dumps(v, ensure_ascii=False)) for k,v in approved.items()])
            return self._read_settings(db)

    @staticmethod
    def validate_tasks(tasks, *, media=None):
        from realita_native.timeline import DRIVING_RATE, H3Task, audio_target_frames, build_segment_schedule, parse_timeline
        for task in tasks:
            task = dict(task)
            try:
                mode = H3Task(task.get("task"))
            except (TypeError, ValueError) as exc:
                raise ValueError("请选择有效的生成方式") from exc
            if not isinstance(task.get("global_text"), str) or not task["global_text"].strip():
                raise ValueError("请填写角色和场景描述")
            if "sample_id" in task and (not isinstance(task["sample_id"], str) or not task["sample_id"].strip()):
                raise ValueError("sample_id 必须是非空文本")
            refs = task.get("reference_image")
            refs = [refs] if isinstance(refs, str) else refs
            if not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], str) or not Path(refs[0]).is_file():
                raise ValueError("需要一张存在的参考图")
            validate_media(refs[0], "reference_image")
            task["reference_image"] = [str(Path(refs[0]).resolve())]
            for key in ("width","height"):
                v = task.get(key)
                if type(v) != int or not 32 <= v <= 4096 or v % 32:
                    raise ValueError("宽高须为 32 到 4096 的 32 倍数")
            seed = task.get("seed", 42)
            if type(seed) is not int or not 0 <= seed <= 2**53 - 1:
                raise ValueError("种子须为 0 至 9007199254740991 的整数")
            if type(task.get("preview", True)) != bool:
                raise ValueError("预览选项须为 true 或 false")
            rows = task["segments"] = parse_timeline(task.get("segments"))
            _, _, frames = build_segment_schedule([s["end_frame"] for s in rows], task.get("fps", 24))
            required = {"RefA2V":"audio_path","RefA2VA":"ref_audio_path"}.get(mode.value)
            task.pop("audio_duration", None)
            for field in ("audio_path", "ref_audio_path"):
                if field != required:
                    task.pop(field, None)
                    continue
                if not isinstance(task.get(field), str) or not Path(task[field]).is_file():
                    raise ValueError("请选择当前模式的音频")
                task[field] = str(Path(task[field]).resolve())
                samples, rate = audio_info(task[field], media=media)
                task["audio_duration"] = samples / rate
                if field == "audio_path":
                    resampled = (samples * DRIVING_RATE + rate - 1) // rate
                    frames = min(frames, audio_target_frames(resampled, DRIVING_RATE))
            output_frames = task.get("output_frames", 0)
            if type(output_frames) != int or not 0 <= output_frames <= frames:
                raise ValueError(f"导出帧数须在 0 到 {frames} 之间，0 表示全部")
            task["effective_frames"] = output_frames or frames
            task.pop("asset_urls", None)
            task.pop("asset_durations", None)
            yield task

    def prepare_tasks(self, tasks, *, media=None):
        """Use the same validated preview and file identity for export and render."""
        media = {} if media is None else media
        for task in self.validate_tasks(tasks, media=media):
            hashes = input_hashes(task, media)
            if "_input_hashes" in task and task["_input_hashes"] != hashes:
                raise ValueError("上次任务的素材已更改，请先复用参数，核对素材后重新生成")
            expected = task.pop("asset_hashes", {})
            if not isinstance(expected, dict) or any(hashes.get(k) != v for k, v in expected.items()):
                raise ValueError("预览后素材已更改，请重新选择素材或重新载入清单，核对后再试")
            task["_input_hashes"] = hashes
            yield task

    def enqueue(self, tasks, *, media=None):
        from realita_native.timeline import PRECISIONS
        settings = self.settings()
        records = []
        for task in self.prepare_tasks(tasks, media=media):
            task["settings"] = dict(settings, **task.get("settings", {}))
            if task["settings"]["precision"] not in PRECISIONS:
                raise ValueError("无效精度")
            key = uuid.uuid4().hex
            records.append((key, time.time(), "queued", json.dumps(task, ensure_ascii=False, allow_nan=False), "等待生成"))
        if not records:
            raise ValueError("没有可加入队列的任务")
        with self.condition:
            if self.quit:
                raise ValueError("工作台正在退出，未添加任务")
            with closing(self.connect()) as db, db:
                db.executemany("INSERT INTO jobs(id,created,status,input,message) VALUES (?,?,?,?,?)", records)
            self.condition.notify_all()
        return [r[0] for r in records]

    def jobs_revision(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT revision FROM queue_version WHERE id=1").fetchone()[0]

    def jobs(self):
        recovering = self.recovering.copy()
        with closing(self.connect()) as db:
            jobs = [dict(row) for row in db.execute(
                """SELECT id,created,started,status,message,done,total,output,elapsed,playable,saved_frames,
                          json_extract(input,'$.task') AS mode, json_extract(input,'$.width') AS width,
                          json_extract(input,'$.height') AS height, json_extract(input,'$.seed') AS seed,
                          json_extract(input,'$.asset_names.reference_image') AS image_name,
                          json_extract(input,'$.preview') AS preview, json_extract(input,'$.sample_id') AS sample_id,
                          json_extract(input,'$.effective_frames') AS frames,
                          json_extract(input,'$.reference_image[0]') AS reference,
                          coalesce(json_extract(input,'$.asset_names.audio_path'),
                                   json_extract(input,'$.asset_names.ref_audio_path'),
                                   json_extract(input,'$.audio_path'),json_extract(input,'$.ref_audio_path')) AS audio_name
                   FROM jobs ORDER BY created DESC,rowid DESC""")]
        for job in jobs:
            if job["id"] in recovering:
                job["recovering"] = True
                job["message"] = "正在检查中断任务的录像…"
            elif (job["status"] in ("cancelled","failed","interrupted") and job["output"]
                    and job["saved_frames"] is None):
                from realita_native.recording import partial_frames
                job["saved_frames"] = partial_frames(job["output"])
                self.update(job["id"], saved_frames=job["saved_frames"])
            path = job.pop("reference")
            if not job["image_name"] and path:
                job["image_name"] = Path(path).name
            if job["audio_name"]:
                job["audio_name"] = Path(str(job["audio_name"])).name
        return jobs

    def job(self, key):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
        if not row:
            raise KeyError(key)
        row = dict(row)
        row["input"] = json.loads(row["input"])
        row["receipt"] = json.loads(row["receipt"]) if row["receipt"] else None
        return row

    def update(self, key, **fields):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE jobs SET " + ",".join(k+"=?" for k in fields) + " WHERE id=?",
                       [*fields.values(), key])

    def cancel(self, key):
        with self.condition:
            if self.active and self.active["id"] == key:
                with closing(self.connect()) as db, db:
                    updated = db.execute("UPDATE jobs SET message=? WHERE id=? AND status='running'",
                                         ("正在停止并保存已完成部分", key))
                    if not updated.rowcount:
                        raise ValueError("任务已结束")
                self.active["stop"].set()
                return
            with closing(self.connect()) as db, db:
                cursor = db.execute("UPDATE jobs SET status='cancelled',message='已取消' WHERE id=? AND status='queued'", (key,))
                if not cursor.rowcount:
                    raise ValueError("任务已结束")

    def edit_cue(self, key, text, chunk=None):
        with self.condition:
            if not self.active or self.active["id"] != key or self.active["stop"].is_set():
                raise ValueError("任务尚未开始或已结束")
            return self.active["cues"].put(text, chunk)

    def _recover(self, key):
        from realita_native.recording import recorded_frames, recover_previews
        row = self.job(key)
        path = Path(row["output"])
        def check_exit():
            if self.quit:
                raise Cancelled()

        full = recorded_frames(path, verify=True, interrupt=check_exit)
        if full:
            if full == row["input"].get("effective_frames"):
                self.update(key, status="done", saved_frames=full, message="已找回完整成片")
            else:
                self.update(key, saved_frames=full, message=f"已找回录像 · {full} 帧")
            return
        partial = path.with_suffix(".partial.mp4")
        saved = recorded_frames(partial, verify=True, interrupt=check_exit)
        if saved:
            self.update(key, saved_frames=saved, output=str(partial if path.exists() else path),
                        message=f"上次运行中断，已保存 {saved} 帧")
            return
        restored = recover_previews(path, interrupt=check_exit)
        if restored is None:
            self.update(key, saved_frames=0, message="上次运行中断，没有完整片段可恢复，可重试")
            return
        output, first, count = restored
        self.update(key, output=str(output), saved_frames=count,
                    message=f"已从预览恢复第 {first} 至 {first+count-1} 帧，共 {count} 帧")

    def _work(self):
        for key in list(self.recovering):
            if self.quit:
                return
            try:
                self._recover(key)
            except Cancelled:
                # Keep the interrupted record eligible for recovery at next launch.
                return
            except Exception as exc:
                self.update(key, saved_frames=0, message=f"录像恢复失败，原文件已保留：{exc}")
            finally:
                with self.condition:
                    self.recovering.discard(key)
        while True:
            with self.condition:
                if self.quit:
                    return
                with closing(self.connect()) as db:
                    row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created,rowid LIMIT 1").fetchone()
                if not row:
                    self.condition.wait()
                    continue
                from realita_native.timeline import LiveCues
                limit = json.loads(row["input"]).get("effective_frames")
                session = self.active = {"id": row["id"], "stop": threading.Event(),
                                         "cues": LiveCues((limit + 16)//17 if limit else None)}
                self.update(row["id"], status="running", message="正在准备输入", started=time.time())
            try:
                self._process(row, session)
            except BaseException as exc:
                if isinstance(exc, Cancelled):
                    message = "已停止"
                elif "OutOfMemory" in type(exc).__name__:
                    message = "显存不足。可在设置中降低常驻预算，或复用参数后缩小画幅。"
                else:
                    message = f"{type(exc).__name__}: {exc}"
                from realita_native.recording import partial_frames
                saved = partial_frames(self.job(row["id"])["output"])
                self.update(row["id"], status="cancelled" if isinstance(exc, Cancelled) else "failed",
                            message=message, saved_frames=saved)
                if not isinstance(exc, Cancelled):
                    try:
                        (self.home / f"{row['id']}.log").write_text(traceback.format_exc(), encoding="utf-8")
                    except OSError:
                        pass
            finally:
                with self.condition:
                    self.active = None

    def _process(self, row, session):
        key, task = row["id"], json.loads(row["input"])
        settings = task["settings"]
        def check():
            if session["stop"].is_set():
                raise Cancelled()
        check()
        def input_stamps():
            paths = [*task["reference_image"], task.get("audio_path"), task.get("ref_audio_path")]
            stats = (Path(p).stat() for p in paths if p)
            return [(s.st_ino, s.st_size, s.st_mtime_ns) for s in stats]
        if "_input_hashes" in task:
            try:
                stamps = input_stamps()
                current = input_hashes(task, interrupt=check)
            except OSError as exc:
                raise ValueError("排队时选择的素材无法读取，请复用参数并重新选择素材") from exc
            if current != task["_input_hashes"]:
                raise ValueError("排队后素材已更改，请复用参数并确认素材后重新生成")
        if not (Path(settings["model_dir"]) / "transformer_realita/config.json").is_file():
            raise ValueError(f"未找到模型配置，请在「模型与设置」选择完整的模型目录或下载权重。当前目录 {settings['model_dir']}")
        from realita_native.data import ManifestItem, build_batch
        from realita_native.config import InputConfig
        from realita_native.engine import Engine
        start = time.monotonic()
        path = Path(settings["output_dir"]) / f"Realita-{key}.mp4"
        source = self.home / "task.json"
        check()
        batch = build_batch(ManifestItem(task, source, 0), InputConfig(manifests=[source]),
                            audio_cache=path.parent / ".audio-cache", literal_text=True)
        check()
        if "_input_hashes" in task and stamps != input_stamps():
            raise ValueError("读取期间素材已经变化，请核对后重新生成")
        cues = session["cues"]
        with cues.lock:
            cues.total = (min(task.get("output_frames") or 2**63, int(batch["video_shape"][0, 0])) + 16) // 17
        if self.engine is None:
            self.engine = Engine()
        self.update(key, output=str(path))
        receipt = self.engine.render(settings["model_dir"], settings["precision"], batch, path,
            seed=task.get("seed", 42), output_frames=task.get("output_frames", 0),
            resident_gib=float(settings["resident_gib"]), cues=session["cues"], interrupt=check,
            fast_weights=settings.get("fast_weights", True),
            fp8_gemm=settings.get("fp8_gemm", False),
            status=lambda text: None if session["stop"].is_set() else self.update(key,message=text),
            progress=lambda done,total: self.update(key,done=done,total=total,elapsed=time.monotonic()-start),
            preview=(lambda p,frames: self.update(key,playable=frames,elapsed=time.monotonic()-start))
                    if task.get("preview",True) else None)
        receipt["motion_edits"] = list(cues.applied)
        message = "已完成 · 实时预览写入失败，成片已保存" if receipt.get("preview_warning") else "已完成"
        self.update(key, status="done", message=message, receipt=json.dumps(receipt,ensure_ascii=False),
                    elapsed=time.monotonic()-start, saved_frames=receipt["frames"])

    def unload(self):
        with self.condition:
            if self.active:
                raise ValueError("请先停止当前任务")
            if self.engine:
                self.engine.unload()

    def request_shutdown(self):
        """Stop dispatch immediately, including during the HTTP shutdown grace period."""
        with self.condition:
            self.quit = True
            if self.active:
                self.active["stop"].set()
            self.condition.notify_all()

    def shutdown(self):
        self.request_shutdown()
        self.thread.join()
        self.instance_lock.release()
