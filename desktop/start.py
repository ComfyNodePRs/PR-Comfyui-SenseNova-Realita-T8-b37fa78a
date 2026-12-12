import argparse
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
import socket
import sys
import threading
import time
import webbrowser
from filelock import Timeout

HERE = Path(__file__).resolve().parent


def install_save_dialog(window, work):
    """Use a native Save As dialog even if WebView2 blocks automatic downloads."""
    from webview import FileDialog

    def save(name, file_type, *, source=None, text=None):
        choice = window.create_file_dialog(FileDialog.SAVE, save_filename=name, file_types=(file_type,))
        if not choice:
            return ""
        dest = Path(choice if isinstance(choice, str) else choice[0])
        if dest.suffix.lower() != Path(name).suffix:
            raise ValueError(f"请保留文件扩展名 {Path(name).suffix}")
        if source and source.resolve() == dest.resolve():
            return dest.name
        # Do not truncate an existing file if the disk fills up during the copy.
        fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
        os.close(fd)
        try:
            if source:
                shutil.copyfile(source, tmp)
            else:
                Path(tmp).write_text(text, encoding="utf-8")
            os.replace(tmp, dest)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return dest.name

    def save_manifest(task):
        return save("realita-manifest.json", "Realita (*.json)",
                    text=json.dumps([task], ensure_ascii=False, indent=2))

    def save_video(job_id):
        from workspace import recording_path
        row = work.job(job_id)
        source = recording_path(row)
        if source is None:
            if row["status"] == "done":
                raise ValueError("成片已移动或删除，请检查输出目录")
            raise ValueError("该任务尚无可保存的视频，请检查任务状态和输出目录")
        return save(source.name, "MP4 (*.mp4)", source=source)

    window.expose(save_manifest, save_video)


def install_close_handler(window, app, server):
    # WinForms blocks its UI thread in FormClosing. Let the WebView flush the
    # latest edit on a separate thread and request the final close via /api/quit.
    closing = threading.Lock()

    def flush():
        try:
            started = window.evaluate_js(
                "typeof exitStudio === 'function' && (exitStudio().catch(e=>message(e.message)),true)"
            )
            if not started:
                app.state.request_exit()
        except Exception:
            logging.exception("无法通知编辑器保存草稿")
            if window.create_confirmation_dialog("退出工作台", "无法保存最新草稿，仍要退出吗？"):
                app.state.request_exit()
        finally:
            closing.release()

    def confirm_busy_exit():
        if server.should_exit:
            return True
        if app.state.workspace.active or app.state.transfers["state"] in ("running", "pausing"):
            if not window.create_confirmation_dialog("退出工作台", "正在生成或下载。确定停止当前操作并退出吗？排队任务会保留。"):
                return False
        # The editor can accept input before WebView2 fires its final loaded
        # event. evaluate_js waits for the bridge on the worker thread.
        if not window.events.before_load.is_set():
            return True
        if closing.acquire(blocking=False):
            threading.Thread(target=flush, daemon=True).start()
        return False

    window.events.closing += confirm_busy_exit


def main(ready=lambda: None):
    parser = argparse.ArgumentParser(description="SenseNova Realita Studio")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("REALITA_DATA_DIR", HERE/"data")))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    # pythonw has no console. Keep startup failures in the portable data directory.
    if sys.stdout is None:
        sys.stdout = sys.stderr = (args.data/"studio.log").open("a",encoding="utf-8",buffering=1)
    import uvicorn
    from app import create_app
    instance_file = args.data/"studio-instance.json"
    try:
        app = create_app(args.data)
    except Timeout:
        if args.headless:
            raise RuntimeError("此数据目录已有工作台在运行")
        if sys.platform == "win32":
            import ctypes
            user32 = ctypes.windll.user32
            handle = user32.FindWindowW(None, "Realita Studio · 音视频工作台")
            if handle:
                user32.ShowWindow(handle, 9)
                user32.SetForegroundWindow(handle)
                return
        # The owner writes its chosen loopback port shortly after acquiring the lock.
        for _ in range(50):
            try:
                port = int(json.loads(instance_file.read_text("utf-8"))["port"])
                if 0 < port < 65536:
                    webbrowser.open(f"http://127.0.0.1:{port}")
                    return
            except (FileNotFoundError, ValueError, KeyError):
                pass
            time.sleep(.1)
        raise RuntimeError("工作台正在启动，请稍候再打开")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        port = sock.getsockname()[1]
        # A disconnected video player or a stalled upload must not keep a closed
        # workspace and its model files locked on Windows.
        config = uvicorn.Config(app,log_level="warning",access_log=False,timeout_graceful_shutdown=5)
        if sys.platform == "win32" and hasattr(config, "get_loop_factory"):
            # This server only needs loopback sockets. On Windows, cancelling a
            # media range request can leave a Proactor transport attached after
            # WinError 10054 and delay shutdown even with no pending jobs.
            config.loop = "asyncio:SelectorEventLoop"
        server = uvicorn.Server(config)
        def request_exit():
            server.should_exit = True
            module = sys.modules.get("webview")
            if module:
                for window in list(module.windows):
                    window.destroy()
        app.state.request_exit = request_exit
        url = f"http://127.0.0.1:{port}"
        temp = instance_file.with_suffix(".tmp")
        temp.write_text(json.dumps({"port":port,"pid":os.getpid()}),"utf-8")
        temp.replace(instance_file)
        print(url,flush=True)
        if args.headless:
            try:
                ready()
                server.run(sockets=[sock])
            finally:
                app.state.workspace.shutdown()
            return
        thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        try:
            while thread.is_alive() and not server.started:
                time.sleep(.05)
            if not server.started:
                raise RuntimeError("本机工作台启动失败")
            ready()
            app.state.updates.check()
            try:
                import webview
                webview.settings["ALLOW_DOWNLOADS"] = True
                window = webview.create_window("Realita Studio · 音视频工作台",url,width=1370,height=900,min_size=(820,650))
                install_save_dialog(window, app.state.workspace)
                install_close_handler(window, app, server)
                webview.start()
            except Exception as exc:
                logging.warning("桌面视图不可用，改用系统浏览器：%s",exc)
                webbrowser.open(url)
                thread.join()
        finally:
            server.should_exit = True
            app.state.workspace.shutdown()
            thread.join(5)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        if sys.platform == "win32" and "--headless" not in sys.argv:
            import ctypes
            log = Path(os.environ.get("REALITA_DATA_DIR", HERE/"data"))/"studio.log"
            ctypes.windll.user32.MessageBoxW(None,f"{exc}\n\n启动日志：{log}","Realita Studio",0x10)
        raise
