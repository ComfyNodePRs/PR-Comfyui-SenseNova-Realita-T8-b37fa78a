"""Exercise the portable update path without running downloaded code."""
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import httpx

root = Path(__file__).resolve().parents[1]
sys.path.append(str(root / "desktop"))
import launcher
import studio_update as updater


class StudioUpdates(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = self.root / "app"
        self.app.mkdir()
        self.store = self.root / ".studio-update"
        self.store.mkdir()
        self.current = "1.0.0"
        self.new = "1.1.0"
        (self.app / "version.json").write_text(json.dumps(dict(version=self.current, runtime=1)))

    def stage(self, extra="", version=None, runtime=1):
        package = self.store / "pending.zip"
        with zipfile.ZipFile(package, "w") as archive:
            for file in launcher.REQUIRED - {"version.json"}:
                archive.writestr(file, b"")
            archive.writestr("version.json", json.dumps(dict(version=version or self.new, runtime=runtime)))
            if extra:
                archive.writestr(extra, b"fail")
        content = package.read_bytes()
        data = dict(version=self.new, size=len(content), sha256=hashlib.sha256(content).hexdigest())
        launcher.write_json(self.store / "pending.json", data)
        return package

    def test_trial_commit_preserves_original(self):
        self.stage()
        chosen, ready = launcher.select_app(self.root, self.store)
        self.assertEqual(launcher.app_info(chosen), self.new)
        self.assertFalse((self.store / "active.json").exists())
        ready()
        self.assertEqual(launcher.select_app(self.root, self.store)[0], chosen)
        self.assertEqual(launcher.app_info(self.app), self.current)

    def test_failed_trial_reverts_and_pauses(self):
        self.stage()
        launcher.select_app(self.root, self.store)
        self.assertEqual(launcher.select_app(self.root, self.store)[0], self.app)
        self.assertEqual(updater.Updates(self.root).check()["state"], "error")

    def test_wrong_version_runtime_or_checksum(self):
        for kwargs in [dict(version="1.0.1"), dict(runtime=2), {}]:
            path = self.stage(**kwargs)
            if not kwargs:
                path.write_bytes(b"A" * path.stat().st_size)
            self.assertEqual(launcher.select_app(self.root, self.store)[0], self.app)
            self.assertFalse(path.exists())

    def test_paths_cannot_replace_user_data(self):
        for name in ("../data/save.py", "ui/../data/save.py", "ui\\fake.py", "runtime/test.py", "models/file.py", "ui/name.exe"):
            self.stage(name)
            self.assertEqual(launcher.select_app(self.root, self.store)[0], self.app)
        self.assertFalse((self.root / "data").exists())

    def test_rejects_unverified_assets_and_downgrades(self):
        data = dict(tag_name="v1.1.0", assets=[dict(name=updater.ASSET, size=30,
            browser_download_url=f"https://github.com/{updater.REPO}/releases/download/v1.1.0/{updater.ASSET}",
            digest="sha256:"+"a"*64, state="uploaded")])
        self.assertEqual(updater.release(data, self.current)["version"], self.new)
        self.assertIsNone(updater.release(data, "1.10.0"))
        with self.assertRaises(ValueError):
            updater.release(dict(data, prerelease=True), self.current)
        for key, value in [("digest", ""), ("size", updater.LIMIT + 1), ("browser_download_url", "https://example.org")]:
            invalid = dict(data, assets=[dict(data["assets"][0], **{key:value})])
            with self.assertRaises(ValueError):
                updater.release(invalid, self.current)

    def test_offline_opt_in_and_preferences(self):
        self.assertTrue(updater.Updates(self.root).status()["auto"])
        (self.root / "models").mkdir()
        (self.root / "models/manifest.json").touch()
        offline = updater.Updates(self.root)
        self.assertFalse(offline.check()["auto"])
        offline.configure(True)
        self.assertTrue(updater.Updates(self.root).status()["auto"])
        with self.assertRaises(ValueError):
            offline.configure("false")

    def test_download_checksum(self):
        dest = self.store / "download.part"
        meta = dict(url="https://github.com/example", size=2, sha256=hashlib.sha256(b"ok").hexdigest())
        with httpx.Client(transport=httpx.MockTransport(lambda _:httpx.Response(200,content=b"ok"))) as client:
            updater.fetch(client, meta, dest)
            self.assertEqual(dest.read_bytes(), b"ok")
            with self.assertRaises(ValueError):
                updater.fetch(client, dict(meta, sha256="a"*64), dest)
