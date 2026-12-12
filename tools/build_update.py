"""Build the application-only release asset for Windows runtime generation 1."""
import hashlib
import zipfile

from build import DIST, application_files, windows_files


def checksum(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(digest+"  "+path.name+"\n",encoding="utf8")
    print(path.name, path.stat().st_size, digest)


def main():
    DIST.mkdir(exist_ok=True)
    name = DIST / "Realita-Studio-update-v1.zip"
    with zipfile.ZipFile(name.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path, dest in application_files():
            if path.suffix not in {".py", ".json", ".js", ".css", ".html", ".svg"}:
                raise ValueError(path)
            package.write(path, dest.as_posix())
    name.with_suffix(".tmp").replace(name)
    checksum(name)
    overlay = DIST / "Realita-Studio-Windows-App.zip"
    with zipfile.ZipFile(overlay.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path, dest in windows_files():
            if dest.parts[0] in {"models", "runtime", "data"} or path.stat().st_size > 1024**2:
                raise ValueError(path)
            package.write(path, dest.as_posix())
    overlay.with_suffix(".tmp").replace(overlay)
    checksum(overlay)


if __name__ == "__main__":
    main()
