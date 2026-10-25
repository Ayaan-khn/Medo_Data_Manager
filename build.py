"""One-command Windows build for Medo Manager.

Run `python build.py` from the project root. It creates a dedicated build
environment, installs pinned dependencies, runs core checks, and creates an
onedir desktop app under dist/Medo Manager/.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BUILD_ENV = ROOT / ".build-venv"
PYTHON = BUILD_ENV / "Scripts" / "python.exe"
DIST = ROOT / "dist"
APP_DIST = DIST / "Medo Manager"
BUILD_MARKER = ".medo-build-output"


def run(*args: str | Path) -> None:
    command = [str(arg) for arg in args]
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    if os.name != "nt":
        raise SystemExit("The packaged desktop build is supported on Windows only.")
    if not PYTHON.is_file():
        run(sys.executable, "-m", "venv", BUILD_ENV)
    run(PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-r", ROOT / "requirements.txt")
    run(PYTHON, "-m", "unittest", "discover", "-s", "tests", "-v")
    run(PYTHON, "desktop_app.py", "--smoke-test")

    if APP_DIST.exists():
        resolved_dist = DIST.resolve()
        resolved_app = APP_DIST.resolve()
        if not resolved_app.is_relative_to(resolved_dist) or not (APP_DIST / BUILD_MARKER).is_file():
            raise SystemExit(f"Build destination exists and is not marked as a Medo build output: {APP_DIST}")
        shutil.rmtree(APP_DIST)
    args = [
        PYTHON, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", "Medo Manager", "--distpath", DIST, "--workpath", ROOT / "build" / "pyinstaller",
        "--specpath", ROOT / "build", "--add-data", f"{ROOT / 'app_ui'};app_ui",
        "--add-data", f"{ROOT / 'models' / 'face_detection_yunet.onnx.onnx'};models",
        "--add-data", f"{ROOT / 'models' / 'face_recognition_sface_2021dec.onnx'};models",
        "--add-data", f"{ROOT / 'THIRD_PARTY_NOTICES.md'};.", "--collect-data", "webview",
        "--hidden-import", "webview.platforms.winforms",
        "--hidden-import", "webview.platforms.edgechromium",
        "--hidden-import", "pythonnet", "--hidden-import", "clr",
        "--hidden-import", "clr_loader",
        "desktop_app.py",
    ]
    run(*args)
    executable = APP_DIST / "Medo Manager.exe"
    if not executable.is_file():
        raise RuntimeError(f"PyInstaller did not produce the expected executable: {executable}")
    run(executable, "--smoke-test")
    (APP_DIST / BUILD_MARKER).write_text("Created by Medo build.py.\n", encoding="utf-8")
    print(f"Build complete: {executable}")
    print("Keep the adjacent _internal folder with the executable when moving or distributing the app.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode or 1)
