"""Windowed Medo Manager application entry point."""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

from app_config import load_config, prepare_data_root, save_config
from data.database import Database
from ui_bridge import UIBridge


def application_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def main() -> int:
    config = load_config()
    data_root, notice = prepare_data_root(config)
    config["data_root"] = str(data_root)
    save_config(config)
    (data_root / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=data_root / "logs" / "medo.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")

    legacy = None
    if not getattr(sys, "frozen", False):
        candidate = application_root() / "data" / "person_registry.json"
        if candidate.is_file():
            legacy = candidate
    database = Database(data_root, legacy_registry=legacy)
    ui_file = application_root() / "app_ui" / "index.html"
    if not ui_file.is_file():
        raise FileNotFoundError(f"Medo UI files are missing: {ui_file}")

    try:
        import webview
    except ImportError as error:
        raise RuntimeError("The desktop bridge is missing. Run `python build.py` to install the packaged dependencies.") from error

    bridge = UIBridge(database, config, notice)
    window = webview.create_window(
        "Medo Manager", ui_file.as_uri(), js_api=bridge, width=1420, height=900,
        min_size=(960, 640), background_color="#171615",
    )
    bridge._window = window
    webview.start(debug=bool(config.get("debug", False)), private_mode=False)
    return 0


def smoke_test() -> int:
    """Headless source/frozen startup check used by the build command."""
    from face_detectors import FaceDetector
    from face_recognition import FaceRecognizer

    root = application_root()
    for relative in ("app_ui/index.html", "app_ui/app.js", "app_ui/styles.css",
                     "models/face_detection_yunet.onnx.onnx", "models/face_recognition_sface_2021dec.onnx"):
        if not (root / relative).is_file():
            raise FileNotFoundError(f"Required packaged asset is missing: {relative}")
    FaceDetector()
    FaceRecognizer()
    with tempfile.TemporaryDirectory(prefix="medo-smoke-") as temporary:
        database = Database(Path(temporary) / "Library")
        result = UIBridge(database, {}).startup()
        if not result.get("success") or result["dashboard"]["photos"]:
            raise RuntimeError("The local database startup check failed.")
    return 0
#data added

if __name__ == "__main__":
    if "--smoke-test" in sys.argv:
        try:
            raise SystemExit(smoke_test())
        except Exception as error:
            print(f"Medo smoke test failed: {error}", file=sys.stderr)
            raise SystemExit(1)
    try:
        raise SystemExit(main())
    except Exception as error:
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, str(error), "Medo Manager", 0x10)
        except Exception:
            print(f"Medo Manager could not start: {error}", file=sys.stderr)
        raise SystemExit(1)
#adding streak here
#adding another streak here
#adding another streak here