"""Persistent app-level settings stored separately from photo sources and the install."""

from __future__ import annotations

import json
import os
from pathlib import Path


def config_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return base / "Medo Manager" / "settings.json"


def load_config() -> dict:
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_config(config: dict) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def default_data_root() -> Path:
    return Path(r"C:\Medo Manager")


def prepare_data_root(config: dict) -> tuple[Path, str | None]:
    requested = Path(config.get("data_root") or default_data_root()).expanduser()
    try:
        requested.mkdir(parents=True, exist_ok=True)
        probe = requested / "app_data" / ".write-check"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return requested.resolve(), None
    except OSError:
        fallback = config_path().parent / "Library"
        fallback.mkdir(parents=True, exist_ok=True)
        config["data_root"] = str(fallback.resolve())
        save_config(config)
        return fallback.resolve(), "Medo Manager could not write to C:\\Medo Manager, so it is using your local app-data folder. You can choose another managed folder in Settings."
