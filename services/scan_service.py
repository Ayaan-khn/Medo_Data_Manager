"""Incremental, cancellable local photo indexing and face review scan."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps

from data.database import Database
from face_detectors import FaceDetector
from face_recognition import FaceRecognizer
from face_recognition.face_matcher import FaceMatcher, best_profile_suggestion


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v"}
ALL_MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
QUOTA_BYTES = 100 * 1024**3


def _within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _managed_size(root: Path) -> int:
    total = 0
    for base, _, names in os.walk(root):
        for name in names:
            try:
                total += (Path(base) / name).stat().st_size
            except OSError:
                continue
    return total


class ScanService:
    def __init__(self, database: Database, data_root: Path | None = None,
                 detector_factory=None, recognizer_factory=None):
        self.db = database
        self.data_root = Path(data_root or database.root).resolve()
        self.detector_factory = detector_factory or FaceDetector
        self.recognizer_factory = recognizer_factory or FaceRecognizer
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}

    @staticmethod
    def inspect_folder(folder: str, data_root: Path | None = None) -> dict:
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise ValueError("Choose an existing folder.")
        if data_root and _within(root, data_root):
            raise ValueError("The Medo managed-data folder cannot be scanned as a source folder.")
        paths = []
        skipped = 0
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if data_root and _within(path, data_root):
                continue
            if path.suffix.casefold() in ALL_MEDIA_EXTENSIONS:
                paths.append(path)
            else:
                skipped += 1
        photos = sum(path.suffix.casefold() in IMAGE_EXTENSIONS for path in paths)
        videos = len(paths) - photos
        try:
            free_bytes = __import__("shutil").disk_usage(root).free
        except OSError:
            free_bytes = None
        return {"source_folder": str(root), "candidate_photos": photos, "videos": videos,
                "candidate_media": len(paths), "unsupported_files": skipped,
                "supported_extensions": sorted(ALL_MEDIA_EXTENSIONS), "free_disk_bytes": free_bytes,
                "quota_bytes": QUOTA_BYTES, "estimated_output_bytes": photos * 80 * 1024,
                "estimate_note": "Approximate generated-thumbnail storage; scanning does not copy original photos."}

    def start_scan(self, folder: str) -> dict:
        summary = self.inspect_folder(folder, self.data_root)
        with self._lock:
            if any(job["status"] == "running" for job in self._jobs.values()):
                raise RuntimeError("A scan is already running.")
            job_id = str(uuid4())
            state = {"job_id": job_id, **summary, "status": "running", "processed": 0,
                     "total": summary["candidate_media"], "current_file": "", "errors": [],
                     "face_detections": 0, "scanned_photos": 0, "unreadable": 0,
                     "completed_files": 0, "percent": 0, "started_clock": monotonic(),
                     "cancel": threading.Event()}
            self._jobs[job_id] = state
        stats = {k: state[k] for k in ("candidate_photos", "videos", "unsupported_files", "scanned_photos", "unreadable", "face_detections")}
        self.db.start_job(job_id, summary["source_folder"], stats)
        thread = threading.Thread(target=self._run, args=(job_id,), name=f"medo-scan-{job_id[:8]}", daemon=True)
        state["thread"] = thread
        thread.start()
        return self.get_status(job_id)

    def cancel_scan(self, job_id: str) -> dict:
        with self._lock:
            state = self._jobs.get(job_id)
            if not state:
                raise KeyError("Scan job was not found.")
            if state["status"] == "running":
                state["cancel"].set()
        return self.get_status(job_id)

    def get_status(self, job_id: str | None = None) -> dict:
        with self._lock:
            if job_id is None:
                candidates = list(self._jobs.values())
                if candidates:
                    state = candidates[-1]
                else:
                    saved = self.db.latest_job()
                    return saved or {"status": "idle", "processed": 0, "total": 0, "percent": 0, "errors": []}
            else:
                state = self._jobs.get(job_id)
                if state is None:
                    saved = self.db.latest_job()
                    if saved and saved["job_id"] == job_id:
                        return {**saved, "processed": saved["stats"].get("processed", 0),
                                "total": saved["stats"].get("total", 0), "percent": saved["stats"].get("percent", 100)}
                    raise KeyError("Scan job was not found.")
            return {k: v for k, v in state.items() if k not in {"thread", "cancel", "started_clock"}}

    def _update(self, state: dict, **updates) -> None:
        with self._lock:
            state.update(updates)
            elapsed = max(0.0, monotonic() - state["started_clock"])
            state["elapsed_seconds"] = round(elapsed, 1)
            total = state["total"]
            state["percent"] = int(state["processed"] * 100 / total) if total else 100
            stats = {k: state.get(k) for k in ("candidate_photos", "videos", "unsupported_files", "processed", "total", "scanned_photos", "unreadable", "face_detections", "percent", "elapsed_seconds")}
            self.db.update_job(state["job_id"], stats, state["status"], state.get("error_summary"))

    def _run(self, job_id: str) -> None:
        with self._lock:
            state = self._jobs[job_id]
        source = Path(state["source_folder"])
        paths = sorted((p for p in source.rglob("*") if p.is_file()
                        and p.suffix.casefold() in ALL_MEDIA_EXTENSIONS
                        and not _within(p, self.data_root)), key=lambda p: str(p).casefold())
        state["total"] = len(paths)
        try:
            detector = self.detector_factory()
            recognizer = self.recognizer_factory()
            threshold = float(self.db.get_setting("match_threshold", 0.55))
            matcher = FaceMatcher(similarity_threshold=threshold, saved_profiles=self.db.profiles(include_review_groups=True))
            for index, path in enumerate(paths):
                if state["cancel"].is_set():
                    self._update(state, status="cancelled", current_file="")
                    return
                self._update(state, current_file=path.name, processed=index)
                try:
                    stat = path.stat()
                    if path.suffix.casefold() in VIDEO_EXTENSIONS:
                        self.db.upsert_photo(path, stat, None, None, "video")
                    else:
                        self._scan_image(path, stat, detector, recognizer, matcher, state)
                except Exception as error:
                    if path.suffix.casefold() in IMAGE_EXTENSIONS:
                        state["unreadable"] += 1
                    errors = state["errors"]
                    if len(errors) < 100:
                        errors.append({"file": path.name, "message": str(error)[:300]})
                self._update(state, processed=index + 1, completed_files=index + 1)
            self._update(state, status="complete", current_file="")
        except Exception as error:
            self._update(state, status="failed", current_file="", error_summary=str(error)[:500])

    def _scan_image(self, path: Path, stat: os.stat_result, detector, recognizer,
                    matcher: FaceMatcher, state: dict) -> None:
        existing, unchanged = self.db.upsert_photo(path, stat, None, None, "scanned")
        photo_id = existing
        if unchanged:
            state["scanned_photos"] += 1
            with self.db.connect() as db:
                state["face_detections"] += db.execute("SELECT COUNT(*) FROM detections WHERE photo_id=?", (photo_id,)).fetchone()[0]
            self._make_thumbnail(path, photo_id)
            return

        # fromfile + imdecode handles Unicode folder names on Windows, where
        # cv2.imread may fail even though the image is valid.
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            self.db.upsert_photo(path, stat, None, None, "unreadable")
            state["unreadable"] += 1
            return
        height, width = image.shape[:2]
        photo_id, _ = self.db.upsert_photo(path, stat, width, height, "scanned")
        faces = detector.detect_faces(image)
        records = []
        for face_index, face in enumerate(faces):
            embedding = recognizer.extract_embedding(image, face)
            person_id = None
            match_score = None
            suggested_person_id = None
            if embedding is not None:
                match = matcher.add_face(str(path.resolve()), face_index, embedding)
                person_id = match["person_id"] if match else None
                match_score = match.get("match_score") if match else None
                if match and match_score is None:
                    suggestion = best_profile_suggestion(embedding, matcher.saved_profiles)
                    if suggestion:
                        suggested_person_id, match_score = suggestion
                embedding = np.asarray(embedding, dtype=np.float32).reshape(-1).tolist()
            records.append({"bbox": face["bbox"], "confidence": face["confidence"],
                            "embedding": embedding, "person_id": person_id,
                            "matching_score": match_score, "suggested_person_id": suggested_person_id,
                            "model_version": getattr(recognizer, "model_version", "opencv-zoo-sface-2021dec-128-v1")})
        self.db.replace_photo_detections(photo_id, records)
        state["scanned_photos"] += 1
        state["face_detections"] += len(faces)
        self._make_thumbnail(path, photo_id)

    def _make_thumbnail(self, source: Path, photo_id: str) -> None:
        destination = self.data_root / "thumbnails" / f"{photo_id}.jpg"
        if destination.exists():
            return
        try:
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                image.thumbnail((720, 720), Image.Resampling.LANCZOS)
                estimated = len(image.tobytes()) // 3
                if _managed_size(self.data_root) + estimated > QUOTA_BYTES:
                    return
                temporary = destination.with_suffix(".tmp.jpg")
                image.save(temporary, "JPEG", quality=82, optimize=True)
                temporary.replace(destination)
            self.db.add_managed_asset(None, destination, "thumbnail")
        except (OSError, ValueError):
            return

