"""Allowlisted Python bridge for the local HTML desktop client."""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from app_config import save_config
from data.database import Database
from services.organizer_service import OrganizerService
from services.scan_service import DEFAULT_MATCH_THRESHOLD, SUPPORTED_MATCH_THRESHOLDS, ScanService
from services.search_service import SearchService
from services.slideshow_service import SlideshowService


class UIBridge:
    def __init__(self, database: Database, config: dict, startup_notice: str | None = None):
        self._database = database
        self.config = config
        self.startup_notice = startup_notice
        self.selected_source = config.get("source_folder")
        self.selected_export = None
        self._window = None
        self._bind_services()

    def _bind_services(self):
        self._scan_service = ScanService(self._database)
        self._search_service = SearchService(self._database)
        self._organizer_service = OrganizerService(self._database)
        self._slideshow_service = SlideshowService(self._database)

    @staticmethod
    def _ok(**data):
        return {"success": True, **data}

    @staticmethod
    def _error(error):
        return {"success": False, "error": str(error)[:500] or "The operation failed."}

    def _folder_dialog(self):
        if not self._window:
            raise RuntimeError("The desktop window is not ready yet.")
        import webview
        result = self._window.create_file_dialog(webview.FOLDER_DIALOG, allow_multiple=False)
        return Path(result[0]).resolve() if result else None

    def startup(self):
        return self._ok(dashboard=self._database.dashboard(), settings=self.get_settings(), notice=self.startup_notice)

    def get_settings(self):
        return {"data_root": str(self._database.root), "source_folder": self.selected_source,
                "quota_bytes": 100 * 1024**3, "notice": self.startup_notice,
                "match_threshold": self._database.get_setting("match_threshold", DEFAULT_MATCH_THRESHOLD),
                "offline": True, "model_assets": ["YuNet", "SFace"]}

    def set_match_threshold(self, threshold):
        try:
            value = float(threshold)
            if value not in SUPPORTED_MATCH_THRESHOLDS:
                return self._error("Choose a supported similarity threshold.")
            self._database.save_setting("match_threshold", value)
            return self._ok(match_threshold=value)
        except Exception as error:
            return self._error(error)

    def choose_source_folder(self):
        try:
            path = self._folder_dialog()
            if not path:
                return self._ok(cancelled=True)
            summary = ScanService.inspect_folder(str(path), self._database.root)
            self.selected_source = str(path)
            self.config["source_folder"] = str(path)
            save_config(self.config)
            return self._ok(summary=summary)
        except Exception as error:
            return self._error(error)

    def inspect_source_folder(self):
        try:
            if not self.selected_source:
                return self._error("Choose a source folder first.")
            return self._ok(summary=ScanService.inspect_folder(self.selected_source, self._database.root))
        except Exception as error:
            return self._error(error)

    def start_scan(self):
        try:
            if not self.selected_source:
                return self._error("Choose a source photo folder first.")
            return self._ok(job=self._scan_service.start_scan(self.selected_source))
        except Exception as error:
            return self._error(error)

    def get_scan_status(self, job_id=None):
        try:
            return self._ok(job=self._scan_service.get_status(job_id))
        except Exception as error:
            return self._error(error)

    def cancel_scan(self, job_id):
        try:
            return self._ok(job=self._scan_service.cancel_scan(str(job_id)))
        except Exception as error:
            return self._error(error)

    def get_dashboard(self):
        try:
            result = self._database.dashboard()
            result["data_root"] = str(self._database.root)
            return self._ok(dashboard=result)
        except Exception as error:
            return self._error(error)

    def get_people(self):
        try:
            return self._ok(people=self._database.people())
        except Exception as error:
            return self._error(error)

    def get_tags(self):
        try:
            return self._ok(tags=self._database.all_tags())
        except Exception as error:
            return self._error(error)

    def get_slideshows(self):
        try:
            return self._ok(slideshows=self._database.slideshows())
        except Exception as error:
            return self._error(error)

    def get_slideshow(self, slideshow_id):
        try:
            slideshow = self._database.get_slideshow(str(slideshow_id))
            if not slideshow: return self._error("Saved slideshow was not found.")
            return self._ok(slideshow=slideshow)
        except Exception as error:
            return self._error(error)

    def get_person(self, person_id):
        try:
            person = self._database.person(str(person_id))
            if not person: return self._error("Person was not found.")
            detections = self._database.detections_for_person(person["person_id"])
            return self._ok(person=person, detections=detections)
        except Exception as error:
            return self._error(error)

    def rename_person(self, person_id, name, relation=None):
        try:
            self._database.rename_person(str(person_id), str(name), str(relation or ""))
            return self._ok(person=self._database.person(str(person_id)))
        except Exception as error:
            return self._error(error)

    def get_review_queue(self):
        try:
            queue = self._database.review_queue()
            return self._ok(queue=queue, count=len(queue))
        except Exception as error:
            return self._error(error)

    def get_review_item(self, group_id, index=0):
        try:
            group_id = str(group_id)
            detections = self._database.detections_for_person(group_id)
            if not detections:
                return self._error("This review group no longer has detections.")
            index = int(index) % len(detections)
            item = detections[index]
            photo = self._database.get_photo(item["photo_id"])
            image_url, width, height = self._image_data_url(Path(photo["source_path"]), max_size=(1600, 1200))
            all_faces = [face for face in self._database.detections_for_person(group_id) if face["photo_id"] == item["photo_id"]]
            suggestion = self._database.person(item.get("suggested_person_id")) if item.get("suggested_person_id") else None
            return self._ok(group_id=group_id, index=index, total=len(detections), filename=photo["filename"],
                            image=image_url, width=width, height=height, bbox=item["bbox"],
                            detection_id=item["detection_id"], examples=len(detections), face_count=len(all_faces),
                            status=self._database.person(group_id)["identity_status"],
                            suggestion={"name": suggestion["display_name"], "person_id": suggestion["person_id"],
                                        "score": item.get("matching_score")} if suggestion and suggestion.get("display_name") else None)
        except Exception as error:
            return self._error(error)

    def assign_person(self, group_id, name="", relation="", person_id=None):
        try:
            group_id = str(group_id)
            queued = {item["person_id"] for item in self._database.review_queue()}
            if group_id not in queued: return self._error("This group is no longer waiting for review.")
            existing_id = str(person_id) if person_id else None
            if existing_id:
                person = self._database.person(existing_id)
                if not person or person["identity_status"] != "named": return self._error("Choose an existing named person.")
            result_id = self._database.assign_group(group_id, str(name) if str(name).strip() else None,
                                                   str(relation) if str(relation).strip() else None, existing_id)
            return self._ok(person_id=result_id)
        except Exception as error:
            return self._error(error)

    def mark_unknown(self, group_id):
        try:
            self._database.mark_group_unknown(str(group_id))
            return self._ok(group_id=str(group_id), status="unknown")
        except Exception as error:
            return self._error(error)

    def skip_review(self, group_id):
        try:
            person = self._database.person(str(group_id))
            if not person or person["identity_status"] != "pending": return self._error("This group is not pending review.")
            return self._ok(group_id=str(group_id), status="pending")
        except Exception as error:
            return self._error(error)

    def unassign_detection(self, detection_id):
        try:
            return self._ok(group_id=self._database.unassign_detection(str(detection_id)))
        except Exception as error:
            return self._error(error)

    def assign_detection(self, detection_id, person_id):
        try:
            self._database.reassign_detection(str(detection_id), str(person_id))
            return self._ok(person_id=str(person_id))
        except Exception as error:
            return self._error(error)

    def split_detection(self, detection_id):
        try:
            return self._ok(group_id=self._database.split_detection(str(detection_id)))
        except Exception as error:
            return self._error(error)

    def search(self, query):
        try:
            return self._ok(**self._search_service.search(str(query)))
        except Exception as error:
            return self._error(error)

    def get_suggestions(self, query):
        try:
            return self._ok(suggestions=self._search_service.suggestions(str(query)))
        except Exception as error:
            return self._error(error)

    def get_photos(self, query="", person_id=None, tag=None, kind="all"):
        try:
            photos = self._database.photos(str(query), str(person_id) if person_id else None,
                                          str(tag) if tag else None, str(kind), limit=1000)
            return self._ok(photos=photos)
        except Exception as error:
            return self._error(error)

    def get_thumbnail(self, photo_id):
        try:
            photo = self._database.get_photo(str(photo_id))
            if not photo: return self._error("Photo was not found.")
            thumbnail = self._database.root / "thumbnails" / f"{photo['photo_id']}.jpg"
            path = thumbnail if thumbnail.is_file() else Path(photo["source_path"])
            url, _, _ = self._image_data_url(path, max_size=(720, 720))
            return self._ok(image=url)
        except Exception as error:
            return self._error(error)

    def _image_data_url(self, path: Path, max_size=(720, 720)):
        if not path.is_file(): raise FileNotFoundError("The source photo is no longer available.")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            width, height = image.size
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=86)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        return url, width, height

    def set_favorite(self, photo_id, favorite):
        try:
            self._database.set_photo_favorite(str(photo_id), bool(favorite))
            return self._ok(photo_id=str(photo_id), favorite=bool(favorite))
        except Exception as error:
            return self._error(error)

    def tag_photos(self, photo_ids, label, tag_type="tag"):
        try:
            safe_ids = [str(item) for item in photo_ids]
            for photo_id in safe_ids:
                if not self._database.get_photo(photo_id): return self._error("A selected photo was not found.")
            return self._ok(result=self._search_service.tag(safe_ids, str(label), str(tag_type)))
        except Exception as error:
            return self._error(error)

    def get_memory(self):
        try:
            photos = self._slideshow_service.memory(10)
            return self._ok(photos=photos, requested=10)
        except Exception as error:
            return self._error(error)

    def save_slideshow(self, name, photo_ids, theme="dark", interval=5):
        try:
            safe_ids = list(dict.fromkeys(str(item) for item in photo_ids))
            if any(not self._database.get_photo(item) for item in safe_ids): return self._error("A selected photo was not found.")
            return self._ok(slideshow=self._slideshow_service.save(str(name), safe_ids, str(theme), int(interval)))
        except Exception as error:
            return self._error(error)

    def preview_organization(self, photo_ids=None, person_id=None):
        try:
            safe_ids = [str(item) for item in (photo_ids or [])]
            if any(not self._database.get_photo(item) for item in safe_ids): return self._error("A selected photo was not found.")
            if person_id and not self._database.person(str(person_id)): return self._error("Person was not found.")
            return self._ok(preview=self._organizer_service.preview(safe_ids, str(person_id) if person_id else None))
        except Exception as error:
            return self._error(error)

    def organize_selected(self, photo_ids):
        try:
            safe_ids = list(dict.fromkeys(str(item) for item in photo_ids))
            if any(not self._database.get_photo(item) for item in safe_ids): return self._error("A selected photo was not found.")
            return self._ok(result=self._organizer_service.copy_selected(safe_ids))
        except Exception as error:
            return self._error(error)

    def choose_export_destination(self):
        try:
            path = self._folder_dialog()
            if not path: return self._ok(cancelled=True)
            self.selected_export = path
            return self._ok(destination=str(path))
        except Exception as error:
            return self._error(error)

    def export_selected(self, photo_ids):
        export_dir = None
        try:
            if not self.selected_export: return self._error("Choose an export destination first.")
            destination = Path(self.selected_export).resolve()
            if not destination.is_dir(): return self._error("The selected export folder is no longer available.")
            safe_ids = list(dict.fromkeys(str(item) for item in photo_ids))
            export_dir = destination / f"Medo Export {datetime.now().strftime('%Y%m%d-%H%M%S')}"
            export_dir.mkdir(exist_ok=False)
            exported = []
            for photo_id in safe_ids:
                photo = self._database.get_photo(photo_id)
                if not photo: raise ValueError("A selected photo was not found.")
                source = Path(photo["source_path"])
                if not source.is_file(): raise FileNotFoundError(f"Source is missing: {source.name}")
                name = "".join(c for c in source.name if c.isalnum() or c in " ._-()").strip(" .") or "photo"
                target = export_dir / f"{photo_id[:8]}_{name}"
                shutil.copy2(source, target)
                if source.stat().st_size != target.stat().st_size or self._file_hash(source) != self._file_hash(target):
                    raise OSError(f"Export verification failed for {source.name}.")
                exported.append(target.name)
            return self._ok(destination=str(export_dir), count=len(exported), filenames=exported)
        except Exception as error:
            if export_dir and export_dir.exists():
                shutil.rmtree(export_dir, ignore_errors=True)
            return self._error(error)

    @staticmethod
    def _file_hash(path: Path) -> str:
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        return checksum.hexdigest()

    def choose_managed_root(self):
        try:
            destination = self._folder_dialog()
            if not destination: return self._ok(cancelled=True)
            current = self._database.root.resolve()
            if destination == current: return self._ok(data_root=str(current), changed=False)
            source = Path(self.selected_source).resolve() if self.selected_source else None
            if source and (destination == source or source in destination.parents or destination in source.parents):
                return self._error("Choose a managed root separate from the source photo folder.")
            if current in destination.parents or destination in current.parents:
                return self._error("Choose a separate folder outside the current Medo data root.")
            if any(job.get("status") == "running" for job in self._scan_service._jobs.values()):
                return self._error("Wait for the current scan to finish before changing the managed root.")
            if destination.exists() and any(destination.iterdir()):
                return self._error("Choose an empty folder so Medo will not overwrite other files.")
            parent = destination.parent
            parent.mkdir(parents=True, exist_ok=True)
            stage = parent / f".{destination.name}.medo-migration-{uuid.uuid4().hex}"
            required = sum((Path(base) / name).stat().st_size for base, _, files in os.walk(current) for name in files)
            if shutil.disk_usage(parent).free < required:
                return self._error("There is not enough free space to safely copy the Medo data folder.")
            try:
                shutil.copytree(current, stage, copy_function=shutil.copy2)
                migrated = Database(stage)
                with migrated.connect() as db:
                    integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
                    if integrity != "ok": raise RuntimeError("The copied database failed its integrity check.")
                if destination.exists(): destination.rmdir()
                stage.replace(destination)
            except Exception:
                shutil.rmtree(stage, ignore_errors=True)
                raise
            config = self.config
            config["data_root"] = str(destination)
            save_config(config)
            self._database = Database(destination)
            self._bind_services()
            return self._ok(data_root=str(destination), changed=True,
                            message="Medo copied and verified its managed library. The previous folder was kept untouched.")
        except Exception as error:
            return self._error(error)

    def import_legacy_registry(self):
        try:
            if not self._window:
                return self._error("The desktop window is not ready yet.")
            import webview
            selected = self._window.create_file_dialog(
                webview.OPEN_DIALOG, allow_multiple=False,
                file_types=("JSON files (*.json)",),
            )
            if not selected:
                return self._ok(cancelled=True)
            source = Path(selected[0]).resolve()
            imported = self._database.migrate_legacy_registry(source)
            return self._ok(imported=imported, source=str(source),
                            backup=str(self._database.app_data / "person_registry.legacy-backup.json"),
                            message="Registry import checked and backed up. The selected JSON file was left unchanged.")
        except Exception as error:
            return self._error(error)

    def get_storage_usage(self):
        try:
            dashboard = self._database.dashboard()
            return self._ok(usage={"used_bytes": dashboard["managed_bytes"], "quota_bytes": dashboard["quota_bytes"],
                                   "remaining_bytes": max(0, dashboard["quota_bytes"] - dashboard["managed_bytes"]),
                                   "data_root": str(self._database.root)})
        except Exception as error:
            return self._error(error)

