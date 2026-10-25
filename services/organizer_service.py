"""Preview and create quota-checked, non-destructive managed copies."""

from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from pathlib import Path

from data.database import Database
from data.database import now_utc
from services.scan_service import QUOTA_BYTES


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _used(root: Path) -> int:
    total = 0
    for base, _, files in os.walk(root):
        for filename in files:
            try: total += (Path(base) / filename).stat().st_size
            except OSError: pass
    return total


class OrganizerService:
    def __init__(self, database: Database):
        self.db = database
        self.root = database.root

    def preview(self, photo_ids: list[str] | None = None, person_id: str | None = None) -> dict:
        selected = set(photo_ids or [])
        if person_id:
            selected.update(item["photo_id"] for item in self.db.detections_for_person(person_id))
        photos = self.db.photos(limit=2000)
        if selected:
            photos = [photo for photo in photos if photo["photo_id"] in selected]
        sources = [Path(photo["source_path"]) for photo in photos if photo["extension"] in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v"
        } and Path(photo["source_path"]).is_file()]
        needed = sum(path.stat().st_size for path in sources)
        used = _used(self.root)
        try: free = shutil.disk_usage(self.root).free
        except OSError: free = 0
        return {"photo_count": len(sources), "estimated_bytes": needed,
                "used_bytes": used, "quota_bytes": QUOTA_BYTES,
                "available_quota_bytes": max(0, QUOTA_BYTES - used), "free_disk_bytes": free,
                "can_copy": used + needed <= QUOTA_BYTES and needed <= free,
                "destination": str(self.root / "organized" / "Library"),
                "photo_ids": [p["photo_id"] for p in photos if Path(p["source_path"]).is_file()]}

    def copy_selected(self, photo_ids: list[str]) -> dict:
        preview = self.preview(photo_ids)
        if not preview["photo_ids"]:
            return {"copied": 0, "reused": 0, "errors": [], "destination": preview["destination"]}
        if not preview["can_copy"]:
            raise OSError("The copy would exceed Medo's 100 GiB quota or the free space on this drive.")
        by_id = {photo["photo_id"]: photo for photo in self.db.photos(limit=2000)}
        staging = self.root / "organized" / f".staging-{uuid.uuid4().hex}"
        final_root = self.root / "organized" / "Library"
        staging.mkdir(parents=True, exist_ok=False)
        staged, records, checksums = [], [], {}
        reused = 0
        try:
            for photo_id in preview["photo_ids"]:
                photo = by_id[photo_id]
                source = Path(photo["source_path"])
                digest = _hash(source)
                if digest in checksums:
                    records.append((photo_id, checksums[digest], digest, source.stat().st_size, False))
                    reused += 1
                    continue
                with self.db.connect() as db:
                    duplicate = db.execute("SELECT path FROM managed_assets WHERE checksum=? AND purpose='organized-copy' LIMIT 1", (digest,)).fetchone()
                if duplicate and Path(duplicate[0]).is_file():
                    checksums[digest] = Path(duplicate[0])
                    records.append((photo_id, Path(duplicate[0]), digest, source.stat().st_size, False))
                    reused += 1
                    continue
                clean_name = "".join(c for c in source.name if c.isalnum() or c in " ._-()").strip(" .")[:150] or "photo"
                target = staging / f"{photo_id[:8]}_{clean_name}"
                shutil.copy2(source, target)
                if target.stat().st_size != source.stat().st_size or _hash(target) != digest:
                    raise OSError(f"Copy verification failed for {source.name}.")
                category = "Videos" if photo["scan_status"] == "video" else "Library"
                destination = self.root / "organized" / category
                checksums[digest] = destination / target.name
                staged.append((target, destination / target.name))
                records.append((photo_id, destination / target.name, digest, target.stat().st_size, True))
            if _used(self.root) > QUOTA_BYTES:
                raise OSError("The copy would exceed Medo's 100 GiB quota after verification.")
            for _, final in staged:
                final.parent.mkdir(parents=True, exist_ok=True)
            for temp, final in staged:
                if final.exists():
                    raise FileExistsError(f"Managed destination already exists: {final.name}")
                temp.replace(final)
            with self.db.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                for photo_id, path, digest, size, _ in records:
                    db.execute("UPDATE photos SET managed_copy_path=? WHERE photo_id=?", (str(path), photo_id))
                    exists = db.execute("SELECT 1 FROM managed_assets WHERE path=?", (str(path.resolve()),)).fetchone()
                    if not exists:
                        db.execute("INSERT INTO managed_assets(asset_id,photo_id,path,purpose,size_bytes,checksum,created_at) VALUES(?,?,?,?,?,?,?)",
                                   (str(uuid.uuid4()), photo_id, str(path.resolve()), "organized-copy", size, digest, now_utc()))
            return {"copied": len(staged), "reused": reused, "errors": [], "destination": str(final_root),
                    "bytes": sum(size for _, _, _, size, _ in records)}
        except Exception:
            for _, final in staged:
                try: final.unlink(missing_ok=True)
                except OSError: pass
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
