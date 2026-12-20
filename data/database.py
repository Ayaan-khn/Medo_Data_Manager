"""Local SQLite storage for the Medo photo library."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4
#data check

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Small transaction-oriented repository; each operation owns a connection."""

    SCHEMA_VERSION = 3

    def __init__(self, root: Path | str, legacy_registry: Path | None = None):
        self.root = Path(root).expanduser().resolve()
        self.app_data = self.root / "app_data"
        self.db_path = self.app_data / "medo.sqlite3"
        self._lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.app_data.mkdir(parents=True, exist_ok=True)
        for name in ("thumbnails", "face_previews", "organized", "exports", "logs"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self._initialize()
        if legacy_registry is not None:
            self.migrate_legacy_registry(Path(legacy_registry))

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._lock, self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS photos (
                    photo_id TEXT PRIMARY KEY, source_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL, extension TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL, modified_ns INTEGER NOT NULL,
                    width INTEGER, height INTEGER, capture_time TEXT,
                    scan_status TEXT NOT NULL DEFAULT 'indexed',
                    managed_copy_path TEXT, content_hash TEXT,
                    favorite INTEGER NOT NULL DEFAULT 0,
                    first_seen_at TEXT NOT NULL, last_scanned_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS photos_filename_idx ON photos(filename COLLATE NOCASE);
                CREATE TABLE IF NOT EXISTS people (
                    person_id TEXT PRIMARY KEY, display_name TEXT, relation TEXT,
                    notes TEXT, identity_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(identity_status IN ('pending','unknown','named')),
                    favorite INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS people_name_idx ON people(display_name COLLATE NOCASE);
                CREATE TABLE IF NOT EXISTS detections (
                    detection_id TEXT PRIMARY KEY, photo_id TEXT NOT NULL
                        REFERENCES photos(photo_id) ON DELETE CASCADE,
                    person_id TEXT REFERENCES people(person_id),
                    bbox TEXT NOT NULL, embedding TEXT, model_version TEXT NOT NULL,
                    confidence REAL NOT NULL, matching_score REAL, suggested_person_id TEXT REFERENCES people(person_id),
                    review_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(review_status IN ('pending','unknown','reviewed')),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS detections_person_idx ON detections(person_id);
                CREATE TABLE IF NOT EXISTS person_embeddings (
                    embedding_id TEXT PRIMARY KEY, person_id TEXT NOT NULL
                        REFERENCES people(person_id) ON DELETE CASCADE,
                    embedding TEXT NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS photo_person (
                    photo_id TEXT NOT NULL REFERENCES photos(photo_id) ON DELETE CASCADE,
                    person_id TEXT NOT NULL REFERENCES people(person_id) ON DELETE CASCADE,
                    PRIMARY KEY(photo_id, person_id)
                );
                CREATE TABLE IF NOT EXISTS tags (
                    tag_id TEXT PRIMARY KEY, label TEXT NOT NULL,
                    normalized_label TEXT NOT NULL, tag_type TEXT NOT NULL DEFAULT 'tag',
                    source TEXT NOT NULL DEFAULT 'user', created_at TEXT NOT NULL,
                    UNIQUE(normalized_label, tag_type)
                );
                CREATE TABLE IF NOT EXISTS photo_tags (
                    photo_id TEXT NOT NULL REFERENCES photos(photo_id) ON DELETE CASCADE,
                    tag_id TEXT NOT NULL REFERENCES tags(tag_id) ON DELETE CASCADE,
                    PRIMARY KEY(photo_id, tag_id)
                );
                CREATE TABLE IF NOT EXISTS scan_jobs (
                    job_id TEXT PRIMARY KEY, source_folder TEXT NOT NULL,
                    started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
                    stats_json TEXT NOT NULL DEFAULT '{}', error_summary TEXT,
                    owner_pid INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS managed_assets (
                    asset_id TEXT PRIMARY KEY, photo_id TEXT REFERENCES photos(photo_id),
                    path TEXT NOT NULL UNIQUE, purpose TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL, checksum TEXT, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS slideshows (
                    slideshow_id TEXT PRIMARY KEY, name TEXT NOT NULL,
                    theme TEXT NOT NULL DEFAULT 'dark', interval_seconds INTEGER NOT NULL DEFAULT 5,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS slideshow_photos (
                    slideshow_id TEXT NOT NULL REFERENCES slideshows(slideshow_id) ON DELETE CASCADE,
                    photo_id TEXT NOT NULL REFERENCES photos(photo_id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    PRIMARY KEY(slideshow_id, photo_id)
                );
                """
            )
            photo_columns = {row["name"] for row in db.execute("PRAGMA table_info(photos)")}
            if "favorite" not in photo_columns:
                db.execute("ALTER TABLE photos ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0")
            job_columns = {row["name"] for row in db.execute("PRAGMA table_info(scan_jobs)")}
            if "owner_pid" not in job_columns:
                db.execute("ALTER TABLE scan_jobs ADD COLUMN owner_pid INTEGER NOT NULL DEFAULT 0")
            db.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                (self.SCHEMA_VERSION, now_utc()),
            )

    def migrate_legacy_registry(self, source: Path) -> int:
        """Import the old JSON registry once, preserving the source and a verified backup."""
        source = source.expanduser().resolve()
        if not source.is_file():
            return 0
        migration_key = f"legacy_registry:{source}"
        with self._lock, self.connect() as db:
            if db.execute("SELECT 1 FROM settings WHERE key=?", (migration_key,)).fetchone():
                return 0
        try:
            raw = source.read_bytes()
            data = json.loads(raw.decode("utf-8"))
            people = data.get("people", {})
            if not isinstance(people, dict):
                raise ValueError("Registry 'people' must be an object.")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            raise RuntimeError(f"Could not migrate the existing people registry: {error}") from error

        backup = self.app_data / "person_registry.legacy-backup.json"
        if not backup.exists():
            temp = backup.with_suffix(".tmp")
            temp.write_bytes(raw)
            temp.replace(backup)
            if backup.read_bytes() != raw:
                raise RuntimeError("Legacy registry backup verification failed; migration stopped.")

        imported = 0
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for person_id, person in people.items():
                if not isinstance(person, dict):
                    continue
                name = str(person.get("name") or "").strip() or None
                db.execute(
                    """INSERT OR IGNORE INTO people
                    (person_id, display_name, relation, notes, identity_status, created_at, updated_at)
                    VALUES(?, ?, NULL, NULL, ?, ?, ?)""",
                    (str(person_id), name, "named" if name else "pending", now_utc(), now_utc()),
                )
                for vector in person.get("embeddings", []):
                    try:
                        values = [float(item) for item in vector]
                        if len(values) != 128 or not all(map(lambda v: abs(v) < 1e9, values)):
                            continue
                    except (TypeError, ValueError):
                        continue
                    db.execute(
                        "INSERT INTO person_embeddings(embedding_id,person_id,embedding,model_version,created_at) VALUES(?,?,?,?,?)",
                        (str(uuid4()), str(person_id), json.dumps(values), "legacy-sface-128", now_utc()),
                    )
                imported += 1
            db.execute("INSERT INTO settings(key,value) VALUES(?,?)", (migration_key, "done"))
        return imported

    def save_setting(self, key: str, value: Any) -> None:
        with self._lock, self.connect() as db:
            db.execute(
                "INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value, ensure_ascii=False)),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock, self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return default

    def start_job(self, job_id: str, source_folder: str, stats: dict[str, Any]) -> None:
        with self._lock, self.connect() as db:
            db.execute(
                "INSERT INTO scan_jobs(job_id,source_folder,started_at,status,stats_json,owner_pid) VALUES(?,?,?,'running',?,?)",
                (job_id, source_folder, now_utc(), json.dumps(stats), os.getpid()),
            )

    @staticmethod
    def _process_is_running(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_process = kernel32.OpenProcess
            open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            open_process.restype = wintypes.HANDLE
            get_exit_code = kernel32.GetExitCodeProcess
            get_exit_code.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
            get_exit_code.restype = wintypes.BOOL
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = (wintypes.HANDLE,)
            close_handle.restype = wintypes.BOOL
            handle = open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return ctypes.get_last_error() == 5  # Access denied means the PID still exists.
            try:
                exit_code = wintypes.DWORD()
                if not get_exit_code(handle, ctypes.byref(exit_code)):
                    return True
                return exit_code.value == 259  # STILL_ACTIVE
            finally:
                close_handle(handle)
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def interrupt_orphaned_jobs(self) -> int:
        """Mark scans left running by a process that has exited as resumable."""
        with self._lock, self.connect() as db:
            rows = db.execute("SELECT job_id,owner_pid FROM scan_jobs WHERE status='running'").fetchall()
            orphaned = [row["job_id"] for row in rows if not self._process_is_running(int(row["owner_pid"] or 0))]
            for job_id in orphaned:
                db.execute(
                    "UPDATE scan_jobs SET status='interrupted',finished_at=?,error_summary=? WHERE job_id=? AND status='running'",
                    (now_utc(), "Medo closed before this scan finished. Start the same folder again to resume; completed files are kept.", job_id),
                )
        return len(orphaned)

    def update_job(self, job_id: str, stats: dict[str, Any], status: str = "running", error: str | None = None) -> None:
        finished = now_utc() if status in {"complete", "cancelled", "failed", "interrupted"} else None
        with self._lock, self.connect() as db:
            db.execute(
                "UPDATE scan_jobs SET stats_json=?, status=?, finished_at=COALESCE(?,finished_at), error_summary=? WHERE job_id=?",
                (json.dumps(stats), status, finished, error, job_id),
            )

    def latest_job(self) -> dict[str, Any] | None:
        with self._lock, self.connect() as db:
            row = db.execute("SELECT * FROM scan_jobs ORDER BY started_at DESC LIMIT 1").fetchone()
        if not row:
            return None
        result = dict(row)
        result["stats"] = json.loads(result.pop("stats_json") or "{}")
        return result

    def upsert_photo(self, path: Path, stat: os.stat_result, width: int | None, height: int | None,
                     status: str, photo_id: str | None = None) -> tuple[str, bool]:
        canonical = str(path.resolve())
        with self._lock, self.connect() as db:
            old = db.execute("SELECT * FROM photos WHERE source_path=?", (canonical,)).fetchone()
            if old:
                unchanged = old["size_bytes"] == stat.st_size and old["modified_ns"] == stat.st_mtime_ns
                db.execute(
                    """UPDATE photos SET filename=?,extension=?,size_bytes=?,modified_ns=?,width=COALESCE(?,width),
                    height=COALESCE(?,height),scan_status=?,last_scanned_at=? WHERE photo_id=?""",
                    (path.name, path.suffix.lower(), stat.st_size, stat.st_mtime_ns, width, height, status, now_utc(), old["photo_id"]),
                )
                return old["photo_id"], unchanged
            photo_id = photo_id or str(uuid4())
            db.execute(
                """INSERT INTO photos(photo_id,source_path,filename,extension,size_bytes,modified_ns,width,height,
                scan_status,first_seen_at,last_scanned_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (photo_id, canonical, path.name, path.suffix.lower(), stat.st_size, stat.st_mtime_ns,
                 width, height, status, now_utc(), now_utc()),
            )
            return photo_id, False

    def claim_photo_scan(self, path: Path, stat: os.stat_result) -> tuple[str, bool]:
        """Mark an image as in progress; only completed unchanged images are reusable."""
        canonical = str(path.resolve())
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute(
                "SELECT photo_id,size_bytes,modified_ns,scan_status FROM photos WHERE source_path=?",
                (canonical,),
            ).fetchone()
            if old:
                unchanged = old["size_bytes"] == stat.st_size and old["modified_ns"] == stat.st_mtime_ns
                if unchanged and old["scan_status"] == "scanned":
                    return old["photo_id"], True
                db.execute(
                    """UPDATE photos SET filename=?,extension=?,size_bytes=?,modified_ns=?,scan_status='scanning',
                    last_scanned_at=? WHERE photo_id=?""",
                    (path.name, path.suffix.lower(), stat.st_size, stat.st_mtime_ns, now_utc(), old["photo_id"]),
                )
                return old["photo_id"], False
            photo_id = str(uuid4())
            db.execute(
                """INSERT INTO photos(photo_id,source_path,filename,extension,size_bytes,modified_ns,scan_status,
                first_seen_at,last_scanned_at) VALUES(?,?,?,?,?,?,'scanning',?,?)""",
                (photo_id, canonical, path.name, path.suffix.lower(), stat.st_size, stat.st_mtime_ns, now_utc(), now_utc()),
            )
            return photo_id, False

    def finish_photo_scan(self, photo_id: str, status: str, width: int | None = None,
                          height: int | None = None) -> None:
        if status not in {"scanned", "unreadable"}:
            raise ValueError("Invalid completed photo scan status.")
        with self._lock, self.connect() as db:
            db.execute(
                "UPDATE photos SET width=COALESCE(?,width),height=COALESCE(?,height),scan_status=?,last_scanned_at=? WHERE photo_id=?",
                (width, height, status, now_utc(), photo_id),
            )

    def profiles(self, include_review_groups: bool = True) -> list[dict[str, Any]]:
        with self._lock, self.connect() as db:
            rows = db.execute(
                """SELECT p.person_id,p.display_name,p.relation,p.identity_status,e.embedding
                FROM people p JOIN person_embeddings e ON e.person_id=p.person_id
                WHERE (? OR p.identity_status='named')
                UNION ALL
                SELECT p.person_id,p.display_name,p.relation,p.identity_status,d.embedding
                FROM people p JOIN detections d ON d.person_id=p.person_id
                WHERE d.embedding IS NOT NULL AND (? OR p.identity_status='named')""",
                (1 if include_review_groups else 0, 1 if include_review_groups else 0),
            ).fetchall()
        profiles = []
        for row in rows:
            try:
                vector = json.loads(row["embedding"])
                if len(vector) == 128:
                    profiles.append({**dict(row), "embedding": vector})
            except (TypeError, json.JSONDecodeError):
                continue
        return profiles

    def ensure_person(self, person_id: str, status: str = "pending") -> None:
        with self._lock, self.connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO people(person_id,identity_status,created_at,updated_at) VALUES(?,?,?,?)",
                (person_id, status, now_utc(), now_utc()),
            )

    def replace_photo_detections(self, photo_id: str, detections: list[dict[str, Any]]) -> None:
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM detections WHERE photo_id=?", (photo_id,))
            db.execute("DELETE FROM photo_person WHERE photo_id=?", (photo_id,))
            for face in detections:
                person_id = face.get("person_id")
                review_status = "pending"
                if person_id:
                    db.execute(
                        "INSERT OR IGNORE INTO people(person_id,identity_status,created_at,updated_at) VALUES(?, 'pending', ?, ?)",
                        (person_id, now_utc(), now_utc()),
                    )
                    group = db.execute("SELECT identity_status FROM people WHERE person_id=?", (person_id,)).fetchone()
                    review_status = "reviewed" if group and group[0] == "named" else "unknown" if group and group[0] == "unknown" else "pending"
                db.execute(
                    """INSERT INTO detections(detection_id,photo_id,person_id,bbox,embedding,model_version,
                    confidence,matching_score,suggested_person_id,review_status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    (face.get("detection_id", str(uuid4())), photo_id, person_id,
                     json.dumps(face["bbox"]), json.dumps(face["embedding"]) if face.get("embedding") else None,
                     face.get("model_version", "sface-128-v1"), float(face.get("confidence", 0.0)),
                     face.get("matching_score"), face.get("suggested_person_id"), review_status, now_utc()),
                )
                if person_id:
                    db.execute("INSERT OR IGNORE INTO photo_person(photo_id,person_id) VALUES(?,?)", (photo_id, person_id))

    def assign_group(self, group_id: str, name: str | None = None, relation: str | None = None,
                     existing_person_id: str | None = None) -> str:
        name = name.strip() if name is not None else None
        relation = relation.strip() if relation else None
        if existing_person_id:
            target_id = existing_person_id
        else:
            if not name:
                raise ValueError("Enter a name or choose an existing person.")
            target_id = group_id
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO people(person_id,display_name,relation,identity_status,created_at,updated_at)
                VALUES(?,?,?,'named',?,?) ON CONFLICT(person_id) DO UPDATE SET
                display_name=COALESCE(excluded.display_name,people.display_name),
                relation=COALESCE(excluded.relation,people.relation),identity_status='named',updated_at=excluded.updated_at""",
                (target_id, name, relation, now_utc(), now_utc()),
            )
            db.execute("UPDATE detections SET person_id=?,review_status='reviewed' WHERE person_id=?", (target_id, group_id))
            db.execute("INSERT OR IGNORE INTO photo_person(photo_id,person_id) SELECT photo_id,? FROM detections WHERE person_id=?", (target_id, target_id))
            if target_id != group_id:
                db.execute("DELETE FROM photo_person WHERE person_id=?", (group_id,))
                db.execute("DELETE FROM people WHERE person_id=? AND NOT EXISTS(SELECT 1 FROM detections WHERE person_id=?)", (group_id, group_id))
        return target_id

    def mark_group_unknown(self, group_id: str) -> None:
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE people SET identity_status='unknown',display_name=NULL,updated_at=? WHERE person_id=?", (now_utc(), group_id))
            db.execute("UPDATE detections SET review_status='unknown' WHERE person_id=?", (group_id,))

    def rename_person(self, person_id: str, name: str, relation: str | None = None) -> None:
        name = name.strip()
        if not name:
            raise ValueError("Name cannot be blank.")
        with self._lock, self.connect() as db:
            cur = db.execute("UPDATE people SET display_name=?,relation=?,identity_status='named',updated_at=? WHERE person_id=?",
                             (name, relation.strip() if relation and relation.strip() else None, now_utc(), person_id))
            if not cur.rowcount:
                raise KeyError("Person was not found.")

    def people(self, include_empty: bool = False) -> list[dict[str, Any]]:
        where = "" if include_empty else "WHERE p.identity_status='named' OR EXISTS(SELECT 1 FROM detections d WHERE d.person_id=p.person_id)"
        with self._lock, self.connect() as db:
            rows = db.execute(
                f"""SELECT p.person_id,p.display_name,p.relation,p.notes,p.identity_status,p.favorite,
                COUNT(DISTINCT d.photo_id) AS photo_count,COUNT(d.detection_id) AS detection_count,
                COUNT(DISTINCT CASE WHEN photos_in_photo.photo_count=1 THEN d.photo_id END) AS solo_photo_count,
                COUNT(DISTINCT CASE WHEN photos_in_photo.photo_count>1 THEN d.photo_id END) AS mixed_photo_count,
                MIN(d.photo_id) AS representative_photo_id
                FROM people p LEFT JOIN detections d ON d.person_id=p.person_id
                LEFT JOIN (SELECT photo_id,COUNT(DISTINCT person_id) AS photo_count FROM photo_person GROUP BY photo_id) photos_in_photo
                    ON photos_in_photo.photo_id=d.photo_id
                {where} GROUP BY p.person_id ORDER BY CASE p.identity_status WHEN 'named' THEN 0 WHEN 'pending' THEN 1 ELSE 2 END,
                p.display_name COLLATE NOCASE"""
            ).fetchall()
        return [dict(row) for row in rows]

    def person(self, person_id: str) -> dict[str, Any] | None:
        return next((item for item in self.people(include_empty=True) if item["person_id"] == person_id), None)

    def get_photo(self, photo_id: str) -> dict[str, Any] | None:
        with self._lock, self.connect() as db:
            row = db.execute("SELECT * FROM photos WHERE photo_id=?", (photo_id,)).fetchone()
        return dict(row) if row else None

    def set_photo_favorite(self, photo_id: str, favorite: bool) -> None:
        with self._lock, self.connect() as db:
            cur = db.execute("UPDATE photos SET favorite=? WHERE photo_id=?", (int(bool(favorite)), photo_id))
            if not cur.rowcount: raise KeyError("Photo was not found.")

    def unassign_detection(self, detection_id: str) -> str:
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT photo_id,person_id FROM detections WHERE detection_id=?", (detection_id,)).fetchone()
            if not row: raise KeyError("Face detection was not found.")
            new_group = str(uuid4())
            db.execute("INSERT INTO people(person_id,identity_status,created_at,updated_at) VALUES(?,'pending',?,?)", (new_group, now_utc(), now_utc()))
            db.execute("UPDATE detections SET person_id=?,suggested_person_id=NULL,matching_score=NULL,review_status='pending' WHERE detection_id=?", (new_group, detection_id))
            db.execute("INSERT OR IGNORE INTO photo_person(photo_id,person_id) VALUES(?,?)", (row["photo_id"], new_group))
            if row["person_id"]:
                db.execute("DELETE FROM photo_person WHERE photo_id=? AND person_id=? AND NOT EXISTS(SELECT 1 FROM detections WHERE photo_id=? AND person_id=?)",
                           (row["photo_id"], row["person_id"], row["photo_id"], row["person_id"]))
        return new_group

    def reassign_detection(self, detection_id: str, person_id: str) -> None:
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            person = db.execute("SELECT identity_status FROM people WHERE person_id=?", (person_id,)).fetchone()
            if not person or person["identity_status"] != "named": raise KeyError("Choose an existing named person.")
            row = db.execute("SELECT photo_id,person_id FROM detections WHERE detection_id=?", (detection_id,)).fetchone()
            if not row: raise KeyError("Face detection was not found.")
            db.execute("UPDATE detections SET person_id=?,review_status='reviewed',suggested_person_id=NULL WHERE detection_id=?", (person_id, detection_id))
            db.execute("INSERT OR IGNORE INTO photo_person(photo_id,person_id) VALUES(?,?)", (row["photo_id"], person_id))
            if row["person_id"]:
                db.execute("DELETE FROM photo_person WHERE photo_id=? AND person_id=? AND NOT EXISTS(SELECT 1 FROM detections WHERE photo_id=? AND person_id=?)",
                           (row["photo_id"], row["person_id"], row["photo_id"], row["person_id"]))

    def pending_face_embeddings(self) -> list[dict[str, Any]]:
        with self._lock, self.connect() as db:
            rows = db.execute(
                """SELECT d.detection_id,d.embedding FROM detections d JOIN people p ON p.person_id=d.person_id
                WHERE p.identity_status='pending' AND d.embedding IS NOT NULL ORDER BY d.created_at"""
            ).fetchall()
        results = []
        for row in rows:
            try:
                embedding = json.loads(row["embedding"])
                if len(embedding) == 128:
                    results.append({"detection_id": row["detection_id"], "embedding": embedding})
            except (TypeError, json.JSONDecodeError):
                continue
        return results

    def auto_reassign_detections(self, assignments: list[tuple[str, str, float]]) -> int:
        """Apply confident pending-face matches to named people in one transaction."""
        changed = 0
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for detection_id, person_id, score in assignments:
                person = db.execute("SELECT identity_status FROM people WHERE person_id=?", (person_id,)).fetchone()
                row = db.execute(
                    """SELECT d.photo_id,d.person_id,p.identity_status FROM detections d
                    LEFT JOIN people p ON p.person_id=d.person_id WHERE d.detection_id=?""",
                    (detection_id,),
                ).fetchone()
                if (not person or person["identity_status"] != "named" or not row
                        or row["identity_status"] != "pending" or row["person_id"] == person_id):
                    continue
                db.execute(
                    "UPDATE detections SET person_id=?,review_status='reviewed',matching_score=?,suggested_person_id=NULL WHERE detection_id=?",
                    (person_id, float(score), detection_id),
                )
                db.execute("INSERT OR IGNORE INTO photo_person(photo_id,person_id) VALUES(?,?)", (row["photo_id"], person_id))
                if row["person_id"]:
                    db.execute(
                        "DELETE FROM photo_person WHERE photo_id=? AND person_id=? AND NOT EXISTS(SELECT 1 FROM detections WHERE photo_id=? AND person_id=?)",
                        (row["photo_id"], row["person_id"], row["photo_id"], row["person_id"]),
                    )
                changed += 1
            db.execute("DELETE FROM people WHERE identity_status='pending' AND NOT EXISTS(SELECT 1 FROM detections WHERE person_id=people.person_id)")
        return changed

    def split_detection(self, detection_id: str) -> str:
        person_id = str(uuid4())
        with self._lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT photo_id,person_id FROM detections WHERE detection_id=?", (detection_id,)).fetchone()
            if not row: raise KeyError("Face detection was not found.")
            db.execute("INSERT INTO people(person_id,identity_status,created_at,updated_at) VALUES(?,'pending',?,?)", (person_id, now_utc(), now_utc()))
            db.execute("UPDATE detections SET person_id=?,review_status='pending' WHERE detection_id=?", (person_id, detection_id))
            db.execute("INSERT OR IGNORE INTO photo_person(photo_id,person_id) VALUES(?,?)", (row["photo_id"], person_id))
            if row["person_id"]:
                db.execute("DELETE FROM photo_person WHERE photo_id=? AND person_id=? AND NOT EXISTS(SELECT 1 FROM detections WHERE photo_id=? AND person_id=?)",
                           (row["photo_id"], row["person_id"], row["photo_id"], row["person_id"]))
        return person_id

    def review_queue(self) -> list[dict[str, Any]]:
        with self._lock, self.connect() as db:
            rows = db.execute(
                """SELECT p.person_id,p.identity_status,COUNT(d.detection_id) AS detection_count,
                COUNT(DISTINCT d.photo_id) AS photo_count,MIN(d.photo_id) AS photo_id,MIN(d.detection_id) AS detection_id
                FROM people p JOIN detections d ON d.person_id=p.person_id
                WHERE p.identity_status='pending' GROUP BY p.person_id ORDER BY p.created_at"""
            ).fetchall()
        return [dict(row) for row in rows]

    def detections_for_person(self, person_id: str) -> list[dict[str, Any]]:
        with self._lock, self.connect() as db:
            rows = db.execute(
                """SELECT d.detection_id,d.photo_id,d.bbox,d.confidence,d.matching_score,d.suggested_person_id,p.source_path,p.filename
                FROM detections d JOIN photos p ON p.photo_id=d.photo_id WHERE d.person_id=? ORDER BY p.filename COLLATE NOCASE""",
                (person_id,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["bbox"] = json.loads(item["bbox"])
            result.append(item)
        return result

    def photos(self, query: str = "", person_id: str | None = None, tag: str | None = None,
               kind: str = "all", limit: int = 500) -> list[dict[str, Any]]:
        clauses, args = [], []
        if kind == "favorites": clauses.append("p.favorite=1")
        if kind == "photos": clauses.append("p.extension NOT IN ('.mp4','.mov','.avi','.mkv','.wmv','.m4v')")
        if kind == "videos": clauses.append("p.extension IN ('.mp4','.mov','.avi','.mkv','.wmv','.m4v')")
        if person_id:
            clauses.append("EXISTS(SELECT 1 FROM photo_person pp WHERE pp.photo_id=p.photo_id AND pp.person_id=?)")
            args.append(person_id)
        if tag:
            clauses.append("EXISTS(SELECT 1 FROM photo_tags pt JOIN tags t ON t.tag_id=pt.tag_id WHERE pt.photo_id=p.photo_id AND t.normalized_label=?)")
            args.append(tag.casefold())
        if query.strip():
            tokens = query.strip().casefold()
            if tokens == "mixed":
                clauses.append("EXISTS(SELECT 1 FROM photo_person mixed_pp WHERE mixed_pp.photo_id=p.photo_id GROUP BY mixed_pp.photo_id HAVING COUNT(DISTINCT mixed_pp.person_id)>1)")
            else:
                clauses.append("(LOWER(p.filename) LIKE ? OR EXISTS(SELECT 1 FROM photo_person pp JOIN people pe ON pe.person_id=pp.person_id WHERE pp.photo_id=p.photo_id AND (LOWER(COALESCE(pe.display_name,'')) LIKE ? OR LOWER(COALESCE(pe.relation,'')) LIKE ?)) OR EXISTS(SELECT 1 FROM photo_tags pt JOIN tags t ON t.tag_id=pt.tag_id WHERE pt.photo_id=p.photo_id AND LOWER(t.label) LIKE ?))")
                like = f"%{tokens}%"
                args.extend([like, like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        args.append(max(1, min(int(limit), 2000)))
        with self._lock, self.connect() as db:
            rows = db.execute(
                f"""SELECT p.photo_id,p.source_path,p.filename,p.extension,p.size_bytes,p.width,p.height,p.scan_status,
                p.managed_copy_path,p.last_scanned_at,p.favorite, (SELECT COUNT(*) FROM detections d WHERE d.photo_id=p.photo_id) face_count,
                (SELECT GROUP_CONCAT(t.label, ', ') FROM photo_tags pt JOIN tags t ON t.tag_id=pt.tag_id WHERE pt.photo_id=p.photo_id) tags
                FROM photos p {where} ORDER BY p.last_scanned_at DESC,p.filename COLLATE NOCASE LIMIT ?""", args
            ).fetchall()
        return [dict(row) for row in rows]

    def all_tags(self) -> list[dict[str, Any]]:
        with self._lock, self.connect() as db:
            rows = db.execute("SELECT t.tag_id,t.label,t.tag_type,t.source,COUNT(pt.photo_id) photo_count FROM tags t LEFT JOIN photo_tags pt ON pt.tag_id=t.tag_id GROUP BY t.tag_id ORDER BY t.tag_type,t.label COLLATE NOCASE").fetchall()
        return [dict(row) for row in rows]

    def slideshows(self) -> list[dict[str, Any]]:
        with self._lock, self.connect() as db:
            rows = db.execute("SELECT s.*,COUNT(sp.photo_id) photo_count FROM slideshows s LEFT JOIN slideshow_photos sp ON sp.slideshow_id=s.slideshow_id GROUP BY s.slideshow_id ORDER BY s.updated_at DESC").fetchall()
        return [dict(row) for row in rows]

    def dashboard(self) -> dict[str, Any]:
        with self._lock, self.connect() as db:
            counts = db.execute("""SELECT COUNT(*) photos,
                SUM(CASE WHEN scan_status='scanned' THEN 1 ELSE 0 END) scanned,
                SUM(CASE WHEN scan_status='unreadable' THEN 1 ELSE 0 END) unreadable,
                SUM(CASE WHEN extension IN ('.mp4','.mov','.avi','.mkv','.wmv','.m4v') THEN 1 ELSE 0 END) videos,
                SUM(CASE WHEN extension NOT IN ('.mp4','.mov','.avi','.mkv','.wmv','.m4v') THEN 1 ELSE 0 END) image_files
                FROM photos WHERE scan_status!='legacy-profile'""").fetchone()
            face_count = db.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
            people = db.execute("SELECT identity_status,COUNT(*) c FROM people GROUP BY identity_status").fetchall()
            photos_no_face = db.execute("SELECT COUNT(*) FROM photos p WHERE p.scan_status='scanned' AND NOT EXISTS(SELECT 1 FROM detections d WHERE d.photo_id=p.photo_id)").fetchone()[0]
            mixed = db.execute("SELECT COUNT(*) FROM photo_person GROUP BY photo_id HAVING COUNT(*)>1").fetchall()
            solo = db.execute("SELECT COUNT(*) FROM photo_person GROUP BY photo_id HAVING COUNT(*)=1").fetchall()
            latest = db.execute("SELECT started_at,status,stats_json,error_summary FROM scan_jobs ORDER BY started_at DESC LIMIT 1").fetchone()
        statuses = {row["identity_status"]: row["c"] for row in people}
        managed_bytes = 0
        for base, _, filenames in os.walk(self.root):
            for filename in filenames:
                try: managed_bytes += (Path(base) / filename).stat().st_size
                except OSError: pass
        latest_job = None
        if latest:
            latest_job = {"started_at": latest["started_at"], "status": latest["status"],
                          "stats": json.loads(latest["stats_json"] or "{}"), "error": latest["error_summary"]}
        return {**dict(counts), "face_detections": face_count, "named_people": statuses.get("named", 0),
                "pending_groups": statuses.get("pending", 0), "unknown_groups": statuses.get("unknown", 0),
                "face_groups": sum(statuses.values()), "solo_photos": len(solo),
                "no_face_photos": photos_no_face, "mixed_photos": len(mixed), "managed_bytes": managed_bytes,
                "quota_bytes": 100 * 1024**3, "latest_job": latest_job}

    def add_tag(self, label: str, tag_type: str = "tag", source: str = "user") -> str:
        label = label.strip()
        if not label or len(label) > 80:
            raise ValueError("Tag must contain 1 to 80 characters.")
        tag_id = str(uuid4())
        with self._lock, self.connect() as db:
            db.execute("INSERT OR IGNORE INTO tags(tag_id,label,normalized_label,tag_type,source,created_at) VALUES(?,?,?,?,?,?)",
                       (tag_id, label, label.casefold(), tag_type, source, now_utc()))
            row = db.execute("SELECT tag_id FROM tags WHERE normalized_label=? AND tag_type=?", (label.casefold(), tag_type)).fetchone()
        return row[0]

    def tag_photos(self, photo_ids: list[str], label: str, tag_type: str = "tag") -> str:
        tag_id = self.add_tag(label, tag_type)
        with self._lock, self.connect() as db:
            db.executemany("INSERT OR IGNORE INTO photo_tags(photo_id,tag_id) VALUES(?,?)", [(pid, tag_id) for pid in photo_ids])
        return tag_id

    def suggestions(self, query: str) -> list[dict[str, str]]:
        prefix = f"%{query.strip().casefold()}%"
        if not query.strip(): return []
        with self._lock, self.connect() as db:
            people = db.execute("SELECT display_name,relation FROM people WHERE identity_status='named' AND (LOWER(display_name) LIKE ? OR LOWER(COALESCE(relation,'')) LIKE ?) LIMIT 8", (prefix, prefix)).fetchall()
            tags = db.execute("SELECT label,tag_type FROM tags WHERE LOWER(label) LIKE ? LIMIT 8", (prefix,)).fetchall()
        found = []
        for row in people:
            if row["display_name"]: found.append({"type":"people","label":row["display_name"]})
            if row["relation"]: found.append({"type":"relations","label":row["relation"]})
        found.extend({"type": "events" if r["tag_type"] == "event" else "activities" if r["tag_type"] == "activity" else "tags", "label": r["label"]} for r in tags)
        return found[:20]

    def combined_search(self, query: str) -> dict[str, Any]:
        import re
        terms = query.strip()
        match = re.fullmatch(r"(.+?)\s+in\s+(.+)", terms, flags=re.IGNORECASE)
        if match:
            person_term, tag_term = (part.strip() for part in match.groups())
            with self._lock, self.connect() as db:
                person = db.execute("SELECT person_id FROM people WHERE identity_status='named' AND (display_name=? COLLATE NOCASE OR relation=? COLLATE NOCASE) LIMIT 1", (person_term, person_term)).fetchone()
                tag = db.execute("SELECT normalized_label FROM tags WHERE label=? COLLATE NOCASE LIMIT 1", (tag_term,)).fetchone()
            if person and tag:
                return {"query": query, "mode": "person_and_tag", "photos": self.photos(person_id=person[0], tag=tag[0])}
        return {"query": query, "mode": "text", "photos": self.photos(query=terms)}

    def create_slideshow(self, name: str, photo_ids: list[str], theme: str = "dark", interval: int = 5) -> str:
        name = name.strip()
        if not name: raise ValueError("Slideshow name cannot be blank.")
        if theme not in {"dark", "light", "minimal", "warm"}: raise ValueError("Unsupported slideshow theme.")
        if not 2 <= int(interval) <= 60: raise ValueError("Interval must be between 2 and 60 seconds.")
        slideshow_id = str(uuid4())
        with self._lock, self.connect() as db:
            unique_ids = list(dict.fromkeys(photo_ids))
            for photo_id in unique_ids:
                item = db.execute("SELECT extension FROM photos WHERE photo_id=?", (photo_id,)).fetchone()
                if not item:
                    raise KeyError("A selected slideshow photo was not found.")
                if item["extension"] in {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v"}:
                    raise ValueError("Saved slideshows can contain photos only.")
            db.execute("INSERT INTO slideshows VALUES(?,?,?,?,?,?)", (slideshow_id,name,theme,int(interval),now_utc(),now_utc()))
            db.executemany("INSERT OR IGNORE INTO slideshow_photos(slideshow_id,photo_id,position) VALUES(?,?,?)",
                           [(slideshow_id, pid, i) for i, pid in enumerate(unique_ids)])
        return slideshow_id

    def get_slideshow(self, slideshow_id: str) -> dict[str, Any] | None:
        with self._lock, self.connect() as db:
            item = db.execute("SELECT * FROM slideshows WHERE slideshow_id=?", (slideshow_id,)).fetchone()
            if not item: return None
            photos = db.execute("SELECT p.photo_id,p.source_path,p.filename,p.extension FROM slideshow_photos sp JOIN photos p ON p.photo_id=sp.photo_id WHERE sp.slideshow_id=? ORDER BY sp.position", (slideshow_id,)).fetchall()
        return {**dict(item), "photos": [dict(p) for p in photos]}

    def add_managed_asset(self, photo_id: str | None, path: Path, purpose: str, checksum: str | None = None) -> None:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root): raise ValueError("Managed files must stay inside the Medo data root.")
        with self._lock, self.connect() as db:
            existing = db.execute("SELECT asset_id FROM managed_assets WHERE path=?", (str(resolved),)).fetchone()
            asset_id = existing[0] if existing else str(uuid4())
            db.execute("INSERT OR REPLACE INTO managed_assets(asset_id,photo_id,path,purpose,size_bytes,checksum,created_at) VALUES(?,?,?,?,?,?,?)",
                       (asset_id, photo_id, str(resolved), purpose, resolved.stat().st_size, checksum, now_utc()))

