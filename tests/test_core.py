from __future__ import annotations

import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from data.database import Database
from face_recognition.face_matcher import FaceMatcher, best_profile_match, best_profile_suggestion
from face_recognition.face_recognition import FaceRecognizer
from services.organizer_service import OrganizerService
from services.scan_service import ScanService
from ui_bridge import UIBridge


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_photo(path: Path, color=(20, 40, 80)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), color).save(path, "JPEG")
    return path


class FixedDetector:
    def __init__(self, faces):
        self.faces = faces

    def detect_faces(self, image):
        return self.faces


class FixedRecognizer:
    model_version = "test-sface-v1"

    def extract_embedding(self, image, face):
        vector = np.zeros(128, dtype=np.float32)
        vector[int(face["bbox"][0]) % 128] = 1
        return vector


class FakeSFace:
    def __init__(self):
        self.received = None

    def alignCrop(self, image, face_row):
        self.received = np.asarray(face_row).copy()
        return image

    def feature(self, aligned):
        vector = np.zeros((1, 128), dtype=np.float32)
        vector[0, 0] = 1
        return vector


def make_face(x=1):
    return {"bbox": (x, 2, x + 15, 20), "confidence": 0.95, "face_data": []}


def finish_scan(service: ScanService, folder: Path) -> dict:
    job = service.start_scan(str(folder))
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = service.get_status(job["job_id"])
        if job["status"] != "running":
            return job
        time.sleep(0.02)
    raise TimeoutError("Test scan did not finish.")


class MedoCoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="medo-test-")
        self.root = Path(self.temporary.name)
        self.data_root = self.root / "managed"
        self.source = self.root / "source"
        self.source.mkdir()
        self.db = Database(self.data_root)

    def tearDown(self):
        self.temporary.cleanup()

    def test_matcher_uses_saved_profiles_and_keeps_ambiguous_matches_unassigned(self):
        first = np.zeros(128, dtype=np.float32)
        first[0] = 1
        profiles = [
            {"person_id": "known", "identity_status": "named", "embedding": first},
        ]
        match = best_profile_match(first, profiles, threshold=0.55, margin=0.08)
        self.assertEqual(match, ("known", 1.0))
        self.assertEqual(best_profile_suggestion(first, profiles), ("known", 1.0))
        duplicate = [{"person_id": "other", "identity_status": "named", "embedding": first}]
        ambiguous = best_profile_match(first, profiles + duplicate, threshold=0.55, margin=0.08)
        self.assertIsNone(ambiguous)
        matcher = FaceMatcher(saved_profiles=profiles + duplicate)
        new_group = matcher.add_face("one.jpg", 0, first)
        self.assertNotIn(new_group["person_id"], {"known", "other"})

    def test_sface_alignment_uses_the_full_yunet_detection_row(self):
        recognizer = FaceRecognizer.__new__(FaceRecognizer)
        recognizer.model = FakeSFace()
        face_data = list(range(15))
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        embedding = recognizer.extract_embedding(image, {"bbox": (0, 0, 10, 10), "face_data": face_data})
        self.assertTrue(np.allclose(recognizer.model.received, face_data))
        self.assertEqual(embedding.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0)

    def test_legacy_json_migration_is_verified_idempotent_and_does_not_modify_source(self):
        registry = self.root / "legacy.json"
        original = {"people": {"person-1": {"name": "Ayaan", "embeddings": [[1.0] + [0.0] * 127]}}}
        registry.write_text(json.dumps(original), encoding="utf-8")
        before = digest(registry)
        imported = self.db.migrate_legacy_registry(registry)
        self.assertEqual(imported, 1)
        self.assertEqual(self.db.migrate_legacy_registry(registry), 0)
        self.assertEqual(digest(registry), before)
        self.assertEqual(self.db.person("person-1")["display_name"], "Ayaan")
        self.assertEqual(len(self.db.profiles()), 1)
        self.assertEqual((self.data_root / "app_data" / "person_registry.legacy-backup.json").read_bytes(), registry.read_bytes())

    def test_pending_unknown_and_named_people_remain_separate_and_persist(self):
        photo = make_photo(self.source / "group.jpg")
        stat = photo.stat()
        photo_id, _ = self.db.upsert_photo(photo, stat, 80, 60, "scanned")
        self.db.replace_photo_detections(photo_id, [
            {"bbox": (1, 2, 10, 12), "confidence": .9, "embedding": [1.0] + [0.0] * 127, "person_id": "pending-a"},
            {"bbox": (20, 2, 30, 12), "confidence": .9, "embedding": [0.0, 1.0] + [0.0] * 126, "person_id": "unknown-b"},
        ])
        self.db.mark_group_unknown("unknown-b")
        self.db.assign_group("pending-a", "Ayaan", "friend")
        queue = {item["person_id"]: item for item in self.db.review_queue()}
        self.assertNotIn("unknown-b", queue)
        self.assertEqual(self.db.person("unknown-b")["identity_status"], "unknown")
        self.assertNotIn("pending-a", queue)
        self.assertEqual(self.db.person("pending-a")["photo_count"], 1)
        self.assertEqual(self.db.person("pending-a")["detection_count"], 1)
        reopened = Database(self.data_root)
        self.assertEqual(reopened.person("pending-a")["relation"], "friend")
        self.assertEqual(reopened.person("unknown-b")["identity_status"], "unknown")
        self.assertEqual(reopened.review_queue(), [])

    def test_photo_person_counts_are_unique_and_mixed_is_structured(self):
        photo = make_photo(self.source / "same.jpg")
        photo_id, _ = self.db.upsert_photo(photo, photo.stat(), 80, 60, "scanned")
        self.db.replace_photo_detections(photo_id, [
            {"bbox": (0, 0, 10, 10), "confidence": .9, "embedding": [1.0] + [0.0] * 127, "person_id": "p1"},
            {"bbox": (12, 0, 22, 10), "confidence": .9, "embedding": [1.0] + [0.0] * 127, "person_id": "p1"},
            {"bbox": (24, 0, 34, 10), "confidence": .9, "embedding": [0.0, 1.0] + [0.0] * 126, "person_id": "p2"},
        ])
        self.db.assign_group("p1", "Ayaan")
        self.db.assign_group("p2", "Mira")
        self.assertEqual(self.db.person("p1")["photo_count"], 1)
        self.assertEqual(self.db.person("p1")["detection_count"], 2)
        self.assertEqual(self.db.dashboard()["mixed_photos"], 1)
        self.assertEqual([p["photo_id"] for p in self.db.photos(query="mixed")], [photo_id])

    def test_scan_is_incremental_safe_for_corrupt_and_video_files(self):
        good = make_photo(self.source / "a.jpg")
        corrupt = self.source / "bad.jpg"
        corrupt.write_bytes(b"not an image")
        video = self.source / "clip.mp4"
        video.write_bytes(b"video placeholder")
        source_hashes = {path: digest(path) for path in (good, corrupt, video)}
        service = ScanService(self.db, detector_factory=lambda: FixedDetector([make_face()]), recognizer_factory=FixedRecognizer)
        first = finish_scan(service, self.source)
        self.assertEqual(first["status"], "complete")
        self.assertEqual(first["scanned_photos"], 1)
        self.assertEqual(first["unreadable"], 1)
        self.assertEqual(first["face_detections"], 1)
        self.assertEqual(len(self.db.review_queue()), 1)
        detections_before = 1
        second = finish_scan(service, self.source)
        self.assertEqual(second["status"], "complete")
        with self.db.connect() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0], detections_before)
            self.assertEqual(connection.execute("SELECT scan_status FROM photos WHERE filename='clip.mp4'").fetchone()[0], "video")
        self.assertEqual({path: digest(path) for path in source_hashes}, source_hashes)

    def test_bundled_models_complete_a_real_scan_of_a_synthetic_fixture(self):
        photo = make_photo(self.source / "blank.jpg", (0, 0, 0))
        before = digest(photo)
        result = finish_scan(ScanService(self.db), self.source)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["scanned_photos"], 1)
        self.assertEqual(result["face_detections"], 0)
        self.assertEqual(digest(photo), before)

    def test_scan_groups_two_people_and_counts_one_mixed_photo(self):
        photo = make_photo(self.source / "two.jpg")
        service = ScanService(self.db, detector_factory=lambda: FixedDetector([make_face(1), make_face(2)]), recognizer_factory=FixedRecognizer)
        result = finish_scan(service, self.source)
        self.assertEqual(result["face_detections"], 2)
        queue = self.db.review_queue()
        self.assertEqual(len(queue), 2)
        self.db.assign_group(queue[0]["person_id"], "Person One")
        self.db.assign_group(queue[1]["person_id"], "Person Two")
        self.assertEqual(self.db.dashboard()["mixed_photos"], 1)
        self.assertEqual(self.db.person(queue[0]["person_id"])["photo_count"], 1)

    def test_rescan_rejects_managed_root_as_source_and_duplicate_filenames_are_distinct(self):
        first = make_photo(self.source / "left" / "same.jpg")
        second = make_photo(self.source / "right" / "same.jpg", (80, 40, 20))
        summary = ScanService.inspect_folder(str(self.source), self.data_root)
        self.assertEqual(summary["candidate_photos"], 2)
        service = ScanService(self.db, detector_factory=lambda: FixedDetector([]), recognizer_factory=FixedRecognizer)
        result = finish_scan(service, self.source)
        self.assertEqual(result["scanned_photos"], 2)
        with self.db.connect() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(DISTINCT photo_id) FROM photos WHERE filename='same.jpg'").fetchone()[0], 2)
        with self.assertRaises(ValueError):
            ScanService.inspect_folder(str(self.data_root), self.data_root)

    def test_search_combines_person_and_event_tag_and_relations(self):
        photo = make_photo(self.source / "birthday.jpg")
        photo_id, _ = self.db.upsert_photo(photo, photo.stat(), 80, 60, "scanned")
        self.db.replace_photo_detections(photo_id, [{"bbox": (1, 2, 10, 12), "confidence": .9, "embedding": [1.0] + [0.0] * 127, "person_id": "person"}])
        self.db.assign_group("person", "Ayaan", "Mom")
        self.db.tag_photos([photo_id], "birthday", "event")
        self.db.tag_photos([photo_id], "hiking", "activity")
        self.assertEqual(self.db.combined_search("Ayaan in birthday")["mode"], "person_and_tag")
        self.assertEqual(len(self.db.combined_search("Ayaan in birthday")["photos"]), 1)
        self.assertEqual(len(self.db.photos(query="Mom")), 1)
        self.assertEqual({item["label"] for item in self.db.suggestions("hik")}, {"hiking"})

    def test_unassign_split_and_reassign_preserve_reviewable_states(self):
        photo = make_photo(self.source / "faces.jpg")
        photo_id, _ = self.db.upsert_photo(photo, photo.stat(), 80, 60, "scanned")
        self.db.replace_photo_detections(photo_id, [{"detection_id": "d1", "bbox": (0,0,10,10), "confidence": .9, "embedding": [1.0]+[0.0]*127, "person_id": "p1"}])
        self.db.assign_group("p1", "Ayaan")
        self.db.reassign_detection("d1", "p1")
        new_group = self.db.unassign_detection("d1")
        self.assertEqual(self.db.review_queue()[0]["person_id"], new_group)
        split_group = self.db.split_detection("d1")
        self.assertNotEqual(new_group, split_group)

    def test_managed_copy_is_hash_verified_and_quota_preflight_blocks(self):
        photo = make_photo(self.source / "copy.jpg")
        photo_hash = digest(photo)
        photo_id, _ = self.db.upsert_photo(photo, photo.stat(), 80, 60, "scanned")
        service = OrganizerService(self.db)
        result = service.copy_selected([photo_id])
        self.assertEqual(result["copied"], 1)
        managed = Path(self.db.get_photo(photo_id)["managed_copy_path"])
        self.assertEqual(digest(managed), photo_hash)
        self.assertEqual(digest(photo), photo_hash)
        with patch("services.organizer_service.QUOTA_BYTES", 1):
            preview = service.preview([photo_id])
            self.assertFalse(preview["can_copy"])

    def test_export_uses_explicit_destination_and_does_not_change_source(self):
        photo = make_photo(self.source / "export.jpg")
        before = digest(photo)
        photo_id, _ = self.db.upsert_photo(photo, photo.stat(), 80, 60, "scanned")
        destination = self.root / "user-export"
        destination.mkdir()
        bridge = UIBridge(self.db, {})
        bridge.selected_export = destination
        result = bridge.export_selected([photo_id])
        self.assertTrue(result["success"])
        exported = list(Path(result["destination"]).iterdir())
        self.assertEqual(len(exported), 1)
        self.assertEqual(digest(exported[0]), before)
        self.assertEqual(digest(photo), before)

    def test_saved_slideshow_persists_theme_interval_and_photos(self):
        photo = make_photo(self.source / "slide.jpg")
        photo_id, _ = self.db.upsert_photo(photo, photo.stat(), 80, 60, "scanned")
        slideshow_id = self.db.create_slideshow("Trip", [photo_id], "warm", 7)
        reopened = Database(self.data_root).get_slideshow(slideshow_id)
        self.assertEqual(reopened["theme"], "warm")
        self.assertEqual(reopened["interval_seconds"], 7)
        self.assertEqual(reopened["photos"][0]["photo_id"], photo_id)

    def test_favorites_filter_and_video_slideshow_rejection(self):
        image = make_photo(self.source / "favorite.jpg")
        image_id, _ = self.db.upsert_photo(image, image.stat(), 80, 60, "scanned")
        self.db.set_photo_favorite(image_id, True)
        self.assertEqual([item["photo_id"] for item in self.db.photos(kind="favorites")], [image_id])
        video = self.source / "clip.mp4"
        video.write_bytes(b"video")
        video_id, _ = self.db.upsert_photo(video, video.stat(), None, None, "video")
        with self.assertRaises(ValueError):
            self.db.create_slideshow("Video should fail", [video_id])


if __name__ == "__main__":
    unittest.main()
