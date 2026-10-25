"""Local memories and persisted slideshow collections."""

import random
from pathlib import Path

from data.database import Database


class SlideshowService:
    def __init__(self, database: Database):
        self.db = database

    def memory(self, count: int = 10) -> list[dict]:
        eligible = [photo for photo in self.db.photos(kind="photos", limit=2000)
                    if photo["scan_status"] == "scanned" and photo["source_path"]
                    and Path(photo["source_path"]).is_file()]
        return random.sample(eligible, min(max(0, int(count)), len(eligible)))

    def save(self, name: str, photo_ids: list[str], theme: str = "dark", interval: int = 5) -> dict:
        slideshow_id = self.db.create_slideshow(name, photo_ids, theme, interval)
        return self.db.get_slideshow(slideshow_id)

    def get(self, slideshow_id: str) -> dict | None:
        return self.db.get_slideshow(slideshow_id)
