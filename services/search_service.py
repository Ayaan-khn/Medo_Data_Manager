"""Local indexed search and autocomplete over library metadata."""

from data.database import Database


class SearchService:
    def __init__(self, database: Database):
        self.db = database

    def search(self, query: str) -> dict:
        return self.db.combined_search(query)

    def suggestions(self, query: str) -> list[dict[str, str]]:
        return self.db.suggestions(query)

    def tag(self, photo_ids: list[str], label: str, tag_type: str = "tag") -> dict:
        return {"tag_id": self.db.tag_photos(photo_ids, label, tag_type), "count": len(set(photo_ids)), "label": label}
