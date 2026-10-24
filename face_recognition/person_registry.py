
import json
from pathlib import Path
from uuid import uuid4

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FOLDER = PROJECT_ROOT / "data"
REGISTRY_FILE = DATA_FOLDER / "person_registry.json"


class PersonRegistry:
    def __init__(self):
        DATA_FOLDER.mkdir(parents=True, exist_ok=True)
        self.people = {}
        self.load()

    def load(self):
        if not REGISTRY_FILE.exists():
            self.people = {}
            return

        try:
            with REGISTRY_FILE.open("r", encoding="utf-8") as file:
                data = json.load(file)

            self.people = data.get("people", {})

        except (json.JSONDecodeError, OSError) as error:
            raise RuntimeError(
                f"Could not load person registry: {error}"
            ) from error

    def save(self):
        DATA_FOLDER.mkdir(parents=True, exist_ok=True)
        temporary_file = REGISTRY_FILE.with_suffix(".tmp")

        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                {"people": self.people},
                file,
                indent=4,
                ensure_ascii=False,
            )

        temporary_file.replace(REGISTRY_FILE)

    def create_person(self, name):
        name = name.strip()

        if not name:
            raise ValueError("Person name cannot be empty.")

        person_id = str(uuid4())

        self.people[person_id] = {
            "name": name,
            "embeddings": [],
        }

        self.save()
        return person_id

    def rename_person(self, person_id, name):
        name = name.strip()

        if not name:
            raise ValueError("Person name cannot be empty.")

        if person_id not in self.people:
            raise KeyError(f"Unknown person ID: {person_id}")

        self.people[person_id]["name"] = name
        self.save()

    def add_embedding(self, person_id, embedding):
        if person_id not in self.people:
            raise KeyError(f"Unknown person ID: {person_id}")

        vector = np.asarray(
            embedding, dtype=np.float32
        ).flatten()

        norm = np.linalg.norm(vector)

        if norm == 0:
            raise ValueError("Embedding cannot be a zero vector.")

        vector = vector / norm

        self.people[person_id].setdefault("embeddings", []).append(
            vector.tolist()
        )
        self.save()

    def get_name(self, person_id):
        person = self.people.get(person_id)
        return person["name"] if person else None

    def get_embedding_profiles(self):
        profiles = []

        for person_id, person in self.people.items():
            for embedding in person.get("embeddings", []):
                profiles.append({
                    "person_id": person_id,
                    "name": person.get("name", "Unknown"),
                    "embedding": np.asarray(
                        embedding, dtype=np.float32
                    ),
                })

        return profiles

    def get_all_people(self):
        return self.people.copy()
