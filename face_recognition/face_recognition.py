
import numpy as np
from uuid import uuid4


class FaceRecognizer:
    def __init__(
        self,
        similarity_threshold=0.45,
        saved_profiles=None,
    ):
        self.similarity_threshold = similarity_threshold
        self.people = []
        self.saved_profiles = saved_profiles or []

    def add_face(self, image_name, face_index, embedding):
        if embedding is None:
            return None

        embedding = np.asarray(
            embedding, dtype=np.float32
        ).flatten()

        norm = np.linalg.norm(embedding)
        if norm == 0:
            return None

        embedding = embedding / norm

        # First, compare against profiles saved from earlier scans.
        best_profile = None
        best_score = -1.0

        for profile in self.saved_profiles:
            saved_embedding = np.asarray(
                profile["embedding"], dtype=np.float32
            ).flatten()

            saved_norm = np.linalg.norm(saved_embedding)
            if saved_norm == 0:
                continue

            saved_embedding = saved_embedding / saved_norm
            score = float(np.dot(embedding, saved_embedding))

            if score > best_score:
                best_score = score
                best_profile = profile

        if (
            best_profile is not None
            and best_score >= self.similarity_threshold
        ):
            person_id = best_profile["person_id"]
            person_name = best_profile.get("name", "Unknown")

            person = self._get_or_create_person(
                person_id,
                person_name,
            )
        else:
            # If no saved profile matches, compare against groups
            # already created during this scan.
            best_person = None
            best_score = -1.0

            for candidate in self.people:
                scores = [
                    float(np.dot(embedding, saved_embedding))
                    for saved_embedding in candidate["embeddings"]
                ]

                score = max(scores)

                if score > best_score:
                    best_score = score
                    best_person = candidate

            if (
                best_person is not None
                and best_score >= self.similarity_threshold
            ):
                person = best_person
            else:
                person = {
                    "person_id": str(uuid4()),
                    "name": None,
                    "embeddings": [],
                    "photos": set(),
                    "face_detections": 0,
                    "matched_saved_profile": False,
                }
                self.people.append(person)

        person["embeddings"].append(embedding)
        person["photos"].add(image_name)
        person["face_detections"] += 1

        return person["person_id"]

    def _get_or_create_person(self, person_id, name):
        for person in self.people:
            if person["person_id"] == person_id:
                return person

        person = {
            "person_id": person_id,
            "name": name,
            "embeddings": [],
            "photos": set(),
            "face_detections": 0,
            "matched_saved_profile": True,
        }

        self.people.append(person)
        return person

    def name_person(self, person_id, name):
        name = name.strip()

        if not name:
            raise ValueError("Name cannot be empty.")

        for person in self.people:
            if person["person_id"] == person_id:
                person["name"] = name
                return

        raise KeyError(f"Unknown person ID: {person_id}")

    def get_summary(self):
        return [
            {
                "person_id": person["person_id"],
                "name": person["name"],
                "photo_count": len(person["photos"]),
                "face_detections": person["face_detections"],
                "photos": sorted(person["photos"]),
                "matched_saved_profile": person[
                    "matched_saved_profile"
                ],
                "embeddings": person["embeddings"],
            }
            for person in self.people
        ]
