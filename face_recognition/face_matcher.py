"""Cosine-similarity matching with a review-safe ambiguity margin."""

from __future__ import annotations

from uuid import uuid4

import numpy as np


def normalized_vector(embedding, expected_dimensions: int = 128) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vector.size != expected_dimensions:
        raise ValueError(f"Expected a {expected_dimensions}-dimension SFace vector; received {vector.size}.")
    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains a non-finite value.")
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise ValueError("Embedding cannot be a zero vector.")
    return vector / norm


def best_profile_match(embedding, profiles, threshold: float = 0.55, margin: float = 0.08):
    """Return (person_id, score) only when the top identity is unambiguous."""
    vector = normalized_vector(embedding)
    per_person: dict[str, float] = {}
    for profile in profiles:
        try:
            candidate = normalized_vector(profile["embedding"])
            if candidate.shape != vector.shape:
                continue
            score = float(np.dot(vector, candidate))
            person_id = str(profile["person_id"])
            per_person[person_id] = max(score, per_person.get(person_id, -1.0))
        except (KeyError, TypeError, ValueError):
            continue
    ranked = sorted(per_person.items(), key=lambda item: item[1], reverse=True)
    if not ranked or ranked[0][1] < threshold:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None
    return ranked[0]


def best_profile_suggestion(embedding, profiles, minimum: float = 0.36, margin: float = 0.08):
    """Return a named profile as a review suggestion, never as an assignment."""
    vector = normalized_vector(embedding)
    per_person: dict[str, float] = {}
    for profile in profiles:
        if profile.get("identity_status") != "named":
            continue
        try:
            candidate = normalized_vector(profile["embedding"])
            if candidate.shape != vector.shape:
                continue
            person_id = str(profile["person_id"])
            score = float(np.dot(vector, candidate))
            per_person[person_id] = max(score, per_person.get(person_id, -1.0))
        except (KeyError, TypeError, ValueError):
            continue
    ranked = sorted(per_person.items(), key=lambda item: item[1], reverse=True)
    if not ranked or ranked[0][1] < minimum:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None
    return ranked[0]


class FaceMatcher:
    """Build stable face groups and match them against persisted embeddings."""

    def __init__(self, similarity_threshold: float = 0.55, saved_profiles=None, ambiguity_margin: float = 0.08):
        self.similarity_threshold = float(similarity_threshold)
        self.ambiguity_margin = float(ambiguity_margin)
        self.saved_profiles = list(saved_profiles or [])
        self.people = []

    def add_face(self, image_name, face_index, embedding):
        if embedding is None:
            return None
        vector = normalized_vector(embedding)

        # A high-confidence saved identity can be reused automatically. Existing
        # pending/unknown clusters are reused as clusters, never promoted to names.
        match = best_profile_match(vector, self.saved_profiles, self.similarity_threshold, self.ambiguity_margin)
        if match:
            person_id, score = match
            profile = next((p for p in self.saved_profiles if str(p.get("person_id")) == person_id), {})
            return {"person_id": person_id, "match_score": score, "identity_status": profile.get("identity_status", "pending")}

        for person in self.people:
            scores = [float(np.dot(vector, candidate)) for candidate in person["embeddings"]]
            score = max(scores, default=-1.0)
            if score >= self.similarity_threshold:
                person["embeddings"].append(vector)
                person["photos"].add(str(image_name))
                person["face_detections"] += 1
                return {"person_id": person["person_id"], "match_score": score, "identity_status": "pending"}

        person = {
            "person_id": str(uuid4()), "name": None, "embeddings": [vector],
            "photos": {str(image_name)}, "face_detections": 1,
        }
        self.people.append(person)
        return {"person_id": person["person_id"], "match_score": None, "identity_status": "pending"}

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
        return [{"person_id": person["person_id"], "name": person["name"],
                 "photo_count": len(person["photos"]), "face_detections": person["face_detections"],
                 "photos": sorted(person["photos"])} for person in self.people]
