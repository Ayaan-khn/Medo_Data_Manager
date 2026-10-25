
from pathlib import Path
import sys

import cv2
import numpy as np


def resource_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


MODEL_PATH = resource_root() / "models" / "face_recognition_sface_2021dec.onnx"


class FaceRecognizer:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"SFace model not found: {MODEL_PATH}"
            )

        self.model = cv2.FaceRecognizerSF.create(
            str(MODEL_PATH),
            "",
        )

    def extract_embedding(self, image, face):
        """
        Extract a normalized SFace feature from a YuNet face record.

        SFace alignment requires the complete 15-value YuNet row: box,
        five landmarks, and detector confidence. A bbox alone is not enough.
        """
        if image is None or image.size == 0:
            return None
        face_data = face.get("face_data") if isinstance(face, dict) else face
        if face_data is None:
            return None
        face_row = np.asarray(face_data, dtype=np.float32).reshape(-1)
        if face_row.size != 15 or not np.isfinite(face_row).all():
            return None

        try:
            aligned_face = self.model.alignCrop(image, face_row)
            embedding = self.model.feature(aligned_face)

            embedding = embedding.astype(np.float32).flatten()
            norm = np.linalg.norm(embedding)

            if norm == 0:
                return None

            return embedding / norm

        except cv2.error as error:
            return None

    def compare_embeddings(self, embedding1, embedding2):
        """Return cosine similarity between two face embeddings."""
        if embedding1 is None or embedding2 is None:
            return None

        vector1 = np.asarray(embedding1, dtype=np.float32).flatten()
        vector2 = np.asarray(embedding2, dtype=np.float32).flatten()

        if vector1.shape != vector2.shape:
            raise ValueError("Embedding dimensions do not match.")

        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)

        if norm1 == 0 or norm2 == 0:
            return None

        return float(np.dot(vector1, vector2) / (norm1 * norm2))
