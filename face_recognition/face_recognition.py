
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "face_recognition_sface_2021dec.onnx"
)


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

    def extract_embedding(self, image, bbox):
        """
        Extract a normalized feature vector from one detected face.

        bbox format: (x1, y1, x2, y2)
        """
        if image is None or image.size == 0:
            return None

        x1, y1, x2, y2 = bbox

        face_box = np.array(
            [x1, y1, x2 - x1, y2 - y1],
            dtype=np.int32,
        )

        try:
            aligned_face = self.model.alignCrop(image, face_box)
            embedding = self.model.feature(aligned_face)

            embedding = embedding.astype(np.float32).flatten()
            norm = np.linalg.norm(embedding)

            if norm == 0:
                return None

            return embedding / norm

        except cv2.error as error:
            print(f"Face feature extraction failed: {error}")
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
