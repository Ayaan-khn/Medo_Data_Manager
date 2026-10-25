"""OpenCV YuNet face detection, including landmarks required by SFace."""

from pathlib import Path
import sys

import cv2


def resource_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


MODEL_PATH = resource_root() / "models" / "face_detection_yunet.onnx.onnx"


class FaceDetector:
    def __init__(self, confidence_threshold=0.60, model_path: Path | str | None = None):
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YuNet face detector model not found: {self.model_path}")
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("This OpenCV build does not provide FaceDetectorYN (YuNet support).")
        self.confidence_threshold = float(confidence_threshold)
        self.net = cv2.FaceDetectorYN.create(
            str(self.model_path), "", (320, 320), self.confidence_threshold, 0.3, 5000
        )

    def detect_faces(self, image):
        if image is None or image.size == 0:
            return []
        height, width = image.shape[:2]
        self.net.setInputSize((width, height))
        _, detections = self.net.detect(image)
        if detections is None:
            return []
        faces = []
        for row in detections:
            x, y, w, h = (float(item) for item in row[:4])
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(width, int(x + w)), min(height, int(y + h))
            if x2 <= x1 or y2 <= y1:
                continue
            faces.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": float(row[14]),
                # The complete YuNet row contains the 5 landmarks that SFace needs.
                "face_data": row.astype("float32").tolist(),
            })
        return faces

    @staticmethod
    def draw_faces(image, faces):
        preview = image.copy()
        for face in faces:
            x1, y1, x2, y2 = face["bbox"]
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 200, 120), 3)
        return preview
