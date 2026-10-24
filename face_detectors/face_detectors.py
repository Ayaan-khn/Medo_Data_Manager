
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

SSD_CONFIG = MODEL_DIR / "deploy.prototxt"
SSD_WEIGHTS = MODEL_DIR / "face_detection_ssd.caffemodel"


class FaceDetector:
    def __init__(self, confidence_threshold=0.60):
        if not SSD_CONFIG.exists():
            raise FileNotFoundError(
                f"SSD configuration not found: {SSD_CONFIG}"
            )

        if not SSD_WEIGHTS.exists():
            raise FileNotFoundError(
                f"SSD weights not found: {SSD_WEIGHTS}"
            )

        self.confidence_threshold = confidence_threshold

        self.net = cv2.dnn.readNetFromCaffe(
            str(SSD_CONFIG),
            str(SSD_WEIGHTS),
        )

    def detect_faces(self, image):
        """
        Return detected faces as dictionaries containing
        bounding boxes and confidence scores.
        """
        if image is None or image.size == 0:
            return []

        height, width = image.shape[:2]

        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=False,
            crop=False,
        )

        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []

        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])

            if confidence < self.confidence_threshold:
                continue

            x1 = int(detections[0, 0, i, 3] * width)
            y1 = int(detections[0, 0, i, 4] * height)
            x2 = int(detections[0, 0, i, 5] * width)
            y2 = int(detections[0, 0, i, 6] * height)

            # Keep coordinates inside the image.
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            faces.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": confidence,
            })

        return faces

    @staticmethod
    def draw_faces(image, faces):
        """Draw boxes on a copy, preserving the original image."""
        preview = image.copy()

        for face in faces:
            x1, y1, x2, y2 = face["bbox"]
            confidence = face["confidence"]

            cv2.rectangle(
                preview,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                preview,
                f"Face {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        return preview
