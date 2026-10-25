
from pathlib import Path

import cv2

from face_detectors import FaceDetector
from face_recognition import FaceRecognizer
from face_recognition.face_matcher import FaceMatcher
from face_recognition.person_registry import PersonRegistry


PHOTO_FOLDER = Path(r"C:\medo_data")
PREVIEW_FOLDER = PHOTO_FOLDER / "medo_previews"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff",
}

SIMILARITY_THRESHOLD = 0.45


def main():
    if not PHOTO_FOLDER.is_dir():
        raise FileNotFoundError(
            f"Photo folder not found: {PHOTO_FOLDER}"
        )

    PREVIEW_FOLDER.mkdir(parents=True, exist_ok=True)

    print("Loading models...")
    detector = FaceDetector(confidence_threshold=0.60)
    recognizer = FaceRecognizer()
    registry = PersonRegistry()

    matcher = FaceMatcher(
        similarity_threshold=SIMILARITY_THRESHOLD,
        saved_profiles=registry.get_embedding_profiles(),
    )

    image_paths = sorted(
        path for path in PHOTO_FOLDER.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    scanned = 0
    unreadable = 0
    total_faces = 0
    embeddings_created = 0

    print(f"\nPhotos found: {len(image_paths)}")

    for image_path in image_paths:
        image = cv2.imread(str(image_path))

        if image is None:
            unreadable += 1
            print(f"Cannot read: {image_path.name}")
            continue

        scanned += 1
        faces = detector.detect_faces(image)

        if not faces:
            print(f"No faces detected: {image_path.name}")
            continue

        total_faces += len(faces)
        preview = detector.draw_faces(image, faces)

        preview_path = PREVIEW_FOLDER / (
            f"{image_path.stem}_preview{image_path.suffix}"
        )

        if not cv2.imwrite(str(preview_path), preview):
            print(f"Could not save preview: {preview_path.name}")

        for face_index, face in enumerate(faces, start=1):
            embedding = recognizer.extract_embedding(
                image, face["bbox"]
            )

            if embedding is None:
                print(
                    f"Feature extraction failed: "
                    f"{image_path.name}, face {face_index}"
                )
                continue

            embeddings_created += 1

            person_id = matcher.add_face(
                image_name=image_path.name,
                face_index=face_index,
                embedding=embedding,
            )

            print(
                f"{image_path.name}, face {face_index} "
                f"-> person {person_id[:8]}"
            )

    # Name newly discovered groups and save their face profiles.
    for person in matcher.get_summary():
        person_id = person["person_id"]
        name = registry.get_name(person_id)

        if name:
            matcher.name_person(person_id, name)
            continue

        print(
            f"\nNew or unmatched group {person_id[:8]}"
        )
        print(
            f"Appears in {person['photo_count']} photo(s), "
            f"with {person['face_detections']} detection(s)."
        )

        for photo_name in person["photos"]:
            print(f"  - {photo_name}")

        name = input(
            "Enter the person's name "
            "(press Enter to skip): "
        ).strip()

        if not name:
            print("Skipped naming this group.")
            continue

        registry.people[person_id] = {
            "name": name,
            "embeddings": [],
        }

        registry.people[person_id] = {
            "name": name,
            "embeddings": [],
        }

        for embedding in person.get("embeddings", []):
            registry.add_embedding(person_id, embedding)

        registry.save()
        matcher.name_person(person_id, name)

        # Ensure the profile exists even if no embeddings were saved.
    print("\n========== MEDO SCAN SUMMARY ==========")
    print(f"Photos found:          {len(image_paths)}")
    print(f"Photos scanned:        {scanned}")
    print(f"Unreadable photos:     {unreadable}")
    print(f"Face detections:       {total_faces}")
    print(f"Embeddings created:    {embeddings_created}")

    print("\n========== PERSON FREQUENCY ==========")

    for person in matcher.get_summary():
        display_name = person["name"] or "Unknown Person"

        print(
            f"\n{display_name}: "
            f"{person['photo_count']} photo(s), "
            f"{person['face_detections']} detection(s)"
        )

        for photo_name in person["photos"]:
            print(f"  - {photo_name}")

    print(f"\nPreviews: {PREVIEW_FOLDER}")
    print("Original photos were not modified.")


if __name__ == "__main__":
    main()
