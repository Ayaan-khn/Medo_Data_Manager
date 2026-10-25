# Medo Manager

Medo Manager is a local-first Windows photo index, face-review, tagging, search, and slideshow app. It reads source photos in place. It does not rename, move, or edit them during scanning. A managed copy or export is only created after you choose that action.

## Build on Windows

Install 64-bit Python 3.11 or later supported by the pinned dependencies, then run this from the project folder:

```powershell
python build.py
```

The build script creates `.build-venv`, installs `requirements.txt`, runs the core checks and a headless model/database smoke check, then packages the desktop app into `dist\Medo Manager\Medo Manager.exe`. Keep the adjacent `_internal` folder with the executable. This is a portable **onedir** app folder rather than a single-file executable. Rebuilds replace the prior app folder only when it contains Medo's build marker; unmarked folders are left alone.

Windows requires the Microsoft Edge WebView2 Runtime for the embedded desktop window. If it is missing, install the Evergreen WebView2 Runtime from Microsoft's official [WebView2 page](https://developer.microsoft.com/microsoft-edge/webview2/).

To launch the source app after dependencies are installed:

```powershell
.build-venv\Scripts\python.exe desktop_app.py
```

To scan from a terminal without opening the desktop window:

```powershell
.build-venv\Scripts\python.exe medo_scan.py --folder "D:\Photos"
```

Add `--data-root "E:\Medo Library"` to choose a different managed-data location, or `--json` for a machine-readable final result.

## First launch and data

- Medo starts with `C:\Medo Manager` as its managed-data folder. If Windows denies write access, it falls back to `%LOCALAPPDATA%\Medo Manager\Library`; you can choose another folder in Settings.
- Select a source folder and scan it. Supported still-image types are JPG/JPEG, PNG, BMP, WebP, TIF, and TIFF. Common video files are indexed separately; this version does not extract video frames or recognize video faces.
- A local SQLite database stores paths and scan metadata. Local thumbnails and face embeddings are saved under the managed-data folder. The app does not upload library content.
- The legacy `data/person_registry.json`, if present when running the source app, is imported once into SQLite. A byte-verified copy is kept in the managed folder; the JSON source is left in place.
- A packaged app has an explicit **Import an older face registry** action in Settings for migrating a registry without bundling private profile data.
- Face groups begin as pending. Confirm a name, mark a group unknown, or skip it. A match score can suggest a saved person, but a human must confirm it. Similarity thresholds control automatic grouping and do not guarantee correct identities.
- Tags and events, favorites, search, manual face-group corrections, and saved photo slideshows are stored locally.
- The 100 GiB managed-data limit covers generated managed files such as thumbnails and organized copies. Scanning does not duplicate originals. Copy previews check free space and the quota before making hash-verified copies. Exports go only to a folder you selected.
- To change the managed folder, choose an empty separate folder. Medo copies the database and managed files, validates the copied database, then uses the new location; the old folder is kept.

## Face models

The app uses OpenCV YuNet detections and SFace embeddings. Bundled model names and SHA-256 values, plus attribution and license references, are recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Face recognition can miss faces or group different people together; review is required before a group becomes named.

## Validation

The build command runs `unittest` coverage for database migrations, face-grouping ambiguity, review state changes, incremental scanning, source-file hash preservation, search and tags, slideshows, quota checks, and managed copies. Its smoke check loads both models and opens a temporary database. A visual/manual review with the Windows WebView2 Runtime is still required on each target Windows environment.

## Known limits in this implementation

- Face review is group-level with per-detection unassign, split, and reassign controls. It does not provide a dedicated face-box drawing editor.
- Video indexing is metadata-only; no video thumbnails or frame-level face analysis are generated.
- User exports and organized files are copies; Medo does not delete originals or provide source-file deletion tools.
- Recognition is local but not an identity guarantee. No demographic, emotion, or relationship inference is performed.
- The bundled application depends on the Windows WebView2 Runtime and is currently packaged as an onedir folder.

See the PDF implementation brief supplied with the task for the full requested product scope.
