
from pathlib import Path
from datetime import datetime
import csv

# Common photo and video formats
MEDIA_EXTENSIONS = {
    # Images
    ".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp",
    ".gif", ".bmp", ".tif", ".tiff", ".avif",
    # Videos
    ".mp4", ".mov", ".avi", ".mkv", ".wmv", ".3gp",
    ".m4v", ".webm", ".mts", ".m2ts"
}


def scan_media(folder_path):
    root = Path(folder_path).expanduser()

    if not root.exists() or not root.is_dir():
        print("Error: That folder does not exist.")
        return

    report_path = Path(__file__).resolve().parent / "media_scan_report.csv"
    media_count = 0
    total_bytes = 0

    print("\nScanning files. This may take a while...\n")

    with report_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "File Name",
            "Full Path",
            "File Type",
            "Size (MB)",
            "Modified Date",
            "Suggested Date Group"
        ])

        for file_path in root.rglob("*"):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in MEDIA_EXTENSIONS:
                continue

            try:
                file_info = file_path.stat()
                modified = datetime.fromtimestamp(file_info.st_mtime)
                size_mb = file_info.st_size / (1024 * 1024)

                writer.writerow([
                    file_path.name,
                    str(file_path),
                    file_path.suffix.lower(),
                    round(size_mb, 2),
                    modified.strftime("%Y-%m-%d %H:%M:%S"),
                    modified.strftime("%Y-%m")
                ])

                media_count += 1
                total_bytes += file_info.st_size

                if media_count % 500 == 0:
                    print(f"Scanned {media_count:,} media files...")

            except (PermissionError, OSError) as error:
                print(f"Skipped: {file_path} ({error})")

    print("\nScan complete.")
    print(f"Media files found: {media_count:,}")
    print(f"Total media size: {total_bytes / (1024**3):.2f} GB")
    print(f"Report saved to: {report_path}")
    print("\nNo files were moved, renamed, or deleted.")


if __name__ == "__main__":
    folder = input(
        "Enter the full path of your photos/videos folder: "
    ).strip().strip('"')

    scan_media(folder)

    #hi g ege g

