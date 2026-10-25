"""Safe command-line entry point for Medo's read-only source scanner."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from data.database import Database
from services.scan_service import ScanService


def main() -> int:
    parser = argparse.ArgumentParser(description="Index local photos without changing the source files.")
    parser.add_argument("--folder", required=True, help="Source photo folder to scan")
    parser.add_argument("--data-root", default=r"C:\Medo Manager", help="Managed Medo library folder")
    parser.add_argument("--json", action="store_true", help="Print one JSON result after completion")
    args = parser.parse_args()

    try:
        root = Path(args.data_root).expanduser().resolve()
        database = Database(root)
        service = ScanService(database)
        job = service.start_scan(args.folder)
        job_id = job["job_id"]
        while job["status"] == "running":
            if not args.json:
                print(f"\r{job['percent']:3d}% · {job['processed']}/{job['total']} · {job.get('current_file', '')[:70]:70}", end="", flush=True)
            time.sleep(0.2)
            job = service.get_status(job_id)
        if not args.json:
            print()
        result = {key: value for key, value in job.items() if key != "cancel"}
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"Scan {job['status']}: {job.get('scanned_photos', 0)} photos, "
                  f"{job.get('face_detections', 0)} faces, {job.get('unreadable', 0)} unreadable.")
            print(f"Managed library: {root}")
            if job.get("errors"):
                print(f"Files with errors: {len(job['errors'])} (details in the scan history).")
        return 0 if job["status"] == "complete" else 1
    except Exception as error:
        if args.json:
            print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False))
        else:
            parser.exit(2, f"Medo scan failed: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
