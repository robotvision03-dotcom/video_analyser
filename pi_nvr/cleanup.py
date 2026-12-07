#!/usr/bin/env python3

import os
import sys
import time
import shutil
from pathlib import Path

RECORDINGS = Path("/mnt/nvr/recordings")
START_THRESHOLD = 85
STOP_THRESHOLD = 75
MIN_FILE_AGE = 30 * 60  # 30 minutes

DRY_RUN = "--dry-run" in sys.argv

def usage_percent(path):
    usage = shutil.disk_usage(path)
    return usage, usage.used * 100 / usage.total

def main():
    if not os.path.ismount("/mnt/nvr"):
        print("ERROR: /mnt/nvr is not mounted. Nothing deleted.")
        return

    if not RECORDINGS.is_dir():
        print("ERROR: recordings directory not found.")
        return

    usage, percent = usage_percent("/mnt/nvr")
    print(f"USB usage: {percent:.1f}%")
    print(f"Free space: {usage.free / (1024**3):.2f} GB")

    if percent < START_THRESHOLD:
        print(f"Below {START_THRESHOLD}% threshold. No cleanup needed.")
        return

    now = time.time()

    files = [
        p for p in RECORDINGS.glob("*.mkv")
        if p.is_file()
        and now - p.stat().st_mtime >= MIN_FILE_AGE
    ]

    files.sort(key=lambda p: p.stat().st_mtime)

    if not files:
        print("No eligible old recordings found.")
        return

    # Always protect the newest recording.
    newest = max(
        (p for p in RECORDINGS.glob("*.mkv") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        default=None
    )

    for file in files:
        usage, percent = usage_percent("/mnt/nvr")

        if percent <= STOP_THRESHOLD:
            break

        if file == newest:
            continue

        size_mb = file.stat().st_size / (1024**2)

        if DRY_RUN:
            print(f"DRY RUN: would delete {file.name} ({size_mb:.1f} MB)")
        else:
            try:
                file.unlink()
                print(f"Deleted: {file.name} ({size_mb:.1f} MB)")
            except OSError as e:
                print(f"Could not delete {file.name}: {e}")

    usage, percent = usage_percent("/mnt/nvr")
    print(f"Final USB usage: {percent:.1f}%")
    print(f"Free space: {usage.free / (1024**3):.2f} GB")

if __name__ == "__main__":
    main()
