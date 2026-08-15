"""Rebuild an existing batch's timestamp indexes without touching its images."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from batch_storyboard_downloader import (
    _write_combined_frame_index,
    _write_traceability_file,
)
from storyboard_downloader import storyboard_interval_seconds


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: rebuild_traceability.py BATCH_DIRECTORY")

    batch_directory = Path(sys.argv[1]).expanduser().resolve()
    rebuilt = 0
    for metadata_path in sorted(batch_directory.glob("*/video_metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        old_interval = float(metadata.get("interval_seconds") or 0)
        interval = storyboard_interval_seconds(
            {"fps": (1.0 / old_interval) if old_interval else 0}
        )
        sheet_paths = sorted(metadata_path.parent.glob("sheet_*.*"))
        frame_count = int(metadata.get("thumbnail_count") or 0)
        indexed = _write_traceability_file(
            video_directory=metadata_path.parent,
            sheet_paths=sheet_paths,
            video_id=str(metadata.get("video_id") or ""),
            title=str(metadata.get("title") or ""),
            source_url=str(metadata.get("source_url") or ""),
            tile_width=int(metadata.get("tile_width") or 0),
            tile_height=int(metadata.get("tile_height") or 0),
            rows=int(metadata.get("rows") or 0),
            columns=int(metadata.get("columns") or 0),
            frame_count=frame_count,
            interval_seconds=interval,
        )
        metadata["traceability_version"] = 3
        metadata["thumbnail_count"] = indexed
        metadata["interval_seconds"] = interval
        metadata["timestamp_basis"] = (
            "zero-based frame index multiplied by YouTube storyboard interval"
        )
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        rebuilt += 1

    _write_combined_frame_index(batch_directory)
    print(f"Rebuilt {rebuilt} video indexes in {batch_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
