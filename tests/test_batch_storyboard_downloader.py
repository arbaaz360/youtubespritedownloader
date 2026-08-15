from __future__ import annotations

import csv
import json
import threading
import time
from io import BytesIO

from PIL import Image
import pytest

import batch_storyboard_downloader as batch
from batch_storyboard_downloader import (
    BatchStoryboardError,
    download_sprite_sheets_from_list,
    load_video_links,
)


def _jpeg_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (640, 180), (25, 50, 75)).save(output, "JPEG")
    return output.getvalue()


def test_load_video_links_from_txt_deduplicates_by_video_id(tmp_path) -> None:
    path = tmp_path / "video_links.txt"
    path.write_text(
        "\n".join(
            [
                "https://www.youtube.com/watch?v=abcdefghijk",
                "https://youtu.be/abcdefghijk",
                "https://www.youtube.com/watch?v=lmnopqrstuv",
            ]
        )
    )
    assert load_video_links(path) == [
        "https://www.youtube.com/watch?v=abcdefghijk",
        "https://www.youtube.com/watch?v=lmnopqrstuv",
    ]


def test_load_video_links_from_csv_uses_url_column(tmp_path) -> None:
    path = tmp_path / "video_links.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["title", "url"])
        writer.writeheader()
        writer.writerow(
            {"title": "Example", "url": "https://www.youtube.com/watch?v=abcdefghijk"}
        )
    assert load_video_links(path) == ["https://www.youtube.com/watch?v=abcdefghijk"]


def test_load_video_links_rejects_csv_without_url_column(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("title,id\nExample,abcdefghijk\n")
    with pytest.raises(BatchStoryboardError, match='column named "url"'):
        load_video_links(path)


def test_batch_download_writes_sheets_manifest_and_resumes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    link_directory = tmp_path / "Example Channel"
    link_directory.mkdir()
    link_file = link_directory / "video_links.txt"
    link_file.write_text(
        "https://www.youtube.com/watch?v=abcdefghijk\n"
        "https://www.youtube.com/watch?v=lmnopqrstuv\n"
    )
    extract_calls: list[str] = []

    class FakeYoutubeDL:
        def __init__(self, _options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, url, download=False):
            assert download is False
            video_id = url.split("v=", 1)[1]
            extract_calls.append(video_id)
            return {
                "id": video_id,
                "title": f"Video {video_id}",
                "duration": 20,
                "formats": [
                    {
                        "format_id": "sb0",
                        "format_note": "storyboard",
                        "width": 320,
                        "height": 180,
                        "fps": 0.1,
                        "rows": 1,
                        "columns": 2,
                        "fragments": [{"url": f"https://images.invalid/{video_id}.jpg"}],
                    }
                ],
            }

    monkeypatch.setattr(batch, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(batch, "_find_deno_runtime", lambda: None)
    monkeypatch.setattr(batch, "_download_bytes", lambda _url, _headers: _jpeg_bytes())

    output_root = tmp_path / "output"
    first = download_sprite_sheets_from_list(link_file, output_root, max_workers=1)

    assert first.downloaded_count == 2
    assert first.skipped_count == 0
    assert first.failed_count == 0
    assert first.total_sheet_count == 2
    assert len(list(first.output_directory.glob("*/sheet_0001.jpg"))) == 2
    assert not list(first.output_directory.glob("*/indexed_sheet_*.jpg"))
    assert len(list(csv.DictReader(first.manifest_file.open(encoding="utf-8-sig")))) == 2
    assert extract_calls == ["abcdefghijk", "lmnopqrstuv"]

    indexes = sorted(first.output_directory.glob("*/frame_index.csv"))
    assert len(indexes) == 2
    rows = list(csv.DictReader(indexes[0].open(encoding="utf-8-sig")))
    assert len(rows) == 2
    assert rows[0]["video_id"] == "abcdefghijk"
    assert rows[0]["timestamp"] == "00:00:00.000"
    assert rows[0]["timestamp_seconds"] == "0.000000000"
    assert rows[0]["row"] == "1"
    assert rows[0]["column"] == "1"
    assert rows[1]["timestamp"] == "00:00:10.000"
    assert rows[1]["timestamp_seconds"] == "10.000000000"
    assert rows[1]["column"] == "2"
    assert rows[1]["youtube_timestamp_url"].endswith("&t=10s")

    combined_rows = list(
        csv.DictReader(first.combined_frame_index_file.open(encoding="utf-8-sig"))
    )
    assert len(combined_rows) == 4
    assert {row["source_url"] for row in combined_rows} == {
        "https://www.youtube.com/watch?v=abcdefghijk",
        "https://www.youtube.com/watch?v=lmnopqrstuv",
    }

    second = download_sprite_sheets_from_list(
        link_file, output_root, resume=True, max_workers=1
    )

    assert second.downloaded_count == 0
    assert second.skipped_count == 2
    assert second.failed_count == 0
    assert extract_calls == ["abcdefghijk", "lmnopqrstuv"]

    # Migrating a version-1 batch removes only the app-generated watermarked
    # companion and rebuilds the CSV; the untouched original remains.
    obsolete = indexes[0].parent / "indexed_sheet_0001.jpg"
    obsolete.write_bytes(_jpeg_bytes())
    metadata_path = indexes[0].parent / "video_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["traceability_version"] = 2
    metadata_path.write_text(json.dumps(metadata))

    migrated = download_sprite_sheets_from_list(
        link_file, output_root, resume=True, max_workers=1
    )
    assert migrated.downloaded_count == 1
    assert migrated.skipped_count == 1
    assert not obsolete.exists()
    assert (indexes[0].parent / "sheet_0001.jpg").exists()


def test_frame_timestamp_preserves_fractional_storyboard_interval() -> None:
    seconds, label, whole_seconds = batch._frame_timestamp(1, 9.99590168)

    assert seconds == "9.995901680"
    assert label == "00:00:09.996"
    assert whole_seconds == 9


def test_batch_processes_multiple_videos_in_parallel(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    video_ids = [f"video{i:06d}" for i in range(4)]
    link_file = tmp_path / "video_links.txt"
    link_file.write_text(
        "".join(f"https://www.youtube.com/watch?v={video_id}\n" for video_id in video_ids)
    )
    state_lock = threading.Lock()
    active = 0
    maximum_active = 0

    class FakeYoutubeDL:
        def __init__(self, _options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, url, download=False):
            nonlocal active, maximum_active
            assert download is False
            video_id = url.split("v=", 1)[1]
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.05)
            with state_lock:
                active -= 1
            return {
                "id": video_id,
                "title": video_id,
                "duration": 10,
                "formats": [
                    {
                        "format_id": "sb0",
                        "format_note": "storyboard",
                        "width": 320,
                        "height": 180,
                        "fps": 0.1,
                        "rows": 1,
                        "columns": 1,
                        "fragments": [{"url": f"https://images.invalid/{video_id}.jpg"}],
                    }
                ],
            }

    monkeypatch.setattr(batch, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(batch, "_find_deno_runtime", lambda: None)
    monkeypatch.setattr(batch, "_download_bytes", lambda _url, _headers: _jpeg_bytes())

    result = download_sprite_sheets_from_list(
        link_file, tmp_path / "output", max_workers=4
    )

    assert result.downloaded_count == 4
    assert maximum_active >= 2
    manifest = list(csv.DictReader(result.manifest_file.open(encoding="utf-8-sig")))
    assert [row["index"] for row in manifest] == ["1", "2", "3", "4"]


@pytest.mark.parametrize("workers", [0, 9, 2.5, True])
def test_batch_rejects_invalid_parallel_worker_count(
    workers: object, tmp_path
) -> None:
    link_file = tmp_path / "video_links.txt"
    link_file.write_text("https://www.youtube.com/watch?v=abcdefghijk\n")
    with pytest.raises(BatchStoryboardError, match="workers"):
        download_sprite_sheets_from_list(
            link_file, tmp_path / "output", max_workers=workers  # type: ignore[arg-type]
        )


def test_batch_continues_after_video_without_storyboard(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    link_file = tmp_path / "video_links.txt"
    link_file.write_text("https://www.youtube.com/watch?v=abcdefghijk\n")

    class FakeYoutubeDL:
        def __init__(self, _options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, download=False):
            return {"id": "abcdefghijk", "title": "No storyboard", "formats": []}

    monkeypatch.setattr(batch, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(batch, "_find_deno_runtime", lambda: None)

    result = download_sprite_sheets_from_list(link_file, tmp_path / "output")

    assert result.downloaded_count == 0
    assert result.failed_count == 1
    assert "abcdefghijk" in result.failures_file.read_text()
