from __future__ import annotations

import csv

import pytest

import channel_exporter
from channel_exporter import (
    ChannelExportError,
    channel_tab_urls,
    export_channel_links,
    normalize_channel_url,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            "https://www.youtube.com/@OpenAI/videos",
            "https://www.youtube.com/@OpenAI",
        ),
        (
            "https://youtube.com/channel/UC1234567890/shorts",
            "https://www.youtube.com/channel/UC1234567890",
        ),
        (
            "https://m.youtube.com/user/Example/streams?view=2",
            "https://www.youtube.com/user/Example",
        ),
    ],
)
def test_normalize_channel_url(value: str, expected: str) -> None:
    assert normalize_channel_url(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "https://example.com/@OpenAI",
        "https://www.youtube.com/watch?v=WQm6ZJ921y8",
        "https://youtu.be/WQm6ZJ921y8",
    ],
)
def test_normalize_channel_url_rejects_non_channels(value: str) -> None:
    with pytest.raises(ChannelExportError):
        normalize_channel_url(value)


def test_channel_tab_urls_can_include_all_content_types() -> None:
    assert channel_tab_urls("https://www.youtube.com/@OpenAI") == [
        ("video", "https://www.youtube.com/@OpenAI/videos"),
        ("short", "https://www.youtube.com/@OpenAI/shorts"),
        ("stream", "https://www.youtube.com/@OpenAI/streams"),
    ]


def test_export_channel_links_deduplicates_and_writes_txt_and_csv(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    responses = {
        "videos": {
            "title": "Example - Videos",
            "channel_id": "UCexample",
            "entries": [
                {"id": "abcdefghijk", "title": "First", "duration": 10},
                {"id": "lmnopqrstuv", "title": "Second", "duration": 20},
            ],
        },
        "shorts": {
            "title": "Example - Shorts",
            "channel_id": "UCexample",
            "entries": [
                {"id": "abcdefghijk", "title": "First duplicate"},
                {"id": "wxyzABCDEF1", "title": "Short"},
            ],
        },
        "streams": {
            "title": "Example - Streams",
            "channel_id": "UCexample",
            "entries": [{"id": "234567890ab", "title": "Live"}],
        },
    }

    class FakeYoutubeDL:
        def __init__(self, _options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, url, download=False):
            assert download is False
            return responses[url.rsplit("/", 1)[-1]]

    monkeypatch.setattr(channel_exporter, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(channel_exporter, "_find_deno_runtime", lambda: None)

    result = export_channel_links("https://www.youtube.com/@Example", tmp_path)

    assert result.link_count == 4
    assert result.counts_by_type == {"video": 2, "short": 1, "stream": 1}
    assert result.text_file.read_text().splitlines() == [
        "https://www.youtube.com/watch?v=abcdefghijk",
        "https://www.youtube.com/watch?v=lmnopqrstuv",
        "https://www.youtube.com/watch?v=wxyzABCDEF1",
        "https://www.youtube.com/watch?v=234567890ab",
    ]
    with result.csv_file.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[-1]["content_type"] == "stream"
