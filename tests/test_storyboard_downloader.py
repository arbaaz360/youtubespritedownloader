from __future__ import annotations

from PIL import Image
import pytest

from storyboard_downloader import (
    StoryboardError,
    expected_frame_count,
    format_timestamp,
    normalize_youtube_url,
    sanitize_filename,
    select_best_storyboard,
    split_sprite_sheet,
    storyboard_interval_seconds,
)


def test_normalize_youtube_url_accepts_common_and_markdown_links() -> None:
    ordinary = "https://www.youtube.com/watch?v=WQm6ZJ921y8"
    assert normalize_youtube_url(ordinary) == ordinary
    assert normalize_youtube_url(f"[{ordinary}]({ordinary})") == ordinary
    assert normalize_youtube_url("https://youtu.be/WQm6ZJ921y8") == (
        "https://youtu.be/WQm6ZJ921y8"
    )


@pytest.mark.parametrize(
    "value",
    ["", "WQm6ZJ921y8", "https://example.com/watch?v=WQm6ZJ921y8"],
)
def test_normalize_youtube_url_rejects_invalid_values(value: str) -> None:
    with pytest.raises(StoryboardError):
        normalize_youtube_url(value)


def test_sanitize_filename_is_cross_platform() -> None:
    assert sanitize_filename('A <bad>: "name"?') == "A _bad__ _name__"
    assert sanitize_filename("CON") == "_CON"
    assert sanitize_filename(" . ") == "YouTube video"


def test_select_best_storyboard_prefers_largest_tile() -> None:
    formats = [
        {
            "format_id": "sb1",
            "format_note": "storyboard",
            "width": 80,
            "height": 45,
            "fps": 1,
            "fragments": [{"url": "small"}],
        },
        {
            "format_id": "sb0",
            "format_note": "storyboard",
            "width": 160,
            "height": 90,
            "fps": 0.5,
            "fragments": [{"url": "large"}],
        },
    ]
    assert select_best_storyboard(formats)["format_id"] == "sb0"


def test_expected_frame_count_caps_last_partial_sheet() -> None:
    storyboard = {
        "rows": 2,
        "columns": 2,
        "fps": 0.5,
        "fragments": [{}, {}],
    }
    assert expected_frame_count(storyboard, 10) == 5


@pytest.mark.parametrize(
    ("fps", "expected"),
    [
        (0.1014014839, 10.0),
        (0.2020348837, 5.0),
        (0.5121951220, 2.0),
        (1.0952380952, 1.0),
        (7.1428571429, 0.14),
    ],
)
def test_storyboard_interval_uses_youtube_discrete_cadence(
    fps: float, expected: float
) -> None:
    assert storyboard_interval_seconds({"fps": fps}) == pytest.approx(expected)


def test_split_sprite_sheet_is_row_major_and_respects_limit() -> None:
    sheet = Image.new("RGB", (20, 20))
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for index, color in enumerate(colors):
        row, column = divmod(index, 2)
        tile = Image.new("RGB", (10, 10), color)
        sheet.paste(tile, (column * 10, row * 10))

    tiles = split_sprite_sheet(
        sheet, tile_width=10, tile_height=10, rows=2, columns=2, limit=3
    )
    assert [tile.getpixel((5, 5)) for tile in tiles] == colors[:3]


def test_format_timestamp_is_windows_safe() -> None:
    assert format_timestamp(3661.234) == "01-01-01.234"
