"""libraw_enhanced.hot_pixel_table: 合成 DNG だけで表作りの規則を確かめる。"""
import json

import numpy as np
import pytest
from test_hot_pixels import BAYER, BLACK, H, W, write_dng

from libraw_enhanced import hot_pixel_table as T

ALWAYS, FOUR = [24, 24], [48, 48]  # [行, 列] (余白なしの DNG なので raw_image の枠と同じ)
DAYS = ["2030:01:01", "2030:01:01", "2030:01:01", "2030:01:01", "2030:01:02", "2030:01:02"]


def photo(path, time, spikes, level=1000):
    mosaic = np.random.default_rng(0).integers(BLACK + level - 10, BLACK + level + 10, (H, W))
    for row, col in spikes:
        mosaic[row, col] = 12000
    tags = [(306, 2, f"{time}\0".encode()), (50735, 2, b"SN-1\0")]
    write_dng(path, mosaic, BAYER, tags)
    return path


def positions(table):
    return [[p["row"], p["col"]] for p in table["positions"]]


def test_build_and_update_without_counting_a_photo_twice(tmp_path):
    files = [photo(tmp_path / f"{i}.dng", f"{day} 10:00:0{i}", [ALWAYS] + [FOUR] * (i >= 2))
             for i, day in enumerate(DAYS)]
    seen = []
    first = T.build_tables(files[:5], progress=lambda done, total, path: seen.append((done, total)))
    (table,) = first.tables
    assert seen[-1] == (5, 5) and not first.skipped
    assert (table["model"], table["serial"], table["frames_used"]) == ("Synth", "SN-1", 5)
    assert positions(table) == [ALWAYS] and table["positions"][0]["color"] == "R"  # FOUR は 3 枚だけ
    table = json.loads(json.dumps(table))  # 呼び出し側が保存して読み直す
    # 同じ写真を足しても数は増えず、新しい 1 枚だけ増える (FOUR は 4 枚で足りないまま)
    (again,) = T.build_tables(tmp_path, existing=[table]).tables
    assert again["frames_used"] == 6 and positions(again) == [ALWAYS]
    assert [p["frames"] for p in again["positions"]] == [6]
    # 同じ日だけの 5 枚は載らない
    one_day = [photo(tmp_path / f"d{i}.dng", f"2030:02:01 10:00:0{i}", [ALWAYS]) for i in range(5)]
    assert positions(T.build_tables(one_day).tables[0]) == []


def test_cancel_returns_nothing_and_bad_files_are_skipped(tmp_path):
    broken = tmp_path / "broken.dng"
    broken.write_bytes(b"not a raw")
    result = T.build_tables([broken])
    assert result.tables == [] and result.skipped[0][0] == broken
    with pytest.raises(T.Cancelled):
        T.build_tables([broken], cancel=lambda: True)


def test_dark_frame(tmp_path):
    dark = photo(tmp_path / "dark.dng", "2030:01:01 00:00:00", [ALWAYS], level=5)
    table = T.build_table_from_dark_frame(dark)
    assert positions(table) == [ALWAYS] and table["dark"] == [ALWAYS]
    # 写真の表に足しても、暗い画面の位置は残る
    (merged,) = T.build_tables([photo(tmp_path / "p.dng", "2030:01:03 00:00:00", [])], existing=[table]).tables
    assert positions(merged) == [ALWAYS]
    with pytest.raises(T.NotDarkFrame, match="not a dark frame"):
        T.build_table_from_dark_frame(photo(tmp_path / "bright.dng", "2030:01:01 00:00:01", [ALWAYS]))
