"""postprocess(hot_pixels=) の判定。小さな合成 DNG (Bayer と X-Trans) を CPU で現像する。"""
import struct

import numpy as np
import pytest

import libraw_enhanced as lre

H, W, BLACK, WHITE = 96, 96, 1024, 16383
SPIKE = 12000  # 天井でない欠陥 (V10L が触らない)
BAYER = [[0, 1], [1, 2]]
XTRANS = [[1, 1, 0, 1, 1, 2], [1, 1, 2, 1, 1, 0], [2, 0, 1, 0, 2, 1],
          [1, 1, 2, 1, 1, 0], [1, 1, 0, 1, 1, 2], [0, 2, 1, 2, 0, 1]]


def write_dng(path, mosaic, pattern, extra_tags=()):
    """非圧縮 16bit の CFA DNG。"""
    n = len(pattern)
    h, w = mosaic.shape
    identity = [(1, 1), (0, 1), (0, 1), (0, 1), (1, 1), (0, 1), (0, 1), (0, 1), (1, 1)]
    tags = [(254, 4, [0]), (256, 4, [w]), (257, 4, [h]), (258, 3, [16]), (259, 3, [1]), (262, 3, [32803]),
            (271, 2, b"Synth\0"), (272, 2, b"Synth\0"), (273, 4, [0]), (274, 3, [1]), (277, 3, [1]), (278, 4, [h]),
            (279, 4, [w * h * 2]), (284, 3, [1]), (33421, 3, [n, n]), (33422, 1, sum(pattern, [])),
            (50706, 1, [1, 4, 0, 0]), (50708, 2, b"Synth\0"), (50714, 3, [BLACK]), (50717, 3, [WHITE]),
            (50721, 10, identity), (50728, 5, [(1, 1)] * 3), (50778, 3, [21])]
    tags = sorted(tags + list(extra_tags))
    fmt = {1: "B", 3: "H", 4: "I", 5: "II", 10: "ii"}
    entries = [(t, k, len(v), v if k == 2 else b"".join(
        struct.pack("<" + fmt[k], *(x if isinstance(x, tuple) else (x,))) for x in v)) for t, k, v in tags]
    offset = 8 + 2 + 12 * len(tags) + 4
    strip = offset + sum((len(r) + 1) // 2 * 2 for *_, r in entries if len(r) > 4)
    body, extra = b"", b""
    for tag, kind, count, data in entries:
        if tag == 273:
            data = struct.pack("<I", strip)
        if len(data) > 4:
            value = struct.pack("<I", offset + len(extra))
            extra += data + b"\0" * (len(data) & 1)
        else:
            value = data.ljust(4, b"\0")
        body += struct.pack("<HHI", tag, kind, count) + value
    path.write_bytes(b"II*\0" + struct.pack("<IH", 8, len(tags)) + body + struct.pack("<I", 0) + extra
                     + mosaic.astype("<u2").tobytes())


def develop(path, hot_pixels=None):
    with lre.imread(str(path)) as raw:
        image = raw.postprocess(demosaic_algorithm=lre.DemosaicAlgorithm.AMaZE, output_bps=32,
                                output_color=lre.ColorSpace.Raw, gamma=(1.0, 1.0), highlight_mode=3,
                                use_gpu_acceleration=False, hot_pixels=hot_pixels)
        return np.array(image), raw.signal_metadata, raw.unrepaired_patches


@pytest.mark.parametrize("pattern", [BAYER, XTRANS], ids=["bayer", "xtrans"])
def test_only_listed_pixels_that_stand_out_are_repaired(tmp_path, pattern):
    rng = np.random.default_rng(0)
    mosaic = rng.integers(BLACK + 990, BLACK + 1010, (H, W))
    lonely, lit, dim, unlisted = (24, 24), (48, 50), (72, 24), (24, 72)  # lit はどちらの配列でも R
    mosaic[lonely] = SPIKE
    mosaic[unlisted] = WHITE
    mosaic[lit[0] - 1:lit[0] + 2, lit[1] - 1:lit[1] + 2] = WHITE  # 隣も明るい = 本物の光
    mosaic[dim] = BLACK  # 暗い欠陥は直さない
    path = tmp_path / "synth.dng"
    write_dng(path, mosaic, pattern)

    plain, plain_meta, none = develop(path)
    assert none is None
    for empty in ([], np.empty((0, 2), np.int32)):
        image, meta, _ = develop(path, empty)
        assert np.array_equal(image, plain) and meta == plain_meta

    fixed, meta, patches = develop(path, [lonely, lit, dim, (-5, 3), (H, 0)])
    hot = meta.pop("hot_pixels")
    assert (hot["requested"], hot["in_frame"], hot["skipped_adjacent"]) == (5, 3, 1)
    (row, col, old, new), = hot["repaired"]
    assert (row, col, old) == (*lonely, SPIKE) and BLACK + 990 <= new <= BLACK + 1010
    assert meta == plain_meta  # 正規化は直す前のまま
    # 切り出しは、直していない現像の同じ場所と同じ値 (欠陥の周り ±12)
    (y0, x0), = patches["origins"]
    assert patches["pixels"] == [list(lonely)]
    near = tuple(slice(v - 12, v + 13) for v in lonely)
    np.testing.assert_allclose(patches["rgb"][0][near[0].start - y0:near[0].stop - y0,
                                                 near[1].start - x0:near[1].stop - x0], plain[near], atol=1e-3)
    assert fixed[lonely].max() < 0.5 * plain[lonely].max()
    far = np.ones((H, W), bool)  # 天井の画素の周りは復元の判定が変わるので外す
    for row, col in (lonely, lit, unlisted):
        far[row - 16:row + 17, col - 16:col + 17] = False
    np.testing.assert_allclose(fixed[far], plain[far], atol=1e-3)
    with lre.imread(str(path)) as raw:
        assert raw.raw_image.reshape(H, W)[lonely] == SPIKE  # RAW は書き換えない


@pytest.mark.parametrize("pattern", [BAYER, XTRANS], ids=["bayer", "xtrans"])
def test_unrepaired_patches_cover_defects_at_borders_and_next_to_each_other(tmp_path, pattern):
    h, w = 130, 142  # (大きさ - 96) が 6 の倍数でない
    mosaic = np.random.default_rng(0).integers(BLACK + 990, BLACK + 1010, (h, w))
    sites = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1),  # Bayer では R, G, G2, B
             (0, 70), (h - 2, 71), (65, 0), (66, w - 1), (100, 100), (105, 103)]  # 最後の 2 つは切り出しが重なる
    for site in sites:
        mosaic[site] = SPIKE
    path = tmp_path / "synth.dng"
    write_dng(path, mosaic, pattern)

    plain = develop(path)[0]
    _, meta, patches = develop(path, sites)
    assert sorted((r, c) for r, c, _, _ in meta["hot_pixels"]["repaired"]) == sorted(sites)
    assert sorted(map(tuple, patches["pixels"])) == sorted(sites)
    for patch, (y0, x0), (y, x) in zip(patches["rgb"], patches["origins"], patches["pixels"]):
        top, left, bottom, right = max(y - 12, 0), max(x - 12, 0), min(y + 13, h), min(x + 13, w)
        assert y0 <= top and x0 <= left and bottom <= y0 + 49 and right <= x0 + 49
        np.testing.assert_allclose(patch[top - y0:bottom - y0, left - x0:right - x0],
                                   plain[top:bottom, left:right], atol=1e-3, err_msg=str((y, x)))
