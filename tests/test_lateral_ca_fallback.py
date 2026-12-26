"""倍率色収差の推定の退避 (当てはめの残りが 0.5px を超えた時に、半径の項+平行移動だけを掛ける) のテスト。

合成の CFA DNG を作る。R・B に「半径に比例する色収差」と「128px のブロックごとに独立なずれ」を入れると、
後者が当てはめの残りになる。"""
import struct

import numpy as np
import pytest

lre = pytest.importorskip("libraw_enhanced")

W, H, CELL = 2816, 2048, 128
BLACK, WHITE = 512, 16383
NEUTRAL = (0.5, 1.0, 0.6)
CA_EDGE_PX = 1.5   # 隅での色収差


def _write_dng(path, cfa):
    """最小の CFA DNG (RGGB, 16bit, 非圧縮)。"""
    cm = [3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570]
    data = cfa.astype("<u2").tobytes()
    name = b"Synth CA\0"
    u16, u32 = lambda v: struct.pack("<H", v), lambda v: struct.pack("<I", v)
    tags = [(254, 4, 1, u32(0)), (256, 4, 1, u32(cfa.shape[1])), (257, 4, 1, u32(cfa.shape[0])),
            (258, 3, 1, u16(16)), (259, 3, 1, u16(1)), (262, 3, 1, u16(32803)), (271, 2, 6, b"Synth\0"),
            (272, 2, len(name), name), (273, 4, 1, None), (277, 3, 1, u16(1)), (278, 4, 1, u32(cfa.shape[0])),
            (279, 4, 1, u32(len(data))), (284, 3, 1, u16(1)), (33421, 3, 2, struct.pack("<HH", 2, 2)),
            (33422, 1, 4, bytes([0, 1, 1, 2])), (50706, 1, 4, bytes([1, 4, 0, 0])), (50708, 2, len(name), name),
            (50714, 3, 1, u16(BLACK)), (50717, 4, 1, u32(WHITE)),
            (50721, 10, 9, b"".join(struct.pack("<ii", int(round(v * 10000)), 10000) for v in cm)),
            (50728, 5, 3, b"".join(struct.pack("<II", int(v * 10000), 10000) for v in NEUTRAL)),
            (50778, 3, 1, u16(21))]
    extra_off = 8 + 2 + 12 * len(tags) + 4
    extra = b""
    entries = []
    for tag, typ, cnt, val in tags:
        if val is not None and len(val) > 4:
            entries.append((tag, typ, cnt, u32(extra_off + len(extra))))
            extra += val + (b"\0" if len(val) % 2 else b"")
        else:
            entries.append((tag, typ, cnt, None if val is None else val.ljust(4, b"\0")))
    data_off = extra_off + len(extra)
    buf = b"II" + struct.pack("<HI", 42, 8) + u16(len(tags))
    for tag, typ, cnt, val in entries:
        buf += struct.pack("<HHI", tag, typ, cnt) + (u32(data_off) if val is None else val)
    path.write_bytes(buf + u32(0) + extra + data)


def _sample(img, x, y):
    """双一次の参照 (端は折り返さず端の値)。"""
    x, y = np.clip(x, 0, W - 1.001), np.clip(y, 0, H - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = x - x0, y - y0
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def _scene():
    """全面に縁のある灰色の絵 (低周波の乱数を急な階調にする)。"""
    rng = np.random.default_rng(1)
    step = 12
    coarse = rng.random((H // step + 2, W // step + 2)).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x0, y0 = (xx / step).astype(np.int32), (yy / step).astype(np.int32)
    fx, fy = xx / step - x0, yy / step - y0
    v = ((coarse[y0, x0] * (1 - fx) + coarse[y0, x0 + 1] * fx) * (1 - fy)
         + (coarse[y0 + 1, x0] * (1 - fx) + coarse[y0 + 1, x0 + 1] * fx) * fy)
    return 0.1 + 0.6 * np.clip((v - 0.5) * 4 + 0.5, 0, 1)


def _make(path, block_sigma, textured=None):
    g = _scene()
    if textured is not None:          # 縁のある範囲を中央だけにする
        yy, xx = np.mgrid[0:H, 0:W]
        g = np.where(np.hypot(xx - W / 2, yy - H / 2) < textured * np.hypot(W / 2, H / 2), g, 0.3).astype(np.float32)
    g[:8, :8] = 1.0   # 画像の最大値が階調の平らな所になると、そこが飽和の扱いになる
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = CA_EDGE_PX / np.hypot(W / 2, H / 2)
    rng = np.random.default_rng(2)
    cam = np.empty((H, W, 3), np.float32)
    cam[..., 1] = g
    for ch, sign in ((0, 1.0), (2, -1.0)):
        off = rng.normal(0, block_sigma, (H // CELL, W // CELL, 2)).astype(np.float32)
        off = off.repeat(CELL, 0).repeat(CELL, 1)
        cam[..., ch] = _sample(g, xx - sign * a * (xx - W / 2) - off[..., 0],
                               yy - sign * a * (yy - H / 2) - off[..., 1])
    cam *= np.array(NEUTRAL, np.float32)
    cfa = cam[..., 1].copy()
    cfa[0::2, 0::2] = cam[0::2, 0::2, 0]
    cfa[1::2, 1::2] = cam[1::2, 1::2, 2]
    _write_dng(path, np.clip(np.round(cfa * (WHITE - BLACK) + BLACK), 0, WHITE).astype(np.uint16))
    return path


def _decode(path, lca):
    with lre.imread(str(path)) as raw:
        img = raw.postprocess(use_camera_wb=True, output_color=lre.ColorSpace.Raw, output_bps=32,
                              gamma=(1.0, 1.0), highlight_mode=0, lateral_ca_correction=lca)
        return np.array(img), raw.lateral_ca_field


def test_poor_fit_with_broad_evidence_applies_radial_part_only(tmp_path):
    path = _make(tmp_path / "noisy.dng", 0.40)
    off, _ = _decode(path, False)
    on, f = _decode(path, True)
    assert f["status"] == "ok", f["reason"]
    assert 0.5 < f["robust_residual"] <= 0.65
    assert "radial + translation only" in f["reason"]
    assert not f["grid_r"].any() and not f["grid_b"].any()
    # 半径の項は入れた色収差 (R は +、B は -) を拾う
    assert sum(f["coef_r"]) == pytest.approx(CA_EDGE_PX, abs=0.3)
    assert sum(f["coef_b"]) == pytest.approx(-CA_EDGE_PX, abs=0.3)
    assert not np.array_equal(off, on)


@pytest.mark.parametrize("sigma, textured, why", [
    (0.9, None, "residual above fallback limit"),
    (0.40, 0.65, "for fallback"),     # 縁が中央だけ: 縁の数か半径の範囲が足りない
])
def test_poor_fit_with_weak_evidence_changes_nothing(tmp_path, sigma, textured, why):
    path = _make(tmp_path / "weak.dng", sigma, textured)
    off, _ = _decode(path, False)
    on, f = _decode(path, True)
    assert f["status"] == "failed"
    assert why in f["reason"], f["reason"]
    assert np.array_equal(off, on)
