"""太陽を明るくする処理（core/sun_glow.cpp）。CPU のみ。"""
import sys
from pathlib import Path

import numpy as np
import pytest

import libraw_enhanced as lre

core = pytest.importorskip('libraw_enhanced._core')
ROOT = Path(__file__).resolve().parents[2]
PROTOTYPE = ROOT / 'tools/highlight_recovery/prototypes/sun-glow-20261229'
GREEN = [0., 1., 0.]          # カメラ RGB の G をそのまま明るさに使う
H, W = 640, 900
CY, CX = 300, 420


def scene(ratio, radius=60, falloff=90.):
    """3 色とも飽和した円と、そこから滑らかに暗くなる空。ratio は光の R/G・B/G。"""
    y, x = np.mgrid[:H, :W]
    d = np.hypot(y - CY, x - CX)
    light = .15 + 1.1 / min(ratio) * np.exp(-np.maximum(d - radius, 0) / falloff)
    full = (light[..., None] * np.array([ratio[0], 1., ratio[1]])).astype(np.float32)
    before = np.minimum(full, 1.)
    label = np.where((y + x) % 2, 1, np.where(y % 2, 2, 0)).astype(np.uint8)   # Bayer
    sat0 = np.take_along_axis(full, label[..., None].astype(int), 2)[..., 0] >= 1.
    recovered = np.where((full >= 1.).any(-1, keepdims=True), np.minimum(full, 1.2), full).astype(np.float32)
    return before, recovered, label, sat0.astype(np.uint8)


def run(s, focal=0., margin=0):
    out = s[1].copy()
    return out, core.sun_glow_apply(s[0], out, s[2], s[3], GREEN, focal, margin=margin)


WARM, NEUTRAL = (1.6, .4), (1., 1.)


def test_warm_sun_is_lifted_smoothly_and_only_inside_the_reported_box():
    s = scene(WARM)
    out, r = run(s, margin=5)
    assert [d['white'] for d in r['lifted']] == [False]
    assert np.isfinite(out).all()
    gain = out[CY, CX, 1] / s[0][CY, CX, 1]
    assert 6 < gain < 40                                   # 局所色で直した高さの 8 倍まで
    assert out[CY, CX].min() > .8 * out[CY, CX].max()       # 中心はほぼ白（暖色のグレアの分だけ色が残る）
    radius = int(r['lifted'][0]['r_in'])
    assert np.diff(out[CY, CX:CX + radius, 1]).max() < 1e-2   # 芯の中は外へ単調に暗くなる
    y0, x0, h, w = r['undo_box']
    outside = np.ones((H, W), bool)
    outside[y0:y0 + h, x0:x0 + w] = False
    np.testing.assert_array_equal(out[outside], s[1][outside])


def test_neutral_core_needs_a_focal_length_to_be_a_white_sun():
    s = scene(NEUTRAL)
    out, r = run(s)
    assert r['lifted'] == [] and r['white_reason'] == 'no_focal_length'
    np.testing.assert_array_equal(out, s[1])
    out, r = run(s, focal=150.)
    assert r['white_reason'] == 'lifted' and r['lifted'][0]['white']
    assert out[CY, CX, 1] > 5 * s[1][CY, CX, 1]


def test_tiny_core_is_unchanged():
    tiny = scene(WARM, radius=1, falloff=1.)
    out, r = run(tiny, focal=150.)
    assert r['white_reason'] == 'no_core'
    np.testing.assert_array_equal(out, tiny[1])


@pytest.mark.parametrize('ratio, focal', [(WARM, 0.), (NEUTRAL, 150.)])
def test_matches_the_python_reference(ratio, focal):
    pytest.importorskip('cv2')
    ndi = pytest.importorskip('scipy.ndimage')
    sys.path.insert(0, str(PROTOTYPE))
    try:
        import sun_exif
        import sun_glow
    finally:
        sys.path.remove(str(PROTOTYPE))
    s = scene(ratio)
    clip = tuple(ndi.distance_transform_edt(~((s[3] > 0) & (s[2] == k))) <= 1.5 for k in range(3))
    to_srgb = np.array([[1., 0, 0], GREEN, [0, 0, 1.]])
    ref, info, _ = sun_glow.apply(s[0], s[1], clip, to_srgb, sun_exif.SunExif(focal35_mm=focal or None))
    out, r = run(s, focal=focal)
    assert len(info) == len(r['lifted']) == 1
    np.testing.assert_allclose(out, ref, rtol=2e-4, atol=2e-4)


@pytest.mark.slow
@pytest.mark.parametrize('name', ['_DSF3426'])
def test_pre_sun_glow_restores_the_plain_image(name):
    """既定で光り、pre_sun_glow を貼り戻すと sun_glow=False と同じ画像になる。"""
    sys.path.insert(0, str(ROOT / 'tools/highlight_recovery'))
    from _paths import raw as raw_path
    path = Path(raw_path(name))
    if not path.exists():
        pytest.skip(f'{name} がありません')
    kw = dict(highlight_mode=3, output_bps=32, use_camera_wb=True, gamma=(1., 1.), output_color=lre.ColorSpace.Raw,
              lateral_ca_correction=True, use_gpu_acceleration=False)
    with lre.imread(str(path)) as raw:
        plain = np.array(raw.postprocess(**kw, sun_glow=False))
        assert raw.pre_sun_glow is None
        lit = np.array(raw.postprocess(**kw))
        patch = raw.pre_sun_glow
    assert lit[..., 1].max() > 4 * plain[..., 1].max()
    (y, x), rgb = patch['origin'], patch['rgb']
    lit[y:y + rgb.shape[0], x:x + rgb.shape[1]] = rgb
    diff = np.abs(lit - plain).max(-1)
    assert diff.max() < .01                                # 外周は、色ずれの補正が長方形の外を読めない分だけ違う
    inner = diff[y + 8:y + rgb.shape[0] - 8, x + 8:x + rgb.shape[1] - 8]
    assert inner.max() < 5e-4                              # 内側は座標計算の丸めだけ（float で約 5e-4 画素 × 明るさの傾き）
