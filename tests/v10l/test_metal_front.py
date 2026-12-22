"""V10L 段 1 の前半（own_place・share・variance）の Metal 版が CPU 版とビット一致すること。
v10l_stage1 を use_metal=False / True で走らせ、idx・idx2・φ・ℓ・δ・x・x'・共有の面（Ssat・Slab・Pf）がすべて同じビットであること。
Bayer（周期 2）・X-Trans 風（周期 6）の label、小さい面・端・細い帯、飽和の密度の違い、s が 1 色だけ有限・全部有限、m に 0 と負が混ざる場合。
Metal が無い環境（Metal 版が使われない）では skip。"""
import numpy as np
import pytest

lre = pytest.importorskip('libraw_enhanced')
core = lre._core
if not hasattr(core, 'v10l_metal_front_stats'):
    pytest.skip('libraw_enhanced._core に v10l_metal_front_stats が無い（install-libraw-enhanced を実行）', allow_module_level=True)


def _label(H, W, kind):
    if kind == 'bayer':
        t = np.array([[0, 1], [1, 2]], np.uint8)
        return np.tile(t, (H // 2 + 1, W // 2 + 1))[:H, :W].copy()
    t = np.random.default_rng(5).integers(0, 3, (6, 6)).astype(np.uint8)
    t[0, 1] = (t[0, 0] + 1) % 3
    return np.tile(t, (H // 6 + 1, W // 6 + 1))[:H, :W].copy()


def _scene(H, W, kind, density, seed, s=(0.95, 1.0, 0.8), neg=False):
    rng = np.random.default_rng(seed)
    label = _label(H, W, kind)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gain = np.zeros((H, W), np.float32)
    nblob = max(1, int(density * 40))
    for _ in range(nblob):
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        r = rng.uniform(2, max(3, min(H, W) / 4)); g = rng.uniform(1, 5)
        gain += g * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
    rgb = (0.1 + 0.4 * rng.random((H, W, 3), dtype=np.float32)) * (1 + gain[..., None])
    s = np.array(s, np.float64)
    sf = np.where(np.isfinite(s), s, 1e9).astype(np.float32)
    m = np.take_along_axis(rgb, label[..., None].astype(np.int64), 2)[..., 0]
    m = np.minimum(m, sf[label]).astype(np.float32)
    if neg:
        m[rng.random((H, W)) < 0.02] = 0
        m[rng.random((H, W)) < 0.01] = -0.01
    sat = ((m >= sf[label] * np.float32(0.999)) & np.isfinite(s)[label]).astype(np.uint8)
    bn = (np.minimum(rgb, sf[None, None, :]) * np.float32(0.97) + np.float32(0.001)).astype(np.float32)
    return m, label, s, sat, bn


def _both(args):
    c = core.v10l_stage1(*args, False)
    core.v10l_metal_front_stats(True)
    g = core.v10l_stage1(*args, True)
    calls = core.v10l_metal_front_stats(True)[2]
    return c, g, calls


def _same(c, g):
    assert c['no_sat'] == g['no_sat']
    if c['no_sat']:
        return
    for k in ('idx', 'idx2', 'phi', 'l', 'delta', 'x', 'xp', 'ssat', 'slab', 'pf'):
        a, b = np.ascontiguousarray(c[k]), np.ascontiguousarray(g[k])
        assert a.shape == b.shape, k
        u = np.uint64 if a.dtype == np.float64 else (np.uint32 if a.dtype == np.float32 else a.dtype)
        assert np.array_equal(a.view(u), b.view(u)), f'{k}: n_diff={int((a.view(u) != b.view(u)).sum())}'


@pytest.mark.parametrize('kind,shape', [('bayer', (64, 96)), ('bayer', (130, 203)), ('bayer', (301, 499)), ('xtrans', (72, 108)), ('xtrans', (133, 251)),
                                        ('bayer', (33, 9)), ('bayer', (9, 33)), ('bayer', (7, 5)), ('xtrans', (200, 13)), ('bayer', (5, 700)), ('bayer', (700, 5))])
@pytest.mark.parametrize('density', [0.1, 0.5, 1.0])
def test_front_bit_identical(kind, shape, density):
    H, W = shape
    m, label, s, sat, bn = _scene(H, W, kind, density, H * 1000 + W)
    if sat.sum() == 0:
        pytest.skip('no saturation')
    c, g, calls = _both((m, label, s, sat, bn))
    if calls == (0, 0, 0):
        pytest.skip('Metal is not available')
    assert calls == (1, 1, 1)
    _same(c, g)


@pytest.mark.parametrize('s', [(np.nan, 1.0, np.nan), (0.9, np.nan, 0.8), (0.95, 1.0, 0.8)])
def test_front_has_levels_and_negative_m(s):
    m, label, s, sat, bn = _scene(97, 131, 'bayer', 0.6, 3, s=s, neg=True)
    if sat.sum() == 0:
        pytest.skip('no saturation')
    c, g, calls = _both((m, label, s, sat, bn))
    if calls == (0, 0, 0):
        pytest.skip('Metal is not available')
    _same(c, g)
