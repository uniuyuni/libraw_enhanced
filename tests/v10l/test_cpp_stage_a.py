"""段 A（C++：ラベル、plateau、s_k、site_sat、near-clip）と Python 参照のビット一致（設計 12 節）。小さな合成データ。
near-clip の λ・band だけは Python が numpy の lstsq（polyfit）、C++ が 2×2 正規方程式なので 1e-12 の相対差まで（sat・n は完全一致）。"""
import numpy as np
import pytest

core = pytest.importorskip('libraw_enhanced._core')
if not hasattr(core, 'v10l_plateau_visible'):
    pytest.skip('libraw_enhanced._core に v10l_* が無い（install-libraw-enhanced を実行）', allow_module_level=True)

from v10l.plateau import clip_map_visible, sat_levels as py_sat_levels
from v10l.ref import near_clip_sat, site_sat

BAYER_RGGB = 0x94949494            # LibRaw の filters（RGGB 相当）
XTRANS = np.array([[1, 1, 0, 1, 1, 2], [1, 1, 2, 1, 1, 0], [2, 0, 1, 0, 2, 1],
                   [1, 1, 2, 1, 1, 0], [1, 1, 0, 1, 1, 2], [0, 2, 1, 2, 0, 1]], np.int8)


def labels(kind, H, W, row0=0, col0=0):
    if kind == 'bayer':
        return core.v10l_build_label(BAYER_RGGB, None, H, W, row0, col0)
    return core.v10l_build_label(0, XTRANS, H, W, row0, col0)


def py_label_bayer(H, W, row0, col0):
    f = BAYER_RGGB
    fc = lambda r, c: (f >> ((((r << 1) & 14) | (c & 1)) << 1)) & 3
    return np.array([[{0: 0, 1: 1, 2: 2, 3: 1}[fc(y + row0, x + col0)] for x in range(W)] for y in range(H)], np.uint8)


def test_labels():
    for r0, c0 in [(0, 0), (1, 1), (3, 5)]:
        assert np.array_equal(labels('bayer', 13, 17, r0, c0), py_label_bayer(13, 17, r0, c0))
        want = np.array([[XTRANS[(y + r0) % 6, (x + c0) % 6] for x in range(17)] for y in range(13)], np.uint8)
        assert np.array_equal(labels('xtrans', 13, 17, r0, c0), want)
    assert core.v10l_build_label(0x94949494, None, 2, 2)[0, 0] == 0
    # 色でない値（LibRaw の 6＝フィルタ無し等）は 255
    odd = np.array([[1, 1, 1, 1, 1, 6]] * 6, np.int8)
    assert (core.v10l_build_label(0, odd, 6, 6)[:, 5] == 255).all()


def make_raw(kind, H, W, seed, black=512, white=16383):
    rng = np.random.default_rng(seed)
    lab = labels(kind, H, W)
    raw = rng.integers(black, white - 400, (H, W))
    sat = np.zeros((H, W), bool)
    sat[:, W - 1] = True                                  # 右縁の 1 列
    sat[0:3, 0:60] = True                                 # 左上の縁
    sat[130:200, 20:90] = True                            # 区画をまたぐ塊
    sat[H - 6:H, W - 20:W] = True                         # 端の半端な区画の中の塊
    raw[sat] = white
    # 山のすぐ下の台地（2 つ目の山）と散在する近い値
    p = rng.random((H, W)) < 0.01
    raw[p & ~sat] = white - 3
    raw[(rng.random((H, W)) < 0.002) & ~sat] = white + 7    # 上限超え
    return raw, lab


@pytest.mark.parametrize('kind', ['bayer', 'xtrans'])
@pytest.mark.parametrize('shape', [(300, 270), (128, 128), (129, 257), (50, 40)])
@pytest.mark.parametrize('dtype', [np.int32, np.uint16])
def test_plateau_matches_python(kind, shape, dtype):
    H, W = shape
    raw, lab = make_raw(kind, H, W, seed=H * 1000 + W)
    clipped_c, peaks_c = core.v10l_plateau_visible(raw.astype(dtype), lab, 512, 16383)
    clipped_p, _, peaks_p = clip_map_visible(raw, lab, 512, 16383)
    assert clipped_p.any()
    assert np.array_equal(clipped_c.astype(bool), clipped_p)
    for c in range(3):
        assert list(peaks_c[c]) == [int(v) for v in peaks_p[c]]


def test_plateau_label_none_and_edge_independence():
    raw, lab = make_raw('bayer', 300, 270, 5)
    lab[::7, ::5] = 255                                    # 色でないサイトは無視される
    c, _ = core.v10l_plateau_visible(raw, lab, 512, 16383)
    cp, _, _ = clip_map_visible(raw, lab, 512, 16383)
    assert np.array_equal(c.astype(bool), cp) and not c[lab == 255].any()
    # 縁の画素を変えても内側の clipped は変わらない（設計 5.1）
    raw2 = raw.copy(); raw2[0, :] = 600; raw2[:, -1] = 600
    c2, _ = core.v10l_plateau_visible(raw2, lab, 512, 16383)
    assert np.array_equal(c[1:, :-1], c2[1:, :-1])


@pytest.mark.parametrize('kind', ['bayer', 'xtrans'])
def test_sat_levels_matches_python(kind):
    rng = np.random.default_rng(7)
    H, W = 61, 53
    lab = labels(kind, H, W)
    m = rng.uniform(0.2, 2.0, (H, W)).astype(np.float32)
    clipped = rng.random((H, W)) < 0.3
    clipped[lab == 2] = False                               # B は clipped 無し＝なし
    clipped[(lab == 0)] = False; clipped[np.nonzero(lab == 0)[0][:4], np.nonzero(lab == 0)[1][:4]] = True   # 偶数個（4）
    nG = int(((lab == 1) & clipped).sum())
    if nG % 2 == 0:
        clipped[np.nonzero((lab == 1) & ~clipped)[0][0], np.nonzero((lab == 1) & ~clipped)[1][0]] = True   # 奇数個にする
    for c in (clipped, clipped & (lab != 1)):
        got = core.v10l_sat_levels(m, lab, c.astype(np.uint8)); want = py_sat_levels(m, lab, c)
        assert np.array_equal(got, want, equal_nan=True)
    assert np.isnan(got[2])


def make_sat_image(kind, seed):
    rng = np.random.default_rng(seed)
    H, W = 90, 100
    lab = labels(kind, H, W)
    m = rng.uniform(0.2, 0.96, (H, W)).astype(np.float32)
    s = np.array([1.1, 0.97, 1.3])
    top = 1 - 2e-5
    for k in range(3):                                      # 各色に丘と頂を作る（B は頂なし）
        idx = np.argwhere(lab == k)
        if k == 2: continue
        sel = idx[rng.permutation(len(idx))[:250]]
        j = rng.integers(0, 3, len(sel)); d = 0.002 * (j + rng.uniform(0.01, 0.99, len(sel)))
        m[sel[:, 0], sel[:, 1]] = ((top - d) * s[k]).astype(np.float32)
        m[sel[:20, 0], sel[:20, 1]] = np.float32(s[k])
    s[2] = np.nan
    return m, lab, s


@pytest.mark.parametrize('kind', ['bayer', 'xtrans'])
@pytest.mark.parametrize('seed', [1, 2, 3])
def test_site_sat_matches_python(kind, seed):
    m, lab, s = make_sat_image(kind, seed)
    s32 = s.astype(np.float32).astype(np.float64)
    sat_c, tau_c = core.v10l_site_sat(m, lab, s32)
    sat_p, tau_p = site_sat(m, lab, s32)
    assert sat_p.any()
    assert np.array_equal(sat_c.astype(bool), sat_p) and np.array_equal(tau_c, tau_p, equal_nan=True)
    assert np.isnan(tau_c[2])


def ring_image(kind, seed, lam_true=0.004):
    """飽和の塊の外側 1 周に τ の下の指数の裾を作る（G）。R にも別の裾を。"""
    rng = np.random.default_rng(seed)
    H = W = 120
    lab = labels(kind, H, W)
    s = np.array([1.2, 1.0, np.nan]); tau = np.array([0.993, 0.994, np.nan])
    m = np.full((H, W), 0.5, np.float32)
    sat0 = np.zeros((H, W), bool); sat0[30:90, 30:90] = True
    for k, lam in ((0, lam_true * 0.7), (1, lam_true)):
        a = sat0 & (lab == k); m[a] = np.float32(s[k])
        ring = np.zeros_like(sat0); ring[29:91, 29:91] = True; ring &= ~sat0
        ys, xs = np.nonzero(ring & (lab == k)); d = np.clip(rng.exponential(lam, len(ys)), 1e-4, 0.0299)
        m[ys, xs] = ((tau[k] - d) * s[k]).astype(np.float32)
    m[sat0 & (lab == 2)] = np.float32(1.0)
    return m, lab, s, tau, sat0


@pytest.mark.parametrize('kind', ['bayer', 'xtrans'])
@pytest.mark.parametrize('seed', [1, 2, 3, 4])
def test_near_clip_matches_python(kind, seed):
    m, lab, s, tau, sat0 = ring_image(kind, seed)
    s32 = s.astype(np.float32).astype(np.float64)
    sat_c, info_c = core.v10l_near_clip(m, lab, s32, sat0.astype(np.uint8), tau, 3.0)
    sat_p, info_p = near_clip_sat(m, lab, s32, sat0, tau, 3.0)
    assert np.array_equal(sat_c.astype(bool), sat_p) and sat_p.sum() > sat0.sum()
    assert info_c[2] is None and info_p[2] is None
    for c in (0, 1):
        assert info_c[c]['n'] == info_p[c]['n'] > 0
        assert info_c[c]['lam'] == pytest.approx(info_p[c]['lam'], rel=1e-12)
        assert info_c[c]['band'] == pytest.approx(info_p[c]['band'], rel=1e-12)


def test_near_clip_no_excess_and_float32_range_edge():
    m = np.full((60, 60), 0.5, np.float32); sat0 = np.zeros((60, 60), bool); sat0[20:40, 20:40] = True; m[sat0] = 1.0
    lab = np.ones((60, 60), np.uint8); s = np.array([np.nan, 1.0, np.nan]); tau = np.array([np.nan, 0.994, np.nan])
    # d がちょうど f32(0.03) の画素（比較は f32、設計 A.5 と Python 参照）
    m[19, 25] = np.float32(np.float32(0.994) - np.float32(0.03))
    sat_c, info_c = core.v10l_near_clip(m, lab, s, sat0.astype(np.uint8), tau, 3.0)
    sat_p, info_p = near_clip_sat(m, lab, s, sat0, tau, 3.0)
    assert np.array_equal(sat_c.astype(bool), sat_p) and info_c[1] == info_p[1] == dict(lam=0.0, band=0.994, n=0)
