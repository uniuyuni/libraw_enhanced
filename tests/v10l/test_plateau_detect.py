"""張り付き値の検出の修正（設計 10 節 (a)(c)(b)）。小さい合成モザイク（Bayer・X-Trans）。C++ と Python 参照の一致も見る。CPU のみ。"""
import numpy as np
import pytest

core = pytest.importorskip('libraw_enhanced._core')
if not hasattr(core, 'v10l_plateau_visible'):
    pytest.skip('libraw_enhanced._core に v10l_* が無い（install-libraw-enhanced を実行）', allow_module_level=True)

from test_cpp_stage_a import labels
from v10l.plateau import clip_map_visible

BLACK, WHITE = 512, 16383
H = W = 300
KINDS = ['bayer', 'xtrans']


def put(raw, lab, c, n, value, rng):
    """色 c のまだ背景のサイトから n 個を選んで value にする。"""
    idx = np.flatnonzero((lab == c).ravel() & (raw.ravel() == 2000))
    raw.ravel()[rng.choice(idx, n, replace=False)] = value


def scene(kind):
    return np.full((H, W), 2000, np.int32), labels(kind, H, W), np.random.default_rng(3)


def run(raw, lab):
    """C++ と Python 参照を流して一致を確かめ、(clipped, {色: 山}, C++ の記録) を返す。"""
    clipped, peaks, diag = core.v10l_plateau_visible(raw, lab, BLACK, WHITE, with_diag=True)
    humps = {}
    cp, _, pp = clip_map_visible(raw, lab, BLACK, WHITE, diag=humps)
    for c in range(3):
        assert diag[c]['hump'] == humps.get(c)
    assert np.array_equal(clipped.astype(bool), cp)
    for c in range(3):
        assert list(peaks[c]) == [int(v) for v in pp[c]]
    return clipped.astype(bool), {c: list(peaks[c]) for c in range(3)}, diag


# ---- (a) 天井ちょうどの少数サイト ----
@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('n', [1, 16])
def test_ceiling_confirmed_by_other_colour(kind, n):
    raw, lab, rng = scene(kind)
    put(raw, lab, 1, 100, 16382, rng)
    put(raw, lab, 0, n, 16382, rng)
    put(raw, lab, 0, 40, 16151, rng)
    clipped, peaks, diag = run(raw, lab)
    assert 16382 in peaks[0] and diag[0]['a_added'] == (16382, n)
    assert clipped[(lab == 0) & (raw == 16382)].all()


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('n,added', [(6, False), (7, True)])
def test_ceiling_alone_needs_seven(kind, n, added):
    raw, lab, rng = scene(kind)
    put(raw, lab, 2, n, 16377, rng)
    clipped, peaks, _ = run(raw, lab)
    assert (16377 in peaks[2]) is added and clipped.any() == added


@pytest.mark.parametrize('kind', KINDS)
def test_smooth_colour_below_other_ceiling_is_left(kind):
    raw, lab, rng = scene(kind)
    put(raw, lab, 1, 200, 16383, rng)
    for v in range(16150, 16301):
        put(raw, lab, 0, 3, v, rng)
    _, peaks, diag = run(raw, lab)
    assert peaks[0] == [] and diag[0]['a_added'] is None


# ---- (c) 幅のある盛り上がり ----
def fill(raw, lab, c, values, rng):
    """色 c の背景サイトに values を撒く。"""
    idx = np.flatnonzero((lab == c).ravel() & (raw.ravel() == 2000))
    raw.ravel()[rng.choice(idx, len(values), replace=False)] = values


def normal(rng, mean, sigma, n):
    return np.rint(rng.normal(mean, sigma, n)).astype(np.int32)


def hump_scene(kind, centres, sigma=4.0, n=2500):
    """色ごとに centres[c] を中心とする幅のある盛り上がり（None は無し）と、なめらかな背景。"""
    raw, lab, rng = scene(kind)
    for c in range(3):
        fill(raw, lab, c, rng.integers(15000, WHITE + 1, 1500), rng)
        if centres[c] is not None:
            fill(raw, lab, c, normal(rng, centres[c], sigma, n), rng)
    return raw, lab


@pytest.mark.parametrize('kind', KINDS)
def test_sharp_peaks_only_do_not_fire(kind):
    raw, lab, rng = scene(kind)
    for c in range(3):
        put(raw, lab, c, 3000, 16243, rng)
    clipped, _, diag = run(raw, lab)
    assert all(diag[c]['hump'] is None for c in range(3))
    assert np.array_equal(clipped, raw == 16243)        # 山の値の画素だけ（走査の前と同じ）


@pytest.mark.parametrize('kind', KINDS)
def test_wide_hump_is_taken_from_its_lower_edge(kind):
    raw, lab = hump_scene(kind, [16250, 16255, 16245])
    clipped, _, diag = run(raw, lab)
    for c, centre in enumerate([16250, 16255, 16245]):
        h = diag[c]['hump']
        assert h['adopted'] and centre - 14 <= h['T'] <= centre - 4
        assert clipped[(lab == c) & (raw >= h['T'])].all() and not clipped[(lab == c) & (raw < h['T'] - 40)].any()


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('shape', ['gradient', 'uniform', 'comb8'])
def test_scene_shapes_do_not_fire(kind, shape):
    raw, lab, rng = scene(kind)
    for c in range(3):
        n = 9000
        if shape == 'gradient':       # 白の手前で終わる勾配に σ=d の雑音
            v = normal(rng, rng.uniform(15900, 16200, n), 35, n)
        elif shape == 'uniform':      # 一様な明るい面（1 点＋σ=d）
            v = normal(rng, 16200, 35, n)
        else:                         # 8 段おきの値しか出ない盛り上がり
            v = normal(rng, 16250, 12, n) // 8 * 8
        fill(raw, lab, c, np.minimum(v, WHITE), rng)
    _, _, diag = run(raw, lab)
    assert all(diag[c]['hump'] is None for c in range(3))
