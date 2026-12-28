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
    cp, _, pp = clip_map_visible(raw, lab, BLACK, WHITE)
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
