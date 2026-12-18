"""設計 10 節「山の見落とし」の数え方（missed_plateau_counts）。小さい合成 Bayer（RGGB）モザイクだけを使う。CPU のみ。"""
import numpy as np
import pytest

C = pytest.importorskip('libraw_enhanced._core')
RGGB = 0x94949494
NAN = float('nan')
H = W = 40
BLACK, WHITE = 0.0, 1000.0
THR = WHITE - 0.05 * (WHITE - BLACK)  # 950
LABEL = np.asarray(C.v10l_build_label(RGGB, None, H, W))
R_SITES = [(y, x) for y in (4, 10, 16, 22) for x in (4, 10, 16, 22, 28)]  # 互いに 6 以上離れた R サイト 20 個（偶数, 偶数）


def counts(raw, clipped, s=(NAN, 1.0, 1.0)):
    return list(C.v10l_missed_plateau_counts(raw, LABEL, clipped, BLACK, WHITE, np.asarray(s, np.float64)))


def scene(n, value=1000, with_clipped=True):
    """R の山が無い（s_R なし）。R サイト n 個を value にし、右隣の G を clipped にする。"""
    raw = np.full((H, W), 100, np.uint16)
    clipped = np.zeros((H, W), np.uint8)
    for y, x in R_SITES[:n]:
        assert LABEL[y, x] == 0 and LABEL[y, x + 1] == 1
        raw[y, x] = value
        if with_clipped: clipped[y, x + 1] = 1
    return raw, clipped


def test_threshold_count_20_vs_19():
    assert counts(*scene(20)) == [20, 0, 0]  # 20 以上で退避（kMinPeak）
    assert counts(*scene(19)) == [19, 0, 0]


def test_isolated_white_sites_are_not_counted():
    assert counts(*scene(20, with_clipped=False)) == [0, 0, 0]


def test_threshold_boundary():
    assert counts(*scene(20, value=int(THR))) == [20, 0, 0]      # ちょうど（>=）
    assert counts(*scene(20, value=int(THR) - 1)) == [0, 0, 0]   # 1 下


def test_channel_with_peak_is_zero():
    assert counts(*scene(20), s=(0.9, 1.0, 1.0)) == [0, 0, 0]


def test_same_colour_clipped_does_not_count():
    raw, clipped = scene(20, with_clipped=False)
    for y, x in R_SITES: clipped[y, x] = 1  # 自分自身（label==k）の clipped は数えない
    assert counts(raw, clipped) == [0, 0, 0]


@pytest.mark.parametrize('seed', [0, 1])
def test_matches_numpy_reference(seed):
    rng = np.random.default_rng(seed)
    raw = rng.integers(900, 1001, (H, W)).astype(np.uint16)
    clipped = (rng.random((H, W)) < 0.04).astype(np.uint8)
    s = (NAN, NAN, 1.0) if seed == 0 else (1.0, NAN, NAN)
    ref = [0, 0, 0]
    pad = np.pad
    for k in range(3):
        if np.isfinite(s[k]): continue
        near = np.zeros((H, W), bool)
        for c in range(3):
            if c == k: continue
            m = pad((clipped.astype(bool) & (LABEL == c)), 2)
            for dy in range(5):
                for dx in range(5):
                    near |= m[dy:dy + H, dx:dx + W]
        ref[k] = int(((LABEL == k) & (raw >= THR) & near).sum())
    got = counts(raw, clipped, s)
    assert got == ref and sum(ref) > 0
