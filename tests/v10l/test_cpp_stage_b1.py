"""段 B1（C++：cv2 同等の基本演算、段 1、post）と Python 参照の一致（設計 12 節）。小さな合成データ、全体で数秒。
- 基本演算：sepE・GaussianBlur・INTER_AREA は cv2 とビット一致、INTER_LINEAR は丁度 2 倍の縮小前の縁だけ最下位ビットの差。
- 段 1・post：相対誤差 ≤1e-5 の画素が 99.99% 以上、集合の境の入れ替わり ≤0.01%、5.15 の不変条件 1〜3 は厳密。
  ℓ・δ は 0 付近を取る対数比の量なので、誤差は |差| ≤ 1e-5·max(|参照|, 1) で測る。"""
import numpy as np
import pytest

core = pytest.importorskip('libraw_enhanced._core')
if not hasattr(core, 'v10l_stage1'):
    pytest.skip('libraw_enhanced._core に v10l_stage1 が無い（install-libraw-enhanced を実行）', allow_module_level=True)

import cv2
from v10l import ref

BAYER = 0x94949494
GE = cv2.getGaussianKernel(7, 1.0).astype(np.float32)


# ---------------------------------------------------------------- 基本演算 vs cv2
def _rand(rng, h, w):
    return (rng.random((h, w)) ** 3 * 5).astype(np.float32)


def test_kernels_match_cv2():
    assert np.array_equal(np.array(core.v10l_op_kernel(7, 1.0), np.float32), GE.ravel())
    assert np.array_equal(np.array(core.v10l_op_kernel(17, 2.0), np.float32), cv2.getGaussianKernel(17, 2.0).astype(np.float32).ravel())


def test_sep_e_and_blur_bit_exact():
    rng = np.random.default_rng(1)
    for h, w in [(64, 80), (37, 53), (1, 9), (9, 1), (1, 1), (2, 3), (18, 1), (1, 17), (5, 40)]:
        a = _rand(rng, h, w)
        assert np.array_equal(core.v10l_op_sep_e(a), cv2.sepFilter2D(a, cv2.CV_32F, GE, GE, borderType=cv2.BORDER_CONSTANT)), (h, w)
        assert np.array_equal(core.v10l_op_blur(a), cv2.GaussianBlur(a, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT)), (h, w)


def test_resize_area_bit_exact():
    rng = np.random.default_rng(2)
    for h, w in [(64, 80), (37, 53), (1, 9), (9, 1), (1, 1), (5, 7), (2, 3), (34, 4), (16, 14), (53, 56), (101, 203), (42, 28)]:
        a = _rand(rng, h, w)
        dh, dw = (h + 1) // 2, (w + 1) // 2
        assert np.array_equal(core.v10l_op_resize_area(a, dh, dw), cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA)), (h, w)


def test_resize_linear_vs_cv2():
    rng = np.random.default_rng(3)
    for h, w in [(37, 53), (1, 9), (9, 1), (1, 1), (5, 7), (2, 3), (11, 40), (41, 22)]:  # どちらかが奇数（丁度 2 倍でない）ならビット一致
        dh, dw = (h + 1) // 2, (w + 1) // 2
        b = _rand(rng, dh, dw)
        if 2 * dh == h and 2 * dw == w: continue
        assert np.array_equal(core.v10l_op_resize_linear(b, h, w), cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)), (h, w)
    # 縦横とも丁度 2 倍：内側はビット一致、縁（最終行・先頭列・SIMD の余り）は最下位ビットの差
    for h, w in [(64, 80), (30, 40), (20, 24)]:
        b = _rand(rng, h // 2, w // 2)
        o = core.v10l_op_resize_linear(b, h, w)
        r = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
        assert np.max(np.abs(o - r) / np.maximum(np.abs(r), 1e-30)) < 3e-7
        assert np.array_equal(o[:-1, 1:min(w, 8 * ((w // 2 - 2) // 4) + 1)], r[:-1, 1:min(w, 8 * ((w // 2 - 2) // 4) + 1)])


def test_histogram_and_np_sum_match_numpy():
    rng = np.random.default_rng(4)
    for n in [0, 1, 5, 700, 70000, 200000]:
        x = (rng.standard_normal(n) * 2).astype(np.float32)
        w = rng.random(n).astype(np.float64)
        hh, ed = core.v10l_op_histogram(x, w, 600)
        rh, re = np.histogram(x, 600, weights=w)
        assert np.array_equal(np.array(ed, np.float32), re.astype(np.float32)) and np.array_equal(np.array(hh), rh), n
    for n in [1, 2, 7, 8, 9, 100, 129, 600, 1000, 4097]:
        a = rng.random(n) * 1e3
        assert core.v10l_op_np_sum(a) == a.sum(), n


# ---------------------------------------------------------------- 合成シーン
def scene(H, W, seed=0, s=(0.95, 1.0, 0.8), nblob=6, fill=None):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.stack([0.3 + 0.5 * np.sin(xx / 17 + seed) ** 2, 0.4 + 0.5 * np.cos(yy / 13) ** 2, 0.25 + 0.4 * np.sin((xx + yy) / 23) ** 2], -1).astype(np.float32)
    gain = np.ones((H, W), np.float32)
    for _ in range(nblob):
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        r = rng.uniform(3, max(4, min(H, W) / 6)); g = rng.uniform(2, 6)
        gain += g * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
    rgb = base * gain[..., None] * np.array([1.0, 1.0, 0.9], np.float32)
    rgb = rgb * (1 + 0.02 * rng.standard_normal(rgb.shape).astype(np.float32))
    if fill is not None: rgb = np.full_like(rgb, fill)
    label = core.v10l_build_label(BAYER, None, H, W)
    sf = np.array(s, np.float32)
    sf_ = np.where(np.isfinite(sf), sf, np.float32(1e9))
    mos = np.take_along_axis(rgb, label[..., None].astype(np.int64), 2)[..., 0]
    m = np.minimum(mos, sf_[label]).astype(np.float32)
    bn = (np.minimum(rgb, sf_[None, None, :]) * np.float32(0.97)).astype(np.float32)
    return m, label, np.array(s, np.float32).astype(np.float64), bn, rgb.astype(np.float32)


def bad_frac(a, b, rel=1e-5, floor=0.0):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    assert a.shape == b.shape
    return np.sum(np.abs(a - b) > rel * np.maximum(np.abs(b), floor)) / max(a.size, 1)


def run_both(m, label, s, bn, rgb, V6s_scale=0.9):
    xp, ctx, dbg = ref.stage1_v10l(m, label, s, bn)
    if ctx is None: return None
    sat = dbg['sat']
    r = core.v10l_stage1(m, label, s, sat.astype(np.uint8), bn)
    V6s = (rgb * np.float32(V6s_scale)).astype(np.float32)
    P, V1, _ = core.v10l_post(V6s, m, label, s, sat.astype(np.uint8), r['idx'], r['idx2'], r['l'], r['delta'], own_floor=False)
    Pref, q = ref.post_p(V6s, m, label, sat, s, ctx, return_q=True); V1ref = ref.post_luma(V6s, Pref, label, sat, own_floor=False, q=q)
    return dict(r=r, dbg=dbg, sat=sat, P=P, V1=V1, Pref=Pref, V1ref=V1ref, V6s=V6s)


def check_all(m, label, s, o, name=''):
    r, dbg, sat = o['r'], o['dbg'], o['sat']
    assert np.array_equal(r['idx'], dbg['idx']) and np.array_equal(r['idx2'], dbg['idx2'])
    assert bad_frac(r['phi'], dbg['phi']) <= 1e-4
    assert bad_frac(r['l'], dbg['l'], floor=1.0) <= 1e-4 and bad_frac(r['delta'], dbg['delta'], floor=1.0) <= 1e-4, name
    for k in ['x', 'xp']: assert bad_frac(r[k], dbg[k]) <= 1e-4, (name, k)
    assert bad_frac(o['P'], o['Pref']) <= 1e-4 and bad_frac(o['V1'], o['V1ref']) <= 1e-4, name
    # 集合の境：pred>Ls（x>m のサイト）の入れ替わり
    flips = np.sum((r['x'] > m) != (dbg['x'] > m))
    assert flips <= 1e-4 * max(len(r['idx']), 1), (name, flips)
    # 5.15 の不変条件 1〜3（C++ の出力で厳密）
    xp = r['xp']
    assert np.array_equal(xp[~sat], m[~sat]), '不変条件 1'
    assert np.isfinite(xp).all() and (xp >= m).all(), '不変条件 2'
    V6s, V1 = o['V6s'], o['V1']
    own = np.take_along_axis(V1, label[..., None].astype(np.int64), 2)[..., 0]
    own6 = np.take_along_axis(V6s, label[..., None].astype(np.int64), 2)[..., 0]
    assert np.array_equal(own[~sat], own6[~sat]), '不変条件 3'
    assert np.isfinite(V1).all() and np.isfinite(o['P']).all()


@pytest.mark.parametrize('H,W,seed', [(64, 80, 1), (61, 77, 2), (96, 128, 3)])
def test_stage1_and_post_match_ref(H, W, seed):
    m, label, s, bn, rgb = scene(H, W, seed)
    o = run_both(m, label, s, bn, rgb)
    assert o is not None and o['sat'].sum() > 100
    check_all(m, label, s, o, (H, W, seed))


# ---------------------------------------------------------------- 端の場合
def test_edge_no_source_C0():
    # 画像のほぼ全体が飽和：源（5×5 に sat が無い）が無く C=0
    m, label, s, bn, rgb = scene(48, 48, 5, fill=3.0)
    m[10, 10] = 0.2  # 実測が 1 つだけ
    o = run_both(m, label, s, bn, rgb)
    assert o is not None
    check_all(m, label, s, o, 'C0')


def test_edge_single_finite_s():
    m, label, s, bn, rgb = scene(64, 64, 6, s=(np.nan, 1.0, np.nan), nblob=4)
    o = run_both(m, label, s, bn, rgb)
    assert o is not None and o['sat'].sum() > 20
    check_all(m, label, s, o, 'single s')


@pytest.mark.parametrize('H,W', [(7, 5), (3, 3), (9, 33), (33, 9)])
def test_edge_odd_and_tiny_pyramid(H, W):
    m, label, s, bn, rgb = scene(H, W, 7, nblob=1)
    # 小さい画像でも飽和サイトを作る
    m[: H // 2 + 1, : W // 2 + 1] = np.minimum(np.maximum(m[: H // 2 + 1, : W // 2 + 1], 1.2), np.array([0.95, 1.0, 0.8], np.float32)[label[: H // 2 + 1, : W // 2 + 1]])
    o = run_both(m, label, s, bn, rgb)
    if o is None: pytest.skip('参照が飽和を見つけない')
    check_all(m, label, s, o, (H, W))


def test_edge_no_saturation():
    m, label, s, bn, rgb = scene(32, 32, 8, nblob=0)
    m = np.minimum(m, 0.5).astype(np.float32)
    r = core.v10l_stage1(m, label, s, np.zeros(m.shape, np.uint8), bn)
    assert r['no_sat'] and np.array_equal(r['xp'], m)
