"""設計 5.15 の 5 の直し（own_floor）：自色が sat の画素で V1_c≥m。小さな合成データ、数秒。
- 参照（post_luma）：own_floor=True で V1_c≥m、直した画素の Y は保たれる（残り 2 色の倍率 t≥0 が 0 に張り付かない限り）。
  own_floor=False は従来の出力（直しの前後で、直した画素以外はビット一致）。
- C++（v10l_post）と参照が一致。"""
import numpy as np
import pytest

import test_cpp_stage_b1 as b1
from v10l import ref

W3 = ref._W3
core = pytest.importorskip('libraw_enhanced._core')


def _run(seed, scale):
    m, label, s, bn, rgb = b1.scene(96, 128, seed)
    xp, ctx, dbg = ref.stage1_v10l(m, label, s, bn)
    sat = dbg['sat']
    r = core.v10l_stage1(m, label, s, sat.astype(np.uint8), bn)
    V6s = (rgb * np.float32(scale)).astype(np.float32)
    P = ref.post_p(V6s, m, label, sat, s, ctx, lattice_fix=False)   # 従来の P7Yown（q なし）の own_floor を測る
    return m, label, s, sat, r, V6s, P


@pytest.mark.parametrize('seed,scale', [(1, 0.3), (2, 0.5), (3, 0.2)])
def test_own_floor_ref_and_cpp(seed, scale):
    m, label, s, sat, r, V6s, P = _run(seed, scale)
    old = ref.post_luma(V6s, P, label, sat, m, own_floor=False)
    new = ref.post_luma(V6s, P, label, sat, m, own_floor=True)
    lb = label[..., None].astype(np.int64)
    own = lambda a: np.take_along_axis(a, lb, 2)[..., 0]
    bound = sat & (own(old) < m)
    assert bound.sum() > 0, '直しが効く画素が無い（テストの入力を見直す）'
    # 直した画素だけが変わる
    changed = (new != old).any(-1)
    assert np.array_equal(changed & ~bound, np.zeros_like(changed))
    assert (own(new)[sat] >= m[sat]).all()
    assert np.array_equal(own(new)[bound], m[bound])
    # 直した画素の Y：解が取れる（Y(V6s)−W_c·m>0）画素では保たれ、取れない画素（t が 0 に張り付く）では Y が増える
    Yb = V6s.astype(np.float64) @ W3; Yn = new.astype(np.float64) @ W3
    feasible = bound & (Yb - W3[label] * m.astype(np.float64) > 1e-6 * Yb)
    assert feasible.sum() > 0
    assert (np.abs(Yn[feasible] - Yb[feasible]) <= 2e-5 * Yb[feasible]).all()
    assert (Yn[bound] >= Yb[bound] * (1 - 1e-5)).all()
    # C++ と一致
    P2, V1, _ = core.v10l_post(V6s, m, label, s, sat.astype(np.uint8), r['idx'], r['idx2'], r['l'], r['delta'], own_floor=True, lattice_fix=False)
    assert np.array_equal(P2, core.v10l_post(V6s, m, label, s, sat.astype(np.uint8), r['idx'], r['idx2'], r['l'], r['delta'], own_floor=False, lattice_fix=False)[0])
    bad = np.abs(V1.astype(np.float64) - new) > 1e-5 * np.maximum(np.abs(new), 1e-30)
    assert bad.mean() <= 1e-4
    assert (own(V1)[sat] >= m[sat]).all()
    _, V1_old, _ = core.v10l_post(V6s, m, label, s, sat.astype(np.uint8), r['idx'], r['idx2'], r['l'], r['delta'], own_floor=False, lattice_fix=False)
    assert ((V1 != V1_old).any(-1) & ~bound).sum() <= 1e-4 * max(bound.sum(), 1) + 2


def test_own_floor_default_true_and_off_is_legacy():
    m, label, s, sat, r, V6s, P = _run(1, 0.3)
    a = ref.post_luma(V6s, P, label, sat, m)
    assert np.array_equal(a, ref.post_luma(V6s, P, label, sat, m, own_floor=True))
    # own_floor=False は m を要らない（従来の呼び方）
    assert np.array_equal(ref.post_luma(V6s, P, label, sat, own_floor=False), ref.post_luma(V6s, P, label, sat, m, own_floor=False))
