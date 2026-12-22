"""設計 5.13b・5.14：GL（post_p の G×(1−π)＋post_luma の L1。C++ は case_a=False で GL、既定は案A→test_case_a.py）。小さな合成データ、数秒。
- 下限（自色 sat サイトの max(o,m)）が効かない入力では恒等（lattice_fix の有無でビット一致）。
- 効く入力では、π_k＜1 の k 成分が持ち上がる（下がらない）。pi_k>=1 の成分は変わらない。
- lattice_fix=False は従来、C++（v10l_post）と参照が一致（on / off とも）。
- L1：q が 0／1 だけ（自色が実測の成分だけ 0）なら従来の P7Yown と一致（own_floor の有無とも）。C++ の V1 は参照と一致、自色 sat で V1_c≥m。"""
import numpy as np
import pytest

import test_cpp_stage_b1 as b1
from v10l import ref

core = pytest.importorskip('libraw_enhanced._core')


def _run(seed, scale):
    m, label, s, bn, rgb = b1.scene(96, 128, seed)
    xp, ctx, dbg = ref.stage1_v10l(m, label, s, bn)
    sat = dbg['sat']
    r = core.v10l_stage1(m, label, s, sat.astype(np.uint8), bn)
    V6s = (rgb * np.float32(scale)).astype(np.float32)
    return m, label, s, sat, ctx, r, V6s


def test_identity_when_floor_does_not_bind():
    m, label, s, sat, ctx, r, V6s = _run(1, 3.0)
    assert np.array_equal(ref.post_p(V6s, m, label, sat, s, ctx), ref.post_p(V6s, m, label, sat, s, ctx, lattice_fix=False))


@pytest.mark.parametrize('seed,scale', [(1, 0.3), (2, 0.5)])
def test_lifts_non_own_components_and_cpp_matches(seed, scale):
    m, label, s, sat, ctx, r, V6s = _run(seed, scale)
    old = ref.post_p(V6s, m, label, sat, s, ctx, lattice_fix=False)
    new = ref.post_p(V6s, m, label, sat, s, ctx)
    own = np.arange(3)[None, None, :] == label[..., None]
    moved = new != old
    assert moved.sum() > 0, '直しが効く画素が無い（テストの入力を見直す）'
    assert (new[moved] > old[moved]).all(), '持ち上げるだけ（下限の戻し分）'
    assert not (moved & ~sat[..., None] & own).any(), '自色の実測サイトは触らない'
    idx2 = np.zeros(m.shape, bool); idx2.ravel()[ctx['idx2']] = True
    assert not (moved.any(-1) & ~idx2).any(), 'idx2 の外は不変'
    sat_u8 = sat.astype(np.uint8)
    for lf, ref_out in ((True, new), (False, old)):
        P, _, _ = core.v10l_post(V6s, m, label, s, sat_u8, r['idx'], r['idx2'], r['l'], r['delta'], lattice_fix=lf, case_a=False)
        assert b1.bad_frac(P, ref_out) <= 1e-4
    P_on = core.v10l_post(V6s, m, label, s, sat_u8, r['idx'], r['idx2'], r['l'], r['delta'], case_a=False)[0]
    assert b1.bad_frac(P_on, new) <= 1e-4, 'lattice_fix の既定は on'


@pytest.mark.parametrize('own_floor', [False, True])
@pytest.mark.parametrize('seed,scale', [(1, 0.3), (2, 0.5), (3, 0.2)])
def test_l1_reduces_to_legacy_for_binary_q(seed, scale, own_floor):
    m, label, s, sat, ctx, r, V6s = _run(seed, scale)
    P = ref.post_p(V6s, m, label, sat, s, ctx, lattice_fix=False)
    own = np.arange(3)[None, None, :] == label[..., None]
    q = np.where(own & ~sat[..., None], 0.0, 1.0)   # 従来の nat（自色が実測）だけ固定、他は倍率
    old = ref.post_luma(V6s, P, label, sat, m, own_floor=own_floor)
    new = ref.post_luma(V6s, P, label, sat, m, own_floor=own_floor, q=q)
    assert (old != V6s).any(), '直す画素が無い（入力を見直す）'
    assert np.all(np.abs(new.astype(np.float64) - old) <= 1e-6 * np.maximum(np.abs(old), 1e-30))
    if own_floor:
        lb = label[..., None].astype(np.int64)
        assert (np.take_along_axis(new, lb, 2)[..., 0][sat] >= m[sat]).all()


@pytest.mark.parametrize('seed,scale', [(1, 0.3), (2, 0.2)])
def test_l1_cpp_matches_ref(seed, scale):
    m, label, s, sat, ctx, r, V6s = _run(seed, scale)
    P, q = ref.post_p(V6s, m, label, sat, s, ctx, return_q=True)
    sat_u8 = sat.astype(np.uint8)
    for of in (True, False):
        V1ref = ref.post_luma(V6s, P, label, sat, m, own_floor=of, q=q)
        _, V1, _ = core.v10l_post(V6s, m, label, s, sat_u8, r['idx'], r['idx2'], r['l'], r['delta'], own_floor=of, case_a=False)
        assert b1.bad_frac(V1, V1ref) <= 1e-4
        if of:
            lb = label[..., None].astype(np.int64)
            assert (np.take_along_axis(V1, lb, 2)[..., 0][sat] >= m[sat]).all()
