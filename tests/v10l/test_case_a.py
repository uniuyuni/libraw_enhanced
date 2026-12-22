"""設計 5.13c：案A（L1 を 3 回かけ、不足を模型に戻す）。小さな合成データ、数秒。
- C++（v10l_post の luma_match=1）と参照（post_a）が P・V1 とも一致。
- 不変条件：自色が実測の成分は不変、自色 sat で V1_c≥m、idx2 の外は不変、有限。
- 下限が効かない入力では GL（post_p＋L1）とビット一致（r0=0 で足すものが無い）。"""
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


@pytest.mark.parametrize('seed,scale', [(1, 0.3), (2, 0.5), (3, 0.2)])
def test_cpp_matches_ref_and_invariants(seed, scale):
    m, label, s, sat, ctx, r, V6s = _run(seed, scale)
    Pref, V1ref = ref.post_a(V6s, m, label, sat, s, ctx)
    P, V1, _ = core.v10l_post(V6s, m, label, s, sat.astype(np.uint8), r['idx'], r['idx2'], r['l'], r['delta'], luma_match=1.0)
    assert b1.bad_frac(P, Pref) <= 1e-4 and b1.bad_frac(V1, V1ref) <= 1e-4
    lb = label[..., None].astype(np.int64)
    idx2 = np.zeros(m.shape, bool); idx2.ravel()[ctx['idx2']] = True
    for V in (V1, V1ref):
        own, own6 = np.take_along_axis(V, lb, 2)[..., 0], np.take_along_axis(V6s, lb, 2)[..., 0]
        assert np.isfinite(V).all()
        assert np.array_equal(own[~sat], own6[~sat]), '自色の実測は不変'
        assert (own[sat] >= m[sat]).all(), '自色 sat で V1_c>=m'
        assert np.array_equal(V[~idx2], V6s[~idx2]), 'idx2 の外は不変'
    assert (V1ref != V6s).any(), '直す画素が無い（入力を見直す）'


def test_identity_with_gl_when_floor_does_not_bind():
    m, label, s, sat, ctx, r, V6s = _run(1, 3.0)
    P, q = ref.post_p(V6s, m, label, sat, s, ctx, return_q=True)
    gl = ref.post_luma(V6s, P, label, sat, m, True, q)
    assert (gl != V6s).any() and np.array_equal(ref.post_a(V6s, m, label, sat, s, ctx)[1], gl)


def test_luma_match_endpoints_and_default():
    """明るさ合わせの強さ β：V1＝P0＋β(V1_A−P0)。ref は β=1 で案A、β=0 で P0 とビット一致、既定 0.3 は自色 sat の下限を守り、C++＝ref。"""
    m, label, s, sat, ctx, r, V6s = _run(1, 0.3)
    mm, lab, ss, bn, rgb = b1.scene(96, 128, 1)
    dem = lambda xp, st: V6s
    V1A = ref.post_a(V6s, m, label, sat, s, ctx)[1]; P0 = ref.post_p(V6s, m, label, sat, s, ctx, lattice_fix=True)
    assert ref.LUMA_MATCH == 0.3 and (V1A != P0).any()
    assert np.array_equal(ref.v10l_stage1(m, label, s, bn, dem, luma_match=1.0, pd=False)[0], V1A)
    assert np.array_equal(ref.v10l_stage1(m, label, s, bn, dem, luma_match=0.0, pd=False)[0], P0)
    V1 = ref.v10l_stage1(m, label, s, bn, dem, pd=False)[0]   # pd=False は PD 以前（案A＋β）の既定
    assert np.array_equal(V1, (P0 + np.float32(0.3) * (V1A - P0)).astype(np.float32))
    cpp = lambda **kw: core.v10l_post(V6s, m, label, s, sat.astype(np.uint8), r['idx'], r['idx2'], r['l'], r['delta'], **kw)[1]
    lb = label[..., None].astype(np.int64)
    for V in (V1, cpp()):
        assert (np.take_along_axis(V, lb, 2)[..., 0][sat] >= m[sat]).all(), '既定 β で自色 sat の下限'
    assert b1.bad_frac(cpp(), V1) <= 1e-4 and b1.bad_frac(cpp(luma_match=1.0), V1A) <= 1e-4 and b1.bad_frac(cpp(luma_match=0.0), P0) <= 1e-4
