"""設計 5.13d PD：位相の偏りの除去（psync）と v10l_stage1 既定（pd=True）の不変条件。小さな合成 Bayer、数秒。C++ は第 2 段階なのでここでは見ない。"""
import numpy as np

from v10l import ref
from test_ref_invariants import _bayer, _demosaic, _scene, H, W

S3 = np.array([1.3, 1.0, 1.1])


def test_phase_period():
    assert ref.phase_period(_bayer()) == 2
    xt = np.tile(np.array([[1, 0, 1, 1, 2, 1], [2, 1, 2, 0, 1, 0], [1, 0, 1, 1, 2, 1], [1, 2, 1, 1, 0, 1], [0, 1, 0, 2, 1, 2], [1, 2, 1, 1, 0, 1]], np.uint8), (2, 2))
    assert ref.phase_period(xt) == 6


def test_psync_removes_only_phase_locked_part():
    cfa = np.tile(_bayer(), (2, 2)); n = cfa.shape[0]; rng = np.random.default_rng(0)
    pat = np.tile(np.array([[0.02, -0.01], [0.0, -0.01]], np.float32), (n // 2, n // 2))                  # 位相ごとの偏り（平均 0）
    noise = (0.002 * rng.standard_normal((n, n))).astype(np.float32); w0 = np.ones((n, n), np.float32); core = np.s_[32:-32, 32:-32]
    out = ref.psync(pat + noise, w0, cfa, 2)
    assert np.abs(out[core] - pat[core]).max() < 0.004                                                  # 偏りは取れる
    assert np.abs(ref.psync(noise, w0, cfa, 2)[core]).max() < 0.002                                     # 偏りが無ければほぼ 0
    assert not ref.psync(pat + noise, 0 * w0, cfa, 2).any()                                              # 標本（重み）が無ければ 0


def test_pd_default_and_invariants():
    m, cfa = _scene(S3); bn = _demosaic(m)
    V1, d = ref.v10l_stage1(m, cfa, S3, bn, _demosaic)
    assert np.array_equal(V1, ref.v10l_stage1(m, cfa, S3, bn, _demosaic, pd=True)[0]), '既定は PD'
    assert not np.array_equal(V1, ref.v10l_stage1(m, cfa, S3, bn, _demosaic, pd=False)[0]), '旧（案A＋β）は残る・PD とは別'
    sat, moved, xpd = d['sat'], d['moved'], d['xpd']; own = np.arange(3)[None, None, :] == cfa[..., None]
    assert moved.any() and not (moved & sat).any(), '持ち上げは実測サイトだけ'
    assert np.array_equal(xpd[~sat & ~moved], m[~sat & ~moved]) and (xpd[moved] > m[moved]).all(), '案 G は上げるだけ・moved の外の実測は不変'
    assert (xpd[sat] >= m[sat]).all()
    assert (V1[own & sat[..., None]] >= np.broadcast_to(m[..., None], V1.shape)[own & sat[..., None]]).all(), '自色 sat で V1_c>=m'
    assert (d['V6s'][~own] >= bn[~own]).all(), '案 H：自色でない補間値は bn を下回らない'
    idx2 = np.zeros(m.shape, bool); idx2.ravel()[d['idx2']] = True
    assert np.array_equal(V1[~idx2], d['V6s'][~idx2]) and np.isfinite(V1).all(), 'idx2 の外は不変'
    nat = own & ~sat[..., None]; assert np.array_equal(V1[nat], d['V6s'][nat]), '自色が実測の画素の自色は V6s（moved の分は案 G で変わった値のまま）'
