"""設計 5.15 の 1〜4：小さな合成モザイクで V10L の参照（v10l_stage1）の不変条件。デモザイクは単純な関数を注入する。"""
import cv2
import numpy as np
import pytest

from v10l.ref import v10l_stage1

H = W = 64


def _bayer():
    cfa = np.empty((H, W), np.uint8)
    cfa[0::2, 0::2] = 0; cfa[0::2, 1::2] = 1; cfa[1::2, 0::2] = 1; cfa[1::2, 1::2] = 2
    return cfa


def _demosaic(x, sat=None):
    """単純なデモザイク：自色はそのまま、他色は 3×3 の同色サイトの平均（5×5 に広げて同色が無い所を避ける）。自色は素通し（5.15 の 3 の前提）。"""
    cfa = _bayer(); out = np.zeros((H, W, 3), np.float32)
    for k in range(3):
        mk = (cfa == k).astype(np.float32)
        num = cv2.boxFilter(x * mk, -1, (5, 5), normalize=False, borderType=cv2.BORDER_REFLECT)
        den = cv2.boxFilter(mk, -1, (5, 5), normalize=False, borderType=cv2.BORDER_REFLECT)
        out[..., k] = np.where(cfa == k, x, num / np.maximum(den, 1e-6))
    return out


def _scene(s, bump=1.8):
    """滑らかな色つきの山。真の値が s_k を超える中心はチャンネルごとに s_k で張り付く。"""
    cfa = _bayer(); yy, xx = np.mgrid[:H, :W]; r2 = (yy - 30) ** 2 + (xx - 34) ** 2
    col = np.array([1.0, 0.9, 0.75]); g = np.exp(-r2 / (2 * 9.0 ** 2))
    true = (0.25 + bump * g)[..., None] * col[None, None, :]
    s_eff = np.where(np.isfinite(s), s, np.inf)
    m = np.minimum(true, s_eff[None, None, :])[np.arange(H)[:, None], np.arange(W)[None, :], cfa]
    return m.astype(np.float32), cfa


@pytest.mark.parametrize('s', [np.array([1.3, 1.0, 1.1]), np.array([np.nan, 1.0, np.nan])], ids=['3ch', 'G-only(s_max/s_min=1)'])
def test_invariants_1_to_3(s):
    m, cfa = _scene(s)
    bn = _demosaic(m)
    V1, d = v10l_stage1(m, cfa, s, bn, _demosaic)
    sat = d['sat']; assert sat.any() and (d['sat0'] <= sat).all()                          # sat は sat0 を含む
    xp = d['xp']
    assert np.array_equal(xp[~sat], m[~sat])                                               # 1：実測サイトは x'＝m（ビット一致）
    assert (xp >= m).all() and np.isfinite(xp).all() and np.isfinite(V1).all()              # 2
    nat = (np.arange(3)[None, None, :] == cfa[..., None]) & ~sat[..., None]
    assert np.array_equal(V1[nat], d['V6s'][nat])                                          # 3：自色が実測の画素の自色＝V6s（ビット一致）
    assert V1.dtype == np.float32 and V1.shape == (H, W, 3)


def test_invariant_4_no_saturated_sites_is_bn():
    s = np.array([1.3, 1.0, 1.1]); m, cfa = _scene(s, bump=0.3)                            # 飽和に届かない
    bn = _demosaic(m)
    V1, d = v10l_stage1(m, cfa, s, bn, _demosaic)
    assert not d['sat0'].any() and d.get('no_saturated_sites') and np.array_equal(V1, bn)


def test_all_s_missing_passes_through():
    m, cfa = _scene(np.array([1.3, 1.0, 1.1])); bn = _demosaic(m)
    V1, d = v10l_stage1(m, cfa, np.full(3, np.nan), bn, _demosaic)
    assert np.array_equal(V1, bn) and not d['sat'].any()
