"""設計 5.13d PD：C++（v10l_psync・v10l_pd_fill・v10l_post の pd 経路）と Python 参照（ref.psync・ref.v10l_stage1(pd=True)）の一致。
Bayer と X-Trans の小さな合成シーン、全体で数秒。
- ガウスぼかし（cv2.GaussianBlur σ=32 と 64/6、REFLECT_101）は cv2 とビット一致（大きな核の FMA の連鎖まで同じ順序）。
- psync は加算の順序まで同じなのでビット一致（log・exp を含まない）。
- 埋め・後段は f32 の log/exp（numpy の SIMD と libm で最下位ビットが違う）を含むので、他の B1 テストと同じ尺度
  （相対誤差 ≤1e-5 の画素が 99.99% 以上）。集合（moved）の入れ替わりは 0.01% 以下。
- 旧動作（pd=False 相当）は test_cpp_stage_b1.py・test_case_a.py が見る。"""
import cv2
import numpy as np
import pytest

core = pytest.importorskip('libraw_enhanced._core')
if not hasattr(core, 'v10l_pd_fill'):
    pytest.skip('libraw_enhanced._core に v10l_pd_fill が無い（ビルドし直す）', allow_module_level=True)

import test_cpp_stage_b1 as b1
from v10l import ref

XT = np.array([[1, 0, 1, 1, 2, 1], [2, 1, 2, 0, 1, 0], [1, 0, 1, 1, 2, 1], [1, 2, 1, 1, 0, 1], [0, 1, 0, 2, 1, 2], [1, 2, 1, 1, 0, 1]], np.int8)
S3 = np.array([0.95, 1.0, 0.8])


def _label(kind, H, W):
    return core.v10l_build_label(b1.BAYER, None, H, W) if kind == 'bayer' else core.v10l_build_label(0, XT, H, W)


def _demosaic(label):
    """単純なデモザイク：自色は素通し、他色は 7×7 の同色サイトの平均。"""
    def f(x, sat=None):
        out = np.zeros(label.shape + (3,), np.float32)
        for k in range(3):
            mk = (label == k).astype(np.float32)
            num = cv2.boxFilter(x * mk, -1, (7, 7), normalize=False, borderType=cv2.BORDER_REFLECT)
            den = cv2.boxFilter(mk, -1, (7, 7), normalize=False, borderType=cv2.BORDER_REFLECT)
            out[..., k] = np.where(label == k, x, num / np.maximum(den, 1e-6))
        return out
    return f


def _scene(kind, H=96, W=128, seed=1):
    label = _label(kind, H, W); rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.stack([0.3 + 0.5 * np.sin(xx / 17 + seed) ** 2, 0.4 + 0.5 * np.cos(yy / 13) ** 2, 0.25 + 0.4 * np.sin((xx + yy) / 23) ** 2], -1).astype(np.float32)
    gain = np.ones((H, W), np.float32)
    for _ in range(6):
        cy, cx = rng.integers(0, H), rng.integers(0, W); r = rng.uniform(3, min(H, W) / 6); g = rng.uniform(2, 6)
        gain += g * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
    rgb = base * gain[..., None] * np.array([1.0, 1.0, 0.9], np.float32)
    rgb = rgb * (1 + 0.02 * rng.standard_normal(rgb.shape).astype(np.float32))
    s32 = S3.astype(np.float32)
    m = np.minimum(np.take_along_axis(rgb, label[..., None].astype(np.int64), 2)[..., 0], s32[label]).astype(np.float32)
    bn = (np.minimum(rgb, s32[None, None, :]) * np.float32(0.97)).astype(np.float32)
    return m, label, S3.astype(np.float32).astype(np.float64), bn


def test_gaussian_blur_bit_exact_vs_cv2():
    rng = np.random.default_rng(0)
    for sg in (64 / 2, 64 / 6):
        for h, w in [(40, 50), (1, 30), (30, 1), (5, 7), (300, 200), (3, 3), (16, 21)]:
            a = (rng.random((h, w)) ** 3 * 5).astype(np.float32)
            assert np.array_equal(core.v10l_op_gauss(a, sg), cv2.GaussianBlur(a, (0, 0), sg)), (sg, h, w)


def test_phase_period():
    assert core.v10l_phase_period(_label('bayer', 12, 12)) == ref.phase_period(_label('bayer', 12, 12)) == 2
    assert core.v10l_phase_period(_label('xtrans', 12, 12)) == ref.phase_period(_label('xtrans', 12, 12)) == 6
    assert core.v10l_phase_period(_label('bayer', 5, 9)) == ref.phase_period(_label('bayer', 5, 9)) == 6   # 6×6 に満たない


@pytest.mark.parametrize('kind,H,W', [('bayer', 96, 128), ('bayer', 61, 77), ('xtrans', 96, 128), ('xtrans', 75, 83)])
@pytest.mark.parametrize('bycol', [False, True])
def test_psync_bit_exact(kind, H, W, bycol):
    label = _label(kind, H, W); rng = np.random.default_rng(3); P = ref.phase_period(label)
    h = (0.05 * rng.standard_normal((H, W))).astype(np.float32); h += np.where(label == 0, 0.03, -0.01).astype(np.float32)   # 位相に同期した偏りを混ぜる
    w0 = (rng.random((H, W)) < 0.6).astype(np.float32) * (0.2 + rng.random((H, W))).astype(np.float32)
    got = core.v10l_psync(h, w0, label, P, bycol)
    exp = ref.psync(h, w0, label, P, bycol)
    assert exp.any() and np.array_equal(got, exp), np.abs(got - exp).max()


@pytest.mark.parametrize('kind,H,W', [('bayer', 700, 300), ('bayer', 61, 77), ('xtrans', 700, 300), ('xtrans', 75, 83)])
def test_psync_need_mask_same_as_full(kind, H, W):
    """need（出力を読む画素）を渡すと、その画素の値は全画素計算とビット一致（核が画像より長い小画像・多重反射も含む）"""
    label = _label(kind, H, W); rng = np.random.default_rng(5); P = ref.phase_period(label)
    h = (0.05 * rng.standard_normal((H, W))).astype(np.float32)
    w0 = (rng.random((H, W)) < 0.6).astype(np.float32) * (0.2 + rng.random((H, W))).astype(np.float32)
    need = np.zeros((H, W), np.uint8); need[H // 3:H // 3 + 5, W // 4:W // 4 + 7] = 1; need[-3:, -4:] = 1; need[1, 2] = 1
    for bycol in (False, True):
        full = core.v10l_psync(h, w0, label, P, bycol); part = core.v10l_psync(h, w0, label, P, bycol, need)
        assert full[need > 0].any() and np.array_equal(full[need > 0], part[need > 0])


@pytest.mark.parametrize('kind,seed', [('bayer', 1), ('bayer', 2), ('xtrans', 1), ('xtrans', 3)])
def test_pd_matches_ref(kind, seed, monkeypatch):
    # 厳密な Python 参照（ref.psync）と比べるので、post の psync も厳密にする（既定は 1/4 の近似）
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_PSYNC_FAST', '0')
    m, label, s, bn = _scene(kind, seed=seed); dem = _demosaic(label); cap = {}
    def dem_cap(x, sat):
        cap['x'] = x; cap['sat'] = sat; V = dem(x, sat); cap['V6'] = V; return V
    V1ref, d = ref.v10l_stage1(m, label, s, bn, dem_cap)
    sat = d['sat']; u8 = sat.astype(np.uint8); assert sat.sum() > 100 and d['moved'].sum() > 10
    r = core.v10l_stage1(m, label, s, u8, bn)
    # 埋め
    xd, moved, _ = core.v10l_pd_fill(m, label, s, u8, bn, r['idx2'], r['l'], r['x'])
    assert np.sum(moved.astype(bool) != d['moved']) <= 1e-4 * max(int(d['moved'].sum()), 1)
    assert b1.bad_frac(xd, d['xpd']) <= 1e-4
    assert np.array_equal(xd[~sat & ~moved.astype(bool)], m[~sat & ~moved.astype(bool)]) and (xd[sat] >= m[sat]).all()
    # 後段だけ（参照のデモザイク出力 V6raw を同じに渡す）：C++ の入力を揃えて見る
    P, V1, _ = core.v10l_post(cap['V6'], m, label, s, u8, r['idx'], r['idx2'], r['l'], r['delta'], bn=bn)
    assert b1.bad_frac(V1, V1ref) <= 1e-4, b1.bad_frac(V1, V1ref)
    # 通し（C++ の埋め → デモザイク → 後段）
    V6c = dem(xd, sat | moved.astype(bool))
    _, V1c, _ = core.v10l_post(V6c, m, label, s, u8, r['idx'], r['idx2'], r['l'], r['delta'], bn=bn)
    assert b1.bad_frac(V1c, V1ref) <= 1e-4, b1.bad_frac(V1c, V1ref)
    # 不変条件（C++ の出力で厳密）
    own = np.arange(3)[None, None, :] == label[..., None]
    assert np.isfinite(V1c).all() and (V1c[own & sat[..., None]] >= np.broadcast_to(m[..., None], V1c.shape)[own & sat[..., None]]).all()
    F = ~own & (V6c < bn); assert (V1c[F] >= bn[F]).all(), '案 H の下限'
    nat = own & ~sat[..., None]; assert np.array_equal(V1c[nat], V6c[nat]), '自色が実測の画素の自色は V6s のまま'
    idx2 = np.zeros(m.shape, bool); idx2.ravel()[r['idx2']] = True
    assert np.array_equal(V1c[~idx2], np.where(F, bn, V6c)[~idx2]), 'idx2 の外は不変'


def test_psync_small_image_and_bad_period():
    label = _label('bayer', 4, 4); z = np.ones((4, 4), np.float32)
    assert not core.v10l_psync(z, z, label, 6, False).any() and not ref.psync(z, z, label, 6, False).any()   # H<P：0
    with pytest.raises(Exception, match="P must"): core.v10l_psync(z, z, label, 0, False)
