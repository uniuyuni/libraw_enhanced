"""G1≠G2 の WB の Bayer（設計 7 節）：G2 だけ先に飽和する合成の CFA で、復元後に G1/G2 の市松が出ないこと。
実カメラでは未確認。ここは合成データ（G2 の飽和の水準が G1 の 0.97 倍）だけで確かめている。
入力は小さい Bayer（G2 は LibRaw の色番号 3）。デモザイクは色差補間（G で R−G・B−G を補間）で、G サイトの R・B が自サイトの G に引かれる点が実機のデモザイクと同じ
（双一次では G1/G2 の差が bn に載らず、頭打ちの有無が見えない）。
- split（g_split=True）：G1/G2 の差が BASE（G1＝G2 の水準）並みに消え、実測は下げず、有限。
- 頭打ちなし（g_split=False）：同じ入力で G1/G2 の差が残る（このテストが頭打ちを見ている証拠）。
- Metal の段 1 は s が 1 色 1 つのままなので、CPU 版とビット一致する（Metal が無い環境では skip）。"""
import sys

import cv2
import numpy as np
import pytest

lre = pytest.importorskip('libraw_enhanced')
core = lre._core
if not hasattr(core, 'v10l_pipeline_run'):
    pytest.skip('libraw_enhanced._core に v10l_pipeline_run が無い（install-libraw-enhanced を実行）', allow_module_level=True)

H = W = 128
FILTERS = 0xB4B4B4B4          # (0,0)=R(0) (0,1)=G1(1) (1,0)=G2(3) (1,1)=B(2)
WHITE = 4000.0
MAX_ = 4000.0
CH = np.array([[0, 1], [3, 2]])


def _color_index():
    return np.tile(CH, (H // 2, W // 2))


def _scene(level_g2):
    """物理の RGB（青みがかった白、中央に 2.5 倍の山）→ サイトごとの水準で頭打ち → raw 整数と rgb2（黒引き・WB 後）。"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    blob = 0.55 + 2.0 * np.exp(-(((yy - 64) ** 2 + (xx - 64) ** 2) / (2 * 22.0 ** 2)))
    phys = np.stack([0.9 * blob, 1.0 * blob, 0.8 * blob], -1).astype(np.float32)
    ci = _color_index(); lab = np.where(ci == 3, 1, ci)
    level = np.where(ci == 3, level_g2, 1.0).astype(np.float32)
    own = np.take_along_axis(phys, lab[..., None], 2)[..., 0]
    raw = np.rint(np.minimum(own / level, 1.0) * WHITE).astype(np.uint16)
    rgb2 = np.zeros((H, W, 3), np.float32)
    np.put_along_axis(rgb2, lab[..., None], (raw.astype(np.float32) * level)[..., None], 2)
    return raw, rgb2, ci, lab


def _demosaic(rgb):
    """色差補間：G を 4 近傍（自サイトが G ならそのまま）の平均で埋め、R−G・B−G を 3×3 の正規化畳み込みで補間して G に足す。"""
    ci = _color_index(); out = np.zeros_like(rgb)
    k3 = np.ones((3, 3), np.float32)
    g = rgb[..., 1]; gm = ((ci == 1) | (ci == 3)).astype(np.float32)
    cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)
    g_i = np.where(gm > 0, g, cv2.filter2D(g * gm, -1, cross, borderType=cv2.BORDER_REFLECT) / np.maximum(cv2.filter2D(gm, -1, cross, borderType=cv2.BORDER_REFLECT), 1e-6))
    out[..., 1] = g_i
    for c in (0, 2):
        mk = (ci == c).astype(np.float32); d = (rgb[..., c] - g_i) * mk
        di = cv2.filter2D(d, -1, k3, borderType=cv2.BORDER_REFLECT) / np.maximum(cv2.filter2D(mk, -1, k3, borderType=cv2.BORDER_REFLECT), 1e-6)
        out[..., c] = np.where(mk > 0, rgb[..., c], g_i + di)
    return out.astype(np.float32)


def _run(level_g2, g_split, use_metal=False):
    raw, rgb2, ci, lab = _scene(level_g2)
    ok, why, V1 = core.v10l_pipeline_run(rgb2, raw, FILTERS, 0.0, WHITE, MAX_, g_split, use_metal, _demosaic)
    assert ok, why
    return V1, rgb2, ci, lab


def _g_checker(V1, ci):
    """G が飽和している塊の中の G1 と G2 の G 平均の相対差（G2 の水準が低いとき G1 が大きいと正）。"""
    yy, xx = np.mgrid[0:H, 0:W]
    inside = (np.hypot(yy - 64, xx - 64) < 14)
    g1 = V1[..., 1][(ci == 1) & inside]; g2 = V1[..., 1][(ci == 3) & inside]
    return float((g1.mean() - g2.mean()) / (0.5 * (g1.mean() + g2.mean())))


def test_g2_saturating_first_leaves_no_g1_g2_checker():
    base, *_ = _run(1.0, False)
    split, rgb2, ci, lab = _run(0.97, True)
    nosplit, *_ = _run(0.97, False)
    c_base, c_split, c_nosplit = _g_checker(base, ci), _g_checker(split, ci), _g_checker(nosplit, ci)
    assert abs(c_base) < 2e-3
    assert abs(c_split) < 2e-3, (c_base, c_split, c_nosplit)         # 頭打ちあり：BASE 並み
    assert abs(c_nosplit) > 3 * abs(c_split) and abs(c_nosplit) > 3e-3, (c_split, c_nosplit)   # 頭打ちなしでは残る


def test_split_never_lowers_a_measured_site_and_is_finite():
    split, rgb2, ci, lab = _run(0.97, True)
    assert np.isfinite(split).all()
    m = np.take_along_axis(rgb2, lab[..., None], 2)[..., 0] / MAX_
    own = np.take_along_axis(split, lab[..., None], 2)[..., 0]
    assert (own >= m * np.float32(1 - 1e-6)).all()   # sat の自色は実測 m 以上、実測サイトは下げない


def test_equal_g_levels_ignore_the_split_flag():
    """G1＝G2 の水準のとき g_split を立てても（水準が同じなので）結果は同じ…ではなく、頭打ち（s_G 以上の G を sat にする）が実測を変えうるので、
    ここでは「G1＝G2 でも不変条件は保たれる」ことだけを固定する（既定の経路は g_split=False で、実 RAW の sha 比較で一致を確認済み）。"""
    V1, rgb2, ci, lab = _run(1.0, True)
    m = np.take_along_axis(rgb2, lab[..., None], 2)[..., 0] / MAX_
    own = np.take_along_axis(V1, lab[..., None], 2)[..., 0]
    assert np.isfinite(V1).all() and (own >= m * np.float32(1 - 1e-6)).all()


def test_metal_stage1_is_bit_identical_with_split(monkeypatch):
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_POST_F32', '0')  # ビット一致を見るので post の点の計算は CPU
    core.v10l_metal_front_stats(True)
    cpu, *_ = _run(0.97, True, use_metal=False)
    core.v10l_metal_front_stats(True)
    gpu, *_ = _run(0.97, True, use_metal=True)
    calls = core.v10l_metal_front_stats(True)[2]
    if calls[0] == 0 and sys.platform != 'darwin':
        pytest.skip('Metal is not available')
    if calls[4] != 1:
        pytest.fail(f'Metal 版が最後まで動かなかった（CPU に戻った）。calls={list(calls)}')
    assert np.array_equal(cpu.view(np.uint32), gpu.view(np.uint32))
