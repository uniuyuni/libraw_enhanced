"""V10L 段 1（own_place・share・源・分散・ピラミッド F/K/M）を GPU に置いたまま流す版が、CPU 版とビット一致すること。
v10l_stage1 を use_metal=False / True で走らせ、idx・idx2・φ・共有の面・ℓ・δ・x・x' をすべてビットで比べる。
log・exp・pow は GPU の float-float 関数（core/highlight_v10l_metal_cr.h）が作り、丸めの境目に近い要素（約 6%）だけ CPU の libm で作り直すので、CPU 版と同じビットになる。
（12/22〜23 朝の版は Metal の組み込み関数を使い、ℓ・x が最大 2e-4 ずれて許容差で比べていた。12/23 にビット一致へ戻した。）
Bayer（周期 2）・X-Trans 風（周期 6）の label、小さい面・端・細い帯、飽和の密度の違い、s が 1 色だけ有限・全部有限、m に 0 と負が混ざる場合。
GPU 段の失敗（LIBRAW_ENHANCED_V10L_FRONT_FAIL=<段>）で GPU の結果を捨てて CPU 版に流し直した出力も CPU 版とビット一致する。
Metal が使えない環境（macOS 以外）では skip。macOS では Metal 版が動かなければ失敗にする（カーネルの壊れを skip で隠さない）。"""
import sys

import numpy as np
import pytest

lre = pytest.importorskip('libraw_enhanced')
core = lre._core
if not hasattr(core, 'v10l_metal_front_stats'):
    pytest.skip('libraw_enhanced._core に v10l_metal_front_stats が無い（install-libraw-enhanced を実行）', allow_module_level=True)


def _label(H, W, kind):
    if kind == 'bayer':
        t = np.array([[0, 1], [1, 2]], np.uint8)
        return np.tile(t, (H // 2 + 1, W // 2 + 1))[:H, :W].copy()
    t = np.random.default_rng(5).integers(0, 3, (6, 6)).astype(np.uint8)
    t[0, 1] = (t[0, 0] + 1) % 3
    return np.tile(t, (H // 6 + 1, W // 6 + 1))[:H, :W].copy()


def _scene(H, W, kind, density, seed, s=(0.95, 1.0, 0.8), neg=False):
    rng = np.random.default_rng(seed)
    label = _label(H, W, kind)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gain = np.zeros((H, W), np.float32)
    nblob = max(1, int(density * 40))
    for _ in range(nblob):
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        r = rng.uniform(2, max(3, min(H, W) / 4)); g = rng.uniform(1, 5)
        gain += g * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
    rgb = (0.1 + 0.4 * rng.random((H, W, 3), dtype=np.float32)) * (1 + gain[..., None])
    s = np.array(s, np.float64)
    sf = np.where(np.isfinite(s), s, 1e9).astype(np.float32)
    m = np.take_along_axis(rgb, label[..., None].astype(np.int64), 2)[..., 0]
    m = np.minimum(m, sf[label]).astype(np.float32)
    if neg:
        m[rng.random((H, W)) < 0.02] = 0
        m[rng.random((H, W)) < 0.01] = -0.01
    sat = ((m >= sf[label] * np.float32(0.999)) & np.isfinite(s)[label]).astype(np.uint8)
    bn = (np.minimum(rgb, sf[None, None, :]) * np.float32(0.97) + np.float32(0.001)).astype(np.float32)
    return m, label, s, sat, bn


def _require_gpu(calls):
    """Metal 版が最後（ピラミッド K）まで動いたこと。macOS で途中で CPU に戻っていれば（カーネルのコンパイル失敗・実行失敗・bad リスト溢れ・自己点検の失敗）失敗、macOS 以外は skip。"""
    if calls[0] == 0 and sys.platform != 'darwin':
        pytest.skip('Metal is not available')
    if calls[4] != 1:
        pytest.fail(f'Metal 版が最後まで動かなかった（GPU の処理が失敗して CPU に戻った）。calls={list(calls)}')


def _both(args):
    c = core.v10l_stage1(*args, False)
    core.v10l_metal_front_stats(True)
    g = core.v10l_stage1(*args, True)
    calls = core.v10l_metal_front_stats(True)[2]
    return c, g, calls


def _same(c, g):
    assert c['no_sat'] == g['no_sat']
    if c['no_sat']:
        return
    for k in ('idx', 'idx2', 'phi', 'ssat', 'slab', 'pf', 'l', 'delta', 'x', 'xp'):   # すべてビット一致
        a, b = np.ascontiguousarray(c[k]), np.ascontiguousarray(g[k])
        assert a.shape == b.shape, k
        u = np.uint64 if a.dtype == np.float64 else (np.uint32 if a.dtype == np.float32 else a.dtype)
        assert np.array_equal(a.view(u), b.view(u)), f'{k}: n_diff={int((a.view(u) != b.view(u)).sum())}'


@pytest.mark.parametrize('kind,shape', [('bayer', (64, 96)), ('bayer', (130, 203)), ('bayer', (301, 499)), ('xtrans', (72, 108)), ('xtrans', (133, 251)),
                                        ('bayer', (33, 9)), ('bayer', (9, 33)), ('bayer', (7, 5)), ('xtrans', (200, 13)), ('bayer', (5, 700)), ('bayer', (700, 5))])
@pytest.mark.parametrize('density', [0.1, 0.5, 1.0])
def test_front_bit_identical(kind, shape, density):
    H, W = shape
    m, label, s, sat, bn = _scene(H, W, kind, density, H * 1000 + W)
    if sat.sum() == 0:
        pytest.skip('no saturation')
    c, g, calls = _both((m, label, s, sat, bn))
    _require_gpu(calls)
    assert (calls[0], calls[2], calls[3], calls[4]) == (1, 1, 1, 1)   # start・wait_var・（F と M）・K が 1 回ずつ
    _same(c, g)


@pytest.mark.parametrize('use_metal', [False, True])
def test_shared_planes_at_idx2(use_metal):
    """stage1 の共有の面（idx2 の順の一覧）は、全面の idx2 の位置の値とビット一致（GPU 版は色ごとのバッファから集める）。"""
    m, label, s, sat, bn = _scene(130, 203, 'bayer', 0.5, 11)
    assert sat.sum()
    r = core.v10l_stage1(m, label, s, sat, bn, use_metal)
    full = core.v10l_shared_planes(m, label, s, sat)
    idx2 = np.asarray(r['idx2'])
    assert 0 < len(idx2) < m.size
    for k in ('ssat', 'slab', 'pf'):
        a, b = np.ascontiguousarray(r[k]), np.ascontiguousarray(full[k].reshape(3, -1)[:, idx2])
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), k


def _sat_sites(H, W, where):
    """sat の置き方：四隅と辺・1 画素・全画素。"""
    sat = np.zeros((H, W), np.uint8)
    if where == 'corners':
        sat[[0, 0, H - 1, H - 1], [0, W - 1, 0, W - 1]] = 1
        sat[0, W // 2] = sat[H - 1, W // 2] = sat[H // 2, 0] = sat[H // 2, W - 1] = 1
    elif where == 'tile_edge':   # GPU の 64 列タイルの境目の両側 (隣のタイルの入力が要る)
        sat[H - 1, 63] = sat[H // 2, 64] = 1
    elif where == 'one':
        sat[H // 2, W // 2] = 1
    else:
        sat[:] = 1
    return sat


@pytest.mark.parametrize('kind', ['bayer', 'xtrans'])
@pytest.mark.parametrize('shape,where', [((64, 96), 'corners'), ((130, 203), 'corners'), ((64, 96), 'one'), ((9, 33), 'one'),
                                         ((64, 96), 'all'), ((1, 1), 'all'), ((1, 40), 'one'), ((3, 5), 'one'), ((3, 5), 'corners'),
                                         ((130, 203), 'tile_edge')])
def test_front_listed_and_full_paths(monkeypatch, kind, shape, where):
    """共有の面を sat の膨張の一覧だけで持つ経路と全面の経路（LIBRAW_ENHANCED_V10L_FRONT_FULL）が、CPU 版とビット一致。m に −0 を混ぜる。
    どちらを通ったか（一覧の長さ、0＝全面）も確かめる。膨張は sepE の核の半径 3、一覧が画素の半分を超える時は全面。"""
    H, W = shape
    m, label, s, _, bn = _scene(H, W, kind, 0.5, 7)
    m = m.copy(); m.flat[1::5] = -0.0
    sat = _sat_sites(H, W, where)
    args = (m, label, s, sat, bn)
    c = core.v10l_stage1(*args, False)
    n_dil = int(np.lib.stride_tricks.sliding_window_view(np.pad(sat, 3), (7, 7)).any((-1, -2)).sum())
    listed = n_dil if n_dil <= H * W // 2 else 0
    if where == 'corners' and H > 3:
        assert listed > 0
    if where == 'all' or shape == (3, 5):
        assert listed == 0
    for full in ('0', '1'):
        monkeypatch.setenv('LIBRAW_ENHANCED_V10L_FRONT_FULL', full)
        core.v10l_metal_front_stats(True)
        g = core.v10l_stage1(*args, True)
        _, _, calls, n_listed = core.v10l_metal_front_stats(True)
        _require_gpu(calls)
        assert n_listed == (0 if full == '1' else listed)
        _same(c, g)


@pytest.mark.parametrize('s', [(np.nan, 1.0, np.nan), (0.9, np.nan, 0.8), (0.95, 1.0, 0.8)])
def test_front_has_levels_and_negative_m(s):
    m, label, s, sat, bn = _scene(97, 131, 'bayer', 0.6, 3, s=s, neg=True)
    if sat.sum() == 0:
        pytest.skip('no saturation')
    c, g, calls = _both((m, label, s, sat, bn))
    _require_gpu(calls)
    _same(c, g)


def test_front_resolves_bad_elements():
    """丸めの境目に近い要素（bad）を CPU で作り直す経路が通ること（pow4・log(Q)・源・log(var) のどれも 1 つ以上）。通らないとビット一致が偶然かもしれない。"""
    m, label, s, sat, bn = _scene(301, 499, 'bayer', 1.0, 11)
    core.v10l_metal_front_bad(True)
    c, g, calls = _both((m, label, s, sat, bn))
    _require_gpu(calls)
    bad = core.v10l_metal_front_bad(True)
    assert all(b > 0 for b in bad), bad
    _same(c, g)


@pytest.mark.parametrize('stage', ['start', 'share', 'var', 'pyr_fm', 'pyr_k'])
def test_front_forced_failure_falls_back_bit_identically(stage, monkeypatch):
    """GPU の段が失敗したら GPU の結果を捨てて最初から CPU 版で流し直す。その出力は CPU 版とビット一致する（失敗させる段を変えて確かめる）。"""
    m, label, s, sat, bn = _scene(130, 203, 'bayer', 0.5, 7)
    c = core.v10l_stage1(m, label, s, sat, bn, False)
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_FRONT_FAIL', stage)
    core.v10l_metal_front_stats(True)
    g = core.v10l_stage1(m, label, s, sat, bn, True)
    calls = core.v10l_metal_front_stats(True)[2]
    assert calls[4] == 0   # 最後の段（ピラミッド K）まで GPU で完了していない
    _same(c, g)


def test_gpu_functions_agree_with_libm():
    """実行ごとの自己点検（GPU の log・exp・pow4・pow3 を固定の標本 4×2^18 点で libm と比べる）。bad でないのに libm と違う点が 0。全定義域の全数検証は v62_cr/crver。"""
    ok, why, n_bad = core.v10l_metal_selfcheck()
    if not ok and not sys.platform == 'darwin':
        pytest.skip(why)
    assert ok, why
    assert 0 < n_bad < 0.2 * 4 * (1 << 18)   # 境目に近い点は数 %。0 や全部は保護範囲の判定が壊れている
