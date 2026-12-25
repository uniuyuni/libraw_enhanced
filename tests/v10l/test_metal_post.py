"""V10L post の sepE（delta_bar・lattice・spread の 3 色まとめ）の Metal 版が CPU 版とビット一致すること（点の計算は LIBRAW_ENHANCED_V10L_POST_F32=0 で CPU）。
点の計算も GPU（float-float）でする既定の経路は、CPU 版との差が丸め程度であること。
post は sepE の入力・出力を共有メモリで直接やり取りするだけで、ぼかしは f32 の和（段 1 前半と同じ核）なので CPU とビット一致する。
v10l_post を use_metal=False / True で走らせ、P・V1 が同じビット。Bayer・X-Trans 風、小さい面・細い帯、PD（bn あり＝案 H と局所 β）も。
Metal が無い環境では skip。"""
import numpy as np
import pytest

lre = pytest.importorskip('libraw_enhanced')
core = lre._core
if not hasattr(core, 'v10l_metal_front_stats'):
    pytest.skip('libraw_enhanced._core に v10l_metal_front_stats が無い', allow_module_level=True)
from test_metal_front import _scene


def _inputs(kind, H, W, density, seed):
    m, label, s, sat, bn = _scene(H, W, kind, density, seed)
    if sat.sum() == 0:
        pytest.skip('no saturation')
    r = core.v10l_stage1(m, label, s, sat, bn, False)
    if r['no_sat']:
        pytest.skip('no_sat')
    rng = np.random.default_rng(seed)
    V6s = (bn * (0.3 + 0.7 * rng.random((H, W, 3), dtype=np.float32))).astype(np.float32)
    return m, label, s, sat, bn, r, V6s


def _both(kind, H, W, density, seed, pd):
    m, label, s, sat, bn, r, V6s = _inputs(kind, H, W, density, seed)
    core.v10l_metal_front_stats(True)
    args = (V6s, m, label, s, sat, r['idx'], r['idx2'], r['l'], r['delta'])
    kw = dict(bn=bn) if pd else {}
    c = core.v10l_post(*args, **kw, use_metal=False)
    core.v10l_metal_front_stats(True)
    g = core.v10l_post(*args, **kw, use_metal=True)
    calls = core.v10l_metal_front_stats(True)[2]
    return c, g, calls


@pytest.mark.parametrize('pd', [False, True])
@pytest.mark.parametrize('kind,shape', [('bayer', (64, 96)), ('bayer', (130, 203)), ('xtrans', (72, 108)), ('xtrans', (133, 251)),
                                        ('bayer', (33, 9)), ('bayer', (9, 33)), ('bayer', (5, 700)), ('xtrans', (200, 13))])
@pytest.mark.parametrize('density', [0.2, 1.0])
def test_post_metal_bit_identical(kind, shape, density, pd, monkeypatch):
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_POST_F32', '0')
    H, W = shape
    c, g, calls = _both(kind, H, W, density, H * 1000 + W, pd)
    if calls[1] == 0:
        pytest.skip('Metal is not available')
    for i in (0, 1):
        a, b = np.ascontiguousarray(c[i]), np.ascontiguousarray(g[i])
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), f'{"PV"[i]}: n_diff={int((a.view(np.uint32) != b.view(np.uint32)).sum())}'


@pytest.mark.parametrize('pd', [False, True])
def test_post_forced_failure_falls_back_bit_identically(pd, monkeypatch):
    """post の Metal 処理が失敗（LIBRAW_ENHANCED_V10L_POST_FAIL=1）したら 1 行ログを出して CPU 版（密な面の sep_e）で続け、出力は CPU 版とビット一致する。"""
    m, label, s, sat, bn, r, V6s = _inputs('bayer', 130, 203, 0.5, 11)
    args = (V6s, m, label, s, sat, r['idx'], r['idx2'], r['l'], r['delta'])
    kw = dict(bn=bn) if pd else {}
    c = core.v10l_post(*args, **kw, use_metal=False)
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_POST_FAIL', '1')
    core.v10l_metal_front_stats(True)
    g = core.v10l_post(*args, **kw, use_metal=True)
    assert core.v10l_metal_front_stats(True)[2][1] == 0   # post の sepE は 1 回も GPU で完了していない
    for i in (0, 1):
        a, b = np.ascontiguousarray(c[i]), np.ascontiguousarray(g[i])
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize('kind,shape', [('bayer', (130, 203)), ('xtrans', (133, 251)), ('bayer', (5, 700))])
def test_pd_fill_sparse_sepe_matches_cpu(kind, shape, monkeypatch):
    """pd_fill の N1L の sepE（疎な Metal 版）が、Metal 無し（POST_METAL=0）・強制失敗（POST_FAIL=1）の CPU 版とビット一致する。"""
    H, W = shape
    m, label, s, sat, bn, r, _ = _inputs(kind, H, W, 0.5, H * 7 + W)
    args = (m, label, s, sat, bn, r['idx2'], r['l'], r['x'])
    core.v10l_metal_front_stats(True)
    g = core.v10l_pd_fill(*args, use_metal=True)
    if core.v10l_metal_front_stats(True)[2][1] == 0:
        pytest.skip('Metal is not available')
    for env, val in (('LIBRAW_ENHANCED_V10L_POST_METAL', '0'), ('LIBRAW_ENHANCED_V10L_POST_FAIL', '1')):
        monkeypatch.setenv(env, val)
        c = core.v10l_pd_fill(*args, use_metal=True)
        monkeypatch.delenv(env)
        for i in (0, 1):
            a, b = np.ascontiguousarray(c[i]), np.ascontiguousarray(g[i])
            assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), f'{env}: pd_fill output {i} differs'


@pytest.mark.parametrize('kind,shape,density', [('bayer', (130, 203), 0.05), ('xtrans', (133, 251), 0.5), ('bayer', (301, 499), 0.002)])
def test_psync_fast_switch(kind, shape, density, monkeypatch):
    """post の同期除去は既定で近似（未設定と 1 は同じ出力）、LIBRAW_ENHANCED_V10L_PSYNC_FAST=0 で厳密。どちらも CPU と Metal はビット一致（点の計算は CPU）。"""
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_POST_F32', '0')
    H, W = shape
    m, label, s, sat, bn, r, V6s = _inputs(kind, H, W, density, H * 1000 + W)
    args = (V6s, m, label, s, sat, r['idx'], r['idx2'], r['l'], r['delta'])
    run = lambda metal: [np.ascontiguousarray(a).view(np.uint32) for a in core.v10l_post(*args, bn=bn, use_metal=metal)[:2]]
    same = lambda x, y: all(np.array_equal(a, b) for a, b in zip(x, y))
    monkeypatch.delenv('LIBRAW_ENHANCED_V10L_PSYNC_FAST', raising=False)
    default = run(False)
    assert same(default, run(True))
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_PSYNC_FAST', '1')
    assert same(default, run(False))
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_PSYNC_FAST', '0')
    exact = run(False)
    assert not same(default, exact)
    assert same(exact, run(True))


@pytest.mark.parametrize('pd', [False, True])
@pytest.mark.parametrize('kind,shape', [('bayer', (130, 203)), ('xtrans', (133, 251)), ('bayer', (5, 700)), ('bayer', (200, 13))])
def test_post_gpu_points_close_to_cpu(kind, shape, pd, monkeypatch):
    """post の点の計算を GPU にした既定の経路（P・V1）が CPU（double）版と丸め差の範囲（2e-6）にある。"""
    monkeypatch.delenv('LIBRAW_ENHANCED_V10L_POST_F32', raising=False)
    monkeypatch.delenv('LIBRAW_ENHANCED_V10L_POST_METAL', raising=False)
    H, W = shape
    c, g, calls = _both(kind, H, W, 1.0, H * 1000 + W, pd)
    if calls[1] == 0:
        pytest.skip('Metal is not available')
    assert 'gpu_f32' in g[2] and 'gpu_f32' not in c[2]
    for i in (0, 1):
        assert np.abs(np.asarray(c[i]) - np.asarray(g[i])).max() <= 2e-6, 'PV'[i]
