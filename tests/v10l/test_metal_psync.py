"""V10L の psync（nblur → hh → psync）の Metal 版（1 つのコマンドバッファ、psync_model・fill_sync 用）が CPU 版とビット一致すること。
Bayer（周期 2）・X-Trans 風（周期 6）の label、色ごとの平均・全位相の平均、need あり・なし、w を値で渡す・バイトで渡す、複数ジョブ。
Metal が無い環境では skip。"""
import numpy as np
import pytest

lre = pytest.importorskip('libraw_enhanced')
core = lre._core


def _label(H, W, kind):
    if kind == 'bayer':
        t = np.array([[0, 1], [1, 2]], np.uint8)
        return np.tile(t, (H // 2 + 1, W // 2 + 1))[:H, :W].copy()
    t = np.random.default_rng(5).integers(0, 3, (6, 6)).astype(np.uint8)
    t[0, 1] = (t[0, 0] + 1) % 3   # 周期 2 にならないように
    return np.tile(t, (H // 6 + 1, W // 6 + 1))[:H, :W].copy()


def _case(H, W, kind, density, seed):
    rng = np.random.default_rng(seed)
    label = _label(H, W, kind)
    m = rng.random((H, W)) < density
    # 塊にする（実画像の飽和域に近づける）
    if density > 0:
        m |= np.roll(m, 1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    idx2 = np.flatnonzero(m.ravel()).astype(np.int64)
    n2 = idx2.size
    a = [(rng.random(n2, dtype=np.float32) * 6 - 3) for _ in range(3)]
    w = [(rng.random(n2, dtype=np.float32) * (rng.random(n2) < 0.7)) for _ in range(3)]
    return label, idx2, a, w, m


def _run(label, idx2, sites, need, jobs, bycol, metal):
    return core.v10l_psync_sync(label, bycol, idx2, sites, need, jobs, metal)


@pytest.mark.parametrize('kind,shape', [('bayer', (64, 96)), ('bayer', (130, 203)), ('bayer', (301, 499)), ('xtrans', (72, 108)), ('xtrans', (133, 251)),
                                        ('xtrans', (30, 11)), ('bayer', (5, 40)), ('bayer', (9, 3)), ('xtrans', (200, 13))])
@pytest.mark.parametrize('bycol', [False, True])
@pytest.mark.parametrize('density', [0.0003, 0.01, 0.3])
def test_psync_sync_bit_identical(kind, shape, bycol, density):
    H, W = shape
    label, idx2, a, w, m = _case(H, W, kind, density, H * 1000 + W)
    if idx2.size == 0:
        pytest.skip('no sites')
    need = m.astype(np.uint8)
    jobs = [(a[k], w[k], None) for k in range(3)]
    rc, uc = _run(label, idx2, idx2, need, jobs, bycol, False)
    rm, um = _run(label, idx2, idx2, need, jobs, bycol, True)
    assert not uc
    if not um:
        if min(H, W) < 6:   # 周期が 6 になり H か W が P 未満：CPU 版は 0 を返す（Metal は使わない）
            assert all(np.array_equal(rc[k].view(np.uint32), rm[k].view(np.uint32)) for k in range(3))
            return
        pytest.skip('Metal is not available')
    if density >= 0.01:
        assert any(np.abs(rc[k]).max() > 0 for k in range(3))   # 自明な 0 同士の比較ではない
    for k in range(3):
        assert np.array_equal(rc[k].view(np.uint32), rm[k].view(np.uint32)), f'job {k}: max diff {np.abs(rc[k] - rm[k]).max()}'


@pytest.mark.parametrize('kind,shape', [('bayer', (130, 203)), ('xtrans', (133, 251))])
def test_psync_sync_bytes_and_no_need(kind, shape):
    H, W = shape
    label, idx2, a, w, m = _case(H, W, kind, 0.02, 7)
    sat = (np.random.default_rng(1).random((H, W)) < 0.01).astype(np.uint8)
    sites = np.flatnonzero(sat.ravel()).astype(np.int64)
    # fill_sync 型：w をバイト面で、need＝sat、サイトは sat
    jobs = [(a[0], None, sat)]
    rc, uc = _run(label, idx2, sites, sat, jobs, True, False)
    rm, um = _run(label, idx2, sites, sat, jobs, True, True)
    if not um:
        pytest.skip('Metal is not available')
    assert np.array_equal(rc[0].view(np.uint32), rm[0].view(np.uint32))
    # need なし（全画素）
    jobs = [(a[1], w[1], None)]
    rc, _ = _run(label, idx2, idx2, None, jobs, False, False)
    rm, um = _run(label, idx2, idx2, None, jobs, False, True)
    assert um
    assert np.array_equal(rc[0].view(np.uint32), rm[0].view(np.uint32))


# 疎な経路 (idx2 の点だけ)：w_bytes と sites が idx2 の中の時。LOCAL=0 は全面の経路、1 は広くても疎な経路
@pytest.mark.parametrize('local', ['0', '1'])
@pytest.mark.parametrize('ds', [1, 4])
@pytest.mark.parametrize('kind,shape', [('bayer', (130, 203)), ('xtrans', (133, 251)), ('bayer', (301, 499))])
@pytest.mark.parametrize('density', [0.0003, 0.02, 0.9])
def test_psync_sync_sparse_bit_identical(monkeypatch, local, ds, kind, shape, density):
    H, W = shape
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_LOCAL', local)
    label, idx2, a, w, m = _case(H, W, kind, density, 11)
    if idx2.size == 0:
        pytest.skip('no sites')
    sat = (m & (np.random.default_rng(2).random((H, W)) < 0.5)).astype(np.uint8)
    sat.flat[idx2[0]] = 1
    sites = np.flatnonzero(sat.ravel()).astype(np.int64)
    cases = ((sat, sites, [(a[0], None, sat)], True),
             (m.astype(np.uint8), idx2, [(a[k], w[k], None) for k in range(3)], False))
    for need, sit, jobs, bycol in cases:
        cpu, _ = core.v10l_psync_sync(label, bycol, idx2, sit, need, jobs, False, ds)
        gpu, used = core.v10l_psync_sync(label, bycol, idx2, sit, need, jobs, True, ds, True)
        if not used:
            pytest.skip('Metal is not available')
        for k in range(len(jobs)):
            assert np.array_equal(cpu[k].view(np.uint32), gpu[k].view(np.uint32)), f'job {k}: max diff {np.abs(cpu[k] - gpu[k]).max()}'
