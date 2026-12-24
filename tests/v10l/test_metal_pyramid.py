"""V10L 段 1 のピラミッド（5.6）の Metal 版が CPU 版とビット一致すること。Metal が無い環境（Metal 版が使われない）では skip。
- 小さい合成入力：Bayer（2 の倍数）・X-Trans（6 の倍数）の形、9 レベルの途中で H か W が 1 になる形、1 画素・細い帯。
- 実 RAW（IMGP1233 new・X-T5 Room day3）：use_gpu_acceleration=False、True で METAL=0、True で METAL=1（段 1 を GPU に置いたまま流す版）のどれも
  V10L 出力（デバッグ出口の V1）が CPU とビット一致。slow。（METAL=1 の log・exp・pow は GPU の float-float 関数＋境目付近だけ CPU の libm。）
  比較は pyramid 以外の GPU 段（defringe・軸上色収差）を含まないよう、V10L の V1 で行う。"""
import os
from pathlib import Path

import numpy as np
import pytest

lre = pytest.importorskip('libraw_enhanced')
core = lre._core


def _planes(H, W, nplanes, seed):
    rng = np.random.default_rng(seed)
    a = rng.random((H, W), dtype=np.float32)
    a[rng.random((H, W)) < 0.3] = 0  # a=0 の面（確信度 0 の所）も混ぜる
    ch = [rng.random((H, W), dtype=np.float32) for _ in range(nplanes - 1)]
    return [a] + ch


def _run(planes, idx, use_metal):
    return core.v10l_pyramid(planes, idx, use_metal)


@pytest.mark.parametrize('shape', [(64, 96), (66, 96), (37, 53), (301, 499), (1, 1), (1, 200), (200, 1), (2, 3), (3, 2), (2, 2), (4, 6), (5, 700), (700, 5), (8, 8)])
@pytest.mark.parametrize('nplanes', [2, 3])
def test_metal_pyramid_bit_identical(shape, nplanes):
    H, W = shape
    planes = _planes(H, W, nplanes, seed=H * 1000 + W)
    idx = np.arange(H * W, dtype=np.int64)
    qc, used_c = _run(planes, idx, False)
    qm, used_m = _run(planes, idx, True)
    assert not used_c
    if not used_m:
        pytest.skip('Metal is not available')
    assert qc.shape == qm.shape == (nplanes, H * W)
    assert np.array_equal(qc.view(np.uint64), qm.view(np.uint64))


@pytest.mark.parametrize('shape', [(64, 96), (37, 53), (1, 200), (3, 2)])
def test_stage1_half_only_when_requested(shape, monkeypatch):
    """LIBRAW_ENHANCED_V10L_STAGE1_HALF=1（最も細かい段を 1/2 解像度で）は指定した時だけ使い、その時も Metal 版は CPU 版とビット一致。"""
    H, W = shape
    planes = _planes(H, W, 3, seed=7)
    idx = np.arange(H * W, dtype=np.int64)
    monkeypatch.delenv('LIBRAW_ENHANCED_V10L_STAGE1_HALF', raising=False)
    exact, _ = _run(planes, idx, False)
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_STAGE1_HALF', '1')
    qc, _ = _run(planes, idx, False)
    assert np.isfinite(qc).all()
    if H > 2 and W > 2: assert not np.array_equal(qc, exact)
    qm, used_m = _run(planes, idx, True)
    if not used_m:
        pytest.skip('Metal is not available')
    assert np.array_equal(qc.view(np.uint64), qm.view(np.uint64))


def test_metal_disabled_flag_uses_cpu():
    planes = _planes(16, 16, 2, 1)
    _, used = _run(planes, np.arange(256, dtype=np.int64), False)
    assert not used


# ---- 実 RAW ----
DAILY = Path.home() / 'Prototype' / 'highlight-daily-20261202'
RAWS = {  # Bayer（Pentax）と X-Trans（X-T5）
    'IMGP1233': Path(os.environ.get('V10L_METAL_RAW_BAYER', DAILY / 'bayer_new' / 'raw' / 'IMGP1233.PEF')),
    'X-T5 Room': Path(os.environ.get('V10L_METAL_RAW_XTRANS', DAILY / 'inputs' / 'raw_restore' / 'DSCF0807.RAF')),
}


def _v1(path, use_gpu, metal, monkeypatch):
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L', '1')
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_DEBUG', '1')
    if metal is None: monkeypatch.delenv('LIBRAW_ENHANCED_V10L_METAL', raising=False)
    else: monkeypatch.setenv('LIBRAW_ENHANCED_V10L_METAL', metal)
    core.v10l_clear_debug()
    with lre.imread(str(path)) as d:
        d.postprocess(demosaic_algorithm=lre.DemosaicAlgorithm.AMaZE, output_bps=32, use_camera_wb=True, gamma=(1.0, 1.0),
                      half_size=False, highlight_mode=3, use_gpu_acceleration=use_gpu, output_color=lre.ColorSpace.Raw)
    return np.ascontiguousarray(core.v10l_last_debug()['V1'])


@pytest.mark.slow
@pytest.mark.parametrize('name', list(RAWS))
def test_metal_v1_matches_cpu_on_real_raw(name, monkeypatch, capfd):
    path = RAWS[name]
    if not path.exists():
        pytest.skip(f'RAW missing: {path}')
    cpu = _v1(path, False, None, monkeypatch)
    gpu_off = _v1(path, True, '0', monkeypatch)   # use_gpu_acceleration=True でも METAL=0 なら CPU のピラミッド
    capfd.readouterr()
    core.v10l_metal_front_stats(True)
    gpu = _v1(path, True, None, monkeypatch)
    assert core.v10l_metal_front_stats(True)[2][4] == 1   # 段 1 の GPU 版が最後（ピラミッド K）まで動いた（途中で CPU に戻っていない）
    assert np.array_equal(cpu.view(np.uint32), gpu_off.view(np.uint32))
    assert np.array_equal(cpu.view(np.uint32), gpu.view(np.uint32))
