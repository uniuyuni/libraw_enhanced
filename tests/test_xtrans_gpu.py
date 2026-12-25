"""Metal 版 X-Trans 3-pass（LIBRAW_ENHANCED_GPU_DEMOSAIC=1）の出力が CPU 版とビット一致することを小さい合成画像で確かめる。
Metal が無ければ skip。"""
import sys
import numpy as np
import pytest

from gpu_demosaic import MAXIMUM, cfa, wrapper

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Metal is macOS only")

DONE = "GPU X-Trans 3-pass demosaic successful"
# X-T5 の配列（0=R, 1=G, 2=B）
XTRANS = np.array([int(c) for c in "110112112110201021112110110112021201"]).reshape(6, 6)


def _cfa(h, w, pattern, seed):
    y, x = np.mgrid[0:h, 0:w]
    return cfa(pattern[y % 6, x % 6], seed)


def _both(img, pattern):
    args = (img, pattern.tolist(), MAXIMUM)
    return wrapper(False).xtrans_demosaic(*args), wrapper(True).xtrans_demosaic(*args)


# 寸法：最小、タイル無し、タイル (114) より小さい、格子 (歩幅 98) の端の前後、64 タイルの束を超える
@pytest.mark.parametrize("h,w", [(2, 2), (22, 300), (23, 25), (60, 113), (117, 121), (197, 293), (216, 213), (900, 1100)])
@pytest.mark.parametrize("shift", [(0, 0), (1, 2), (3, 1), (5, 4)])
def test_gpu_matches_cpu(h, w, shift, monkeypatch, capfd):
    monkeypatch.setenv("LIBRAW_ENHANCED_GPU_DEMOSAIC", "1")
    pattern = np.roll(XTRANS, shift, (0, 1))
    cpu, gpu = _both(_cfa(h, w, pattern, h + w), pattern)
    assert capfd.readouterr().out.count(DONE) == 1          # CPU に戻っていない
    assert np.array_equal(cpu.view(np.uint32), gpu.view(np.uint32))


def test_gpu_is_off_without_the_environment_variable(monkeypatch, capfd):
    monkeypatch.delenv("LIBRAW_ENHANCED_GPU_DEMOSAIC", raising=False)
    _both(_cfa(40, 41, XTRANS, 0), XTRANS)
    assert DONE not in capfd.readouterr().out


@pytest.mark.parametrize("value", [1e-30, 1e-41])            # 二乗が非正規化数になる値と、非正規化数そのもの
def test_tiny_input_falls_back_to_cpu(value, monkeypatch, capfd):
    monkeypatch.setenv("LIBRAW_ENHANCED_GPU_DEMOSAIC", "1")
    img = _cfa(40, 41, XTRANS, 0)
    img[10, 10, XTRANS[10 % 6, 10 % 6]] = value * MAXIMUM
    cpu, gpu = _both(img, XTRANS)
    assert "falling back to CPU" in capfd.readouterr().out
    assert np.array_equal(cpu.view(np.uint32), gpu.view(np.uint32))


# XTRANS_RELAX=1（一部のカーネルだけ FMA 融合・結合則を許す）も同じ出力
def test_relaxed_gpu_matches_cpu(monkeypatch, capfd):
    monkeypatch.setenv("LIBRAW_ENHANCED_GPU_DEMOSAIC", "1")
    monkeypatch.setenv("XTRANS_RELAX", "1")
    cpu, gpu = _both(_cfa(216, 213, XTRANS, 0), XTRANS)
    assert capfd.readouterr().out.count(DONE) == 1
    assert np.array_equal(cpu.view(np.uint32), gpu.view(np.uint32))
