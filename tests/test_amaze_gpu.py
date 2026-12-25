"""Metal 版 AMaZE（既定で使う。LIBRAW_ENHANCED_GPU_DEMOSAIC=0 で CPU）の出力が CPU 版とビット一致することを小さい合成画像で確かめる。
Metal が無ければ skip。"""
import sys
import numpy as np
import pytest

from gpu_demosaic import MAXIMUM, cfa, wrapper

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Metal is macOS only")

DONE = "GPU AMaZE demosaic completed"


def _cfa(h, w, filters, seed):
    y, x = np.mgrid[0:h, 0:w]
    ch = (filters >> ((((y << 1) & 14) | (x & 1)) << 1)) & 3
    return cfa(np.where(ch == 3, 1, ch), seed)


def _both(img, filters):
    args = (img, filters, [2.1, 1.0, 1.55, 1.0], MAXIMUM)
    return wrapper(False).amaze_demosaic(*args), wrapper(True).amaze_demosaic(*args)


# 寸法：最小、タイル (160) より小さい、128 の倍数の前後、64 タイルの束を超える
@pytest.mark.parametrize("h,w", [(2, 2), (33, 35), (255, 273), (257, 239), (900, 1100)])
@pytest.mark.parametrize("filters", [0x94949494, 0x16161616, 0x61616161, 0x49494949])
def test_gpu_matches_cpu(h, w, filters, monkeypatch, capfd):
    monkeypatch.setenv("LIBRAW_ENHANCED_GPU_DEMOSAIC", "1")
    cpu, gpu = _both(_cfa(h, w, filters, h + w), filters)
    assert capfd.readouterr().out.count(DONE) == 1          # CPU に戻っていない
    assert np.array_equal(cpu.view(np.uint32), gpu.view(np.uint32))


def test_gpu_is_on_by_default(monkeypatch, capfd):
    monkeypatch.delenv("LIBRAW_ENHANCED_GPU_DEMOSAIC", raising=False)
    _both(_cfa(33, 35, 0x94949494, 0), 0x94949494)
    assert capfd.readouterr().out.count(DONE) == 1


def test_gpu_is_off_with_zero(monkeypatch, capfd):
    monkeypatch.setenv("LIBRAW_ENHANCED_GPU_DEMOSAIC", "0")
    _both(_cfa(33, 35, 0x94949494, 0), 0x94949494)
    assert DONE not in capfd.readouterr().out


@pytest.mark.parametrize("value", [1e-30, 1e-41])            # 二乗が非正規化数になる値と、非正規化数そのもの
def test_tiny_input_falls_back_to_cpu(value, monkeypatch, capfd):
    monkeypatch.setenv("LIBRAW_ENHANCED_GPU_DEMOSAIC", "1")
    img = _cfa(33, 35, 0x94949494, 0)
    img[10, 10, 0] = value * MAXIMUM
    cpu, gpu = _both(img, 0x94949494)
    assert "falling back to CPU" in capfd.readouterr().out
    assert np.array_equal(cpu.view(np.uint32), gpu.view(np.uint32))
