"""Metal 版 AMaZE（既定で使う。LIBRAW_ENHANCED_GPU_DEMOSAIC=0 で CPU）の出力が CPU 版とビット一致することを小さい合成画像で確かめる。
Metal が無ければ skip。"""
import sys
import numpy as np
import pytest

# 先にパッケージを読む（_core を直接読むと、単体で走らせた時に二重登録になる。tests/v10l と同じ）
lre = pytest.importorskip("libraw_enhanced")

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Metal is macOS only")

MAXIMUM = 16383.0
DONE = "GPU AMaZE demosaic completed"


def _wrapper(gpu):
    w = lre._core.LibRawWrapper()
    if "+" not in w.get_device_info():          # "CPU + GPU" のときだけ Metal がある
        pytest.skip("no Metal device")
    w.set_gpu_acceleration(gpu)
    return w


def _cfa(h, w, filters, seed):
    """乱数、飽和の塊、平坦部、1 画素の縞（Nyquist の経路）を持つ (H,W,3) の CFA。値は CFA の色の ch に置く。"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    v = rng.integers(0, 16384, (h, w)).astype(np.float32)
    v[(y // 24 + x // 24) % 5 == 0] = MAXIMUM
    flat = (y // 40 + x // 40) % 4 == 1
    v[flat] = 500 + rng.integers(0, 3, flat.sum())
    v[h // 2:, : w // 2] = ((x[h // 2:, : w // 2] & 1) * 9000 + 1000.5)
    ch = (filters >> ((((y << 1) & 14) | (x & 1)) << 1)) & 3
    img = np.zeros((h, w, 3), np.float32)
    np.put_along_axis(img, np.where(ch == 3, 1, ch)[..., None], v[..., None], axis=2)
    return img


def _both(img, filters):
    args = (img, filters, [2.1, 1.0, 1.55, 1.0], MAXIMUM)
    return _wrapper(False).amaze_demosaic(*args), _wrapper(True).amaze_demosaic(*args)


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
