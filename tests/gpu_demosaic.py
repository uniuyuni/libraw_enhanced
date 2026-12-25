"""Metal 版デモザイク（test_amaze_gpu.py・test_xtrans_gpu.py）の共通部分。"""
import numpy as np
import pytest

# 先にパッケージを読む（_core を直接読むと、単体で走らせた時に二重登録になる。tests/v10l と同じ）
lre = pytest.importorskip("libraw_enhanced")

MAXIMUM = 16383.0


def wrapper(gpu):
    w = lre._core.LibRawWrapper()
    if "+" not in w.get_device_info():          # "CPU + GPU" のときだけ Metal がある
        pytest.skip("no Metal device")
    w.set_gpu_acceleration(gpu)
    return w


def cfa(ch, seed):
    """乱数、飽和の塊、平坦部、1 画素の縞（AMaZE の Nyquist の経路）を持つ (H,W,3) の CFA。値は CFA の色の ch に置く。"""
    h, w = ch.shape
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    v = rng.integers(0, 16384, (h, w)).astype(np.float32)
    v[(y // 24 + x // 24) % 5 == 0] = MAXIMUM
    flat = (y // 40 + x // 40) % 4 == 1
    v[flat] = 500 + rng.integers(0, 3, flat.sum())
    v[h // 2:, : w // 2] = ((x[h // 2:, : w // 2] & 1) * 9000 + 1000.5)
    img = np.zeros((h, w, 3), np.float32)
    np.put_along_axis(img, ch[..., None], v[..., None], axis=2)
    return img
