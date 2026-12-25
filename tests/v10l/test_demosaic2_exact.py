"""V10L の厳密な 2 回目のデモザイク（入力が変わったタイルだけをやり直す）は、全面の実行とビット一致。
小さい合成モザイクで、Bayer（CPU は矩形の切り出し、GPU は Metal のタイル）と X-Trans 3 パスを確かめる。"""
import re

import numpy as np
import pytest

lre = pytest.importorskip('libraw_enhanced')

MAXIMUM = 16383.0
XTRANS = [[1, 1, 0, 1, 1, 2], [1, 1, 2, 1, 1, 0], [2, 0, 1, 0, 2, 1], [1, 1, 2, 1, 1, 0], [1, 1, 0, 1, 1, 2], [0, 2, 1, 2, 0, 1]]
RGGB, FILTERS_XTRANS = 0x94949494, 9


def _mosaic(v, filters):
    """(H,W) の値を CFA の色の ch に置いた (H,W,3)。"""
    y, x = np.mgrid[0:v.shape[0], 0:v.shape[1]]
    if filters == FILTERS_XTRANS:
        c = np.array(XTRANS)[y % 6, x % 6]
    else:
        c = (filters >> ((((y << 1) & 14) | (x & 1)) << 1)) & 3
        c = np.where(c == 3, 1, c)
    img = np.zeros((*v.shape, 3), np.float32)
    np.put_along_axis(img, c[..., None], v[..., None], axis=2)
    return img


@pytest.mark.parametrize('filters,gpu', [(FILTERS_XTRANS, False), (RGGB, False), (RGGB, True)])
def test_changed_tiles_match_full_run(filters, gpu, capfd):
    wrapper = lre._core.LibRawWrapper()
    if not hasattr(wrapper, 'demosaic2_tiles'): pytest.skip('arm64 only')
    wrapper.set_gpu_acceleration(gpu)
    v = np.random.default_rng(1).integers(0, 16000, (400, 500)).astype(np.float32)
    w = v.copy()
    w[60:90, 80:120] = MAXIMUM
    w[398, 3] = MAXIMUM   # 画像の端（端の処理を持つタイル）
    tiled, full, first = wrapper.demosaic2_tiles(_mosaic(v, filters), _mosaic(w, filters), filters, XTRANS,
                                                 [2.1, 1.0, 1.55, 1.0], MAXIMUM)
    out = capfd.readouterr().out
    if 'GPU AMaZE demosaic failed' in out: pytest.skip('Metal rejected the input')
    n, total = map(int, re.search(r'demosaic2: (\d+)/(\d+) tiles changed', out).groups())
    assert 0 < n < total
    assert not np.array_equal(full, first)
    np.testing.assert_array_equal(tiled, full)
