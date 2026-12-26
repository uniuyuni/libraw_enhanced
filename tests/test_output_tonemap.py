"""整数出力の局所ハイライト肩（core/output_tonemap.*）。

正解は参照実装 tools/highlight_recovery/prototypes/v116_output_tonemap/otm.py の
k=0.6・alpha=0.7・上限 0.95・W=+2EV（比較ページの B = k60c95）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

lre = pytest.importorskip("libraw_enhanced")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "tools/highlight_recovery/prototypes/v116_output_tonemap"))
import otm  # noqa: E402

B = dict(k=0.6, ceil=0.95)

RAW = Path(__file__).resolve().parent / "fixtures" / "temp" / "GR IIIx Plant.DNG"


def tonemap(image, gpu=False):
    wrapper = lre._core.LibRawWrapper()
    wrapper.set_gpu_acceleration(gpu)
    return wrapper.output_tonemap(np.asarray(image, np.float32))


def synthetic(height, width, seed=0):
    """暗部から W の外まで、縁をまたぐ段差とノイズ、有彩色を含む線形画像。"""
    rng = np.random.default_rng(seed)
    ramp = 2.0 ** np.linspace(-5, 3, width, dtype=np.float32)
    n = np.tile(ramp, (height, 1))
    n[: height // 3, : width // 4] = 6.0
    n[-height // 4:, -width // 5:] = 0.02
    n *= 1 + 0.2 * rng.standard_normal(n.shape, dtype=np.float32)
    rgb = n[..., None] * np.array([1.0, 0.7, 0.4], np.float32)
    return (rgb * rng.uniform(0.6, 1.0, rgb.shape)).astype(np.float32)


# 8x8 未満、4 の倍数でない大きさ、半径が 2 より大きくなる大きさ（max/1000 の偶数丸め 2.5 -> 2 を含む）
@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (257, 403), (64, 2500), (3700, 61)])
def test_cpu_matches_reference(shape):
    x = synthetic(*shape)
    assert np.abs(tonemap(x) - otm.apply(x, **B)).max() <= 1e-4


def test_max_le_1_with_nonfinite():
    rng = np.random.default_rng(1)
    x = (10.0 ** rng.uniform(-4, 4, (65, 97, 3))).astype(np.float32)
    x *= np.where(rng.random(x.shape) < 0.1, -1, 1)
    x.reshape(-1)[::7] = np.nan
    x.reshape(-1)[1::11] = np.inf
    x.reshape(-1)[2::13] = -np.inf
    y = tonemap(x)
    assert np.isfinite(y).all() and y.max() <= 1.0
    # 負の大きな値は整数出力で 0 になるので、表示範囲で比べる
    assert np.abs(np.clip(y, 0, 1) - np.clip(otm.apply(x, **B), 0, 1)).max() <= 1e-4


def test_flat_white_is_ceil():
    for level in (4.0, 100.0):
        y = tonemap(np.full((40, 56, 3), level, np.float32))
        assert np.abs(y - 0.95).max() <= 1e-6


def test_dark_is_bit_identical():
    rng = np.random.default_rng(2)
    x = rng.uniform(-0.05, 0.6, (300, 700, 3)).astype(np.float32)
    assert np.array_equal(tonemap(x), x)
    bright = x.copy()
    bright[:, 500:] = 3.0
    # 明部から十分離れた暗部もそのまま
    assert np.array_equal(tonemap(bright)[:, :400], x[:, :400])


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (257, 403), (64, 2500), (3700, 61)])
def test_gpu_matches_cpu_including_edges(shape, capfd):
    if not lre.is_apple_silicon():
        pytest.skip("Metal が無い")
    x = synthetic(*shape, seed=3)
    x[0, :] = 20.0  # 縁の窓（個数の正規化）が効く値
    x[:, -1] = 3.0
    gpu = tonemap(x, gpu=True)
    assert "GPU output tone map completed" in capfd.readouterr().out
    diff = np.abs(gpu - tonemap(x))
    assert diff.max() <= 1e-4
    edges = np.concatenate([diff[0].ravel(), diff[-1].ravel(), diff[:, 0].ravel(), diff[:, -1].ravel()])
    assert edges.max() <= 1e-4


def test_gpu_dark_identity_and_nonfinite():
    if not lre.is_apple_silicon():
        pytest.skip("Metal が無い")
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 0.6, (131, 203, 3)).astype(np.float32)
    assert np.array_equal(tonemap(x, gpu=True), x)
    y = x.copy()
    y[::5, ::3] = np.nan
    y[1::7, ::2] = np.inf
    y[2::11, 1::4] = -np.inf
    out = tonemap(y, gpu=True)
    assert np.isfinite(out).all() and out.max() <= 1.0
    assert np.abs(out - tonemap(y)).max() <= 1e-4


def srgb16(linear):
    """ライブラリの 16bit 出力と同じ順（sRGB ガンマ -> [0,1] -> 丸め）。"""
    v = np.where(linear <= 0.0031308, 12.92 * linear,
                 1.055 * np.power(np.maximum(linear, 0.0031308), 1 / 2.4) - 0.055)
    return np.round(np.clip(v, 0, 1) * 65535).astype(np.int32)


@pytest.mark.skipif(not RAW.exists(), reason=f"fixture missing: {RAW}")
def test_postprocess_applies_to_integer_rebuild_only():
    with lre.imread(str(RAW)) as raw:
        def develop(mode=3, bps=16, gamma=(1.0, 1.0), **kw):
            return raw.postprocess(half_size=True, use_camera_wb=True, use_gpu_acceleration=False,
                                   demosaic_algorithm=lre.DemosaicAlgorithm.Linear,
                                   highlight_mode=mode, output_bps=bps, gamma=gamma,
                                   exp_shift=2.0, **kw)

        linear = develop(bps=32)
        assert linear.max() > 1.0
        # float 出力は引数によらず同じ
        assert np.array_equal(develop(bps=32, output_tonemap=False), linear)
        # 切ると float を [0,1] に切って量子化しただけ
        off = develop(output_tonemap=False)
        assert np.array_equal(off, (np.clip(linear, 0, 1) * 65535 + 0.5).astype(np.uint16))
        # 既定は float の結果に肩を掛けて量子化したもの
        on = develop()
        assert np.array_equal(on, (np.clip(tonemap(linear), 0, 1) * 65535 + 0.5).astype(np.uint16))
        assert not np.array_equal(on, off)
        # 8bit にも掛かる。ガンマの前に掛かるので、sRGB の出力は参照実装と一致する
        assert not np.array_equal(develop(bps=8), develop(bps=8, output_tonemap=False))
        encoded = develop(gamma=(0.0, 0.0)).astype(np.int32)
        assert np.abs(encoded - srgb16(otm.apply(linear, **B))).max() <= 8
        # 4 以上は 3 と同じ。mode 0/1 には掛けない
        with pytest.warns(UserWarning):
            lre.high_level_api._warned_highlight_mode = False
            assert np.array_equal(develop(mode=4), on)
        for mode in (0, 1):
            assert np.array_equal(develop(mode=mode), develop(mode=mode, output_tonemap=False))
