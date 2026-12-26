"""LibRaw port behaviour: colour matrix, highlight clipping, white balance, gamma.

All cases run on the CPU with half-size output of a small DNG fixture.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest

import libraw_enhanced as lre

ROOT = Path(__file__).resolve().parents[1]
RAW_FIXTURE = ROOT / "tests" / "fixtures" / "temp" / "GR IIIx Plant.DNG"

pytestmark = pytest.mark.skipif(
    not RAW_FIXTURE.exists(), reason=f"fixture missing: {RAW_FIXTURE}"
)

BASE = dict(
    half_size=True,
    output_bps=32,
    demosaic_algorithm=lre.DemosaicAlgorithm.Linear,
    gamma=(1.0, 1.0),
    use_camera_wb=True,
    use_gpu_acceleration=False,
)


@pytest.fixture(scope="module")
def raw():
    with lre.imread(str(RAW_FIXTURE)) as r:
        yield r


def develop(raw, **kwargs):
    return raw.postprocess(**{**BASE, **kwargs})


@pytest.mark.parametrize(
    "space",
    [
        lre.ColorSpace.sRGB,
        lre.ColorSpace.ProPhotoRGB,
        lre.ColorSpace.ACEScg,
        lre.ColorSpace.Rec2020,
    ],
)
def test_neutral_stays_neutral_through_output_matrix(raw, space):
    camera = develop(raw, output_color=lre.ColorSpace.Raw).reshape(-1, 3)[::97]
    output = develop(raw, output_color=space).reshape(-1, 3)[::97]

    matrix = np.linalg.lstsq(camera, output, rcond=None)[0].T

    assert not np.allclose(matrix, np.eye(3), atol=1e-3)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-4)


def test_saturation_threshold_is_measured_before_white_balance(raw):
    # maximum / data_maximum comes from the black-subtracted integer data, so
    # it does not move with the white balance multipliers.
    develop(raw, use_camera_wb=True)
    with_camera_wb = raw.get_threshold()
    develop(raw, use_camera_wb=False)
    without_camera_wb = raw.get_threshold()

    assert with_camera_wb == without_camera_wb
    assert 0.5 < with_camera_wb <= 1.0


def test_highlight_clip_and_unclip(raw):
    clipped = develop(raw, output_color=lre.ColorSpace.Raw)
    unclipped = develop(
        raw, output_color=lre.ColorSpace.Raw, highlight_mode=lre.HighlightMode.Unclip
    )

    # Clip stops every channel at the white level (1.0 = green saturation),
    # Unclip keeps the white-balanced red/blue above it.
    assert float(clipped.max()) <= 1.0 + 1e-6
    assert float(unclipped.max()) > 1.0

    # Below half the white level no site (a green pixel averages two) reaches
    # saturation, so both modes are identical there.
    far = unclipped.max(axis=2) < 0.49
    np.testing.assert_array_equal(clipped[far], unclipped[far])


def test_highlight_blend_is_rejected(raw):
    with pytest.raises(lre._core.LibRawError, match="Blend"):
        develop(raw, highlight_mode=lre.HighlightMode.Blend)


@pytest.mark.parametrize("gpu", [False, True])
def test_highlight_modes_above_3_equal_rebuild(raw, gpu):
    kw = dict(output_color=lre.ColorSpace.Raw, use_gpu_acceleration=gpu,
              axial_ca_correction=True, defringe=True)
    rebuild = develop(raw, highlight_mode=lre.HighlightMode.Rebuild, **kw)
    level = raw.chroma_reference_level

    for mode in (4, 5, 6, 9, 10):
        np.testing.assert_array_equal(develop(raw, highlight_mode=mode, **kw), rebuild)
        assert raw.chroma_reference_level == level


def test_highlight_mode_above_3_warns_once(raw, monkeypatch):
    monkeypatch.setattr(lre.high_level_api, "_warned_highlight_mode", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        develop(raw, highlight_mode=3)
        assert not caught
        develop(raw, highlight_mode=5)
        develop(raw, highlight_mode=6)

    assert [w.category for w in caught] == [UserWarning]
    assert "behaves like 3" in str(caught[0].message)


def test_green_matching_is_opt_in_and_skipped_in_half_size(raw):
    full = dict(half_size=False, output_color=lre.ColorSpace.Raw)
    default = develop(raw, **full)
    matched = develop(raw, green_matching=True, **full)

    np.testing.assert_array_equal(default, develop(raw, green_matching=False, **full))
    assert not np.array_equal(default, matched)

    half = dict(half_size=True, output_color=lre.ColorSpace.Raw)
    np.testing.assert_array_equal(
        develop(raw, **half), develop(raw, green_matching=True, **half)
    )


def libraw_gamma_curve(power, slope):
    """Port of LibRaw gamma_curve(1/power, slope): returns encode(x)."""
    g0, ts = 1.0 / power, slope
    g2 = g3 = g4 = 0.0
    bnd = [0.0, 0.0]
    bnd[int(ts >= 1)] = 1.0
    if ts and (ts - 1) * (g0 - 1) <= 0:
        for _ in range(48):
            g2 = (bnd[0] + bnd[1]) / 2
            bnd[int((g2 / ts) ** -g0 / g0 - 1 / g0 - 1 / g2 > -1)] = g2
        g3, g4 = g2 / ts, g2 * (1 / g0 - 1)
    return lambda x: np.where(x < g3, x * ts, x**g0 * (1 + g4) - g4)


@pytest.mark.parametrize("power, slope", [(2.222, 4.5), (2.4, 12.92)])
def test_slope_gamma_matches_libraw_gamma_curve(raw, power, slope):
    linear = develop(raw, output_color=lre.ColorSpace.sRGB)
    encoded = develop(raw, output_color=lre.ColorSpace.sRGB, gamma=(power, slope))

    positive = linear > 0
    np.testing.assert_allclose(
        encoded[positive],
        libraw_gamma_curve(power, slope)(linear[positive]),
        rtol=0,
        atol=2e-5,
    )
    # The curve is monotonic: ordering of the linear values is preserved.
    order = np.argsort(linear[positive][::997])
    assert np.all(np.diff(encoded[positive][::997][order]) >= -1e-6)


@pytest.mark.parametrize(
    "user_flip, turns", [(3, 2), (5, 1), (6, -1), (90, -1), (270, 1)]
)
def test_user_flip_rotates_like_rawpy(raw, user_flip, turns):
    base = develop(raw, output_color=lre.ColorSpace.Raw)
    flipped = develop(raw, output_color=lre.ColorSpace.Raw, user_flip=user_flip)

    # np.rot90: positive turns are counter-clockwise
    np.testing.assert_array_equal(flipped, np.rot90(base, turns))
    geometry = raw.get_output_geometry(half_size=True)
    assert (geometry["height"], geometry["width"]) == flipped.shape[:2]


def test_bayer_half_size_bins_each_2x2_block_without_interpolation(raw):
    kw = dict(output_color=lre.ColorSpace.Raw, use_camera_wb=True)
    half = develop(raw, half_size=True, **kw)
    mosaic = develop(raw, preprocess=True, half_size=True, **kw)  # full-size mosaic

    # Mosaic of the GR IIIx: RGGB-type 2x2 blocks; each site carries one channel.
    height, width = half.shape[:2]
    assert mosaic.shape[:2] == (2 * height, 2 * width)
    blocks = mosaic[: 2 * height, : 2 * width].reshape(height, 2, width, 2, 3)
    red = blocks[..., 0].sum(axis=(1, 3))
    green = blocks[..., 1].sum(axis=(1, 3)) / 2
    blue = blocks[..., 2].sum(axis=(1, 3))
    expected = np.stack([red, green, blue], axis=-1)

    # The preprocess output is scaled by the bit depth, the pixel output by the
    # white level: they differ by one constant factor.
    mask = expected > 0.02
    ratio = half[mask] / expected[mask]
    assert np.std(ratio) / np.mean(ratio) < 1e-4


def test_xtrans_half_size_averages_full_size_demosaic():
    fixture = ROOT / "tests" / "fixtures" / "X-T4 Sakura.RAF"
    if not fixture.exists():
        pytest.skip(f"fixture missing: {fixture}")

    kw = dict(output_color=lre.ColorSpace.Raw)
    with lre.imread(str(fixture)) as xtrans:
        half = develop(xtrans, half_size=True, **kw)
        full = develop(xtrans, half_size=False, **kw)

    height, width = half.shape[:2]
    averaged = full[: 2 * height, : 2 * width].reshape(height, 2, width, 2, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(half, averaged, rtol=0, atol=1e-6)


def test_user_wb_is_honoured_and_default_keeps_daylight_wb(raw):
    kw = dict(use_camera_wb=False, output_color=lre.ColorSpace.Raw)
    default = develop(raw, **kw)
    ones = develop(raw, user_wb=(1, 1, 1, 1), **kw)
    double_red = develop(raw, user_wb=(2, 1, 1, 1), **kw)

    # Without user_wb the file's daylight multipliers apply, not (1,1,1,1).
    assert not np.allclose(default, ones)
    # user_wb reaches the pipeline: red scales by its multiplier.
    np.testing.assert_allclose(double_red[..., 0], 2 * ones[..., 0], rtol=1e-5)
    np.testing.assert_array_equal(double_red[..., 1:], ones[..., 1:])


def test_parameters_do_not_persist_between_calls(raw):
    kw = dict(output_color=lre.ColorSpace.Raw)
    before = develop(raw, **kw)
    changed = develop(raw, user_sat=3000, user_black=300, no_auto_scale=True, **kw)
    after = develop(raw, **kw)

    assert not np.array_equal(before, changed)
    np.testing.assert_array_equal(before, after)


def test_bright_and_exp_shift_scale_linear_output(raw):
    kw = dict(output_color=lre.ColorSpace.Raw)
    base = develop(raw, **kw)

    np.testing.assert_allclose(develop(raw, bright=2, **kw), 2 * base, rtol=1e-6)
    np.testing.assert_allclose(develop(raw, exp_shift=0.5, **kw), 0.5 * base, rtol=1e-6)
