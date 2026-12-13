"""LibRaw port behaviour: colour matrix, highlight clipping, white balance, gamma.

All cases run on the CPU with half-size output of a small DNG fixture.
"""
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

    # Away from saturation (demosaic reaches two sites) both modes are identical.
    bright = np.pad(unclipped.max(axis=2) >= 0.98, 2)
    near = np.zeros_like(bright)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            near |= np.roll(bright, (dy, dx), axis=(0, 1))
    far = ~near[2:-2, 2:-2]
    np.testing.assert_array_equal(clipped[far], unclipped[far])


def test_highlight_blend_is_rejected(raw):
    with pytest.raises(lre._core.LibRawError, match="Blend"):
        develop(raw, highlight_mode=lre.HighlightMode.Blend)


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
