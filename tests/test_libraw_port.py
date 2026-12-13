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
