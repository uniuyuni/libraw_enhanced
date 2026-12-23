"""Old highlight recovery (recover_highlights): the saturation test is per channel.

R and B clip far above 1.0 once white balance is applied, so a fixed 1.0 made
the old recovery rewrite bright pixels that were not saturated.  The level is
decided per photo and per channel from the decode (white, black, WB multiplier,
maximum); see compute_saturation_levels in core/libraw_wrapper.cpp.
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


@pytest.fixture(scope="module")
def decoded():
    with lre.imread(str(RAW_FIXTURE)) as r:
        r.postprocess(half_size=True, output_bps=32, use_camera_wb=True,
                      output_color=lre.ColorSpace.Raw, highlight_mode=3,
                      use_gpu_acceleration=False)
        yield r


def _image(lv, g_frac, rb_level):
    """Uniform 8x8 image (so the neighbour averaging of fully white pixels keeps the value):
    G at g_frac of its level, R and B at rb_level."""
    return np.broadcast_to(np.float32([rb_level, lv[1] * g_frac, rb_level]), (8, 8, 3)).copy()


def test_levels_follow_wb_black_and_maximum(decoded):
    m = decoded.signal_metadata
    lv = np.array(m["saturation_levels"], np.float64)
    wb = np.array(m["white_balance"][:3], np.float64)
    # level_c = raw_c * wb_c / maximum * (1 - margin): raw_c (black-subtracted
    # raw level, same for all channels when black levels agree) is recovered
    # from it and must be one positive number below 65536.
    raw = lv * m["normalization_maximum"] / wb / 0.99
    assert np.all(raw > 0) and np.all(raw < 65536)
    black = m["black_levels"]
    if len(set(black[:3])) == 1:
        np.testing.assert_allclose(raw, raw[0], rtol=1e-6)


def test_bright_pixel_with_unclipped_green_is_left_alone(decoded):
    # R and B far above 1.0 (white balance makes them large) but G not at its level
    lv = np.array(decoded.signal_metadata["saturation_levels"], np.float32)
    img = _image(lv, 0.8, 1.5 * lv[1])
    out = decoded._wrapper.recover_highlights(img)
    np.testing.assert_array_equal(out, img)


def test_clipped_green_is_rebuilt_from_r_and_b(decoded):
    lv = np.array(decoded.signal_metadata["saturation_levels"], np.float32)
    img = _image(lv, 1.02, 1.5 * lv[1])
    out = decoded._wrapper.recover_highlights(img)
    assert out[4, 4, 1] > img[4, 4, 1] * 1.3


def test_r_or_b_below_green_level_is_not_selected(decoded):
    lv = np.array(decoded.signal_metadata["saturation_levels"], np.float32)
    img = _image(lv, 1.02, 0.5 * lv[1])   # rebuilt G would be lower than the measured one
    out = decoded._wrapper.recover_highlights(img)
    np.testing.assert_array_equal(out, img)


def test_explicit_scalar_threshold_applies_to_all_channels(decoded):
    img = np.broadcast_to(np.float32([1.2, 1.1, 1.2]), (8, 8, 3)).copy()
    out = decoded._wrapper.recover_highlights(img, 1.0)
    assert out[4, 4, 1] > 1.1
