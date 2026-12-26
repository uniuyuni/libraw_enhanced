"""CPU defringe: the standalone API and the decode (in place) give the same result."""
from pathlib import Path

import numpy as np
import pytest

import libraw_enhanced as lre

RAW = Path(__file__).resolve().parent / "fixtures" / "temp" / "GR IIIx Plant.DNG"


@pytest.mark.skipif(not RAW.exists(), reason=f"fixture missing: {RAW}")
def test_standalone_cpu_matches_in_place_decode():
    """
    The decode runs defringe in place; the standalone API (separate output
    buffer) must give the same bits, including the one-sided red/blue pass.
    Needs a real decode: the in-place path is not exposed on its own.
    """
    kw = dict(half_size=True, output_bps=32, use_camera_wb=True, output_color=lre.ColorSpace.Raw,
              highlight_mode=3, gamma=(1, 1), use_gpu_acceleration=False)
    with lre.imread(str(RAW)) as r:
        in_place = np.array(r.postprocess(**kw, defringe=True, defringe_strength=10.0), np.float32)
        plain = np.array(r.postprocess(**kw, defringe=False), np.float32)
        r._wrapper.set_gpu_acceleration(False)
        alone = r.defringe(plain, strength=10.0,
                           reference_level=r.highlight_stage_saturation_level(3),
                           edge_reference=2.169)  # kDefringeEdgeReference
    assert not np.array_equal(in_place, plain), "defringe did nothing"
    np.testing.assert_array_equal(alone, in_place)
