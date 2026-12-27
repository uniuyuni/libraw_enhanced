"""The float32 output shares the decode buffer (no copy), so it must outlive the RawImage."""
import gc
from pathlib import Path

import numpy as np
import pytest

import libraw_enhanced as lre

RAW = Path(__file__).resolve().parent / "fixtures" / "temp" / "GR IIIx Plant.DNG"
KW = dict(half_size=True, output_bps=32, gamma=(1, 1), output_color=lre.ColorSpace.Raw)


@pytest.mark.skipif(not RAW.exists(), reason=f"fixture missing: {RAW}")
def test_float_output_survives_close_and_the_next_decode():
    raw = lre.imread(str(RAW))
    arr = raw.postprocess(**KW, use_camera_wb=True)
    assert not arr.flags.owndata, "the output is a copy, not the shared decode buffer"
    keep = arr.copy()
    # the pixels were moved into the result, so there is nothing left to return
    left = raw._wrapper.get_processed_image()
    assert not left.is_valid() and left.error_code == lre._core.constants.LIBRAW_OUT_OF_ORDER_CALL
    raw.close()
    del raw
    gc.collect()
    with lre.imread(str(RAW)) as other:
        # different white balance: a reused buffer would not hold the same pixels
        assert not np.array_equal(other.postprocess(**KW, use_camera_wb=False), keep)
    np.testing.assert_array_equal(arr, keep)


@pytest.mark.skipif(not RAW.exists(), reason=f"fixture missing: {RAW}")
def test_second_decode_on_the_same_object_keeps_the_first_output():
    with lre.imread(str(RAW)) as raw:
        arr1 = raw.postprocess(**KW, use_camera_wb=True)
        keep = arr1.copy()
        arr2 = raw.postprocess(**KW, use_camera_wb=False)
    np.testing.assert_array_equal(arr1, keep)
    assert arr2.shape == keep.shape and not np.array_equal(arr2, keep)
