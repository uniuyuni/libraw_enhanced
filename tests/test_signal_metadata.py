"""Exact signal interpretation and unchanged pixels after metadata exposure.

Run from ShadeWave with SHADEWAVE_RUN_SIGNAL_METADATA=1. Uses existing RAWs and
the saved native crops from the highlight trial; no fixtures are rewritten.
"""
import json
import os
import pathlib
import sys
import unittest
import unittest.mock

import numpy as np
import libraw_enhanced as lre

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "scripts"),
                str(pathlib.Path(__file__).resolve().parents[1] / "tools" / "highlight_recovery")]
from _paths import SHADEWAVE_BASELINES, raw as raw_path
import _decode_baseline_helper as H
from cores import decode_profile as D
from evaluate_highlight_recovery import sensor_metadata


def kwargs(mode):
    kw = D.postprocess_kwargs(D.get_profile(D.PV1),lre)
    kw.update(output_color=lre.ColorSpace.Raw, highlight_mode=mode,
              defringe=False,defringe_green=False,axial_ca_correction=False,lateral_ca_correction=False)
    return kw


class MetadataLifecycleTest(unittest.TestCase):
    def test_no_decode_means_no_signal_metadata(self):
        raw = lre.RawImage()
        self.assertIsNone(raw.signal_metadata)
        raw.close()
        self.assertIsNone(raw.signal_metadata)


@unittest.skipUnless(os.environ.get("SHADEWAVE_RUN_SIGNAL_METADATA")=="1","requires local RAW trial assets")
class NativeSignalMetadataTest(unittest.TestCase):
    @unittest.mock.patch.dict(os.environ, {"LIBRAW_ENHANCED_V10L": "0"})  # saved crops are the old recovery
    def test_exact_cfa_signal_and_native_pixels_match_saved_crops_in_a_batch(self):
        folder = SHADEWAVE_BASELINES / "highlight_recovery_v3/cache"
        records = [("_DSF4124","flower_petals"),("IMGP1858","sky"),("X-T5_Room","room")]
        first_info = None
        for stem,case in records:
            with self.subTest(case=case):
                meta = json.loads((folder/f"{stem}.json").read_text())
                path = str(raw_path({"X-T5_Room": "X-T5 Room"}.get(stem, stem)))
                sensor = sensor_metadata(path)
                with np.load(folder/f"{case}.npz") as z:
                    expected = {k:z[k] for k in ("rgb","current","origin")}
                with H.suppress_native_output(),lre.imread(path) as raw:
                    self.assertIsNone(raw.signal_metadata)
                    info_raw = raw.sizes
                    mosaic = np.asarray(raw.raw_image).reshape(info_raw.raw_height,info_raw.raw_width).copy()
                    image = raw.postprocess(**kwargs(0))
                    info = raw.signal_metadata
                    self.assertIsNotNone(info)
                    self.assertGreater(info["normalization_maximum"],0)
                    self.assertGreater(info["saturation_threshold"],0)
                    self.assertFalse(info["spatial_black_levels"])
                    self.assertIsNotNone(info["black_levels"])
                    y,x = expected["origin"]
                    h,w = expected["rgb"].shape[:2]
                    np.testing.assert_array_equal(image[y:y+h,x:x+w],expected["rgb"])
                    yy,xx = np.mgrid[0:image.shape[0]:11,0:image.shape[1]:11]
                    oy,ox = sensor["top_margin"],sensor["left_margin"]
                    pat = np.asarray(sensor["raw_pattern"])
                    cfa = pat[(yy+oy)%len(pat),(xx+ox)%len(pat)]
                    samples = mosaic[yy+oy,xx+ox].astype(np.float64)
                    predicted = ((samples-np.asarray(info["black_levels"])[cfa])
                                 *np.asarray(info["white_balance"])[cfa]/info["normalization_maximum"])
                    measured = image[yy,xx,cfa]
                    ok = (predicted>.05)&(predicted<.8)
                    err = np.abs(predicted[ok]-measured[ok])/predicted[ok]
                    # Bayer green matching slightly changes the measured G;
                    # X-Trans samples should agree to floating-point precision.
                    limit = .01 if len(pat)==2 else 1e-5
                    self.assertLess(float(np.quantile(err,.95)),limit)
                    # Caller changes cannot corrupt metadata held by RawImage.
                    copy = raw.signal_metadata
                    copy["normalization_maximum"] = -1
                    self.assertGreater(raw.signal_metadata["normalization_maximum"],0)
                    if case=="flower_petals": first_info = info
                with H.suppress_native_output(),lre.imread(path) as raw:
                    image = raw.postprocess(**kwargs(3))
                    np.testing.assert_array_equal(image[y:y+h,x:x+w],expected["current"])
                    self.assertEqual(raw.signal_metadata["white_balance"],info["white_balance"])
                    if case=="flower_petals":
                        raw.postprocess(**{**kwargs(0),"preprocess":True})
                        self.assertIsNone(raw.signal_metadata)
                    raw.load_file(path)
                    self.assertIsNone(raw.signal_metadata)
        # Repeat the first file *after* the other cameras/stream formatting.
        path=json.loads((folder/"_DSF4124.json").read_text())["source"]
        with H.suppress_native_output(),lre.imread(path) as raw:
            raw.postprocess(**kwargs(0))
            self.assertEqual(raw.signal_metadata,first_info)


if __name__=="__main__":
    unittest.main()
