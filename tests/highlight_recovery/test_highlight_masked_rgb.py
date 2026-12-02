"""Outcome checks for limiting RGB highlight recovery with a CFA clipping mask."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery, recovery_weight


class MaskedHighlightRecoveryTest(unittest.TestCase):
    def test_keep_real_magenta_and_apply_recovery_near_clipping(self):
        before = np.full((32,64,3), (1.6,.3,1.5), dtype=np.float32)
        current = np.full_like(before, 1.5)
        clipped = np.zeros(before.shape[:2], bool)
        clipped[:,8:20:2] = True
        out = masked_recovery(before, current, recovery_weight(clipped))
        np.testing.assert_array_equal(out[:,8:20],current[:,8:20])
        np.testing.assert_array_equal(out[:,28:],before[:,28:])
        green = out[16,18:28,1]
        self.assertTrue((np.diff(green) <= 0).all())
        self.assertGreater(len(np.unique(green)), 3)

    def test_a_frame_with_no_clipping_keeps_original_hdr_rgb(self):
        before = np.full((8,8,3),(2.1,.9,1.3),dtype=np.float32)
        clipped = np.zeros(before.shape[:2],bool)
        out = masked_recovery(before,np.ones_like(before),recovery_weight(clipped))
        np.testing.assert_array_equal(out,before)

    def test_smooth_sensor_gradient_stays_smooth_before_the_clipping_boundary(self):
        ramp = np.tile(np.linspace(.7,1,121,dtype=np.float32),(9,1))
        clipped = ramp >= 1
        cfa = np.zeros(ramp.shape,np.uint8)
        weight = headroom_weight(ramp,cfa,clipped,np.ones(3,np.float32))
        self.assertEqual(float(weight[4,0]),0.)
        self.assertEqual(float(weight[4,-1]),1.)
        self.assertTrue((np.diff(weight[4]) >= 0).all())
        self.assertLess(float(np.diff(weight[4]).max()),.025)


if __name__ == '__main__':
    unittest.main()
