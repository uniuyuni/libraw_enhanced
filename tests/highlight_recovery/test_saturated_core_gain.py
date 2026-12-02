import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from saturated_core_gain import find_saturated_cores, repair_saturated_core_gain


class SaturatedCoreGainTest(unittest.TestCase):
    def setUp(self):
        yy, xx = np.indices((61, 65))
        self.cfa = np.array([[0, 1], [1, 2]])[yy % 2, xx % 2]
        self.core = np.zeros((61, 65), bool); self.core[23:38, 25:40] = True
        self.use = ~self.core
        self.raw_valid = ~self.core
        self.ref = np.full(self.core.shape, 2.)
        self.current = self.ref.copy(); self.current[self.use] *= 1.5

    def test_continue_keeps_uniform_gain_and_outside_exactly(self):
        before = [v.copy() for v in (self.ref, self.current, self.use, self.raw_valid, self.cfa)]
        out, core, info = repair_saturated_core_gain(self.ref, self.current, self.use,
                                                     self.raw_valid, self.cfa, mode='continue')
        np.testing.assert_array_equal(core, self.core)
        np.testing.assert_allclose(out[core], 3., atol=1e-12)
        np.testing.assert_array_equal(out[~core], self.current[~core])
        self.assertGreater(out.min(), 1.)
        self.assertEqual(info['components'], 1)
        for original, copy in zip((self.ref, self.current, self.use, self.raw_valid, self.cfa), before):
            np.testing.assert_array_equal(original, copy)

    def test_fade_keeps_core_reference_and_far_pixels(self):
        out, core, _ = repair_saturated_core_gain(self.ref, self.current, self.use,
                                                   self.raw_valid, self.cfa, mode='fade', fade_width=8)
        np.testing.assert_array_equal(out[core], self.ref[core])
        np.testing.assert_array_equal(out[:10], self.current[:10])
        self.assertGreater(out[22, 30], self.ref[22, 30])
        self.assertLess(out[22, 30], self.current[22, 30])

    def test_excludes_edge_valid_raw_monochrome_and_small_regions(self):
        mask = np.ones((55, 55), bool)
        mask[:10, :10] = False  # frame
        mask[4:13, 20:29] = False  # contains valid raw sample
        mask[18:22, 4:8] = False  # no 7x7 seed
        mask[30:40, 30:40] = False  # one CFA colour
        raw_valid = mask.copy(); raw_valid[7, 23] = True
        yy, xx = np.indices(mask.shape)
        cfa = np.array([[0, 1], [1, 2]])[yy % 2, xx % 2]
        cfa[30:40, 30:40] = 0
        core, info = find_saturated_cores(mask, raw_valid, cfa)
        self.assertFalse(core.any()); self.assertEqual(info['components'], 0)

    def test_missing_or_dark_reference_excludes_entire_component(self):
        for bad in (0., np.nan):
            ref = self.ref.copy(); ref[27, 29] = bad
            current = self.current.copy(); current[27, 29] = bad
            out, core, info = repair_saturated_core_gain(ref, current, self.use,
                                                         self.raw_valid, self.cfa)
            self.assertFalse(core.any())
            self.assertEqual(info['excluded_invalid_reference_components'], 1)
            np.testing.assert_array_equal(out, current)

    def test_all_invalid_frame_and_no_hole_are_noop(self):
        for use, valid in ((np.zeros_like(self.use), np.zeros_like(self.use)),
                           (np.ones_like(self.use), np.ones_like(self.use))):
            current = self.ref.copy()
            out, core, _ = repair_saturated_core_gain(self.ref, current, use, valid, self.cfa)
            self.assertFalse(core.any())
            np.testing.assert_array_equal(out, current)

    def test_invalid_use_and_gain_are_rejected(self):
        with self.assertRaises(ValueError):
            repair_saturated_core_gain(self.ref, self.current, self.use, self.raw_valid, self.cfa, mode='bad')
        altered = self.current.copy(); altered[25, 27] += 1
        with self.assertRaises(ValueError):
            repair_saturated_core_gain(self.ref, altered, self.use, self.raw_valid, self.cfa)


if __name__ == '__main__':
    unittest.main()
