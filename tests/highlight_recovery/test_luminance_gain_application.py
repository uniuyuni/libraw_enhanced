import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from luminance_gain_application import apply_low_frequency_gain
from luminance_detail_metrics import detail_metrics


class LuminanceGainTest(unittest.TestCase):
    def setUp(self):
        yy, xx = np.indices((51, 53))
        self.ref = 1.4 + .1*np.sin(xx*.8) + .08*np.cos(yy*.5)
        self.mask = np.ones(self.ref.shape, bool)

    def test_uniform_gain_and_identity_preserve_texture_and_inputs(self):
        for multiplier in (1., 2.):
            ref = self.ref.copy(); target = ref*multiplier; mask = self.mask.copy()
            original = [a.copy() for a in (ref, target, mask)]
            out, use, diag = apply_low_frequency_gain(ref, target, mask)
            np.testing.assert_allclose(out, target, rtol=1e-14, atol=1e-14)
            self.assertTrue(use.all())
            self.assertEqual(diag['kernel_size'], 19)
            self.assertAlmostEqual(detail_metrics(ref, out, mask)['highpass_rms_ratio'], 1.)
            for current, before in zip((ref, target, mask), original):
                np.testing.assert_array_equal(current, before)

    def test_missing_and_masked_values_do_not_spread_or_change(self):
        target = 2*self.ref; target[12, 13] = np.nan
        mask = self.mask.copy(); mask[20:24, 24:27] = False
        out, use, _ = apply_low_frequency_gain(self.ref, target, mask)
        self.assertFalse(use[12, 13])
        np.testing.assert_array_equal(out[~use], self.ref[~use])
        np.testing.assert_allclose(out[use], 2*self.ref[use], rtol=1e-14)
        self.assertTrue(np.isfinite(out).all())

    def test_gain_spike_is_limited_to_kernel_footprint(self):
        ref = np.ones((51, 53)); target = ref.copy(); target[25, 26] = 2
        out, _, _ = apply_low_frequency_gain(ref, target, self.mask)
        outside = np.ones_like(self.mask); outside[16:35, 17:36] = False
        np.testing.assert_array_equal(out[outside], ref[outside])
        self.assertGreater(out[25, 26], 1)
        self.assertLess(out[25, 26], 2)

    def test_texture_with_smooth_gain_is_retained_better_than_flat_target(self):
        yy, xx = np.indices((51, 53))
        ref = np.ones_like(xx, dtype=float); ref[:, 26] = 1.5
        target = 1.2*np.exp(.002*yy)  # target lacks the reference thin line
        out, _, _ = apply_low_frequency_gain(ref, target, self.mask)
        interior = np.zeros_like(self.mask); interior[10:-10, 10:-10] = True
        applied = detail_metrics(ref, out, interior)
        direct = detail_metrics(ref, target, interior)
        self.assertGreater(applied['highpass_rms_ratio'], direct['highpass_rms_ratio'])
        self.assertGreater(applied['highpass_rms_ratio'], .5)

    def test_invalid_arguments_and_no_support(self):
        for sigma in (0, -1, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                apply_low_frequency_gain(self.ref, self.ref, self.mask, sigma=sigma)
        with self.assertRaises(ValueError):
            apply_low_frequency_gain(self.ref, self.ref, self.mask.astype(int))
        with self.assertRaises(ValueError):
            apply_low_frequency_gain(self.ref, self.ref[:, :-1], self.mask)
        out, use, diag = apply_low_frequency_gain(self.ref, self.ref, np.zeros_like(self.mask))
        np.testing.assert_array_equal(out, self.ref)
        self.assertFalse(use.any()); self.assertFalse(diag['available'])


if __name__ == '__main__':
    unittest.main()
