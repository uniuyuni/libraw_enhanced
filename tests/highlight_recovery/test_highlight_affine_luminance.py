"""End-result checks for the separate affine camera-colour experiment."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_affine_luminance import estimate_affine, reconstruct_affine


class AffineLuminanceTest(unittest.TestCase):
    def test_recovers_affine_relationship_and_hdr_with_clipped_channels(self):
        yy, xx = np.indices((31, 33))
        truth = 1.4 + .012 * xx + .008 * yy
        coeff = np.array([1., 0., 0.])
        a0 = np.array([1., -.2, 0.])
        b0 = np.array([0., .8, .3])
        rgb = truth[..., None] * a0 + b0
        ref = np.ones(truth.shape, bool)
        originals = [x.copy() for x in (rgb, ref, coeff)]
        a, b, anchors, _, info = estimate_affine(rgb, ref, coeff, radius=5)
        self.assertTrue(info['available'])
        self.assertTrue(anchors.any())
        np.testing.assert_allclose(a, np.broadcast_to(a0, a.shape), atol=1e-9)
        np.testing.assert_allclose(b, np.broadcast_to(b0, b.shape), atol=1e-9)
        np.testing.assert_allclose(a @ coeff, 1, atol=1e-10)
        np.testing.assert_allclose(b @ coeff, 0, atol=1e-10)
        cfa = np.array([[0, 1], [1, 2]])[yy % 2, xx % 2]
        mosaic = np.take_along_axis(rgb, cfa[..., None], -1)[..., 0]
        for remaining in ((0,), (1,), (1, 2), (0, 1), (0, 1, 2)):
            valid = np.isin(cfa, remaining)
            y, support, _ = reconstruct_affine(mosaic, cfa, valid, a, b, coeff, radius=4)
            self.assertTrue(support.all())
            np.testing.assert_allclose(y, truth, atol=1e-9)
            self.assertGreater(y.min(), 1.)
        for actual, original in zip((rgb, ref, coeff), originals):
            np.testing.assert_array_equal(actual, original)

    def test_flat_reference_and_no_anchor_report_unavailable(self):
        rgb = np.ones((19, 19, 3))
        for ref in (np.ones((19, 19), bool), np.zeros((19, 19), bool)):
            a, b, anchors, distance, info = estimate_affine(rgb, ref, [1, 0, 0])
            self.assertFalse(info['available'])
            self.assertFalse(anchors.any())
            self.assertTrue(np.isnan(a).all() and np.isnan(b).all())
            self.assertTrue(np.isinf(distance).all())
            valid = np.zeros((19, 19), bool)
            y, support, _ = reconstruct_affine(np.ones((19, 19)), np.zeros((19, 19), int),
                                               valid, a, b, [1, 0, 0])
            self.assertFalse(support.any())
            self.assertTrue(np.isnan(y).all())

    def test_small_slopes_report_noise_amplification(self):
        h = w = 15
        coeff = np.array([1., 0., 0.])
        a = np.broadcast_to([1., 1e-6, 0.], (h, w, 3)).copy()
        b = np.zeros_like(a)
        cfa = np.ones((h, w), int)
        valid = np.ones((h, w), bool)
        y, supported, info = reconstruct_affine(np.full((h, w), 2e-6), cfa, valid, a, b, coeff)
        self.assertTrue(supported.all())
        np.testing.assert_allclose(y, 2.)
        self.assertGreater(info['intercept_variance_factor'][7, 7], 1e9)


if __name__ == '__main__':
    unittest.main()
