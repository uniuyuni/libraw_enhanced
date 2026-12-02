"""Outcome checks for the frozen colour prior; no application changes."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_luminance_colour import estimate_colour, extend_colour, extend_fields
from highlight_raw_luminance import reconstruct_luminance


class FrozenColourTest(unittest.TestCase):
    def test_scalar_field_continuation_preserves_boundary_and_constant(self):
        mask = np.ones((17, 19), bool)
        mask[5:12, 6:13] = False
        field = np.full((17, 19, 1), np.nan)
        field[mask, 0] = 2.5
        result, _, info = extend_fields(field, mask)
        self.assertTrue(info['available'])
        self.assertEqual(result.shape, field.shape)
        np.testing.assert_allclose(result[..., 0], 2.5, atol=1e-13)
        np.testing.assert_array_equal(result[mask], field[mask])

    def test_smooth_colour_between_measured_borders_and_normalization(self):
        yy, xx = np.indices((27, 33), dtype=float)
        coeff = np.array([.3, .9, -.2])
        q = np.stack([.9+.002*xx, 1.1+.001*yy, .5+.001*xx], -1)
        # Build an affine normalized field without an extra nonlinear division.
        q[..., 1] = (1-coeff[0]*q[..., 0]-coeff[2]*q[..., 2])/coeff[1]
        mask = np.zeros(xx.shape, bool)
        mask[[0, -1], :] = True
        mask[:, [0, -1]] = True
        anchors = np.where(mask[..., None], q, np.nan)
        result, distance, info = extend_colour(anchors, mask, coeff)
        np.testing.assert_allclose(result, q, atol=2e-13)
        np.testing.assert_allclose(result @ coeff, 1, atol=1e-13)
        np.testing.assert_array_equal(result[mask], q[mask])
        self.assertGreater(distance.max(), 0)
        self.assertTrue(info['available'])

    def test_no_colour_anchors_remains_unavailable(self):
        q, distance, info = extend_colour(np.full((9, 11, 3), np.nan),
                                           np.zeros((9, 11), bool), [.3, .9, -.2])
        self.assertTrue(np.isnan(q).all())
        self.assertTrue(np.isinf(distance).all())
        self.assertFalse(info['available'])

    def test_constant_colour_ramp_survives_two_channel_clipping(self):
        yy, xx = np.indices((64, 60))
        coeff = np.array([.7, .8, -.1])
        light = .1+yy*.025+xx*.0005
        rgb = light[..., None]*[.3, 1.2, 1.15]
        truth = rgb @ coeff
        pattern = np.array([[0, 1], [1, 2]])
        for phase in ((0, 0), (1, 0), (0, 1), (1, 1)):
            with self.subTest(phase=phase):
                cfa = pattern[(yy+phase[0]) % 2, (xx+phase[1]) % 2]
                samples = np.take_along_axis(rgb, cfa[..., None], -1)[..., 0]
                valid = samples < 1
                q, anchors, distance, _, detail = estimate_colour(
                    np.minimum(samples, 1), cfa, valid, coeff, radius=3)
                out, supported, _ = reconstruct_luminance(
                    np.minimum(samples, 1), cfa, valid, q, coeff, radius=3)
                self.assertTrue(supported.all())
                self.assertGreater(distance.max(), 10)
                np.testing.assert_allclose(out, truth, atol=1e-10)
                self.assertGreater(out.max(), 1)


if __name__ == '__main__':
    unittest.main()
