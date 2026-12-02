"""Behavioral checks for the display-only highlight experiment."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_sky_highlight_display import shoulder, WEIGHTS


class SkyHighlightDisplayTests(unittest.TestCase):
    def test_highlight_adjustment_preserves_dark_values_and_rgb_ratios(self):
        rgb = np.array([[.1, .1, .1], [.6, .3, .2], [3., 2., 1.]])
        out = shoulder(rgb, 2.)
        np.testing.assert_array_equal(out[0], rgb[0])
        np.testing.assert_allclose(out / rgb, (out / rgb)[:, :1] * np.ones((1, 3)), rtol=1e-12)
        self.assertTrue(np.all((out @ WEIGHTS)[1:] < (rgb @ WEIGHTS)[1:]))

    def test_shoulder_is_monotonic_and_smooth_at_threshold(self):
        y = np.linspace(0, 10, 10001)
        out = shoulder(np.repeat(y[:, None], 3, axis=1), 2.)[:, 0]
        self.assertTrue(np.all(np.diff(out) > 0))
        eps = 1e-6
        samples = np.repeat(np.array([.18-eps, .18, .18+eps])[:, None], 3, axis=1)
        values = shoulder(samples, 2.)[:, 0]
        self.assertLess(abs((values[1]-values[0])/eps - (values[2]-values[1])/eps), 1e-4)


if __name__ == '__main__':
    unittest.main()
