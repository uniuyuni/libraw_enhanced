import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_highlight_recovery import display_linear
from evaluate_sky_tone_rendering import render, YCOEF, VARIANTS


class SkyToneRenderingTests(unittest.TestCase):
    def test_baseline_matches_existing_display(self):
        rng = np.random.default_rng(7)
        rgb = rng.uniform(-1, 10, (40, 30, 3)).astype(np.float32)
        transform = np.array([[1.4, -.3, -.1], [-.2, 1.4, -.2], [0, -.3, 1.3]], np.float32)
        actual, *_ = render(rgb, transform, 1.3, 'baseline')
        np.testing.assert_array_equal(actual, display_linear(rgb, transform, 1.3))

    def test_valid_and_equal_luminance_for_colour_toggle(self):
        rgb = np.array([[[0, 0, 0], [1, .2, .1], [.1, .2, 3],
                         [-4, 2, .1], [1000, 20, 500], [-5, -2, -1]]], np.float32)
        outputs = {}
        for variant in VARIANTS:
            out, target, _, _ = render(rgb, np.eye(3, dtype=np.float32), 1., variant)
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue(np.all((out >= 0) & (out <= 1)))
            np.testing.assert_allclose(out @ YCOEF, target, atol=2e-6)
            outputs[variant] = out @ YCOEF
        np.testing.assert_allclose(outputs['baseline'], outputs['colour'], atol=2e-6)
        np.testing.assert_allclose(outputs['brightness'], outputs['combined'], atol=2e-6)

    def test_neutral_ramp_stays_neutral_and_monotonic(self):
        ramp = np.geomspace(1e-6, 1e4, 100, dtype=np.float32)
        rgb = np.repeat(ramp[:, None], 3, axis=1)[None, ...]
        for variant in VARIANTS:
            out, *_ = render(rgb, np.eye(3, dtype=np.float32), 1., variant)
            np.testing.assert_allclose(out[..., 0], out[..., 1], atol=2e-7)
            np.testing.assert_allclose(out[..., 1], out[..., 2], atol=2e-7)
            self.assertTrue(np.all(np.diff(out[0, :, 0]) >= 0))


if __name__ == '__main__':
    unittest.main()
