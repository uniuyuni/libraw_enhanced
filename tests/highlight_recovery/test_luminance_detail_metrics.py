import unittest
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from luminance_detail_metrics import detail_metrics, context_metrics


class DetailMetricsTest(unittest.TestCase):
    def setUp(self):
        yy, xx = np.indices((31, 35))
        self.image = 1.5 + .05*np.sin(xx*.7) + .03*np.cos(yy*.4)
        self.mask = np.ones(self.image.shape, bool)

    def test_uniform_gain_preserves_highpass_and_inputs(self):
        image, candidate, mask = self.image.copy(), self.image*2, self.mask.copy()
        before = [a.copy() for a in (image, candidate, mask)]
        result = detail_metrics(image, candidate, mask)
        self.assertEqual(result['eligible_count'], image.size)
        self.assertAlmostEqual(result['highpass_rms_ratio'], 1.)
        self.assertAlmostEqual(result['highpass_correlation'], 1.)
        self.assertAlmostEqual(result['log2_gain']['median_abs'], 1.)
        for a, b in zip((image, candidate, mask), before):
            np.testing.assert_array_equal(a, b)

    def test_blurred_thin_line_has_less_highpass_energy(self):
        image = np.ones((41, 41)); image[:, 20] = 2
        blurred = cv2.GaussianBlur(image, (7, 7), 1)
        result = detail_metrics(image, blurred, np.ones_like(image, bool))
        self.assertLess(result['highpass_rms_ratio'], 1)
        self.assertGreater(result['highpass_rms_ratio'], 0)

    def test_nan_boundary_cannot_contaminate_eligible_detail(self):
        image = self.image.copy(); candidate = 2*image
        candidate[10, 10] = np.nan
        result = detail_metrics(image, candidate, self.mask)
        self.assertEqual(result['eligible_count'], image.size-1)
        self.assertEqual(result['detail_count'], (31-6)*(35-6)-49)
        self.assertAlmostEqual(result['highpass_rms_ratio'], 1.)
        self.assertAlmostEqual(result['highpass_correlation'], 1.)

    def test_no_common_support(self):
        result = detail_metrics(self.image, self.image, np.zeros_like(self.mask))
        self.assertEqual(result['eligible_count'], 0)
        self.assertEqual(result['detail_count'], 0)
        self.assertIsNone(result['highpass_rms_ratio'])
        self.assertIsNone(result['log2_gain']['median_abs'])
        self.assertEqual(context_metrics(self.image, self.image, np.zeros_like(self.mask))['count'], 0)

    def test_context_known_ev_and_identical(self):
        for gain, expected in ((1., 0.), (2., 1.), (.25, 2.)):
            result = context_metrics(self.image*gain, self.image, self.mask)
            self.assertEqual(result['count'], self.image.size)
            for key in ('median_abs', 'p95_abs', 'max_abs'):
                self.assertAlmostEqual(result[key], expected)


if __name__ == '__main__':
    unittest.main()
