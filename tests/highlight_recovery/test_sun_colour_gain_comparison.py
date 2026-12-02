"""Behaviour of the sun comparison with frozen targets and a new RGB baseline."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_sun_colour_gain import compare


class SunColourGainComparisonTest(unittest.TestCase):
    def test_new_baseline_recomputes_gain_and_preserves_colour_and_support(self):
        h = w = 180
        yy, xx = np.indices((h, w))
        core = (yy-90)**2+(xx-90)**2 < 9**2
        valid = ~core
        cfa = ((yy % 2)+(xx % 2)).astype(np.uint8)
        support = ~core
        transform = np.eye(3)
        target = 4. + xx / 1000.
        targets = {'ratio': target, 'affine': target*1.5,
                   'ratio_applied': support, 'affine_applied': support}
        rgb = np.ones((h, w, 3), dtype=np.float32)
        rgb[..., 0] = 1.5
        rgb *= (1 + yy[..., None] / 1000).astype(np.float32)
        original_rgb = rgb.copy()
        original_target = target.copy()
        images, arrays, info = compare(rgb, transform, targets, {'valid': valid, 'cfa': cfa})
        new_rgb = rgb * 2
        images2, arrays2, _ = compare(new_rgb, transform, targets, {'valid': valid, 'cfa': cfa})
        for method, expected in [('ratio', 4), ('affine', 6)]:
            self.assertAlmostEqual(arrays[method+'_smoothed_y'][10, 10], arrays2[method+'_smoothed_y'][10, 10], places=5)
            self.assertAlmostEqual(arrays[method+'_smoothed_y'][10, 10], expected*(4.01/4.), places=2)
            self.assertTrue(np.array_equal(images[method][core], rgb[core]))
            self.assertTrue(np.array_equal(images2[method][core], new_rgb[core]))
            self.assertGreater(info[method]['fade']['pixels'], 0)
            self.assertAlmostEqual(images[method][20, 20, 0]/images[method][20, 20, 1], 1.5, places=6)
            self.assertGreater(arrays[method+'_smoothed_y'][90, 100], arrays[method+'_y'][90, 100])
        self.assertFalse(np.array_equal(arrays['ratio_y'], arrays['affine_y']))
        self.assertTrue(np.array_equal(rgb, original_rgb))
        self.assertTrue(np.array_equal(target, original_target))


if __name__ == '__main__':
    unittest.main()
