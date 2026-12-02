import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_validity_ablation import intervene, restoration_amount



class ValidityAblationTests(unittest.TestCase):
    def test_no_support_leaves_both_variants_unchanged(self):
        before = np.full((4, 4, 3), 2., np.float32)
        final = np.full((4, 4, 3), 1., np.float32)
        restored, anchored = intervene(before, final, np.zeros_like(final))
        np.testing.assert_array_equal(restored, final)
        np.testing.assert_array_equal(anchored, final)


    def test_full_support_restores_before(self):
        rng = np.random.default_rng(42)
        before = rng.uniform(.1, 2, (4, 4, 3)).astype(np.float32)
        final = rng.uniform(.1, 2, (4, 4, 3)).astype(np.float32)
        restored, anchored = intervene(before, final, np.ones_like(final))
        np.testing.assert_allclose(restored, before, atol=1e-6)
        assert np.isfinite(anchored).all()


    def test_one_supported_channel_anchors_intensity_and_preserves_ratios(self):
        final = np.array([[[1., 2., 3.]]], np.float32)
        before = np.array([[[1.5, 1., 1.]]], np.float32)
        amount = np.array([[[1., 0., 0.]]], np.float32)
        _, anchored = intervene(before, final, amount)
        np.testing.assert_allclose(anchored[0, 0, 0], before[0, 0, 0])
        np.testing.assert_allclose(anchored / final, 1.5)


    def test_sensor_support_fades_smoothly_from_clipped_region(self):
        y, x = np.indices((160, 160))
        cfa = np.array([[0, 1], [1, 2]])[y % 2, x % 2]
        clip = np.zeros((160, 160), bool); clip[:, :80] = True
        amount = restoration_amount(cfa, clip, np.full((160, 160), .5), np.ones(3))
        profile = amount[80, :, 0]
        assert profile[70] == 0 and profile[130] == 1
        assert np.max(np.abs(np.diff(profile))) < .08
        assert np.isfinite(amount).all()
