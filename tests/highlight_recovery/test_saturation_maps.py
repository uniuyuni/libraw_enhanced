import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from export_imgp1858_saturation_maps import raw_block_counts, camera_cutoffs, rgb_masks, render


class SaturationMapsTest(unittest.TestCase):
    def test_counts_zero_through_three(self):
        cfa = np.tile([[0, 1], [1, 2]], (1, 4))
        clipped = np.array([[0,0, 1,0, 1,1, 1,1], [0,0, 0,0, 0,0, 0,1]], bool)
        labels = raw_block_counts(cfa, clipped)
        np.testing.assert_array_equal(labels[0, ::2], [0, 1, 2, 3])
        np.testing.assert_array_equal(labels[0], labels[1])

    def test_one_or_two_green_sites_count_once(self):
        cfa = np.tile([[0,1],[1,2]], (1,2))
        clipped = np.array([[0,1,0,1],[0,0,1,0]], bool)
        np.testing.assert_array_equal(raw_block_counts(cfa, clipped), np.ones((2,4), np.uint8))

    def test_wb_threshold_agrees_with_sensor_measurements(self):
        sensor = np.array([16377, 16377, 16377])
        black = np.array([64, 65, 66])
        wb = np.array([2.1, 1., 1.7])
        threshold = camera_cutoffs(sensor, black, 16319, wb)
        camera = ((sensor - black) / 16319 * wb).astype(np.float32)
        self.assertTrue(rgb_masks(camera[None,None,:], threshold).all())
        self.assertFalse(rgb_masks((camera - np.float32(1e-5))[None,None,:], threshold).any())

    def test_render_retains_dimensions_and_exact_label_colours(self):
        labels = np.array([[0,1],[2,3]], np.uint8)
        rendered = render(np.full((2,2), 12, np.uint8), labels)
        self.assertEqual(rendered.shape, (2,2,3))
        np.testing.assert_array_equal(rendered[0,0], [12,12,12])
        np.testing.assert_array_equal(rendered[0,1], [255,220,40])
        np.testing.assert_array_equal(rendered[1,0], [255,135,35])
        np.testing.assert_array_equal(rendered[1,1], [235,45,60])

if __name__ == '__main__': unittest.main()
