import numpy as np
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from diagnose_no_rb_cfa_restore import restore


def test_only_valid_measured_channel_is_restored_without_mutation():
    rgb = np.array([[[2.,-3.,4.],[5.,6.,7.]],[[8.,9.,10.],[11.,12.,13.]]], dtype=np.float32)
    original = rgb.copy(); mosaic = np.array([[2.,-4.],[6.,8.]], np.float32)
    cfa = np.array([[0,1],[2,0]], np.uint8); valid = np.array([[True,True],[False,True]])
    wb = np.array([2.,3.,4.], np.float32)
    out = restore(rgb,mosaic,cfa,wb,valid)
    expected = original.copy(); expected[0,0,0]=4.; expected[0,1,1]=-12.; expected[1,1,0]=16.
    np.testing.assert_array_equal(out,expected)
    np.testing.assert_array_equal(rgb,original)
    np.testing.assert_array_equal(restore(out,mosaic,cfa,wb,valid),out)


class CFARestoreTest(unittest.TestCase):
    def test_valid_signed_hdr_components_only(self):
        test_only_valid_measured_channel_is_restored_without_mutation()

    def test_invalid_geometry_and_validity_rejected(self):
        rgb = np.ones((2,2,3), np.float32)
        for mask in (np.ones((2,2), int), np.ones((3,2), bool)):
            with self.assertRaises(ValueError):
                restore(rgb, np.ones((2,2)), np.zeros((2,2), np.uint8), np.ones(3), mask)
