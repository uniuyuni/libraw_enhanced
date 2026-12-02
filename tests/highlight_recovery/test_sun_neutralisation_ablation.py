"""Phase isolation and HDR preservation for the diagnostic bridge."""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_sun_neutralisation_ablation import bridge, apply
from highlight_trial_native import recover

class SunAblationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.dll=bridge(Path(cls.temp.name))
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_warm_highlight_stage_changes_only_expected_channels(self):
        rgb=np.full((12,12,3),[.7,.7,.7],np.float32)
        rgb[5,5]=[2.,1.,1.6]
        rgb[2,2]=[.1,.2,.1]
        original=rgb.copy()
        g=apply(self.dll,rgb,.5,1)
        neutral=apply(self.dll,rgb,.5,2)
        full=apply(self.dll,rgb,.5,3)
        self.assertTrue(np.array_equal(g[5,5,[0,2]],rgb[5,5,[0,2]]))
        self.assertGreater(g[5,5,1],rgb[5,5,1])
        self.assertLess(abs(float(neutral[5,5,0]-neutral[5,5,2])),abs(float(g[5,5,0]-g[5,5,2])))
        self.assertGreater(float(g.max()),1.)
        for a in (g,neutral,full):
            self.assertTrue(np.array_equal(a[2,2],rgb[2,2]))
            self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.array_equal(full,recover(rgb,.5,white_average=False)))
        self.assertTrue(np.array_equal(rgb,original))
    def test_phase_validation(self):
        with self.assertRaises(ValueError):apply(self.dll,np.ones((2,2,3)),.5,0)

if __name__=='__main__':unittest.main()
