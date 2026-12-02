"""No-R/B ablation keeps phase semantics, HDR and out-of-gate samples."""
import sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_sun_no_rb import apply,bridge,cfa_residual
from highlight_trial_native import recover

class NoRBTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.dll=bridge(Path(cls.temp.name))
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_phase_and_hdr(self):
        rgb=np.full((12,12,3),[.7,.7,.7],np.float32);rgb[5,5]=[2,1,1.6];rgb[2,2]=[.1,.2,.1];original=rgb.copy()
        g=apply(self.dll,rgb,.5,1);no_rb=apply(self.dll,rgb,.5,4);full=apply(self.dll,rgb,.5,3)
        self.assertTrue(np.array_equal(full,recover(rgb,.5,white_average=False)))
        self.assertTrue(np.array_equal(no_rb[2,2],rgb[2,2]));self.assertTrue(np.array_equal(rgb,original))
        self.assertGreater(no_rb.max(),1);self.assertTrue(np.isfinite(no_rb).all())
        self.assertGreater(abs(float(no_rb[5,5,0]-no_rb[5,5,2])),abs(float(full[5,5,0]-full[5,5,2])))
        self.assertTrue(np.allclose(no_rb[5,5],g[5,5]))
    def test_residual_is_one_cfa_channel(self):
        rgb=np.ones((2,2,3),np.float32);rgb[0,0,2]=5
        cfa=np.array([[0,1],[2,0]],np.uint8);valid=np.ones((2,2),bool)
        r=cfa_residual(rgb,np.ones((2,2)),cfa,np.ones(3),valid)
        self.assertEqual(r['max_abs'],0)
        rgb[0,0,0]=1.1
        self.assertGreater(cfa_residual(rgb,np.ones((2,2)),cfa,np.ones(3),valid)['max_abs'],.09)

if __name__=='__main__':unittest.main()
