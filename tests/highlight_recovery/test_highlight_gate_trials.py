"""Outcome tests for limited changes to the legacy discontinuous correction."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_gate_trials import upper_band,lower_band,retain_green


class GateTrialTest(unittest.TestCase):
    def test_upper_preserves_old_off_far_on_and_hdr(self):
        p=np.array([[[2.,1.,.49],[2.,1.,.5],[2.,1.,.55],[2.,1.,.7]]],np.float32)
        old=p.copy();old[...,1]=.7;old[0,0]=p[0,0]
        result,_=upper_band(p,old,np.ones((1,4)),.5)
        np.testing.assert_array_equal(result[0,0],p[0,0]);np.testing.assert_array_equal(result[0,1],p[0,1])
        np.testing.assert_array_equal(result[0,3],old[0,3]);self.assertGreater(float(result.max()),1.)
        self.assertGreater(float(result[0,2,1]),.7)

    def test_upper_cancels_the_gate_jump_in_the_limit(self):
        def probe(eps):
            p=np.array([[[1.2,1.,.5-eps],[1.2,1.,.5+eps]]],np.float32)
            old=p.copy();old[0,1,1]=.73
            r,_=upper_band(p,old,np.ones((1,2)),.5)
            return float(abs(r[0,0,1]-r[0,1,1]))
        self.assertLess(probe(1e-5),probe(.01)*.001)

    def test_lower_keeps_on_and_off_boundaries_and_connects_the_correction(self):
        p=np.full((11,31,3),[1.2,1.,.4],np.float32);p[:,:,2]=np.linspace(.4,.6,31)
        old=p.copy();old[p[...,2]>=.5,1]=.7
        r,info=lower_band(p,old,np.ones((11,31)),.5)
        on=p[...,2]>=.5;off=p[...,2]<=.5*2**(-.2)
        np.testing.assert_array_equal(r[on],old[on]);np.testing.assert_array_equal(r[off],old[off])
        self.assertLess(float(abs(np.diff(r[5,:,1])).max()),.15)
        self.assertLess(info['relative_residual'],1e-6)

    def test_green_retention_keeps_lifts_and_other_channels(self):
        p=np.array([[[1.2,1.,.55],[1.5,.2,1.4],[.4,.6,.4]]],np.float32)
        current=p.copy();current[0,0,1]=.75;current[0,1,1]=.9;old=current.copy();old[0,2]=p[0,2]
        r,_=retain_green(p,current,old,np.array([[1.,1.,0.]]))
        self.assertTrue((r[...,1]>=p[...,1]).all())
        np.testing.assert_array_equal(r[...,[0,2]],old[...,[0,2]])
        np.testing.assert_array_equal(r[0,1],old[0,1]);np.testing.assert_array_equal(r[0,2],p[0,2])


if __name__=='__main__':unittest.main()
