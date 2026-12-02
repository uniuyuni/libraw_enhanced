import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_joint_boundary import Calibration
from highlight_joint_calibration_units import calibration_for_wb
class Units(unittest.TestCase):
 def test_white_balance_conversion_preserves_raw_scale(self):
  ref=np.array([2.,1.,4.]);target=np.array([1.,3.,2.]);cal=Calibration(np.array([.2,.4,.8]),.5,.6,.7,'fixed')
  converted=calibration_for_wb(cal,ref,target);np.testing.assert_allclose(converted.observation_scale/target,cal.observation_scale/ref)
  residual_raw=np.array([.03,-.02,.07]);np.testing.assert_allclose((residual_raw*ref)/cal.observation_scale,(residual_raw*target)/converted.observation_scale)
  self.assertEqual((converted.prior_scale,converted.edge_scale,converted.gain_scale),(.5,.6,.7));np.testing.assert_array_equal(cal.observation_scale,[.2,.4,.8])
 def test_invalid_units_rejected(self):
  cal=Calibration(np.ones(3),1,1,1,'fixed')
  for bad in ([1,0,1],[1,np.nan,1],[1,2]):
   with self.assertRaises(ValueError):calibration_for_wb(cal,[1,1,1],bad)
if __name__=='__main__':unittest.main()
