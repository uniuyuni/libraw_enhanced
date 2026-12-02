import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_shared_cfa_extrapolation import real_fit, summarize, target_masks
from evaluate_shared_cfa_gate import PATTERN
class Extrapolation(unittest.TestCase):
 def test_hidden_high_measurements_never_enter_fit(self):
  y,x=np.indices((24,24)); cfa=np.tile(PATTERN,(4,4)); raw=.7+.02*x+.004*y; cap=.9
  a=real_fit(raw,cfa,cap); changed=raw.copy(); changed[raw>=cap]+=3
  b=real_fit(changed,cfa,cap)
  np.testing.assert_array_equal(a['training'],b['training']); np.testing.assert_array_equal(a['prediction'],b['prediction']);np.testing.assert_array_equal(a['usable'],b['usable'])
 def test_interior_target_and_negative_unmeasured_channel(self):
  y,x=np.indices((24,24)); cfa=np.tile(PATTERN,(4,4)); target=np.zeros((24,24),bool); target[12,12]=True
  tile=(y//6+x//6)%2; train=np.stack([(tile==fold)&~target for fold in range(2)])
  pred=np.ones((2,24,24,3)); usable,own,distance,_=target_masks(pred,cfa,train,target,True)
  self.assertTrue(usable[12,12]); np.testing.assert_array_equal(distance[:,12,12],[0,0])
  measured=int(cfa[12,12]); other=(measured+1)%3; pred[1,12,12,other]=-.1
  usable,own,_,_=target_masks(pred,cfa,train,target,True)
  self.assertTrue((own[:,12,12]>0).all()); self.assertFalse(usable[12,12])
 def test_interval_requires_both_folds_and_whole_patch(self):
  rows=[{'target':2,'usable':2,'eligible':True,'inside_both':1,'outside_hull':1,'errors':np.array([[.01,.03],[.02,.01]])},{'target':3,'usable':0,'eligible':False,'inside_both':0,'outside_hull':0,'errors':np.empty((2,0))}]
  r=summarize(rows,.025);self.assertEqual(r['site_coverage'],.4);self.assertEqual(r['fold_site_PI_coverage'],.75);self.assertEqual(r['both_folds_site_PI_coverage'],.5);self.assertEqual(r['patch_all_target_predicted_and_covered'],0.)
if __name__=='__main__':unittest.main()
