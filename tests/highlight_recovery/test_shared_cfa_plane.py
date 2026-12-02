import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from shared_cfa_plane import fit
class SharedPlane(unittest.TestCase):
 def setUp(self):
  self.cfa=np.tile(np.array([[1,1,0,1,1,2],[1,1,2,1,1,0],[2,0,1,0,2,1],[1,1,2,1,1,0],[1,1,0,1,1,2],[0,2,1,2,0,1]]),(4,4)); y,x=np.indices((24,24)); self.truth=np.stack([.5+.002*x+.003*y,.4-.001*x+.002*y,.3+.004*x-.001*y],-1); self.raw=np.take_along_axis(self.truth,self.cfa[...,None],-1)[...,0]; self.mask=((y//6+x//6)%2==0)
 def test_plane_and_no_holdout_leakage(self):
  out,info=fit(self.raw,self.cfa,self.mask); self.assertEqual(info['rank'],[3,3,3]); np.testing.assert_allclose(out,self.truth,atol=1e-14)
  changed=self.raw.copy(); changed[~self.mask]=1e9; result,_=fit(changed,self.cfa,self.mask); np.testing.assert_array_equal(out,result)
 def test_rank_failure(self):
  mask=self.mask&(self.cfa!=2); out,info=fit(self.raw,self.cfa,mask); self.assertLess(info['rank'][2],3); self.assertTrue(np.isnan(out[...,2]).all()); self.assertTrue(np.isfinite(out[...,:2]).all())
if __name__=='__main__': unittest.main()
