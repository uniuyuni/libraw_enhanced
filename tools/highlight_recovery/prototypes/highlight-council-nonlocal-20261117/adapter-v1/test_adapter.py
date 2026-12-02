import unittest
import numpy as np
from adapter import recover
class Tests(unittest.TestCase):
 def test_raw_contract_and_abstention(self):
  yy,xx=np.indices((72,72)); c=(yy%2)*2+xx%2; m=np.full((72,72),.4); v=np.ones_like(m,bool); m[0,0]=1; v[0,0]=False; m[70,70]=-.2
  out,ev=recover(m,c,v,1,tile_size=12,phase=2,apply_provisional=True)
  self.assertEqual(out[70,70],-.2); np.testing.assert_array_equal(out[v],m[v]); self.assertEqual(out[0,0],1); self.assertEqual(ev[0]['state'],'provisional')
  out,ev=recover(m,c,v,1,tile_size=12,phase=2,max_candidate_span=1e-12,max_holdout_rmse=1e-12)
  self.assertEqual(ev[0]['state'],'unknown')
 def test_holdout_and_span_abstention(self):
  yy,xx=np.indices((72,72)); c=(yy%2)*2+xx%2; m=np.full((72,72),.4); v=np.ones_like(m,bool); m[0,0]=1; v[0,0]=False; m[0,1]=.3
  out,ev=recover(m,c,v,1,tile_size=12,phase=2,max_holdout_rmse=0)
  self.assertEqual(ev[0]['state'],'unknown'); self.assertEqual(out[0,0],1)
 def test_observation_outside_mask_does_not_change(self):
  yy,xx=np.indices((72,72)); c=(yy%2)*2+xx%2; m=np.full((72,72),.4); v=np.ones_like(m,bool); m[0,0]=1; v[0,0]=False
  a,e=recover(m,c,v,1,tile_size=12,phase=2,apply_provisional=True); m[0,0]=17; b,f=recover(m,c,v,1,tile_size=12,phase=2,apply_provisional=True)
  self.assertEqual(a[0,0],b[0,0]); self.assertEqual(e,f)
if __name__=='__main__': unittest.main()
