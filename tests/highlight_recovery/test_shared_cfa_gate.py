import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_shared_cfa_gate import generate,hidden_pair
from shared_cfa_plane import fit
from shared_cfa_gate import features,decide
from audit_shared_cfa_gate import convex_support

class GateData(unittest.TestCase):
 def test_independent_reproducible_datasets(self):
  cal=generate('calibration',2); eva=generate('evaluation',2); repeat=generate('calibration',2)
  self.assertTrue(set(x['id'] for x in cal).isdisjoint(x['id'] for x in eva))
  np.testing.assert_array_equal(cal[0]['mosaic'],repeat[0]['mosaic']); self.assertFalse(np.array_equal(cal[0]['mosaic'],eva[0]['mosaic']))
 def test_heldout_not_leaked(self):
  d=generate('calibration',1)[0]; y,x=np.indices((24,24)); train=d['valid'] & ((y//6+x//6)%2==0)
  before,_=fit(d['mosaic'],d['cfa'],train); altered=d['mosaic'].copy(); altered[~train]+=100
  after,_=fit(altered,d['cfa'],train); np.testing.assert_array_equal(before,after)
 def test_hidden_truth_pair_has_identical_observations(self):
  case,alt,mask=hidden_pair(); self.assertTrue(mask.any()); self.assertGreater(np.max(alt['truth']-case['truth']),.01)
  observed=np.take_along_axis(alt['truth'],case['cfa'][...,None],-1)[...,0]
  np.testing.assert_array_equal(np.minimum(observed,1),case['mosaic'])
  np.testing.assert_array_equal(observed<1,case['valid'])
 def test_gate_input_and_rank_failure(self):
  d=generate('evaluation',12)[5]; self.assertEqual(d['scene'],'rank_failure')
  r=features(d['mosaic'],d['cfa'],d['valid'],d['sigma']); passed,mask=decide(r,1e9); self.assertFalse(passed); self.assertFalse(mask.any())
 def test_observation_identical_pair_and_phase_coverage(self):
  a,b,bump=hidden_pair(); x=features(a['mosaic'],a['cfa'],a['valid'],0); y=features(b['mosaic'],b['cfa'],b['valid'],0)
  self.assertEqual(x['score'],y['score']); p,mask=decide(x,1e9); q,mask2=decide(y,1e9)
  self.assertEqual(p,q); np.testing.assert_array_equal(mask,mask2); self.assertFalse((mask&bump).any())
  for f in x['folds']:
   self.assertEqual(sum(f['counts'][f'phase_{i}_{j}'] for i in range(6) for j in range(6)),int(f['heldout'].sum()))
   self.assertFalse((f['training']&f['heldout']).any())
 def test_convex_geometry_known_rectangle_and_triangle(self):
  rectangle=np.array([[0,0],[4,0],[4,3],[0,3]])
  target=np.array([[2,1],[4,1],[5,1],[7,7],[-3,-4]],float)
  inside,dist=convex_support(rectangle,target)
  np.testing.assert_array_equal(inside,[True,True,False,False,False]); np.testing.assert_allclose(dist,[0,0,1,5,5])
  triangle=np.array([[0,0],[4,0],[0,3]])
  inside,dist=convex_support(triangle,np.array([[1,1],[4,3]],float))
  np.testing.assert_array_equal(inside,[True,False]); np.testing.assert_allclose(dist,[0,2.4])
  inside,dist=convex_support(np.empty((0,2)),target); self.assertFalse(inside.any()); self.assertTrue(np.isnan(dist).all())
if __name__=='__main__':unittest.main()
