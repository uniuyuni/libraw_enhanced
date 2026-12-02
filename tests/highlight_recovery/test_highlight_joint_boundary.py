import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_joint_boundary import Calibration,JointProblem,solve,_gaussian
class Joint(unittest.TestCase):
 def fixture(self):
  rng=np.random.default_rng(19);sh=(9,10);base=rng.uniform(.5,2.,sh+(3,));l=np.array([.17,1.04,-.21]);cfa=rng.integers(0,3,sh);m=np.take_along_axis(base,cfa[...,None],-1)[...,0]*rng.uniform(.9,1.1,sh);valid=rng.random(sh)>.2;core=np.zeros(sh,bool);core[4,4]=True;active=np.ones(sh,bool);active[[0,-1],:]=False;active[:,[0,-1]]=False;w=rng.uniform(.3,1.,sh);safe=rng.random(sh)>.5;q=base/(base@l)[...,None];target=base@l*1.08;cal=Calibration(np.array([.08,.08,.08]),.3,.2,.4,'synthetic test');return base,l,m,cfa,valid,np.ones(3),q,target,active,core,w,safe,cal
 def test_gradient_matches_directional_difference(self):
  p=JointProblem(*self.fixture());rng=np.random.default_rng(55);x=p.initial()+rng.normal(0,.02,3*p.n);v=rng.normal(size=x.size);v/=np.linalg.norm(v);f,g=p.evaluate(x);eps=1e-6;fd=(p.evaluate(x+eps*v)[0]-p.evaluate(x-eps*v)[0])/(2*eps);self.assertAlmostEqual(fd,g@v,places=7)
 def test_gaussian_is_self_adjoint(self):
  rng=np.random.default_rng(3);a=rng.normal(size=(13,14));b=rng.normal(size=(13,14));self.assertAlmostEqual(np.sum(a*_gaussian(b)),np.sum(_gaussian(a)*b),places=12)
 def test_noop_and_core_unchanged_and_hdr(self):
  args=list(self.fixture());base=args[0].copy();args[8][:]=False;out,info=solve(*args);np.testing.assert_array_equal(out,base);self.assertEqual(info['status'],'no_op')
  args=list(self.fixture());out,info=solve(*args,maxiter=200);np.testing.assert_array_equal(out[~args[8]|args[9]],args[0][~args[8]|args[9]]);self.assertGreater(out.max(),1)
 def test_large_roi_does_not_false_stop_on_mean_gradient(self):
  sh=(64,64);yy,xx=np.indices(sh);cfa=(yy+xx)%3;base=np.full(sh+(3,),.5);valid=np.ones(sh,bool);q=np.ones_like(base);active=np.ones(sh,bool);core=np.zeros(sh,bool);w=np.ones(sh);l=np.array([.2,.7,.1]);cal=Calibration(np.full(3,.1),.4,.2,.4,'fixed synthetic')
  _,info=solve(base,l,np.full(sh,.7),cfa,valid,np.ones(3),q,np.full(sh,.6),active,core,w,np.ones(sh,bool),cal,maxiter=50)
  self.assertGreater(info['iterations'],0);self.assertLess(info['objective'],info['initial_objective']);self.assertIn('optimizer_scaled_gradient_max',info)
 def test_unconverged_output_does_not_hide_candidate(self):
  args=list(self.fixture());out,info=solve(*args,maxiter=1)
  self.assertEqual(info['status'],'unconverged_unchanged');np.testing.assert_array_equal(out,args[0]);self.assertTrue(np.isfinite(info['unconverged_candidate']).all());np.testing.assert_array_equal(info['unconverged_candidate'][args[9]],args[0][args[9]])
 def test_invalid_masked_inputs_do_not_contaminate_gradient(self):
  args=list(self.fixture());args[0][0,0]=np.nan;args[2][0,0]=np.nan;args[4][0,0]=False;p=JointProblem(*args);f,g=p.evaluate(p.initial());self.assertTrue(np.isfinite(f));self.assertTrue(np.isfinite(g).all())
 def test_invalid_colour_or_empty_prior_not_fabricated(self):
  args=list(self.fixture());args[0][2,2]=[-1,1,1];args[6][:]=np.nan;out,info=solve(*args,maxiter=200);np.testing.assert_array_equal(out[2,2],args[0][2,2]);self.assertEqual(info['prior_sites'],0)
if __name__=='__main__':unittest.main()
