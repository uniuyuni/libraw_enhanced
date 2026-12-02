import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
import _paths  # 移管: ShadeWave の場所
from highlight_joint_boundary_v2 import Calibration,JointProblem,solve,_gaussian,BilinearGrid,OrthonormalGainBasis,colour_quadratic_solution,choose_warm_start
class Joint(unittest.TestCase):
 def fixture(self):
  rng=np.random.default_rng(19);sh=(9,10);base=rng.uniform(.5,2.,sh+(3,));l=np.array([.17,1.04,-.21]);cfa=rng.integers(0,3,sh);m=np.take_along_axis(base,cfa[...,None],-1)[...,0]*rng.uniform(.9,1.1,sh);valid=rng.random(sh)>.2;core=np.zeros(sh,bool);core[4,4]=True;active=np.ones(sh,bool);active[[0,-1],:]=False;active[:,[0,-1]]=False;w=rng.uniform(.3,1.,sh);safe=rng.random(sh)>.5;q=base/(base@l)[...,None];target=base@l*1.08;cal=Calibration(np.array([.08,.08,.08]),.3,.2,.4,'synthetic test');return base,l,m,cfa,valid,np.ones(3),q,target,active,core,w,safe,cal
 def test_gradient_matches_directional_difference(self):
  p=JointProblem(*self.fixture(),raw_origin=(2,5));rng=np.random.default_rng(55);x=p.initial()+rng.normal(0,.02,2*p.n+p.basis.size);v=rng.normal(size=x.size);v/=np.linalg.norm(v);f,g=p.evaluate(x);eps=1e-6;fd=(p.evaluate(x+eps*v)[0]-p.evaluate(x-eps*v)[0])/(2*eps);self.assertAlmostEqual(fd,g@v,places=7)
 def test_gaussian_is_self_adjoint(self):
  rng=np.random.default_rng(3);a=rng.normal(size=(13,14));b=rng.normal(size=(13,14));self.assertAlmostEqual(np.sum(a*_gaussian(b)),np.sum(_gaussian(a)*b),places=12)
 def test_bilinear_adjoint_and_sensor_anchoring(self):
  rng=np.random.default_rng(11);grid=BilinearGrid((11,13),(5,7));c=rng.normal(size=grid.size);a=rng.normal(size=(11,13))
  self.assertAlmostEqual(np.sum(grid.forward(c)*a),np.dot(c,grid.adjoint(a)),places=12)
  whole=BilinearGrid((20,21),(0,0));part=BilinearGrid((11,13),(5,7));yg,xg=np.indices(whole.shape);fullnodes=2*yg+3*xg;yy,xx=np.indices(part.shape);partnodes=2*(yy+5//3)+3*(xx+7//3)
  np.testing.assert_allclose(whole.forward(fullnodes)[5:16,7:20],part.forward(partnodes),atol=1e-12)
 def test_orthonormal_basis_spans_original_and_adjoint(self):
  rng=np.random.default_rng(123);grid=BilinearGrid((21,22),(5,7));basis=OrthonormalGainBasis(grid);c=rng.normal(size=grid.size);old=_gaussian(grid.forward(c));coef=basis.adjoint(old);reconstructed=basis.forward(coef)
  np.testing.assert_allclose(reconstructed,old,rtol=1e-10,atol=1e-12)
  d=rng.normal(size=basis.size);pixels=rng.normal(size=old.shape);self.assertAlmostEqual(np.sum(basis.forward(d)*pixels),np.dot(d,basis.adjoint(pixels)),places=12)
  for a in basis.axes:self.assertEqual(a['rank'],np.count_nonzero(a['singular_values']>a['tolerance']))
 def test_objective_matches_saved_coarse_parameterization(self):
  import importlib.util
  snapshot=(_paths.SHADEWAVE / 'tests/results/joint-boundary-synthetic-calibration-v2/source-highlight-joint-boundary-v2-coarse.py')
  if not snapshot.exists():self.skipTest('archived coarse source unavailable')
  spec=importlib.util.spec_from_file_location('saved_coarse_solver',snapshot);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
  args=self.fixture();old=module.JointProblem(*args,raw_origin=(2,5));new=JointProblem(*args,raw_origin=(2,5));rng=np.random.default_rng(12);c=rng.normal(0,.1,old.grid.size);z=old.initial()[:2*old.n]+rng.normal(0,.01,2*old.n)
  old_v=np.r_[z,c];new_v=np.r_[z,new.basis.adjoint(module._gaussian(old.grid.forward(c)))];f0,g0=old.evaluate(old_v);f1,g1=new.evaluate(new_v)
  self.assertAlmostEqual(f0,f1,places=11);np.testing.assert_allclose(g0[:2*old.n],g1[:2*new.n],atol=1e-11);np.testing.assert_allclose(old.image(old_v),new.image(new_v),atol=1e-12)
 def test_sparse_colour_quadratic_reduces_prior_plus_edges(self):
  p=JointProblem(*self.fixture(),raw_origin=(2,5));v=p.initial();p.evaluate(v);before=p.last_components.get('prior',0)+p.last_components['edges'];z,info=colour_quadratic_solution(p);v[:2*p.n]=z[p.free].ravel();p.evaluate(v);after=p.last_components.get('prior',0)+p.last_components['edges']
  self.assertLessEqual(after,before+1e-12);self.assertEqual(info['status'],'solved');self.assertLess(info['relative_residual'],1e-10)
 def test_unanchored_connected_component_keeps_base_colour(self):
  args=list(self.fixture());args[8][:]=True;args[9][:]=False;p=JointProblem(*args,raw_origin=(2,5),prior_support=np.zeros(args[8].shape,bool));z,info=colour_quadratic_solution(p)
  self.assertEqual(info['unanchored_components'],1);np.testing.assert_array_equal(z,p.z0)
 def test_warm_candidate_with_increasing_full_objective_is_rejected(self):
  sh=(8,8);base=np.ones(sh+(3,));valid=np.ones(sh,bool);p=JointProblem(base,[.2,.7,.1],np.ones(sh),np.zeros(sh,dtype=int),valid,np.ones(3),base,np.ones(sh),valid,np.zeros(sh,bool),np.ones(sh),valid,Calibration(np.ones(3),1,1,1,'test'),raw_origin=(0,0));v=p.initial();bad=p.z0.copy();bad[p.free]=1.
  chosen,info=choose_warm_start(p,v,bad);self.assertFalse(info['accepted']);np.testing.assert_array_equal(chosen,v)
 def test_overflow_returns_correct_gradient_shape(self):
  p=JointProblem(*self.fixture(),raw_origin=(2,5));x=p.initial();x[0]=1000.;f,g=p.evaluate(x)
  self.assertTrue(np.isinf(f));self.assertEqual(g.shape,x.shape);self.assertTrue(np.isfinite(g).all())
 def test_noop_and_core_unchanged_and_hdr(self):
  args=list(self.fixture());base=args[0].copy();args[8][:]=False;out,info=solve(*args,raw_origin=(2,5));np.testing.assert_array_equal(out,base);self.assertEqual(info['status'],'no_op')
  args=list(self.fixture());out,info=solve(*args,raw_origin=(2,5),maxiter=200);np.testing.assert_array_equal(out[~args[8]|args[9]],args[0][~args[8]|args[9]]);self.assertGreater(out.max(),1)
 def test_large_roi_does_not_false_stop_on_mean_gradient(self):
  sh=(64,64);yy,xx=np.indices(sh);cfa=(yy+xx)%3;base=np.full(sh+(3,),.5);valid=np.ones(sh,bool);q=np.ones_like(base);active=np.ones(sh,bool);core=np.zeros(sh,bool);w=np.ones(sh);l=np.array([.2,.7,.1]);cal=Calibration(np.full(3,.1),.4,.2,.4,'fixed synthetic')
  _,info=solve(base,l,np.full(sh,.7),cfa,valid,np.ones(3),q,np.full(sh,.6),active,core,w,np.ones(sh,bool),cal,raw_origin=(2,5),maxiter=50)
  self.assertGreater(info['iterations'],0);self.assertLess(info['objective'],info['initial_objective']);self.assertIn('optimizer_scaled_gradient_max',info)
 def test_unconverged_output_does_not_hide_candidate(self):
  args=list(self.fixture());out,info=solve(*args,raw_origin=(2,5),maxiter=1)
  self.assertEqual(info['status'],'unconverged_unchanged');np.testing.assert_array_equal(out,args[0]);self.assertTrue(np.isfinite(info['unconverged_candidate']).all());np.testing.assert_array_equal(info['unconverged_candidate'][args[9]],args[0][args[9]])
 def test_invalid_masked_inputs_do_not_contaminate_gradient(self):
  args=list(self.fixture());args[0][0,0]=np.nan;args[2][0,0]=np.nan;args[4][0,0]=False;p=JointProblem(*args,raw_origin=(2,5));f,g=p.evaluate(p.initial());self.assertTrue(np.isfinite(f));self.assertTrue(np.isfinite(g).all())
 def test_gain_penalty_is_applied_to_actual_smoothed_gain(self):
  args=list(self.fixture());args[10][:]=.01;p=JointProblem(*args,raw_origin=(2,5));v=p.initial();v[2*p.n:]=1.;p.evaluate(v)
  h=p.basis.forward(np.ones(p.basis.size));g=p.W*h;expected=np.sum(g[p.free]**2)/(p.n*p.cal.gain_scale**2)
  self.assertAlmostEqual(p.last_components['gain'],expected,places=14)
  self.assertLess(expected,1e-3/(p.cal.gain_scale**2))
 def test_core_free_can_infer_prior_while_outside_fixed(self):
  sh=(14,14);yy,xx=np.indices(sh);cfa=(yy+xx)%3;base=np.ones(sh+(3,));l=np.array([.2,.7,.1]);q0=np.array([1.2,1.,.8]);q0=q0/(q0@l);q=np.broadcast_to(q0,base.shape).copy();m=np.take_along_axis(q,cfa[...,None],-1)[...,0];core=np.zeros(sh,bool);core[5:9,5:9]=True;valid=~core;active=np.ones(sh,bool);active[[0,-1],:]=False;active[:,[0,-1]]=False;cal=Calibration(np.full(3,.05),.2,.5,.5,'synthetic');args=(base,l,m,cfa,valid,np.ones(3),q,np.ones(sh),active,core,np.ones(sh),np.zeros(sh,bool),cal)
  with self.assertRaises(ValueError):solve(*args,core_mode='free',raw_origin=(2,5),maxiter=600)
  image,diag=solve(*args,core_mode='free',raw_origin=(2,5),prior_support=np.ones(sh,bool),maxiter=600);self.assertEqual(diag['status'],'converged',diag['message']);self.assertEqual(diag['free_core_sites'],int(core.sum()));self.assertEqual(diag['observation_sites'],int((active&valid).sum()));self.assertGreater(np.max(abs(image[core]-base[core])),.02);np.testing.assert_array_equal(image[~active],base[~active])
  fixed,di=solve(*args,core_mode='fixed',raw_origin=(2,5),maxiter=600);np.testing.assert_array_equal(fixed[core],base[core]);self.assertEqual(di['free_core_sites'],0)
 def test_invalid_colour_or_empty_prior_not_fabricated(self):
  args=list(self.fixture());args[0][2,2]=[-1,1,1];args[6][:]=np.nan;out,info=solve(*args,raw_origin=(2,5),maxiter=200);np.testing.assert_array_equal(out[2,2],args[0][2,2]);self.assertEqual(info['prior_sites'],0)
if __name__=='__main__':unittest.main()
