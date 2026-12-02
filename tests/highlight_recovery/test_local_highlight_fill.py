import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
import _paths  # 移管: ShadeWave の場所
from local_highlight_fill import implement_local_fill,derive_preserve_mask
from highlight_raw_luminance import local_plane
from saturated_core_gain import find_saturated_cores

class LocalFill(unittest.TestCase):
 def scene(self):
  y,x=np.indices((31,31));zr=.01*x+.005*y;zb=-.008*x+.012*y;lum=np.exp(.01*x-.003*y);coeff=np.array([.2,.7,.1]);u=np.stack([np.exp(zr),np.ones_like(zr),np.exp(zb)],-1);truth=u/(u@coeff)[...,None]*lum[...,None]
  valid=np.ones((31,31),bool);valid[15,15]=False;region=np.zeros((31,31),bool);region[12:19,12:19]=True;base=truth.copy();base[region]*=.6;before=base.copy();before[15,15,0]+=.3
  return truth,base,before,valid,np.zeros((31,31),np.uint8),coeff,region
 def test_harmonic_field_color_y_and_exact_outside(self):
  truth,base,before,valid,cfa,coeff,region=self.scene();one,two,maps,diag=implement_local_fill(base,before,valid,cfa,coeff)
  np.testing.assert_array_equal(maps['affected'],region);np.testing.assert_allclose(two[region],truth[region],atol=2e-14)
  np.testing.assert_allclose((one@coeff)[region],(base@coeff)[region],atol=5e-15)
  np.testing.assert_array_equal(one[~region],base[~region]);np.testing.assert_array_equal(two[~region],base[~region]);self.assertEqual(diag['components'][0]['status'],'filled')
  self.assertGreater(two.max(),1.)
 def test_protected_core_is_exact_and_boundary_roles_separate(self):
  _,base,before,valid,cfa,coeff,region=self.scene();preserve=np.zeros(valid.shape,bool);preserve[14:17,14:17]=True
  one,two,m,diag=implement_local_fill(base,before,valid,cfa,coeff,preserve_mask=preserve)
  np.testing.assert_array_equal(one[preserve],base[preserve]);np.testing.assert_array_equal(two[preserve],base[preserve]);np.testing.assert_array_equal((one@coeff)[preserve],(base@coeff)[preserve])
  np.testing.assert_array_equal(m['affected'],region&~preserve);self.assertTrue(m['display_held_boundary'].any());self.assertTrue(m['outer_boundary'].any());self.assertFalse((m['display_held_boundary']&m['outer_boundary']).any());self.assertTrue((m['display_held_boundary']<=preserve).all());self.assertEqual(diag['components'][0]['display_held_anchor_sites'],int(m['display_held_boundary'].sum()))
 def test_all_preserved_and_invalid_mask(self):
  _,base,before,valid,cfa,coeff,_=self.scene();one,two,m,d=implement_local_fill(base,before,valid,cfa,coeff,preserve_mask=np.ones(valid.shape,bool));np.testing.assert_array_equal(one,base);np.testing.assert_array_equal(two,base);self.assertFalse(m['affected'].any());self.assertEqual(d['components'][0]['status'],'all_preserved')
  for bad in (np.ones((2,2),bool),np.ones(valid.shape,float)):
   with self.assertRaises(ValueError):implement_local_fill(base,before,valid,cfa,coeff,preserve_mask=bad)
 def test_default_matches_saved_previous_version(self):
  import importlib.util
  path=(_paths.SHADEWAVE / 'tests/results/local-highlight-fill-v1/source-local-highlight-fill-v0.1.0.py')
  if not path.exists():self.skipTest('previous source snapshot unavailable')
  spec=importlib.util.spec_from_file_location('saved_local_fill',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
  _,base,before,valid,cfa,coeff,_=self.scene();a=old.implement_local_fill(base,before,valid,cfa,coeff);b=implement_local_fill(base,before,valid,cfa,coeff)
  np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])
  for name in a[2]:np.testing.assert_array_equal(a[2][name],b[2][name])
 def test_tiled_preserve_matches_full_for_bayer_and_xtrans(self):
  rng=np.random.default_rng(21);shape=(54,62);valid=np.ones(shape,bool);valid[17:37,20:43]=False;valid[:9,:8]=False;y,x=np.indices(shape)
  bayer=np.array([[0,1],[1,2]],dtype=np.uint8);xtrans=np.array([[1,1,0,1,1,2],[1,1,2,1,1,0],[2,0,1,0,2,1],[1,1,2,1,1,0],[1,1,0,1,1,2],[0,2,1,2,0,1]],dtype=np.uint8)
  for cfa in (bayer[y%2,x%2],xtrans[y%6,x%6]):
   orig=valid.copy();expected_support=local_plane(np.zeros(shape),valid.astype(float),radius=3)[1];expected,_=find_saturated_cores(expected_support,valid,cfa)
   self.assertTrue(expected.any());np.testing.assert_array_equal(derive_preserve_mask(valid,cfa,tile_size=13),expected);np.testing.assert_array_equal(derive_preserve_mask(valid,cfa,tile_size=512),expected);np.testing.assert_array_equal(valid,orig)
  clean=np.ones(shape,bool);self.assertFalse(derive_preserve_mask(clean,cfa,tile_size=10).any())
  edge=np.ones(shape,bool);edge[:20,:20]=False;self.assertFalse(derive_preserve_mask(edge,cfa,tile_size=11).any())
 def test_saved_sun_preserve_matches_exact_core(self):
  path=(_paths.SHADEWAVE / 'tests/results/sun-no-rb-comparison/linear.npz')
  if not path.exists():self.skipTest('cached sun data unavailable')
  with np.load(path) as z:
   actual=derive_preserve_mask(z['valid'],z['cfa']);np.testing.assert_array_equal(actual,z['core']);self.assertEqual(actual.sum(),9225)
 def test_mask_independent_of_neutral_or_magenta(self):
  _,base,before,valid,cfa,coeff,_=self.scene();_,_,a,_=implement_local_fill(base,before,valid,cfa,coeff)
  neutral=np.ones_like(base);before2=neutral.copy();before2[15,15,1]=2;_,_,b,_=implement_local_fill(neutral,before2,valid,cfa,coeff)
  np.testing.assert_array_equal(a['affected'],b['affected'])
 def test_noop_and_edge_component_excluded(self):
  _,base,_,valid,cfa,coeff,_=self.scene();one,two,m,d=implement_local_fill(base,base,valid,cfa,coeff);np.testing.assert_array_equal(one,base);self.assertFalse(m['affected'].any())
  valid[:]=True;valid[1,1]=False;before=base.copy();before[1,1]=3;one,two,m,d=implement_local_fill(base,before,valid,cfa,coeff);np.testing.assert_array_equal(two,base);self.assertTrue(m['excluded'].any());self.assertEqual(d['components'][0]['status'],'touches_image_edge')
 def test_invalid_anchor_preserves_whole_component(self):
  _,base,before,valid,cfa,coeff,_=self.scene();base[11,15,1]=-1;one,two,m,d=implement_local_fill(base,before,valid,cfa,coeff);np.testing.assert_array_equal(one,base);np.testing.assert_array_equal(two,base);self.assertFalse(m['affected'].any());self.assertEqual(d['components'][0]['status'],'invalid_rgb_or_y')
if __name__=='__main__':unittest.main()
