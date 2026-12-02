import json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_evidence import ObservationEvidence,EstimateEvidence,HighlightEvidence,measured_wb,luminance_adapter,low_frequency
from highlight_raw_luminance import reconstruct_luminance
from export_highlight_evidence import display_crop
from export_highlight_recovery_gallery import orient
class Evidence(unittest.TestCase):
 def obs(self,variance=None,state='unknown'):
  y,x=np.indices((9,9)); cfa=((x+y)%3).astype(np.uint8); valid=np.ones((9,9),bool);valid[0,0]=False
  return ObservationEvidence(np.full((9,9),.5),cfa,valid,~valid,valid.astype(float),variance,state)
 def test_unknown_unit_route_and_separate_support(self):
  o=self.obs();valid,var=luminance_adapter(o);self.assertIsNone(var);q=np.ones((9,9,3));coef=np.ones(3)/3
  a,sa,_=reconstruct_luminance(o.mosaic,o.cfa,o.valid,q,coef);b,sb,_=reconstruct_luminance(o.mosaic,o.cfa,valid,q,coef,noise_variance=var)
  np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(sa,sb)
  colour=EstimateEvidence(np.ones((9,9),bool)); y=EstimateEvidence(np.eye(9,dtype=bool));bundle=HighlightEvidence(o,colour,y,y)
  self.assertFalse(np.array_equal(bundle.colour.support,bundle.ratio_y.support));self.assertIsNone(bundle.colour.conditional_variance)
  self.assertIsNone(json.loads(json.dumps({'variance':bundle.observation.variance}))['variance'])
 def test_single_measured_wb_calibration_and_clipped(self):
  o=self.obs(np.full((9,9),.04),'sensor_calibrated');m,var=measured_wb(o,[2,3,4]);self.assertEqual(m.shape,(9,9));np.testing.assert_allclose(var,.04*np.array([2,3,4])[o.cfa]**2)
  valid,eff=luminance_adapter(o);self.assertFalse(valid[0,0]);self.assertEqual(o.mosaic[0,0],.5);self.assertEqual(eff[1,1],.04)
  o.relative_weight[1,1]=.25;v,e=luminance_adapter(o,use_relative=True);self.assertAlmostEqual(e[1,1],.16);o.relative_weight[2,2]=0;v,e=luminance_adapter(o,use_relative=True);self.assertFalse(v[2,2]);self.assertTrue(np.isfinite(e).all())
 def test_low_frequency_exact_kernel_and_missing(self):
  o=self.obs(np.full((9,9),.04),'sensor_calibrated');result=low_frequency(o,sigma=1,truncate=1);k=np.exp(-.5*np.arange(-1,2)**2);k/=k.sum();K=k[:,None]*k[None,:];cy,cx=4,4
  mask=(o.valid[cy-1:cy+2,cx-1:cx+2] & (o.cfa[cy-1:cy+2,cx-1:cx+2]==1));w=K*mask;mass=w.sum();neff=mass**2/(w*w).sum();var=.04*(w*w).sum()/mass**2
  self.assertAlmostEqual(result[1]['mass'][cy,cx],mass);self.assertAlmostEqual(result[1]['n_eff'][cy,cx],neff);self.assertAlmostEqual(result[1]['conditional_variance'][cy,cx],var)
  o.valid[:]=False;o.clipped[:]=True;result=low_frequency(o,sigma=1,truncate=1);self.assertFalse(result[1]['support'].any());self.assertTrue(np.isnan(result[1]['conditional_variance']).all());self.assertEqual(result[1]['n_eff'].max(),0)
 def test_uncalibrated_opt_in_and_variance_state(self):
  o=self.obs(np.full((9,9),.04),'empirical')
  with self.assertRaises(ValueError): luminance_adapter(o)
  valid,var=luminance_adapter(o,uncalibrated_var_as_relative=True);self.assertEqual(var[1,1],.04)
  result=low_frequency(o,sigma=1,truncate=1);self.assertEqual(result[0]['variance_state'],'empirical');self.assertIn('independent_input_noise',result[0]['assumptions'])
  original=o.mosaic.copy();luminance_adapter(o,uncalibrated_var_as_relative=True);low_frequency(o,sigma=1,truncate=1);np.testing.assert_array_equal(o.mosaic,original)
 def test_validation_of_evidence(self):
  o=self.obs();o.mosaic[1,1]=np.nan
  with self.assertRaises(ValueError):self.obs_from(o)
  o.mosaic[1,1]=.5;o.mosaic[0,0]=np.nan;self.obs_from(o)
  support=np.ones((2,2),bool)
  with self.assertRaises(ValueError):EstimateEvidence(support,variance_factor=np.full((2,2),-1.))
  with self.assertRaises(ValueError):EstimateEvidence(support,conditional_variance=np.zeros((2,2)),calibration_state='sensor_calibrated')
 def obs_from(self,o):return ObservationEvidence(o.mosaic,o.cfa,o.valid,o.clipped,o.relative_weight)
 def test_display_native_orientation_and_crop(self):
  a=np.arange(192*3600,dtype=np.int32).reshape(192,3600)
  expected=orient(a,5)[2400:3000,:192];actual=display_crop(a,5)
  np.testing.assert_array_equal(actual,expected);self.assertGreater(np.ptp(actual),0)
 def test_four_slot_green_weights_and_support_are_independent(self):
  cfa=np.tile(np.array([[0,1],[3,2]],dtype=np.uint8),(3,3));valid=np.ones((6,6),bool);m=np.ones((6,6));variance=np.full((6,6),.25)
  o=ObservationEvidence(m,cfa,valid,~valid,np.ones((6,6)),variance,'sensor_calibrated',slot_count=4)
  measured,v=measured_wb(o,[2,3,4,5]);self.assertEqual(measured[0,1],3);self.assertEqual(measured[1,0],5);self.assertEqual(v[0,1],2.25);self.assertEqual(v[1,0],6.25)
  with self.assertRaises(ValueError):measured_wb(o,[2,3,4])
  with self.assertRaises(ValueError):luminance_adapter(o)
  scales=low_frequency(o,sigma=1,truncate=1);self.assertEqual(len(scales),4)
  self.assertFalse(np.array_equal(scales[1]['mass'],scales[3]['mass']))
  only_g2=np.where(cfa==3,1.,0.);o.relative_weight[:]=only_g2;scales=low_frequency(o,sigma=1,truncate=1)
  self.assertFalse(scales[1]['support'].any());self.assertTrue(scales[3]['support'].any())
  with self.assertRaises(ValueError):ObservationEvidence(m,cfa,valid,~valid,np.ones((6,6)))
  with self.assertRaises(ValueError):ObservationEvidence(m,cfa,valid,~valid,np.ones((6,6)),slot_count=5)
 def test_three_slot_default_matches_explicit(self):
  a=self.obs();b=ObservationEvidence(a.mosaic,a.cfa,a.valid,a.clipped,a.relative_weight,slot_count=3)
  for x,y in zip(low_frequency(a),low_frequency(b)):
   np.testing.assert_array_equal(x['mass'],y['mass']);np.testing.assert_array_equal(x['n_eff'],y['n_eff'])
  for x,y in zip(measured_wb(a,[2,1,3]),measured_wb(b,[2,1,3])):
   if x is None:self.assertIsNone(y)
   else:np.testing.assert_array_equal(x,y)
 def test_reject_claim_unknown_with_variance(self):
  with self.assertRaises(ValueError):self.obs(np.ones((9,9)),'unknown')
if __name__=='__main__':unittest.main()
