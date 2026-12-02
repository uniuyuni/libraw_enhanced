import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_evidence import ObservationEvidence
from highlight_evidence_consumer import estimate_from_observation
from highlight_luminance_colour import estimate_colour
from highlight_raw_luminance import reconstruct_luminance

class Consumer(unittest.TestCase):
 def test_three_slot_matches_direct_exactly(self):
  y,x=np.indices((24,24));cfa=((x+y)%3).astype('uint8');m=np.array([.7,.9,1.1])[cfa];valid=np.ones((24,24),bool);valid[8,8]=False
  obs=ObservationEvidence(m,cfa,valid,~valid,valid.astype(float));coeff=np.array([.2,.7,.1]);out=estimate_from_observation(obs,coeff)
  q,anchors,dist,_,_=estimate_colour(m,cfa,valid,coeff);yv,s,diag=reconstruct_luminance(m,cfa,valid,q,coeff)
  for a,b in ((out.q,q),(out.colour.anchors,anchors),(out.colour.anchor_distance,dist),(out.luminance,yv),(out.ratio_y.support,s),(out.ratio_y.variance_factor,diag['intercept_variance_factor'])):np.testing.assert_array_equal(a,b)
  self.assertIsNone(out.ratio_y.conditional_variance);self.assertIs(out.observation,obs);self.assertEqual(out.provenance['noise_weight_policy'],'unit_proxy');self.assertEqual(out.provenance['variance_factor_units'],'unit-noise amplification factor')
 def make_four(self):
  cfa=np.tile(np.array([[0,1],[3,2]],dtype=np.uint8),(18,18));gain=np.array([1.,2.,.7,4.]);rgb=np.array([1.1,.8,.5]);mapping=np.array([0,1,2,1]);m=rgb[mapping[cfa]]*gain[cfa]
  valid=np.ones(cfa.shape,bool);valid[10,10]=False;var=.01*gain[cfa]**2
  return ObservationEvidence(m,cfa,valid,~valid,valid.astype(float),var,'sensor_calibrated',slot_count=4),gain
 def test_four_slot_gain_and_variance_preserve_original(self):
  obs,gain=self.make_four();original=obs.mosaic.copy();v0=obs.variance.copy(); coeff=np.array([.2,.7,.1]);args=dict(slot_to_rgb=(0,1,2,1),response_gain=gain,response_state='empirical',response_source='test calibration',response_domain='black-subtracted raw',model_domain='normalized model')
  out=estimate_from_observation(obs,coeff,**args);np.testing.assert_allclose(out.luminance[out.ratio_y.support],np.array([1.1,.8,.5])@coeff,atol=1e-12)
  self.assertIsNotNone(out.ratio_y.conditional_variance);self.assertEqual(out.ratio_y.calibration_state,'sensor_calibrated');np.testing.assert_array_equal(obs.mosaic,original);np.testing.assert_array_equal(obs.variance,v0)
  self.assertEqual(out.provenance['noise_weight_policy'],'sensor_calibrated_inverse_variance');self.assertEqual(out.provenance['variance_factor_units'],'conditional model-Y squared units');self.assertEqual(out.provenance['response_gain'],gain.tolist());self.assertEqual(out.provenance['response_domain'],'black-subtracted raw')
  changed=obs.mosaic.copy();changed[~obs.valid]=np.nan;obs2=ObservationEvidence(changed,obs.cfa,obs.valid,obs.clipped,obs.relative_weight,obs.variance,obs.variance_state,slot_count=4)
  same=estimate_from_observation(obs2,coeff,**args);np.testing.assert_array_equal(out.luminance,same.luminance)
 def test_missing_response_and_uncalibrated_variance(self):
  obs,gain=self.make_four();coeff=np.array([.2,.7,.1]);args=dict(slot_to_rgb=(0,1,2,1),response_gain=gain,response_state='relative',response_source='specified',response_domain='raw',model_domain='model')
  for key in args:
   bad=args.copy();bad.pop(key)
   with self.assertRaises((ValueError,TypeError)):estimate_from_observation(obs,coeff,**bad)
  bad=args.copy();bad['response_gain']=[1,0,1,1]
  with self.assertRaises(ValueError):estimate_from_observation(obs,coeff,**bad)
  obs.variance_state='empirical'
  with self.assertRaises(ValueError):estimate_from_observation(obs,coeff,**args)
  out=estimate_from_observation(obs,coeff,uncalibrated_var_as_relative=True,**args);self.assertIsNone(out.ratio_y.conditional_variance);self.assertIn('relative proxy',out.provenance['variance_factor_units'])
 def test_colour_variance_downweights_an_outlier(self):
  y,x=np.indices((24,24));cfa=((x+y)%3).astype(np.uint8);valid=np.ones((24,24),bool);m=np.ones((24,24));m[12,12]=4.
  coeff=np.ones(3)/3;variance=np.ones((24,24));variance[12,12]=1e6
  _,_,_,plain,_=estimate_colour(m,cfa,valid,coeff);_,_,_,weighted,_=estimate_colour(m,cfa,valid,coeff,noise_variance=variance)
  self.assertGreater(abs(plain[12,12,0]-1),.01);self.assertLess(abs(weighted[12,12,0]-1),1e-5)
  valid[0,0]=False;variance[0,0]=np.nan;estimate_colour(m,cfa,valid,coeff,noise_variance=variance)
  variance[1,1]=0
  with self.assertRaises(ValueError):estimate_colour(m,cfa,valid,coeff,noise_variance=variance)
 def test_no_anchors_are_unavailable(self):
  obs,_=self.make_four();obs.valid[:]=False;obs.clipped[:]=True
  out=estimate_from_observation(obs,[.2,.7,.1],slot_to_rgb=(0,1,2,1),response_gain=[1,2,1,4],response_state='relative',response_source='test',response_domain='raw',model_domain='model')
  self.assertFalse(out.colour.support.any());self.assertFalse(out.ratio_y.support.any());self.assertTrue(np.isnan(out.luminance).all())
if __name__=='__main__':unittest.main()
