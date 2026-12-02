import copy,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_evidence_consumer import estimate_from_observation
import numpy as np
import _paths  # 移管: ShadeWave の cores が要る
if _paths.shadewave_root() is None:
    import pytest
    pytest.skip('SHADEWAVE_ROOT が未設定（ShadeWave の cores.sensor_evidence が要る）', allow_module_level=True)
from cores.sensor_evidence import observation_from_sensor_maps

class SensorMapBridge(unittest.TestCase):
 def maps(self):
  return {'raw_dn':np.array([[5.,10.,30.],[4.,12.,22.]]),'cfa':np.array([[0,1,2],[3,1,2]],dtype=np.uint8),
   'active':np.array([[True,True,True],[True,False,True]]),'measured':np.array([[True,True,True],[True,False,True]]),
   'saturated':np.array([[False,False,True],[False,False,False]]),'observation_valid':np.zeros((2,3),bool),
   'optically_masked':np.zeros((2,3),bool),'optical_mask_known':True,'reported_saturation_candidate':np.array([[False,False,True],[False,False,False]]),
   'black_level':np.array([[10.,10.,10.],[10.,np.nan,10.]]),'variance':None,'noise_state':'unknown'}
 def test_strict_unknown_does_not_invent_validity(self):
  m=self.maps();r=observation_from_sensor_maps(m,10);o=r['observation'];self.assertFalse(o.valid.any());self.assertTrue(o.clipped[0,2]);self.assertFalse(o.clipped[1,1]);self.assertIsNone(o.variance);self.assertEqual(o.variance_state,'unknown')
 def test_explicit_relative_policy_preserves_raw_and_four_slots(self):
  m=self.maps();before=copy.deepcopy(m);o=observation_from_sensor_maps(m,10,use_relative_candidates=True)['observation']
  np.testing.assert_array_equal(o.valid,[[True,True,False],[True,False,True]]);self.assertEqual(o.slot_count,4);self.assertEqual(o.mosaic[0,0],-.5);self.assertEqual(o.mosaic[1,2],1.2)
  for k in m:
   if isinstance(m[k],np.ndarray):np.testing.assert_array_equal(m[k],before[k])
 def test_censor_known_and_invalid_are_independent(self):
  m=self.maps();m['observation_valid'][:]=m['active'];m['observation_valid'][0,2]=False
  union=np.array([[False,True,False],[False,False,False]]);known=np.array([[True,True,False],[False,True,True]])
  r=observation_from_sensor_maps(m,10,censor_evidence={'candidate_union':union,'censor_known':known,'sources':[{'name':'candidate','source':'test','state':'empirical'}]});o=r['observation']
  np.testing.assert_array_equal(o.valid,[[True,False,False],[False,False,True]]);self.assertTrue(o.clipped[0,1]);self.assertFalse(o.clipped[1,0])
 def test_relative_observation_connects_to_existing_estimator(self):
  cfa=np.tile(np.array([[0,1],[3,2]],dtype=np.uint8),(12,12));raw=np.array([1.,.8,.6,.8])[cfa]*100;active=np.ones((24,24),bool);none=np.zeros((24,24),bool)
  m={'raw_dn':raw,'cfa':cfa,'active':active,'measured':active,'saturated':none,'observation_valid':none,'optically_masked':none,'optical_mask_known':True,'reported_saturation_candidate':none,'black_level':np.zeros((24,24)),'variance':None,'noise_state':'unknown'}
  bridge=observation_from_sensor_maps(m,100,use_relative_candidates=True);r=estimate_from_observation(bridge['observation'],[.2,.7,.1],slot_to_rgb=(0,1,2,1),response_gain=[1,1,1,1],response_state='relative',response_source='test',response_domain='pre-WB',model_domain='normalized')
  np.testing.assert_allclose(r.luminance[r.ratio_y.support],.82,atol=1e-12);self.assertIsNone(r.ratio_y.conditional_variance)
 def test_reject_bad_inputs(self):
  m=self.maps()
  for value in (0,-1,np.nan,np.inf):
   with self.assertRaises(ValueError):observation_from_sensor_maps(m,value)
  m['black_level'][0,0]=np.nan
  with self.assertRaises(ValueError):observation_from_sensor_maps(m,10)
  m=self.maps();m['variance']=np.ones((2,3))
  with self.assertRaises(ValueError):observation_from_sensor_maps(m,10)
  m=self.maps();m['optical_mask_known']=False
  with self.assertRaises(ValueError):observation_from_sensor_maps(m,10,use_relative_candidates=True)
if __name__=='__main__':unittest.main()
