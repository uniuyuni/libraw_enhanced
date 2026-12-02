import tempfile,unittest
from pathlib import Path
import numpy as np
import tifffile
import _paths  # 移管: ShadeWave の cores が要る
if _paths.shadewave_root() is None:
    import pytest
    pytest.skip('SHADEWAVE_ROOT が未設定（ShadeWave の cores.sensor_evidence が要る）', allow_module_level=True)
from cores.sensor_evidence import dng_noise_profile,model_variance,cfa_crop_pattern,to_highlight_observation,PhysicalCalibration,resolve_sensor_calibration,normalize_raw_dn
class SensorEvidence(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.path=Path(self.tmp.name)/'fixture.dng';self.geometry={'top_margin':0,'left_margin':0,'active_height':8,'active_width':8,'raw_origin_pattern':[[0,1],[3,2]]}
 def write(self,profile=(.02,.001,.03,.002,.04,.003),dtype='d',planes=True):
  tags=[(50706,'B',4,(1,4,0,0),False),(50829,'I',4,(0,0,8,8),False),(33421,'H',2,(2,2),False),(33422,'B',4,(0,1,1,2),False)]
  if planes:tags.append((50710,'B',3,(0,1,2),False))
  if profile is not None:tags.append((51041,dtype,len(profile),profile,False))
  tifffile.imwrite(self.path,np.zeros((8,8),np.uint16),photometric=32803,metadata=None,extratags=tags)
 def test_dng_selection_and_missing_malformed(self):
  self.write();r=dng_noise_profile(self.path,8,8,geometry=self.geometry);self.assertEqual(r['state'],'available');self.assertEqual(r['cfa_plane_color'],[0,1,2]);self.assertIsNone(r['mapping_to_libraw_slots']);self.assertFalse(r['linear_domain_verified'])
  self.assertEqual(dng_noise_profile(self.path,9,8,geometry=self.geometry)['state'],'unsupported');self.assertEqual(dng_noise_profile(self.path,8,8)['state'],'unsupported')
  self.write(profile=None);self.assertEqual(dng_noise_profile(self.path,8,8,geometry=self.geometry)['state'],'not_present')
  self.write(profile=(0.,.1));self.assertEqual(dng_noise_profile(self.path,8,8,geometry=self.geometry)['state'],'malformed')
  self.write(profile=(.1,.1),dtype='f');self.assertEqual(dng_noise_profile(self.path,8,8,geometry=self.geometry)['state'],'malformed')
 def test_ambiguous_and_big_endian_subifd(self):
  tags=[(50706,'B',4,(1,4,0,0),False),(50829,'I',4,(0,0,8,8),False),(33421,'H',2,(2,2),False),(33422,'B',4,(0,1,1,2),False),(50710,'B',3,(0,1,2),False),(51041,'d',2,(.1,.01),False)]
  with tifffile.TiffWriter(self.path,byteorder='>') as f:
   f.write(np.zeros((8,8),np.uint16),photometric=32803,metadata=None,extratags=tags)
  r=dng_noise_profile(self.path,8,8,geometry=self.geometry);self.assertEqual(r['state'],'available');self.assertEqual(len(r['value']),1)
  with tifffile.TiffWriter(self.path) as f:
   f.write(np.zeros((8,8),np.uint16),photometric=32803,metadata=None,extratags=tags)
   f.write(np.zeros((8,8),np.uint16),photometric=32803,metadata=None,extratags=tags)
  self.assertEqual(dng_noise_profile(self.path,8,8,geometry=self.geometry)['state'],'unsupported')
  with tifffile.TiffWriter(self.path) as f:
   f.write(np.zeros((4,4),np.uint16),subifds=1,metadata=None,extratags=[(50706,'B',4,(1,4,0,0),False)])
   f.write(np.zeros((8,8),np.uint16),photometric=32803,metadata=None,extratags=tags[1:])
  self.assertEqual(dng_noise_profile(self.path,8,8,geometry=self.geometry)['state'],'available')
  self.path.write_bytes(b'II*\x00\xff');self.assertEqual(dng_noise_profile(self.path,8,8,geometry=self.geometry)['state'],'unsupported')
 def test_variance_units_mapping_and_unknown(self):
  p={'state':'available','value':[[.1,.02],[.2,.03],[.3,.04]],'linear_domain_verified':False}
  cfa=np.array([[0,1,2,3]]);z=np.full((1,4),.5);mapping=[0,1,2,1];wb=[2,3,4,5]
  with self.assertRaises(ValueError):model_variance(z,cfa,profile=p,plane_for_slot=mapping,scale=2,wb=wb,linear_domain_verified=True)
  p['linear_domain_verified']=True;r=model_variance(z,cfa,profile=p,plane_for_slot=mapping,scale=2,wb=wb,linear_domain_verified=True)
  expect=np.array([(.1+.08)*4,(.2+.12)*9,(.3+.16)*16,(.2+.12)*25]);np.testing.assert_allclose(r['variance'][0],expect);self.assertEqual(r['state'],'empirical')
  with self.assertRaises(ValueError):to_highlight_observation(z,cfa,np.ones_like(cfa,bool),np.ones_like(z))
  observed=to_highlight_observation(z,cfa,np.ones_like(cfa,bool),np.ones_like(z),slot_count=4);self.assertEqual(observed.slot_count,4);np.testing.assert_array_equal(observed.cfa,cfa)
  o=to_highlight_observation(z[:,:3],cfa[:,:3],np.ones((1,3),bool),np.ones((1,3)));self.assertIsNone(o.variance);self.assertEqual(o.variance_state,'unknown');self.assertIsNone(PhysicalCalibration().full_well_electrons)
 def test_provider_scope_and_payload_hash(self):
  import hashlib,json
  evidence={'native':{'geometry':{'camera_make':'X','camera_model':'Y'},'capture':{'iso_speed':100}},'noise_profile':{'state':'available','value':[[.1,.01]]}}
  supplied={'id':'a','version':'1','make':'X','model':'Y','iso':100,'raw_mode':'RAW','domain':'linear','black_reference':'known','normalization':1,'plane_labels':['R'],'coefficients':[[.1,.01]],'units':'normalized','source':'lab','temperature_conditions':'known'}
  supplied['sha256']=hashlib.sha256(json.dumps(supplied,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
  fields=('raw_mode','domain','black_reference','normalization','plane_labels','units','temperature_conditions');scope={k:supplied[k] for k in fields}
  self.assertEqual(resolve_sensor_calibration(evidence,supplied)['state'],'unknown')
  self.assertEqual(resolve_sensor_calibration(evidence,supplied,expected_scope=scope)['state'],'sensor_calibrated')
  for k in fields:
   wrong=dict(scope);wrong[k]='mismatch';self.assertEqual(resolve_sensor_calibration(evidence,supplied,expected_scope=wrong)['state'],'unknown',k)
  bad=dict(supplied,sha256='a'*64);self.assertEqual(resolve_sensor_calibration(evidence,bad,expected_scope=scope)['state'],'unknown')
 def test_invalid_not_automatically_clipped_when_explicit(self):
  cfa=np.zeros((2,2),dtype=np.uint8);valid=np.array([[True,False],[False,True]]);clipped=np.array([[False,True],[False,False]])
  obs=to_highlight_observation(np.ones((2,2)),cfa,valid,np.ones((2,2)),clipped=clipped)
  np.testing.assert_array_equal(obs.clipped,clipped);self.assertFalse(obs.valid[1,0]);self.assertFalse(obs.clipped[1,0])
  default=to_highlight_observation(np.ones((2,2)),cfa,valid,np.ones((2,2)));np.testing.assert_array_equal(default.clipped,~valid)
 def test_black_normalization_and_wb_variance(self):
  raw=np.array([100.,110.,150.]);black=np.array([100.,100.,110.]);z=normalize_raw_dn(raw,black,100.);np.testing.assert_allclose(z,[0.,.1,.4]);self.assertEqual(raw[0],100.)
  profile={'state':'available','value':[[.2,.01]],'linear_domain_verified':True};cfa=np.array([0,1,2]);var=model_variance(z,cfa,profile=profile,plane_for_slot=[0,0,0,0],scale=2.,wb=[2,3,4,5],linear_domain_verified=True)['variance']
  np.testing.assert_allclose(var,(.4*z+.04)*np.array([4,9,16]))
 def test_signal_metadata_property_unchanged_without_processing(self):
  from libraw_enhanced.high_level_api import RawImage
  obj=RawImage.__new__(RawImage);obj._signal_metadata=None;self.assertIsNone(obj.signal_metadata)
  obj._signal_metadata={'normalization_maximum':2.};copy=obj.signal_metadata;copy['normalization_maximum']=5.;self.assertEqual(obj.signal_metadata['normalization_maximum'],2.)
 def test_nonzero_cfa_crop_phase_and_g2(self):
  raw=np.array([[0,1],[3,2]],np.uint8);crop=cfa_crop_pattern(raw,1,1,4,4);np.testing.assert_array_equal(crop[:2,:2],[[2,3],[1,0]])
  x=np.arange(36,dtype=np.uint8).reshape(6,6)%4;out=cfa_crop_pattern(x,7,5,8,7);self.assertEqual(out[0,0],x[1,5]);self.assertEqual(out[7,6],x[2,5])
if __name__=='__main__':unittest.main()
