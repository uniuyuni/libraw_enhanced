"""CFA sensor-map behavior without GPU or demosaic."""
import copy
import os
import unittest
from pathlib import Path
import numpy as np
import libraw_enhanced as lre

class SensorMaps(unittest.TestCase):
 def metadata(self):
  return {'stage':'unpack_snapshot','geometry':{'raw_height':8,'raw_width':9,'top_margin':2,'left_margin':1,'active_height':4,'active_width':6,'raw_origin_pattern':[[0,1],[3,2]],'masked_areas_tlbr':[[2,1,3,2],[0,0,0,0]]},'sensor':{'black_base':64,'black_cblack_full':[1,2,3,7,2,3,0,1,2,10,11,12],'black_repeat_rows':2,'black_repeat_cols':3,'maximum':100}}
 def test_non_symmetric_repeat_and_slot_green_and_threshold(self):
  raw=np.full((8,9),99,np.uint16);raw[2,2]=100;raw[2,3]=101;meta=self.metadata();before=raw.copy();m=lre.build_sensor_maps(raw,meta,(0,0),levels_domain_verified=True)
  self.assertEqual(m['black_level'][2,2],64+float([1,2,3,7][m['cfa'][2,2]])+1)
  self.assertEqual(m['black_level'][3,2],64+float([1,2,3,7][m['cfa'][3,2]])+11)
  self.assertTrue(m['optically_masked'][2,1]);self.assertFalse(m['observation_valid'][2,1])
  self.assertTrue(m['saturation_known'][2,2]);self.assertTrue(m['saturated'][2,2]);self.assertTrue(m['saturated'][2,3]);self.assertFalse(m['saturated'][3,3]);self.assertTrue(m['observation_valid'][3,3])
  self.assertFalse(m['active'][0,0]);self.assertFalse(m['saturation_known'][0,0]);self.assertFalse(m['saturated'][0,0]);np.testing.assert_array_equal(raw,before)
 def test_unknown_never_becomes_confident_and_crop_invariant(self):
  raw=np.full((8,9),100,np.uint16);meta=self.metadata();allmap=lre.build_sensor_maps(raw,meta,(0,0));self.assertIsNone(allmap['variance']);self.assertEqual(allmap['noise_state'],'unknown');self.assertFalse(allmap['saturation_known'].any());self.assertFalse(allmap['observation_valid'].any());self.assertTrue(allmap['reported_saturation_candidate'].any());self.assertEqual(allmap['relative_weight'].max(),0)
  crop=lre.build_sensor_maps(raw[1:6,2:8],meta,(1,2));
  for key in ('cfa','active','optically_masked','black_level','reported_saturation_candidate'):np.testing.assert_array_equal(crop[key],allmap[key][1:6,2:8])
 def test_invalid_metadata_and_coordinates(self):
  raw=np.zeros((2,2),np.uint16);meta=self.metadata()
  for pos in ((True,0),(1.,0),(-1,0),(7,8)):
   with self.assertRaises(ValueError):lre.build_sensor_maps(raw,meta,pos)
  m=copy.deepcopy(meta);m['stage']='postprocess'
  with self.assertRaises(ValueError):lre.build_sensor_maps(raw,m,(0,0))
  m=copy.deepcopy(meta);m['geometry']['masked_areas_tlbr']=[[2,2,1,3]]
  with self.assertRaises(ValueError):lre.build_sensor_maps(raw,m,(0,0))
 def test_invalid_region_before_unpack(self):
  for region in ((True,0,1,1),(1.,0,1,1),(0,0,0,1),(0,0,1)):
   with self.assertRaises(ValueError):lre.read_sensor_observation('not-a-real-file',region=region)
 def test_real_bayer_roi_matches_cached_observations(self):
  path=Path.home() / 'Prototype/highlight-daily-20261202/inputs/raw_restore/IMGP1858.PEF';root=os.environ.get('SHADEWAVE_ROOT');cache=Path(root or '/nonexistent') / 'tests/results/highlight_recovery_v3/cache/sky.npz'
  if not path.exists() or not cache.exists():self.skipTest('local real RAW and cache unavailable')
  out=lre.read_sensor_observation(str(path),region=(1232,2960,24,24));self.assertEqual(out['metadata']['stage'],'unpack_snapshot');self.assertTrue(out['raw_dn'].flags.owndata)
  with np.load(cache) as f:np.testing.assert_array_equal(out['raw_dn'],f['mosaic'][:24,:24])
  maps=lre.build_sensor_maps(out['raw_dn'],out['metadata'],out['raw_origin']);self.assertFalse(maps['saturation_known'].any());self.assertIsNone(maps['variance'])
 def test_corrupt_file_does_not_return_zero_data(self):
  with self.assertRaises(Exception):lre.read_sensor_observation(__file__,region=(0,0,2,2))
  import tempfile
  with tempfile.NamedTemporaryFile() as f:
   f.write(b'not a raw file');f.flush()
   with self.assertRaises(Exception):lre.read_sensor_observation(f.name,region=(0,0,2,2))
 def test_real_xtrans_roi_matches_saved_probe(self):
  path=Path.home() / 'Prototype/highlight-daily-20261202/inputs/Codex/2026-11-14/raw/inputs/highlight recovery/_DSF3426.RAF';probe=Path.home() / 'Prototype/highlight-daily-20261202/inputs/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz'
  if not path.exists() or not probe.exists():self.skipTest('local real RAW and probe unavailable')
  with np.load(probe) as f:
   y,x,_,_=map(int,f['box']);g=lre.read_sensor_metadata(str(path))['geometry'];out=lre.read_sensor_observation(str(path),region=(y+g['top_margin'],x+g['left_margin'],24,24));m=lre.build_sensor_maps(out['raw_dn'],out['metadata'],out['raw_origin']);np.testing.assert_array_equal(m['cfa'],f['cfa'][:24,:24]);np.testing.assert_allclose((out['raw_dn'].astype(float)-1022)/float(f['maximum']),f['mosaic'][:24,:24],atol=1e-7)
if __name__=='__main__':unittest.main()
