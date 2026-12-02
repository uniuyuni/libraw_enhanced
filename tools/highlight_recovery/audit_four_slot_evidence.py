"""Inspect cached K-70 CFA observations without decoding or collapsing greens."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from cores.sensor_evidence import cfa_crop_pattern,to_highlight_observation
from highlight_evidence import measured_wb,low_frequency,VERSION

CACHE=(_paths.SHADEWAVE / 'tests/results/highlight_recovery_v3/cache/sky.npz');META=(_paths.SHADEWAVE / 'tests/results/sensor-evidence/bayer-metadata.json');OUT=(_paths.SHADEWAVE / 'tests/results/four-slot-evidence')
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def main():
 paths=[CACHE,META,Path(__file__),Path('scripts/highlight_evidence.py'),Path('cores/sensor_evidence.py')];hashes={str(p):sha(p) for p in paths}
 metadata=json.loads(META.read_text());native=metadata['native'];g=native['geometry']
 with np.load(CACHE) as f:
  m=f['mosaic'][:256,:256];old=f['cfa'][:256,:256];clipped=f['clipped'][:256,:256];origin=f['origin'].tolist();alignment=f['alignment'].tolist();cached_wb=f['wb'].tolist()
 if alignment!=[g['top_margin'],g['left_margin']]:raise ValueError('cache alignment disagrees with native geometry')
 cfa=cfa_crop_pattern(np.asarray(g['active_origin_pattern'],dtype=np.uint8),*origin,256,256)
 if not np.array_equal(np.where(cfa==3,1,cfa),old):raise ValueError('four-slot CFA phase does not match cached three-colour CFA')
 valid=~clipped;observation=to_highlight_observation(m,cfa,valid,valid.astype(np.float32),slot_count=4)
 native_wb=np.asarray(native['colour']['camera_wb_4'],float)
 if not np.isfinite(native_wb).all() or native_wb[1]<=0:raise ValueError('camera WB unavailable')
 wb=native_wb/native_wb[1];measured,variance=measured_wb(observation,wb);levels=low_frequency(observation)
 result={'version':VERSION,'input_and_code_sha256':hashes,'source':'K-70 cached CFA, no RAW decode','origin_active':origin,'alignment_raw':alignment,'crop_shape':[256,256],'collapsed_cfa_exact':True,'slot_counts':[int((cfa==i).sum()) for i in range(4)],'valid_by_slot':[int((valid&(cfa==i)).sum()) for i in range(4)],'slot_count':observation.slot_count,'variance_state':observation.variance_state,'variance':None,'wb_variance':None if variance is None else 'available','wb4':wb.tolist(),'wb_source':'LibRaw camera_wb_4 divided by G1; relative display/diagnostic WB, not claim of applied decode WB','cached_processed_wb3':cached_wb,'measurement_units':'DN multiplied by relative WB; no black subtraction','measured_shape':list(measured.shape),'low_frequency':[{'support_count':int(x['support'].sum()),'n_eff_median':float(np.median(x['n_eff'][x['support']])) if x['support'].any() else None,'variance':None if x['conditional_variance'] is None else 'available','state':x['variance_state']} for x in levels]}
 if hashes!={str(p):sha(p) for p in paths}:raise RuntimeError('input or code changed')
 OUT.mkdir(parents=True,exist_ok=False);(OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
