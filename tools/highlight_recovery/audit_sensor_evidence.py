"""CPU-only pre-demosaic metadata audit of fixed Bayer and X-Trans inputs."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import ctypes,hashlib,json,sys
from pathlib import Path
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
import numpy as np
import libraw_enhanced
from cores.sensor_evidence import collect_path,cfa_crop_pattern,resolve_sensor_calibration
OUT=(_paths.SHADEWAVE / 'tests/results/sensor-evidence')
PATHS={'xtrans':Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/highlight recovery/_DSF3426.RAF'),'bayer':Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws/IMGP1858/IMGP1858.PEF')}
PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=False); paths=list(PATHS.values())+[PROBE,Path(__file__),Path('cores/sensor_evidence.py'),Path('external/libraw_enhanced/core/libraw_wrapper.cpp'),Path('external/libraw_enhanced/core/libraw_wrapper.h'),Path('external/libraw_enhanced/core/python_bindings.cpp'),Path('external/libraw_enhanced/libraw_enhanced/_version.py'),Path('external/libraw_enhanced/libraw_enhanced/high_level_api.py')];hashes={str(p):sha(p) for p in paths}
 lib=ctypes.CDLL(str(Path('.pixi/libraw-install/lib/libraw.dylib').resolve()));lib.libraw_version.restype=ctypes.c_char_p; version=lib.libraw_version().decode();report={'package_version':libraw_enhanced.__version__,'libraw_version':version,'source_sha256':hashes,'files':{}}
 for name,path in PATHS.items():
  evidence=collect_path(path); native=evidence['native'];geo=native['geometry'];period=geo['pattern_period']; raw=np.asarray(geo['raw_origin_pattern'],dtype=np.uint8);active=cfa_crop_pattern(raw,geo['top_margin'],geo['left_margin'],*period);assert np.array_equal(active,geo['active_origin_pattern'])
  if name=='xtrans':
   with np.load(PROBE) as z:
    y,x,h,w=map(int,z['box']); pred=cfa_crop_pattern(raw,y,x,h,w);assert np.array_equal(np.where(pred==3,1,pred),z['cfa'])
  selected=resolve_sensor_calibration(evidence);assert selected['state']=='unknown'
  (OUT/f'{name}-metadata.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False,allow_nan=False))
  report['files'][name]={'source_sha256':hashes[str(path)],'make':geo['camera_make'],'model':geo['camera_model'],'raw_shape':[geo['raw_height'],geo['raw_width']],'active_shape':[geo['active_height'],geo['active_width']],'margin':[geo['top_margin'],geo['left_margin']],'pattern_period':period,'slots':np.unique(raw).tolist(),'active_phase_verified':True,'probe_phase_verified':name=='xtrans','black_base':native['sensor']['black_base'],'black_repeat':[native['sensor']['black_repeat_rows'],native['sensor']['black_repeat_cols']],'maximum':native['sensor']['maximum'],'wb_slots':native['colour']['camera_wb_4'],'capture':native['capture'],'noise_profile_state':evidence['noise_profile']['state'],'calibration_state':selected['state']}
 assert hashes=={str(p):sha(p) for p in paths}
 (OUT/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
