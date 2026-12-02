"""Summarize positive local Y valley depths from existing sector profiles; no solver."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT=_paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_sun_no_rb import perimeter

OUT=ROOT/'tests/results/joint-assumption-audit'
V2=ROOT/'tests/results/joint-boundary-v2'
SUN=ROOT/'tests/results/sun-no-rb-comparison/linear.npz'
paths=[V2/'sun/perimeter.json',V2/'sun/arrays.npz',OUT/'fixed_no_fade.npz',SUN,Path(__file__),ROOT/'scripts/evaluate_sun_no_rb.py']

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 before={str(p):sha(p) for p in paths}
 profiles=json.loads((V2/'sun/perimeter.json').read_text())['sectors']
 with np.load(V2/'sun/arrays.npz') as z, np.load(OUT/'fixed_no_fade.npz') as f, np.load(SUN) as src:
  profiles.update(perimeter({'fixed_no_fade':f['rgb']},z['core'],src['transform']))
 result={}
 for label,sectors in profiles.items():
  valleys=[]
  for sector,rows in enumerate(sectors):
   for i in range(2,len(rows)-1):
    left,mid,right=(rows[j]['y_median'] for j in (i-1,i,i+1))
    if any(x is None or not np.isfinite(x) or x<=0 for x in (left,mid,right)):continue
    if mid<left and mid<right:
     valleys.append({'sector':sector,'bin_index':i,'distance':rows[i]['distance'],
                     'depth_ev':float(np.log2(min(left,right)/mid)),
                     'left_y':left,'center_y':mid,'right_y':right})
  depth=[x['depth_ev'] for x in valleys]
  result[label]={'count':len(depth),'max_depth_ev':max(depth) if depth else None,
                 'median_depth_ev':float(np.median(depth)) if depth else None,
                 'sum_depth_ev':sum(depth),'valleys':valleys}
 if before!={str(p):sha(p) for p in paths}:raise RuntimeError('input changed')
 (OUT/'valley-depth.json').write_text(json.dumps({'definition':'log2(min(Y left, Y right)/Y center) for positive strict local minima; bins 2 through penultimate; 16 sectors','source_sha256':before,'source_unchanged':True,'cases':result},indent=2,ensure_ascii=False,allow_nan=False)+'\n')

if __name__=='__main__':main()
