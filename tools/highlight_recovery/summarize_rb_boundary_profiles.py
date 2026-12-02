"""Summarize median chroma/Y jumps on identical 16-sector masks."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json,sys
from pathlib import Path
import numpy as np
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
P=ROOT/'tests/results/rb-boundary-causes-v1/sun-perimeter.json'
def main():
 data=json.loads(P.read_text());result={}
 for name,rows in data['sectors'].items():
  a=[];b=[];y=[]
  for bins in rows:
   for i,j,arr in [(0,2,a),(2,3,b)]:
    u=bins[i]['linear_srgb_over_Y_median'];v=bins[j]['linear_srgb_over_Y_median']
    if u is not None and v is not None:arr.append(float(np.linalg.norm(np.array(u)-v)))
   u=bins[0]['Y_median'];v=bins[2]['Y_median']
   if u is not None and v is not None:y.append(float(v-u))
  def stat(v):return {'count':len(v),'median':float(np.median(v)) if v else None,'max':float(np.max(v)) if v else None}
  result[name]={'core_to_first_exterior_colour_direction_l2':stat(a),'first_to_second_exterior_colour_direction_l2':stat(b),'first_exterior_minus_core_Y':stat(y)}
 out={'description':'L2 distance between per-sector median linear sRGB/Y; core may be spatially broad. This is direction contrast, not perceptual colour difference or ground truth. Shared positive-Y mask.','input_sha256':sha(P),'script_sha256':sha(Path(__file__)),'cases':result};(P.parent/'sun-profile-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
