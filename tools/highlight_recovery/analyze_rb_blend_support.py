"""Add target-restricted local support and own-CFA updates to the saved audit."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from audit_rb_blend_support import OUT,SYN,stats as _stats
def stats(v):
 r=_stats(v);r["p95_abs"]=float(np.percentile(np.abs(v),95)) if v.size else None;return r
D=ROOT/'tests/results/no-rb-real-control';SUN=ROOT/'tests/results/sun-no-rb-comparison/linear.npz'
def main():
 res=json.loads((OUT/'results.json').read_text());extra={}
 for name in ('sun','petals','leaves','warm_to_neutral','true_magenta','colour_boundary','no_op'):
  src=SUN if name=='sun' else D/name/'linear.npz' if name in ('petals','leaves') else SYN/f'{name}.npz'
  info=res['cases']['_DSF3426' if name=='sun' else '_DSF4124' if name in ('petals','leaves') else name]['global'];t=info.get('threshold',.5)
  with np.load(src) as z:valid=z['valid'].copy();cfa=z['cfa'].copy()
  with np.load(OUT/name/'maps.npz') as z:
   before=z['before'];g=z['g_only'];rb=z['rb_added'];support=z['local_supported'];ratio=z['log_local_over_global'];core=z['core'];target=(before[...,0]>=np.float32(t))&(before[...,2]>=np.float32(t));local={};distances={}
   for c in (0,2):
    available=valid&(cfa==c); distances[c]=distance_transform_edt(~available) if available.any() else np.full(valid.shape,np.inf)
   for zone,mask in [('all',np.ones(target.shape,bool)),('target',target),('target_noncore',target&~core)]:
    common=mask&support;local[zone]={'count':int(mask.sum()),'both_supported_positive':int(common.sum()),'unknown':int((mask&~support).sum()),'log_local_ratio_over_global':stats(ratio[common]),'nearest_R_distance':stats(distances[0][common]),'nearest_B_distance':stats(distances[2][common])}
   updates={}
   for channel in range(3):
    for v in (True,False):
     mask=target&(cfa==channel)&(valid==v);updates[f'{channel}_{"valid" if v else "invalid"}']={'G_stage_own_delta':stats((g[...,channel]-before[...,channel])[mask]),'RB_stage_own_delta':stats((rb[...,channel]-g[...,channel])[mask])}
   extra[name]={'threshold':t,'target_count':int(target.sum()),'target_local_fit':local,'target_own_site_updates':updates}
 (OUT/'additional-analysis.json').write_text(json.dumps({'script_sha256':sha(Path(__file__)),'description':'Target means before R and B >= threshold; separate CFA samples; no probability/confidence calibration. Local window is 7x7 and truncated at saved ROI edge.', 'cases':extra},indent=2,allow_nan=False))
 print('additional target-restricted data ready')
if __name__=='__main__':main()
