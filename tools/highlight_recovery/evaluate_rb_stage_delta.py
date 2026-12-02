"""Separate saved sun G-only and R/B stages; no decode."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from evaluate_sun_no_rb import perimeter
from evaluate_rb_factorial import S,PROBE,OUT,Y,metric
P=ROOT/'tests/results/sun-neutralisation-ablation/linear.npz'
def main():
 paths=[P,S,PROBE,ROOT/'tests/results/sun-neutralisation-ablation/results.json'];hashes={str(p):sha(p) for p in paths}
 with np.load(P) as a,np.load(S) as b,np.load(PROBE) as p:
  for k in ('before','valid','cfa','core','transform'):assert np.array_equal(a[k],b[k]),k
  g=a['g-only'].astype(float);rb=a['neutral-no-loca'].astype(float);valid=a['valid'].copy();cfa=a['cfa'].copy();core=a['core'].copy();transform=a['transform'].copy();mosaic=b['mosaic'].copy();wb=p['wb'].copy()
 coeff=Y@transform;gy=g@coeff;ry=rb@coeff;eligible=(gy>0)&(ry>0)&np.isfinite(g).all(-1)&np.isfinite(rb).all(-1);sat=sum(maximum_filter((~valid&(cfa==c)).astype(np.uint8),size=7) for c in range(3));roi=np.zeros(valid.shape,bool);roi[:,634:1146]=True
 zones={}
 for name,mask in [('all',np.ones(valid.shape,bool)),('roi',roi),('core',core),('noncore',~core),*[(f'saturated_near_{i}',sat==i) for i in range(4)]]:
  use=mask&eligible;delta=(ry-gy)[use];qd=rb[use]/ry[use,None]-g[use]/gy[use,None]
  zones[name]={'count':int(use.sum()),'mean_Y_delta':float(delta.mean()) if delta.size else None,'Y_delta_p10_p50_p90':np.percentile(delta,[10,50,90]).tolist() if delta.size else None,'mean_abs_direction_delta':float(np.mean(abs(qd))) if delta.size else None,'g_only':metric(g,g,mosaic,cfa,valid,wb,mask,sat,core,coeff,transform),'rb_added':metric(rb,g,mosaic,cfa,valid,wb,mask,sat,core,coeff,transform)}
 sectors=perimeter({'g_only':g,'rb_added':rb},core,transform);valleys={}
 for n,rows in sectors.items():
  depths=[]
  for bins in rows:
   for i in range(2,len(bins)-1):
    a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
    if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:depths.append(float(np.log2(min(a,c)/b)))
  valleys[n]={'count':len(depths),'max_depth_ev':max(depths) if depths else None,'sum_depth_ev':sum(depths)}
 assert {p:sha(Path(p)) for p in hashes}==hashes
 (OUT/'sun'/'stage-delta.json').write_text(json.dumps({'input_sha256':hashes,'script_sha256':sha(Path(__file__)),'input_alignment_exact':['before','valid','cfa','core','transform'],'box_yxhw':[2590,1200,192,3600],'comparison':'g-only to neutral-no-loca; excludes LoCA and later headroom/G-retention/field','valleys':valleys,'zones':zones},indent=2,allow_nan=False))
 print('stage valleys',valleys)
if __name__=='__main__':main()
