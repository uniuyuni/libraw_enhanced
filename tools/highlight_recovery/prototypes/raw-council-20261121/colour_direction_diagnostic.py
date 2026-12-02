import json,hashlib
from pathlib import Path
import numpy as np
O=Path(__file__).parent
with np.load(O/'replay/sun/inputs.npz') as f:z={k:f[k] for k in f.files}
with np.load(O/'sun-decomposition-v2.npz') as f:d={k:f[k] for k in f.files}
p=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117/quality-targets/approved-sun-linear.npz')
with np.load(p) as f:target=f['colour-y'];affected=f['affected']
m=d['eligible'];q=d['q'][m];assert np.all(q>0);assert np.allclose(q@z['y_coeff'],1,atol=1e-12,rtol=0)
ratios=target[m]/q;index=np.argsort(ratios,axis=1);v=np.take_along_axis(ratios,index,axis=1);w=np.take_along_axis(q,index,axis=1);mid=(np.cumsum(w,axis=1)>=w.sum(1)[:,None]/2).argmax(1);optimal_y=v[np.arange(len(v)),mid]
fixed_error=float(abs(z['base'][affected&~m]-target[affected&~m]).sum()/(3*affected.sum()))
report={'fixed_region_RGB_MAE_contribution_on_affected':fixed_error};arrays={}
for key,y in [('without_floor',optimal_y),('with_floor',np.maximum(optimal_y,d['lower'][m]))]:
 out=z['base'].astype(float).copy();out[m]=q*y[:,None];error=float(abs(out[affected]-target[affected]).mean());arrays[key]=out
 report[key]={'continuous_fixed_colour_direction_minimum_RGB_MAE':error,'editable_RGB_MAE_contribution_on_affected':error-fixed_error}
report['limitations']='Target-fitted oracle diagnostic only, never used by reconstruction. Weighted median is continuous L1 optimum for the fixed q direction. Float32 cast can change the bound by rounding. Fixed-region and G-floor effects are reported separately; this is not attribution to G-density selection.'
report['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();(O/'colour-direction-diagnostic.json').write_text(json.dumps(report,indent=2));np.savez_compressed(O/'colour-direction-diagnostic.npz',**arrays);print(json.dumps(report,indent=2))
