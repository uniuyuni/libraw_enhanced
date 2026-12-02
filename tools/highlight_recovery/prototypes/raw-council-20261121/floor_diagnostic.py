import json,hashlib
from pathlib import Path
import numpy as np
O=Path(__file__).parent;P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');results={}
for name in ('sun','flower_petals'):
 with np.load(O/'replay'/name/'inputs.npz') as z:d={k:z[k] for k in z.files}
 with np.load(O/(name+'-decomposition-v2.npz')) as z:e={k:z[k] for k in z.files}
 with np.load(O/'replay'/name/'result.npz') as z:old=z['ratio'].copy()
 m=e['eligible'];out=d['base'].copy();out[m]=(e['q'][m]*np.exp(e['Lpre'][m,None])).astype(out.dtype)
 assert np.isfinite(out).all() and np.array_equal(out[d['core']],d['base'][d['core']]) and np.array_equal(out[d['weight']==0],d['base'][d['weight']==0])
 images={'current':old,'nofloor':out};report={};roi=d['roi'];active=roi&m
 if name=='sun':
  with np.load(P/'quality-targets/approved-sun-linear.npz') as z:target=z['colour-y'].copy();affected=z['affected'].copy()
  projection=target.copy();fixed=d['core']|(d['weight']==0);projection[fixed]=d['base'][fixed];edit=~fixed;projection[edit,1]=np.maximum(projection[edit,1],d['before'][edit,1])
  images.update(target=target,closest_RGB_Gfloor=projection)
  bad=active&(target[...,1]<d['before'][...,1]);delta=d['before'][...,1].astype(float)-target[...,1]
  report['target_vs_floor']={'below_count':int(bad.sum()),'max_deficit':float(delta[bad].max()),'median_deficit':float(np.median(delta[bad])),'valid_G_CFA_count':int((bad&d['valid']&(d['cfa']==1)).sum()),'invalid_G_CFA_count':int((bad&~d['valid']&(d['cfa']==1)).sum()),'non_G_CFA_count':int((bad&(d['cfa']!=1)).sum()),'weight_zero_changed':int(np.any(target!=d['base'],axis=-1)[d['weight']==0].sum()),'fixed_and_Gfloor_minimum_RGB_MAE_on_affected':float(abs(projection[affected]-target[affected]).mean())}
 for key,im in images.items():
  coeff=d['y_coeff'];y=im@coeff;r=np.take_along_axis(im,d['cfa'][...,None],-1)[...,0]-d['mosaic']*d['wb'][d['cfa']]
  met={'CFA_valid_MAE':[float(abs(r[roi&d['valid']&(d['cfa']==k)]).mean()) for k in range(3)],'CFA_valid_mean_signed':[float(r[roi&d['valid']&(d['cfa']==k)].mean()) for k in range(3)],'saved_invalid_site_lower_violations':[int((roi&~d['valid']&(d['cfa']==k)&(r<0)).sum()) for k in range(3)],'active_below_demosaic_G':int((im[...,1][active]<d['before'][...,1][active]).sum())}
  if name=='sun':met['target_RGB_MAE']=float(abs(im[affected]-target[affected]).mean());met['target_Y_MAE']=float(abs(y[affected]-(target@coeff)[affected]).mean())
  report[key]=met
 np.savez_compressed(O/(name+'-floor-diagnostic.npz'),**images);results[name]=report
results['limitations']='Diagnostic only; no production contract change. Saved invalid-site m*wb is an empirical saved lower-bound comparison, not calibrated physical saturation. CFA RGB residual and appearance error are separate.'
results['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();(O/'floor-diagnostic.json').write_text(json.dumps(results,indent=2,allow_nan=False));print(json.dumps(results,indent=2))
