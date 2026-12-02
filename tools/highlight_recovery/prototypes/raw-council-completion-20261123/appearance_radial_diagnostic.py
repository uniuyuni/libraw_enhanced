import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import label,maximum_filter
O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');sys.path.insert(0,str(O))
from appearance_local_curvature import scene
from appearance_core_majority import C,read,render,R

def describe(d,current):
 prior,info=render(d,current);active=np.any(prior!=current,axis=-1);labs,n=label(maximum_filter(~d['valid'],size=7),structure=np.ones((3,3)));counts=np.bincount(labs.ravel());counts[0]=0;component=labs==np.argmax(counts);cy,cx=np.argwhere(component).mean(0);yy,xx=np.indices(active.shape);dy=yy-cy;dx=xx-cx;r=np.hypot(dy,dx);ux=np.divide(dx,r,out=np.zeros_like(r),where=r>0);uy=np.divide(dy,r,out=np.zeros_like(r),where=r>0);coef=d['y_coeff'];a=prior@coef;b=current@coef;qa=np.divide(prior,a[...,None],out=np.zeros_like(prior,dtype=float),where=a[...,None]>0);qb=np.divide(current,b[...,None],out=np.zeros_like(current,dtype=float),where=b[...,None]>0);fields={'Y':a-b,'qR':qa[...,0]-qb[...,0],'qB':qa[...,2]-qb[...,2]};stats={}
 for key,v in fields.items():
  gy,gx=np.gradient(v);rad=gy*uy+gx*ux;tan=-gy*ux+gx*uy;region=active&(r>0);stats[key]={'difference_median':float(np.median(v[region])) if region.any() else None,'radial_gradient_median':float(np.median(rad[region])) if region.any() else None,'radial_positive_fraction':float((rad[region]>0).mean()) if region.any() else None,'tangent_gradient_median':float(np.median(tan[region])) if region.any() else None,'tangent_positive_fraction':float((tan[region]>0).mean()) if region.any() else None}
 # Same-color observed ±6 triplet residuals compare current/appearance at observed positions.
 c=d['cfa'];valid=d['valid'];obs=d['mosaic']*d['wb'][c];results={};h,w=c.shape
 for axis,ddy,ddx in [('horizontal',0,6),('vertical',6,0)]:
  sy=slice(ddy,h-ddy);sx=slice(ddx,w-ddx);mid=np.s_[sy,sx];left=np.s_[slice(0,h-2*ddy),slice(0,w-2*ddx)];right=np.s_[slice(2*ddy,h),slice(2*ddx,w)];supported=active[mid]&valid[mid]&valid[left]&valid[right]&(c[mid]==c[left])&(c[mid]==c[right]);out={}
  for k in range(3):
   mask=supported&(c[mid]==k);v=[]
   for im in (None,current,prior):
    source=obs if im is None else np.take_along_axis(im,c[...,None],-1)[...,0];v.append(source[mid]-.5*(source[left]+source[right]))
   out[str(k)]={'count':int(mask.sum()),'current_abs_error':float(abs(v[1][mask]-v[0][mask]).mean()) if mask.any() else None,'majority_abs_error':float(abs(v[2][mask]-v[0][mask]).mean()) if mask.any() else None}
  results[axis]=out
 return {'active':int(active.sum()),'difference':stats,'same_colour_raw_triplets':results}
cases={}
for name,path in [('sun',C/'sun/inputs.npz'),('old_warm',C.parent/'warm_to_neutral-colour-pair-inputs.npz')]:
 d=read(path);current=read(C/'sun/result.npz')['ratio'] if name=='sun' else read(C.parent/'warm_to_neutral-colour-pair.npz')['current'];cases[name]=describe(d,current)
 if name=='sun':
  z=read(R/'tests/results/local-highlight-fill-v2/linear.npz');prior,_=render(d,current);cases[name]['solar_target_rgb_MAE']={'current':float(abs(current[z['affected']]-z['colour-y'][z['affected']]).mean()),'majority':float(abs(prior[z['affected']]-z['colour-y'][z['affected']]).mean())}
for kind in ('warm','reflection'):
 for sensor in ('bayer','xtrans'):
  for phase in (0,1):
   d,current,truth,mask,line=scene(sensor,phase,kind);name=f'{kind}_{sensor}_{phase}';cases[name]=describe(d,current);prior,_=render(d,current);coeff=d['y_coeff'];ty=truth@coeff
   cases[name]['truth_q_MAE']={}
   for key,im in [('current',current),('majority',prior)]:
    y=im@coeff;good=mask&(y>0)&(ty>0);cases[name]['truth_q_MAE'][key]=float(abs(im[good]/y[good,None]-truth[good]/ty[good,None]).mean())
Path(sys.argv[1]).write_text(json.dumps({'method':'Sign and median of radial and tangent gradient of majority-minus-current Y and q, centred at largest 7x7-dilated clipped component. RAW comparison is same-colour valid ±6 triplet curvature error, not used to select. Fixed masks; truth solely scored.','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':cases},indent=2,allow_nan=False)+'\n')
