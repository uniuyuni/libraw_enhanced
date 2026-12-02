import sys,json,subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');C=Path('/Users/uniuyuni/Prototype/raw-council-20261121');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');root=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws');paths={'bayer':root/'IMGP1858/IMGP1858.PEF','xtrans':root/'_DSF4124/_DSF4124.RAF'};exe=P/'raw-reprojection-v1/real/cfa_color'
def evaluate(d):
 c=d['cfa'];m=d['mosaic']*d['wb'][c];valid=d['valid']&np.isfinite(m)&(m>0);near=binary_dilation(~d['valid'],iterations=8);h,w=c.shape;res={}
 for name,dy,dx in [('horizontal',0,6),('vertical',6,0)]:
  lo_y=max(0,dy);hi_y=h-dy;lo_x=max(0,dx);hi_x=w-dx;center=np.s_[lo_y:hi_y,lo_x:hi_x];left=np.s_[lo_y-dy:hi_y-dy,lo_x-dx:hi_x-dx];right=np.s_[lo_y+dy:hi_y+dy,lo_x+dx:hi_x+dx];same=(c[center]==c[left])&(c[center]==c[right]);central=near[center]&valid[center]&same;support=central&valid[left]&valid[right];z=np.log(np.maximum(m,1e-30));curv=z[center]-.5*(z[left]+z[right]);entry={}
  for colour in range(3):
   a=central&(c[center]==colour);b=support&(c[center]==colour);v=abs(curv[b]);entry[str(colour)]={'central':int(a.sum()),'both_observed':int(b.sum()),'one_or_both_missing':int(a.sum()-b.sum()),'abs_log_second_difference_p50_p90_p99':np.percentile(v,[50,90,99]).tolist() if v.size else None,'max_location_yx':([int(t+o) for t,o in zip(np.unravel_index(np.argmax(np.where(b,abs(curv),-1)),b.shape),(lo_y,lo_x))] if v.size else None)}
  res[name]=entry
 return {'domain':'valid center within 8px dilation of clipped CFA, excluding six-pixel image border; same CFA colour at ±6; log WB RAW residual centre minus mean of endpoints','near_pixels':int(near.sum()),'directions':res}
cases={}
for name,path in [('sun',C/'replay/sun/inputs.npz'),('warm_to_neutral',C/'warm_to_neutral-colour-pair-inputs.npz')]:
 with np.load(path) as z:d={k:z[k].copy() for k in ('valid','mosaic','cfa','wb')}
 cases[name]=evaluate(d)
for path in sorted((O/'holdout-padded').glob('*-inputs.npz')):
 with np.load(path) as z:d={k:z[k].copy() for k in ('valid','mosaic','cfa','wb')}
 cases[path.name.removesuffix('-inputs.npz')]=evaluate(d)
for sensor,path in paths.items():
 pat=np.array([[int(v) for v in row.split()] for row in subprocess.check_output([str(exe),str(path)],text=True).splitlines()],np.uint8);yy,xx=np.indices((240,240));x=xx-120;y=yy-120;brightness=.20+6*np.exp(-((x/42)**2+(y/37)**2));stripe=.19*np.exp(-((x-(.30*y+50))/1.2)**2);colour=np.where((y>0)[...,None],[1.12,.72,.94],[1.14,.96,.53]);rgb=(brightness+stripe)[...,None]*colour;cfa=pat[yy%6,xx%6];raw=np.take_along_axis(rgb,cfa[...,None],-1)[...,0];cases['reflection_'+sensor]=evaluate({'valid':raw<1,'mosaic':np.minimum(raw,1).astype(np.float32),'cfa':cfa,'wb':np.ones(3)})
Path(sys.argv[1]).write_text(json.dumps({'method':'Fixed ±6-pixel same-colour CFA second difference, both axes, robust log-amplitude summaries, no tuned detection threshold; missing endpoints counted. Curvature, smooth nonlinear gradients and noise also contribute; not a line detector.','cases':cases},indent=2,allow_nan=False)+'\n')
