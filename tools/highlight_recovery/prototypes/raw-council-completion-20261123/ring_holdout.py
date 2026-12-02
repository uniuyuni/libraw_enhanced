import sys,json,subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import label,maximum_filter,distance_transform_edt
O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');C=Path('/Users/uniuyuni/Prototype/raw-council-20261121');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');root=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws');paths={'bayer':root/'IMGP1858/IMGP1858.PEF','xtrans':root/'_DSF4124/_DSF4124.RAF'};exe=P/'raw-reprojection-v1/real/cfa_color'
def evalcase(d):
 valid,cfa,mosaic,wb=(d[k] for k in ('valid','cfa','mosaic','wb'));labels,n=label(maximum_filter(~valid,size=7),structure=np.ones((3,3)));counts=np.bincount(labels.ravel());counts[0]=0;idx=int(np.argmax(counts));own=labels==idx;cy,cx=np.argwhere(own).mean(0);dist=distance_transform_edt(~own);yy,xx=np.indices(valid.shape);angle=np.arctan2(yy-cy,xx-cx);sample=mosaic*wb[cfa];ring=(dist>=1)&(dist<=8)&valid&(sample>0);y=np.log(sample[ring]);colour=cfa[ring];r=(dist[ring]-4.5)/4;ang=angle[ring];x=(xx[ring]-cx)/max(valid.shape);z=(yy[ring]-cy)/max(valid.shape);R=(colour==0).astype(float);B=(colour==2).astype(float);base=np.column_stack([np.ones(len(y)),R,B,x,z,x*x,x*z,z*z]);radial=np.column_stack([base,R*r,B*r]);angular=np.column_stack([base,R*np.cos(ang),R*np.sin(ang),B*np.cos(ang),B*np.sin(ang)]);both=np.column_stack([radial,R*np.cos(ang),R*np.sin(ang),B*np.cos(ang),B*np.sin(ang)]);models={'common':base,'radial':radial,'angular':angular,'both':both};fold_results=[]
 for offset in (0,.25,.5,.75):
  sectors=np.floor((ang+np.pi)*16/(2*np.pi)+offset).astype(int)%16;folds=sectors%4;phase={}
  for name,X in models.items():
   residual=np.full(y.shape,np.nan);rank_ok=True
   for k in range(4):
    train=folds!=k;test=~train
    if not test.any() or np.linalg.matrix_rank(X[train])<X.shape[1]:rank_ok=False;continue
    coef=np.linalg.lstsq(X[train],y[train],rcond=None)[0];residual[test]=y[test]-X[test]@coef
   phase[name]={'mae':float(np.mean(abs(residual))) if np.isfinite(residual).all() else None,'by_colour':[float(np.mean(abs(residual[colour==c]))) if np.isfinite(residual[colour==c]).all() and (colour==c).any() else None for c in range(3)],'rank_ok':rank_ok}
  fold_results.append(phase)
 return {'samples':int(ring.sum()),'samples_RGB':[int((colour==c).sum()) for c in range(3)],'component_area':int(own.sum()),'offset_folds':fold_results}
cases={}
for name,path in [('sun',C/'replay/sun/inputs.npz'),('warm_to_neutral',C/'warm_to_neutral-colour-pair-inputs.npz')]:
 with np.load(path) as f:d={k:f[k].copy() for k in ('valid','cfa','mosaic','wb')}
 cases[name]=evalcase(d);print(name,flush=True)
for sensor,path in paths.items():
 pattern=np.array([[int(v) for v in row.split()] for row in subprocess.check_output([str(exe),str(path)],text=True).splitlines()],np.uint8);yy,xx=np.indices((240,240));x=xx-120;y=yy-120;brightness=.20+6*np.exp(-((x/42)**2+(y/37)**2));stripe=.19*np.exp(-((x-(.30*y+50))/1.2)**2);colour=np.where((y>0)[...,None],[1.12,.72,.94],[1.14,.96,.53]);rgb=(brightness+stripe)[...,None]*colour;cfa=pattern[yy%6,xx%6];raw=np.take_along_axis(rgb,cfa[...,None],-1)[...,0];d={'cfa':cfa,'mosaic':np.minimum(raw,1).astype(np.float32),'valid':raw<1,'wb':np.ones(3)};cases['reflection_'+sensor]=evalcase(d);print(sensor,flush=True)
Path(sys.argv[1]).write_text(json.dumps({'method':'Radius 1..8 outside largest 7x7-dilated clipped component; log WB RAW at actual CFA coordinates. Common quadratic spatial log intensity + channel intercept, radial adds R/B x distance, angular adds R/B x sin/cos angle, both adds both. 16 angular sectors, interleaved four-way held-out sectors, four fixed starting offsets; OLS, no threshold or tuning, no truth or appearance. Correlated samples and shared fitting imply diagnostic only.','cases':cases},indent=2,allow_nan=False)+'\n')
