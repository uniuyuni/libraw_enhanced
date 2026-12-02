import json
from pathlib import Path
import numpy as np
from ratio import propagate
h=w=72; yy,xx=np.indices((h,w));cfa=np.where(yy%2==0,np.where(xx%2==0,0,1),np.where(xx%2==0,1,2));truth=np.empty((h,w,3),np.float64);truth[:,:36]=[.8,.5,.2];truth[:,36:]=[.2,.5,.8];m=np.take_along_axis(truth,cfa[...,None],axis=-1)[...,0];valid=np.ones((h,w),bool);gap=(xx>=30)&(xx<42);valid[gap&(cfa!=1)]=False;weight=gap.astype(float);core=np.zeros((h,w),bool)
out,meta,_=propagate(m,cfa,valid,np.ones(3),truth,truth,weight,core)
color_error=np.mean(abs(out-truth),axis=-1);own=np.take_along_axis(out,cfa[...,None],axis=-1)[...,0];res=abs(own-m); interior=(yy>=6)&(yy<66); support=interior&gap&valid; missing=interior&gap&~valid; regions={'left_gap':interior&gap&(xx<36),'right_gap':interior&gap&(xx>=36),'supported_in_gap':support,'missing_in_gap':missing,'outside_gap':interior&~gap}; report={}
for name,sel in regions.items():report[name]={'count':int(sel.sum()),'rgb_mae':float(color_error[sel].mean()),'rgb_max_abs':float(np.max(abs(out[sel]-truth[sel]))),'raw_residual_on_valid':float(res[sel&valid].mean()) if np.any(sel&valid) else None}
Path(__file__).with_name('equal-g-results.json').write_text(json.dumps({'meta':meta,'regions':report,'note':'artificial known truth; constant G, color step, missing R/B only in gap; exact truth baseline and weight 1 in gap'},indent=2)+'\n');np.savez_compressed(Path(__file__).with_name('equal-g-arrays.npz'),truth=truth,output=out,valid=valid,cfa=cfa,gap=gap)
