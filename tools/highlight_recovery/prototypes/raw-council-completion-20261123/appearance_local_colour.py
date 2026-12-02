from pathlib import Path
import sys,json,hashlib
import numpy as np
O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');sys.path[:0]=[str(O),str(P)]
import appearance_local_curvature as trial
from appearance_local_detail import transfer
from highlight_raw_luminance import local_plane
from hull import enclosed

def recover(d,current):
 previous,meta=transfer(d,current);out=current.astype(float).copy();valid=d['valid'];c=d['cfa'];obs=d['mosaic'].astype(float)*d['wb'][c];planes=[];support=[]
 for k in range(3):
  sample=valid&(c==k)&(obs>0);p,s,_=local_plane(obs,sample.astype(float),radius=3);planes.append(p);support.append(s&enclosed(sample,3)&np.isfinite(p)&(p>0))
 p=np.stack(planes,-1);s=support[0]&support[1]&support[2];coef=d['y_coeff'];y=previous['local']@coef;den=p@coef;use=np.any(previous['majority']!=current,axis=-1)&s&(y>0)&(den>0)&np.isfinite(den);q=p[use]/den[use,None];lower=d['before'][...,1][use]/q[:,1];adjusted=np.maximum(y[use],np.nextafter(lower,np.full_like(lower,np.inf)));out[use]=q*adjusted[:,None];bad=use&(out[...,1]<d['before'][...,1]);out[bad,1]=d['before'][...,1][bad];assert np.isfinite(out).all() and np.array_equal(out[~use],current[~use]) and np.array_equal(out[d['core']],current[d['core']]) and np.array_equal(out[d['weight']==0],current[d['weight']==0]);meta.update(colour_support=int(use.sum()),raw_colour_fallback=int((np.any(previous['majority']!=current,axis=-1)&~use).sum()),green_floor_count=int((adjusted>y[use]).sum()));return {'fusion':current,'majority':previous['majority'],'previous_local':previous['local'],'raw_colour':out},meta
cases=trial.evaluate(recovery=recover);Path(sys.argv[1]).write_text(json.dumps({'method':'3 per-channel radius-3 RAW local planes and own-colour convex hull support; normalize q by Y coefficients, retain previous local Y subject to G floor; all unsupported fall back to fusion. Scene target and truth only for scoring.','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':cases},indent=2,allow_nan=False)+'\n')
