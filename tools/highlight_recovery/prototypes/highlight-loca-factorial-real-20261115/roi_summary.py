"""ROI-only independent post-analysis of frozen linear outputs v0.1.0."""
import json,hashlib
from pathlib import Path
import numpy as np
O=Path('/Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
files=[Path(__file__)]+[O/n/'linear.npz' for n in ('petals','leaves')];hashes={str(p):sha(p) for p in files};out={}
for n in ('petals','leaves'):
 with np.load(O/n/'linear.npz') as a:d={k:a[k] for k in a.files}
 out[n]={'pairs':{},'cfa_max_abs':{}}
 for a,b in [('skip_only','legacy'),('floor_only','both'),('floor_only','legacy'),('both','skip_only')]:
  diff=d[a]-d[b];out[n]['pairs'][a+'_vs_'+b]={'exact':bool(np.array_equal(d[a],d[b])),'changed_pixels':int(np.any(diff!=0,axis=-1).sum()),'max_abs':float(abs(diff).max())}
 c=d['cfa'];valid=d['valid'];obs=d['mosaic']*d['wb'][c]
 for a in ('legacy','skip_only','floor_only','both'):
  err=np.take_along_axis(d[a],c[...,None],axis=-1)[...,0]-obs
  out[n]['cfa_max_abs'][a]={str(i):float(abs(err[valid&(c==i)]).max()) if np.any(valid&(c==i)) else None for i in range(3)}
assert hashes=={str(p):sha(p) for p in files}
(O/'roi-independent-summary.json').write_text(json.dumps({'version':'0.1.0','input_hashes':hashes,'input_hashes_unchanged':True,'scope':'saved ROI only; no full-frame policy equality claim','regions':out},indent=2)+'\n')
print(json.dumps(out))
