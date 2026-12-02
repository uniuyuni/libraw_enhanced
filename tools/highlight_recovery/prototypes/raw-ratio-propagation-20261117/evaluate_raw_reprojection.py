"""Fixed raw reprojection test: alter clipped CFA only, retain native demosaic."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path(__file__).parent;O=P/'raw-reprojection-v1';O.mkdir(exist_ok=True)
sys.path[:0]=[str(R),str(R/'scripts'),'/Users/uniuyuni/Prototype/highlight-council-nonlocal-20261117/green-bound-field']
import highlight_trial_native as native
from local_highlight_fill import derive_preserve_mask
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from bound import bound
Y=np.array([.2126,.7152,.0722])
manifest=json.loads(Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json').read_text());raw=Path(next(e['path'] for e in manifest['existing_test_raws'] if e['name']=='_DSF4124'))
with np.load('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz') as z:maximum=float(z['maximum'])
models=np.load(P/'display-v1/arrays.npz');results={};arrays={}
for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
 with np.load(R/'tests/results/no-rb-synthetic'/f'{name}.npz') as z:d={k:z[k].copy() for k in z.files}
 before=d['before'];m=d['mosaic'];c=d['cfa'];v=d['valid'];truth=d['truth'];model=models[name+'_ratio'];w=headroom_weight(m,c,~v,np.ones(3));core=derive_preserve_mask(v,c)
 replay=native.demosaic(m,raw,np.ones(4,np.float32),maximum);assert np.array_equal(replay,before),float(abs(replay-before).max())
 pred=np.take_along_axis(model,c[...,None],-1)[...,0];fixed=m.copy();fixed[~v]=np.maximum(m[~v],pred[~v]);assert np.array_equal(fixed[v],m[v]);assert np.all(fixed[~v]>=m[~v]);new=native.demosaic(fixed,raw,np.ones(4,np.float32),maximum)
 candidate=masked_recovery(d['old'],new,w);candidate[core]=d['old'][core]
 # G-bound is a separate rendering constraint; no Y preservation claim here.
 source=models[name+'_base'].copy();source[...,1]=np.maximum(source[...,1],before[...,1]);safe,stats=bound(source,candidate,before,(w>0)&~core)
 mask=binary_dilation(~v,iterations=8)&(truth.min(-1)<1)&((truth@Y)>1e-8)
 met={}
 for label,a in [('base',d['old']),('raw_reprojected',candidate),('green_safe',safe)]:
  ay=a@Y;ty=truth@Y;ok=mask&(ay>1e-8);res=np.take_along_axis(a,c[...,None],-1)[...,0]-m;edges=ok[:,1:]&ok[:,:-1]
  met[label]={'q':float(abs(a[ok]/ay[ok,None]-truth[ok]/ty[ok,None]).mean()) if ok.any() else None,'Y':float(abs(ay[ok]-ty[ok]).mean()) if ok.any() else None,'step_p95':float(np.percentile(abs(np.diff(ay,axis=1)-np.diff(ty,axis=1))[edges],95)) if edges.any() else None,'G_drop':int((a[...,1]<before[...,1]).sum()),'cfa_mae':[float(abs(res[v&(c==k)]).mean()) for k in range(3)],'peak':float(a.max())}
 assert np.isfinite(safe).all();assert np.array_equal(candidate[core],d['old'][core]);assert np.array_equal(candidate[w==0],d['old'][w==0]);
 if name=='no_op':assert np.array_equal(candidate,before) and np.array_equal(safe,before)
 results[name]={'metrics':met,'native_replay_exact':True,'bound':stats,'known_CFA_exact':True};arrays[name+'_new']=candidate;arrays[name+'_safe']=safe;print(name,results[name],flush=True)
np.savez_compressed(O/'arrays.npz',**arrays);(O/'results.json').write_text(json.dumps(results,indent=2))
