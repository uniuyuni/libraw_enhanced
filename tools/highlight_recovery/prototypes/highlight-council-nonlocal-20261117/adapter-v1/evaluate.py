import json,sys
from pathlib import Path
import numpy as np
from adapter import recover
ROOT=Path('/Users/uniuyuni/PythonProjects/ShadeWave'); sys.path.insert(0,str(ROOT/'scripts')); import highlight_trial_native as native
P=Path(__file__).parent; parent=Path('/Users/uniuyuni/Prototype/highlight-council-nonlocal-20261117/highlight-council-nonlocal-20261117'); baseline=json.loads((parent/'ledger.json').read_text()); result={}; arrays={}
manifest=json.loads(Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json').read_text()); raw=next(e['path'] for e in manifest['existing_test_raws'] if e['name']=='_DSF4124'); maximum=float(np.load('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')['maximum'])
for roi in ('petals','leaves'):
 with np.load(ROOT/'tests/results/no-rb-real-control'/roi/'linear.npz') as f: m=f['mosaic'].astype(float); c=f['cfa']; valid=f['valid']
 offset=144 if roi=='petals' else 300; m=m[offset:]; c=c[offset:]; valid=valid[offset:]; old=set(); coords=[(y,x) for y in range(0,len(m)-11,12) for x in range(0,m.shape[1]-11,12) if valid[y:y+12,x:x+12].all() and np.all(m[y:y+12,x:x+12]>0)]
 elig=[]
 for y,x in coords:
  a=m[y:y+12,x:x+12]; cf=c[y:y+12,x:x+12]; good=a<.5
  if (y,x) not in old and (~good).any() and all(np.sum(good&(cf==k))>=2 for k in np.unique(c)): elig.append((y,x))
 chosen=elig[:8]; observed=m.copy(); mask=valid.copy(); truth=m.copy();
 for y,x in chosen:
  s=np.s_[y:y+12,x:x+12]; truth[s]=2*m[s]; observed[s]=np.minimum(truth[s],1); mask[s]=truth[s]<1
 out,ev=recover(observed,c,mask,1,tile_size=12,phase=6,apply_provisional=True)
 target_mask=np.zeros_like(mask)
 for y,x in chosen: target_mask[y:y+12,x:x+12]=True
 out[~target_mask]=observed[~target_mask]
 rows=[]
 for y,x in chosen:
  s=np.s_[y:y+12,x:x+12]; miss=~mask[s]; rec=next(z for z in ev if z['target']==(y,x));
  rows.append({'target':[y,x],'missing':int(miss.sum()),'state':rec['state'],'raw_mae':float(np.mean(abs(out[s][miss]-truth[s][miss]))),'clip_mae':float(np.mean(abs(observed[s][miss]-truth[s][miss]))),'holdout_rmse':rec['holdout_rmse'],'candidate_span':rec['candidate_span']})
 # Decode full ROI with unchanged native X-Trans CPU bridge; all arrays share coordinate phase (origins multiple of six).
 wb=np.ones(4,np.float32); ref=native.demosaic(truth,raw,wb,maximum); pre=native.demosaic(observed,raw,wb,maximum); post=native.demosaic(out,raw,wb,maximum)
 for row in rows:
  y,x=row['target']; s=np.s_[y:y+12,x:x+12]; row['rgb_mae_clip']=float(np.mean(abs(pre[s]-ref[s]))); row['rgb_mae_post']=float(np.mean(abs(post[s]-ref[s])))
 result[roi]={'offset_y':offset,'rows':rows}; arrays.update({roi+'_truth':truth,roi+'_observed':observed,roi+'_output':out,roi+'_mask':mask,roi+'_rgb_truth':ref,roi+'_rgb_before':pre,roi+'_rgb_after':post})
np.savez_compressed(P/'heldout.npz',**arrays)
(P/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
