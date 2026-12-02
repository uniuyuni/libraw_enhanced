"""Frozen-gate synthetic and independently split real-CFA artificial clipping."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np
from shared_cfa_plane import fit
from shared_cfa_gate import features,decide
from audit_shared_cfa_gate import convex_support
from evaluate_shared_cfa_gate import generate,hidden_pair,digest

VERSION='0.1.0'; OUT=(_paths.SHADEWAVE / 'tests/results/shared-cfa-extrapolation'); OLD=(_paths.SHADEWAVE / 'tests/results/shared-cfa-gate')
PETALS=(_paths.SHADEWAVE / 'tests/results/no-rb-real-control/petals/linear.npz'); SUN=(_paths.SHADEWAVE / 'tests/results/sun-no-rb-comparison/linear.npz'); CAPS=(.05,.2,.8)
Y,X=np.indices((24,24)); POS=np.stack([X,Y],-1);TILE=(Y//6+X//6)%2

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stat(a):
 a=np.asarray(a);return None if not a.size else {'count':int(a.size),'mae':float(np.mean(np.abs(a))),'p95':float(np.quantile(np.abs(a),.95)),'max':float(np.max(np.abs(a)))}
def q95(values):
 if not values: return None
 return float(np.quantile(values,.95,method='higher'))
def own(pred,cfa):
 return np.take_along_axis(pred,cfa[None,...,None],axis=-1)[...,0]
def same_colour_support(cfa,train):
 masks=[];dist=[]
 for f in range(2):
  per=[]; ds=[]
  for c in range(3):
   inside,dd=convex_support(POS[train[f]&(cfa==c)],POS);per.append(inside);ds.append(dd)
  masks.append(np.stack(per));dist.append(np.stack(ds))
 return np.stack(masks),np.stack(dist)
def target_masks(pred,cfa,train,target,allowed):
 support,distance=same_colour_support(cfa,train); p=own(pred,cfa); take=np.take_along_axis(support,cfa[None,None,...],axis=1)[:,0]; ds=np.take_along_axis(distance,cfa[None,None,...],axis=1)[:,0]
 usable=target & bool(allowed) & np.isfinite(pred).all(axis=(0,3)) & (pred>=0).all(axis=(0,3))
 return usable,p,ds,support

def crop_inputs(path):
 with np.load(path) as z: return {k:z[k].copy() for k in ('mosaic','cfa','valid')}
def patches(data):
 raw=data['mosaic']; valid=data['valid'];
 return [(y,x) for y in range(0,raw.shape[0]-23,24) for x in range(0,raw.shape[1]-23,24) if valid[y:y+24,x:x+24].all() and np.isfinite(raw[y:y+24,x:x+24]).all() and (raw[y:y+24,x:x+24]>=0).all()]
def real_fit(raw,cfa,cap):
 target=raw>=cap; trainvalid=raw<cap; mosaic=np.minimum(raw,cap); preds=[]; trains=[]; info=[]; rms=[]
 for fold in range(2):
  train=trainvalid&(TILE==fold);hold=trainvalid&(TILE!=fold); pred,result=fit(mosaic,cfa,train);preds.append(pred);trains.append(train);info.append(result)
  p=np.take_along_axis(pred,cfa[...,None],-1)[...,0];r=p[hold]-mosaic[hold];rms.append(None if not len(r) or not np.isfinite(r).all() else float(np.sqrt(np.mean(r*r))))
 pred=np.stack(preds);trains=np.stack(trains); eligible=all(i['rank']==[3,3,3] and all(s[-1]/s[0]>1e-6 for s in i['singular_values']) for i in info)
 usable,values,dist,support=target_masks(pred,cfa,trains,target,eligible)
 return {'prediction':pred,'usable':usable,'values':values,'distance':dist,'support':support,'target':target,'training':trains,'rank':[i['rank'] for i in info],'sv':[i['singular_values'] for i in info],'holdout_rms':rms,'eligible':eligible}
def summarize(records,width):
 target=sum(r['target'] for r in records);n=sum(r['usable'] for r in records); patches_with=sum(r['target']>0 for r in records); available=sum(r['usable']>0 for r in records)
 errors=np.concatenate([r['errors'].ravel() for r in records if r['errors'].size]) if n else np.array([])
 covered=sum(int(np.all(np.abs(r['errors'])<=width)) for r in records if r['errors'].size) if width is not None else 0
 return {'patches':len(records),'patches_with_targets':patches_with,'patches_with_predictions':available,'patches_numerical_failure':sum(not r.get('numerical',r['eligible']) for r in records),'patches_gate_rejected':sum(not r['eligible'] for r in records if r.get('numerical',r['eligible'])),'target_sites':target,'predicted_sites':n,'inside_same_colour_hulls':sum(r['inside_both'] for r in records),'outside_same_colour_hulls':sum(r['outside_hull'] for r in records),'site_coverage':n/target if target else None,'error':stat(errors),'interval_halfwidth':width,'fold_site_PI_coverage':float(np.mean(abs(errors)<=width)) if errors.size and width is not None else None,'both_folds_site_PI_coverage':sum(int(np.all(np.abs(r['errors'])<=width,axis=0).sum()) for r in records if r['errors'].size)/n if n and width is not None else None,'conditional_patch_PI_coverage':covered/available if available and width is not None else None,'patch_all_target_predicted_and_covered':sum(r['usable']==r['target'] and r['target']>0 and np.all(abs(r['errors'])<=width) for r in records)/patches_with if patches_with and width is not None else None}
def main():
 OUT.mkdir(parents=True,exist_ok=False)
 sources=[PETALS,SUN,OLD/'manifest.json',OLD/'threshold.json',OLD/'results.json',Path(__file__),Path('scripts/shared_cfa_plane.py'),Path('scripts/shared_cfa_gate.py'),Path('scripts/audit_shared_cfa_gate.py'),Path('scripts/evaluate_shared_cfa_gate.py')]; hashes={str(p):sha(p) for p in sources}
 oldmanifest=json.loads((OLD/'manifest.json').read_text()); threshold=json.loads((OLD/'threshold.json').read_text())['threshold']; previous=json.loads((OLD/'results.json').read_text()); cal=generate('calibration'); ev=generate('evaluation',126); base,bump,_=hidden_pair();ev.extend([base,bump])
 for rows,stored in ((cal,oldmanifest['calibration']),(ev,oldmanifest['evaluation'])):
  assert all(a['id']==b['id'] and digest(a)==b['sha256'] for a,b in zip(rows,stored)) and len(rows)==len(stored)
 petals=crop_inputs(PETALS);sun=crop_inputs(SUN); calcoords=patches(petals);evcoords=patches(sun)
 manifest={'version':VERSION,'input_and_code_sha256':hashes,'synthetic_calibration_ids':[c['id'] for c in cal],'synthetic_evaluation_ids':[c['id'] for c in ev],'real_calibration':'petals','real_evaluation':'sun','caps':CAPS,'nonoverlap_grid_origin':[0,0],'real_calibration_windows':calcoords,'real_evaluation_windows':evcoords,'note':'Use only all-original-valid, finite, nonnegative 24x24 windows; dropped remainders.'}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)); manifest_hash=sha(OUT/'manifest.json')
 synthetic_cal=[]
 for c in cal:
  r=features(c['mosaic'],c['cfa'],c['valid'],c['sigma']); passed,_=decide(r,threshold); pred=np.stack([f['prediction'] for f in r['folds']]); train=np.stack([f['training'] for f in r['folds']]); target=c['mosaic']>=1
  mask,p,_,_=target_masks(pred,c['cfa'],train,target,passed)
  if mask.any(): synthetic_cal.append(float(np.max(abs(p[:,mask]-c['raw_noiseless'][mask]))))
 swidth=q95(synthetic_cal)
 real_cal=[]; calrows=[]
 for cap in CAPS:
  for y,x in calcoords:
   raw=petals['mosaic'][y:y+24,x:x+24]; cfa=petals['cfa'][y:y+24,x:x+24];r=real_fit(raw,cfa,cap); m=r['usable']; error=r['values'][:,m]-raw[m];
   if error.size:real_cal.append(float(np.max(abs(error))/cap))
   calrows.append({'cap':cap,'y':y,'x':x,'eligible':r['eligible'],'target':int(r['target'].sum()),'usable':int(m.sum()),'max_normalized_error':float(np.max(abs(error))/cap) if error.size else None})
 rwidth=q95(real_cal)
 frozen={'version':VERSION,'synthetic_halfwidth':swidth,'synthetic_eligible_patches':len(synthetic_cal),'synthetic_patch_max_errors':synthetic_cal,'real_normalized_halfwidth':rwidth,'real_calibration_eligible_patches':len(real_cal),'real_patch_max_normalized_errors':real_cal,'empirical_quantile':'95% higher','manifest_sha256':manifest_hash,'calibration_note':'Synthetic calibration reused original gate calibration; real calibration petals only. No formal coverage guarantee.'}
 (OUT/'intervals.json').write_text(json.dumps(frozen,indent=2,allow_nan=False));interval_hash=sha(OUT/'intervals.json')
 synthetic_records=[]; synth_arrays={}; prev_by_id={v['id']:v for v in previous['patches']}
 for c in ev:
  with np.load(OLD/'patches'/f"{c['id']}.npz") as f: z={k:f[k] for k in f.files}
  passed=prev_by_id[c['id']]['passed']; pred=z['prediction']; target=c['mosaic']>=1; usable,p,dist,_=target_masks(pred,c['cfa'],z['training'],target,passed); true_cfa=np.take_along_axis(c['truth'],c['cfa'][...,None],axis=-1)[...,0]; errors=p[:,usable]-true_cfa[usable]
  synthetic_records.append({'id':c['id'],'scene':c['scene'],'eligible':passed,'numerical':prev_by_id[c['id']]['numerical'],'target':int(target.sum()),'usable':int(usable.sum()),'strict_target':int((target&z['trusted']).sum()),'errors':errors,'distance':dist[:,usable],'inside_both':int((usable & (dist==0).all(axis=0)).sum()),'outside_hull':int((usable & ~(dist==0).all(axis=0)).sum())})
  synth_arrays[c['id']+'_usable']=usable; synth_arrays[c['id']+'_prediction']=pred; synth_arrays[c['id']+'_distance']=dist
 assert np.array_equal(synth_arrays['evaluation-hidden-base_prediction'],synth_arrays['evaluation-hidden-bump_prediction']) and np.array_equal(synth_arrays['evaluation-hidden-base_usable'],synth_arrays['evaluation-hidden-bump_usable'])
 np.savez_compressed(OUT/'synthetic-diagnostic.npz',**synth_arrays)
 real_records=[];(OUT/'real-patches').mkdir()
 for cap in CAPS:
  for y,x in evcoords:
   raw=sun['mosaic'][y:y+24,x:x+24];cfa=sun['cfa'][y:y+24,x:x+24]; r=real_fit(raw,cfa,cap);m=r['usable'];error=r['values'][:,m]-raw[m]
   rec={'cap':cap,'y':y,'x':x,'eligible':r['eligible'],'target':int(r['target'].sum()),'usable':int(m.sum()),'errors':error,'distance':r['distance'][:,m],'rms':r['holdout_rms'],'rank':r['rank'],'inside_both':int((m & (r['distance']==0).all(axis=0)).sum()),'outside_hull':int((m & ~(r['distance']==0).all(axis=0)).sum())};real_records.append(rec)
   np.savez_compressed(OUT/'real-patches'/f'cap{cap}-y{y}-x{x}.npz',truth_cfa=raw,mosaic=np.minimum(raw,cap),cfa=cfa,**{k:r[k] for k in ('prediction','usable','distance','support','target','training','rank','eligible')})
 synth_summary={}
 for scene in sorted({r['scene'] for r in synthetic_records}):
  rows=[r for r in synthetic_records if r['scene']==scene];synth_summary[scene]=summarize(rows,swidth);synth_summary[scene]['strict_clipped_target_sites']=sum(r['strict_target'] for r in rows)
 real_summary={}
 for cap in CAPS:
  rows=[r for r in real_records if r['cap']==cap];real_summary[str(cap)]=summarize(rows,None if rwidth is None else rwidth*cap)
 def distance_bins(rows):
  out=[]
  for lo,hi in ((0,1),(1,3),(3,6),(6,np.inf)):
   arrays=[]
   for r in rows:
    if r['errors'].size:
     d=r['distance'];e=r['errors'];mask=(d>=lo)&(d<hi)&np.isfinite(d);arrays.extend(abs(e[mask]).tolist())
   out.append({'pixels_from_hull':[lo,None if np.isinf(hi) else hi],'error':stat(arrays)})
  return out
 output={'version':VERSION,'manifest_sha256':manifest_hash,'intervals_sha256':interval_hash,'synthetic':synth_summary,'synthetic_distance_bins':distance_bins(synthetic_records),'real':real_summary,'real_distance_bins':{str(cap):distance_bins([r for r in real_records if r['cap']==cap]) for cap in CAPS},'synthetic_records':[{k:v for k,v in r.items() if k not in ('errors','distance')} for r in synthetic_records],'real_calibration_records':calrows,'real_evaluation_records':[{k:v for k,v in r.items() if k not in ('errors','distance')} for r in real_records]}
 (OUT/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False))
 if hashes!={str(p):sha(p) for p in sources}:raise RuntimeError('input changed')
if __name__=='__main__':main()
