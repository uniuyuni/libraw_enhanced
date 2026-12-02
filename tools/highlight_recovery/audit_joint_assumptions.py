"""Fixed-input counterfactuals, not a calibrated reconstruction or production candidate."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=_paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
import numpy as np
from scipy.ndimage import binary_dilation
from highlight_joint_boundary import Calibration,solve
from highlight_joint_calibration_units import calibration_for_wb
from evaluate_joint_boundary import render, SUN, SYNTH, PROBE, CAL, MANIFEST

V2=ROOT/'tests/results/joint-boundary-v2'
OUT=ROOT/'tests/results/joint-assumption-audit'
Y=np.array([.2126,.7152,.0722])

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def run(a, wb, coeff, calibration, *, fixed_core, fade, q=None):
 core=a['core'];weight=a['weight'];active=weight>0
 active=active.copy();active[:9]=False;active[-9:]=False;active[:,:9]=False;active[:,-9:]=False
 if fixed_core:active &= ~core
 target_core=core if fixed_core else np.zeros_like(core)
 W=a['gain_weight'] if fade else weight
 args=(a['old'],coeff,a['mosaic'],a['cfa'],a['valid'],wb,a['q'] if q is None else q,
       a['target_y'],active,target_core,W,a['anchors'],calibration)
 image,diag=solve(*args,prior_support=a['prior_support'],maxiter=30)
 candidate=diag.pop('unconverged_candidate',None)
 if diag['status']=='unconverged_unchanged':
  image,diag=solve(*args,prior_support=a['prior_support'],maxiter=120)
  candidate=diag.pop('unconverged_candidate',None)
 if not np.isfinite(image).all() or not np.array_equal(image[~active],a['old'][~active]):raise ValueError('output invariant failed')
 if fixed_core and not np.array_equal(image[core],a['old'][core]):raise ValueError('fixed core changed')
 return image,diag,candidate,active

def main():
 paths=[V2/'sun/arrays.npz',V2/'warm_to_neutral/arrays.npz',V2/'results.json',SUN,PROBE,
        SYNTH/'warm_to_neutral.npz',CAL,MANIFEST,Path(__file__),ROOT/'scripts/highlight_joint_boundary.py',
        ROOT/'scripts/highlight_joint_calibration_units.py']
 hashes={str(p):sha(p) for p in paths}
 cj=json.loads(CAL.read_text());cal=Calibration(**{k:cj[k] for k in ('observation_scale','prior_scale','edge_scale','gain_scale','source')})
 refwb=np.asarray(json.loads(MANIFEST.read_text())['wb']);old_results=json.loads((V2/'results.json').read_text())
 OUT.mkdir(parents=True,exist_ok=True)
 with np.load(V2/'sun/arrays.npz') as z: a={k:z[k].copy() for k in z.files}
 with np.load(SUN) as z: transform=z['transform'].copy();exposure=float(z['exposure'])
 with np.load(PROBE) as z: wb=z['wb'].copy()
 coeff=Y@transform;casecal=calibration_for_wb(cal,refwb,wb);core=a['core'];records={}
 for fixed,fade in ((True,True),(True,False),(False,True),(False,False)):
  name=('fixed' if fixed else 'free')+'_'+('fade' if fade else 'no_fade')
  if fixed and fade:
   image=a['joint'];diag=old_results['case_results']['sun']['solver'];candidate=None;active=a['active']
  else:image,diag,candidate,active=run(a,wb,coeff,casecal,fixed_core=fixed,fade=fade)
  np.savez_compressed(OUT/f'{name}.npz',rgb=image,active=active,**({} if candidate is None else {'unconverged_candidate':candidate}))
  render(image,transform,exposure,-6,False).save(OUT/f'{name}-6.png')
  y=image@coeff;old=a['old']@coeff;near=binary_dilation(core,iterations=8)&~core
  records[name]={'solver':diag,'active_count':int(active.sum()),'core_changed_count':int(np.any(image[core]!=a['old'][core],axis=-1).sum()),
                 'core_y_mean':float(y[core].mean()),'old_core_y_mean':float(old[core].mean()),
                 'boundary_y_mean':float(y[near].mean()),'boundary_y_min':float(y[near].min()),
                 'diagnostic_candidate_available':candidate is not None}
  if candidate is not None:render(candidate,transform,exposure,-6,False).save(OUT/f'{name}-unconverged-6.png')
 sun={'core_valid_count':int((a['valid']&core).sum()),'core_prior_support_count':int((a['prior_support']&core).sum()),
      'core_count':int(core.sum()),'cases':records,'interpretation':'counterfactual only; core truth is unknown; no observations invented'}
 with np.load(V2/'warm_to_neutral/arrays.npz') as z:a={k:z[k].copy() for k in z.files}
 with np.load(SYNTH/'warm_to_neutral.npz') as z:truth=z['truth'].copy()
 wb=np.ones(3);coeff=Y;casecal=calibration_for_wb(cal,refwb,wb)
 ty=truth@coeff;q=np.full_like(truth,np.nan);good=np.isfinite(ty)&(ty>1e-8);q[good]=truth[good]/ty[good,None]
 image,diag,candidate,active=run(a,wb,coeff,casecal,fixed_core=True,fade=True,q=q)
 near=binary_dilation(~a['valid'],iterations=8)&~a['core'];true_y=truth@coeff
 def error(img):
  yy=img@coeff;mask=near&(yy>1e-8)&(true_y>1e-8)
  return float(np.mean(np.abs(img[mask]/yy[mask,None]-truth[mask]/true_y[mask,None]))) if mask.any() else None
 warm={'solver':diag,'old_colour_direction_mae':error(a['old']),'joint_colour_direction_mae':error(a['joint']),
       'oracle_colour_direction_mae':error(image),'oracle_is_not_deployable':True,
       'oracle_replaced':'q direction only; target Y, masks, base and fixed calibration unchanged',
       'diagnostic_candidate_available':candidate is not None}
 np.savez_compressed(OUT/'warm-oracle.npz',rgb=image,**({} if candidate is None else {'unconverged_candidate':candidate}))
 render(image,np.eye(3),1.,0,False).save(OUT/'warm-oracle-0.png')
 if hashes!={str(p):sha(p) for p in paths}:raise RuntimeError('input changed')
 (OUT/'results.json').write_text(json.dumps({'source_sha256':hashes,'source_unchanged':True,'sun':sun,'warm':warm},indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def summarize_saved_candidates():
    result=json.loads((OUT/'results.json').read_text())
    with np.load(V2/'sun/arrays.npz') as z:
        core=z['core'].copy();base=z['old'].copy()
    with np.load(SUN) as z:coeff=Y@z['transform']
    near=binary_dilation(core,iterations=8)&~core
    for name,record in result['sun']['cases'].items():
        with np.load(OUT/f'{name}.npz') as z:
            if 'unconverged_candidate' not in z:continue
            image=z['unconverged_candidate'];lum=image@coeff
            record['unconverged_candidate_metrics']={'core_changed_count':int(np.any(image[core]!=base[core],axis=-1).sum()),
                'core_y_mean':float(lum[core].mean()),'boundary_y_mean':float(lum[near].mean()),
                'boundary_y_min':float(lum[near].min()),'interpretation':'unconverged diagnostic; not formal output'}
    result['source_sha256'][str(Path(__file__))]=sha(Path(__file__))
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--summarize',action='store_true');args=parser.parse_args()
 if args.summarize:summarize_saved_candidates()
 else:main();summarize_saved_candidates()
