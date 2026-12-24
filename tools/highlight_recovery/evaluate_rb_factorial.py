"""Saved B/no-RB factorization: diagnostic only, CPU, no clipping or decode."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import sys,json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation,maximum_filter
from PIL import Image
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from evaluate_luminance_detail import encode
from local_highlight_fill import derive_preserve_mask
from evaluate_sun_no_rb import perimeter
OUT=ROOT/'tests/results/rb-factorial-v1'; Y=np.array([.2126,.7152,.0722]); V=ROOT/'tests/results/local-fill-gallery-v2'
FLOWER_META=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/_DSF4124/source.json')
S=ROOT/'tests/results/sun-no-rb-comparison/linear.npz'; F=ROOT/'tests/results/no-rb-real-control'; SYN=ROOT/'tests/results/no-rb-synthetic';PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')

def factor(B,N,coeff,core):
 B=B.astype(np.float64);N=N.astype(np.float64);yb=B@coeff;yn=N@coeff
 good=np.isfinite(B).all(-1)&np.isfinite(N).all(-1)&np.isfinite(yb)&np.isfinite(yn)&(yb>0)&(yn>0)
 support=np.any(B!=N,axis=-1); ychange=B.copy();cchange=B.copy();ychange[good]=B[good]*(yn[good]/yb[good])[:,None];cchange[good]=N[good]*(yb[good]/yn[good])[:,None]
 pure={'B':B,'Y':ychange,'colour':cchange,'N':np.where(good[...,None],N,B)}; use=good&support&~core
 held={k:np.where(use[...,None],a,B) for k,a in pure.items()}
 for k,a in pure.items():
  assert np.isfinite(a).all() and np.array_equal(a[~good],B[~good]);assert np.array_equal(held[k][~use],B[~use])
 if good.any():
  assert np.allclose(ychange[good]@coeff,yn[good],rtol=1e-12,atol=1e-12)
  assert np.allclose(cchange[good]@coeff,yb[good],rtol=1e-12,atol=1e-12)
  assert np.allclose(ychange[good]*yb[good,None],B[good]*yn[good,None],rtol=1e-12,atol=1e-12)
 return pure,held,good,support

def metric(img,B,mosaic,cfa,valid,wb,mask,sat,core,coeff,transform):
 delta=img-B;rgb=img@transform.T; rb=[]
 for c in range(3):
  fields={}
  for layer,sel in [('all',mask),('core',mask&core),('outside_core',mask&~core),*[(f'saturated_near_{i}',mask&(sat==i)) for i in range(4)]]:
   use=sel&valid&(cfa==c); a=(img[...,c]-mosaic*wb[c])[use]
   fields[layer]={'count':int(a.size),'bias':float(a.mean()) if a.size else None,'p95_abs':float(np.percentile(abs(a),95)) if a.size else None,'max_abs':float(np.max(abs(a))) if a.size else None}
  rb.append(fields)
 u=mask
 return {'cfa_residual_by_colour_rgb':rb,'core_max_rgb_change':float(np.max(abs(delta[core]))) if core.any() else 0.,'core_max_g_change':float(np.max(abs(delta[...,1][core]))) if core.any() else 0.,'mask_max_g_change':float(np.max(abs(delta[...,1][u]))) if u.any() else 0.,'y_median':float(np.median((img@coeff)[u])) if u.any() else None,'linear_srgb_median':np.median(rgb[u],axis=0).tolist() if u.any() else None}

def main():
 OUT.mkdir(parents=True,exist_ok=True);paths=[S,PROBE,FLOWER_META,F/'results.json',SYN/'results.json',ROOT/'tests/results/sun-no-rb-comparison/results.json',ROOT/'scripts/evaluate_no_rb_synthetic.py',ROOT/'scripts/evaluate_no_rb_real_control.py',ROOT/'scripts/evaluate_sun_no_rb.py']+[F/c/'linear.npz' for c in ('petals','leaves')]+list(SYN.glob('*.npz'))+[V/c/'result.npz' for c in ('sun','flower_petals','flower_leaf')];hashes={str(p):sha(p) for p in paths};report={}
 for case in ('sun','petals','leaves','warm_to_neutral','true_magenta','colour_boundary','no_op'):
  path=S if case=='sun' else F/case/'linear.npz' if case in ('petals','leaves') else SYN/f'{case}.npz'; synthetic=case not in ('sun','petals','leaves')
  with np.load(path) as z: data={k:z[k].copy() for k in z.files}
  B=data['old_colour'] if case=='sun' else data['old'];N=data['new_colour'] if case=='sun' else data['new'];valid=data['valid'];cfa=data['cfa'];mosaic=data['mosaic'];core=data['core'] if case=='sun' else derive_preserve_mask(valid,cfa)
  if synthetic:transform=np.eye(3);wb=np.ones(3);exposure=1.;flip=0
  elif case=='sun':
   with np.load(PROBE) as p:transform=p['transform'].copy();wb=p['wb'].copy();exposure=float(p['exposure']);flip=int(p['flip'])
  else:
   transform=data['transform'];wb=data['wb'];fm=json.loads(FLOWER_META.read_text());exposure=float(fm['exposure']);flip=int(fm['flip']);assert np.array_equal(transform,np.array(fm['transform'],dtype=np.float32))
  coeff=Y@transform;pure,held,good,support=factor(B,N,coeff,core)
  sat=sum(maximum_filter((~valid&(cfa==c)).astype(np.uint8),size=7) for c in range(3));roi=np.ones(valid.shape,bool)
  if case=='sun':roi[:]=False;roi[:,634:1146]=True
  source_match=None
  if not synthetic:
   refcase={'sun':'sun','petals':'flower_petals','leaves':'flower_leaf'}[case]
   with np.load(V/refcase/'result.npz') as r:
    if case=='sun': ref=B[:,634:1146];x=r['new'];offset=[0,634]
    elif case=='petals':ref=B;x=r['new'][568:868,828:1128];offset=[568,828]
    else:ref=B;x=r['new'][400:1000,550:1150];offset=[400,550]
    source_match={'offset_in_gallery_yx':offset,'max_abs':float(np.max(abs(ref-x))),'exact':bool(np.array_equal(ref,x))}
    if not source_match['exact']:raise ValueError(f'gallery mismatch {case}: {source_match}')
  metrics={};out=OUT/case;out.mkdir(exist_ok=True)
  for series,variants in [('pure',pure),('held',held)]:
   metrics[series]={}
   for name,img in variants.items():
    v={zone:metric(img,B,mosaic,cfa,valid,wb,mask,sat,core,coeff,transform) for zone,mask in [('all',np.ones(valid.shape,bool)),('roi',roi)]}
    if synthetic:
     truth=data['truth'];truth_y=truth@coeff;iy=img@coeff; synthetic_core=truth.min(-1)>=1;eligible=binary_dilation(~valid,iterations=8)&~synthetic_core&(truth_y>1e-8)&good;edge=eligible[:,1:]&eligible[:,:-1];v['truth']={'count':int(eligible.sum()),'Y_mae':float(np.mean(abs(iy[eligible]-truth_y[eligible]))) if eligible.any() else None,'direction_mae':float(np.mean(abs(img[eligible]/iy[eligible,None]-truth[eligible]/truth_y[eligible,None]))) if eligible.any() else None,'Y_step_error_p95':float(np.percentile(abs(np.diff(iy,axis=1)-np.diff(truth_y,axis=1))[edge],95)) if edge.any() else None}
    metrics[series][name]=v
    for ev in (0,-4,-6):encode(img,{'transform':transform,'exposure':exposure,'flip':flip},ev).save(out/f'{series}-{name}-{ev}.png')
  before=data['before'].astype(float);ref={zone:metric(before,B,mosaic,cfa,valid,wb,mask,sat,core,coeff,transform) for zone,mask in [('all',np.ones(valid.shape,bool)),('roi',roi)]}
  if synthetic:
   truth=data['truth'];truth_y=truth@coeff;iy=before@coeff;common=eligible & (iy>0);edge=common[:,1:]&common[:,:-1]
   ref['truth']={'count':int(common.sum()),'Y_mae':float(np.mean(abs(iy[common]-truth_y[common]))) if common.any() else None,'direction_mae':float(np.mean(abs(before[common]/iy[common,None]-truth[common]/truth_y[common,None]))) if common.any() else None,'Y_step_error_p95':float(np.percentile(abs(np.diff(iy,axis=1)-np.diff(truth_y,axis=1))[edge],95)) if edge.any() else None}
   if int(common.sum()) != int(eligible.sum()):raise ValueError('before is not positive on shared truth mask')
  metrics['before']=ref
  for ev in (0,-4,-6):encode(before,{'transform':transform,'exposure':exposure,'flip':flip},ev).save(out/f'before-{ev}.png')
  np.savez_compressed(out/'linear.npz',before=before,**{f'{s}_{k}':v for s,d in [('pure',pure),('held',held)] for k,v in d.items()},good=good,support=support,core=core,valid=valid,cfa=cfa,mosaic=mosaic,transform=transform,wb=wb)
  valleys=None
  if case=='sun':
   sectors=perimeter({f'{s}_{k}':v for s,d in [('pure',pure),('held',held)] for k,v in d.items()},core,transform);valleys={}
   for name,rows in sectors.items():
    depths=[]
    for bins in rows:
     for i in range(2,len(bins)-1):
      a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
      if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:depths.append(float(np.log2(min(a,c)/b)))
    valleys[name]={'count':len(depths),'max_depth_ev':max(depths) if depths else None,'sum_depth_ev':sum(depths)}
   (out/'perimeter.json').write_text(json.dumps(sectors,indent=2,allow_nan=False))
  report[case]={'input':str(path),'shape':list(valid.shape),'gallery_match':source_match,'roi':'sun strip x=634:1146' if case=='sun' else 'whole saved crop','core_source':'saved sun core' if case=='sun' else 'derive_preserve_mask(valid,cfa), geometry only','support_definition':'any float32 channel B != N exactly','good_count':int(good.sum()),'invalid_count':int((~good).sum()),'support_count':int(support.sum()),'core_count':int(core.sum()),'metrics':metrics,'sun_valleys':valleys};print(case,flush=True)
 if {p:sha(Path(p)) for p in hashes}!=hashes:raise RuntimeError('inputs changed')
 (OUT/'results.json').write_text(json.dumps({'version':'0.1.0','source_sha256':hashes,'source_unchanged':True,'script_sha256':sha(Path(__file__)),'scope':'final-output decomposition; diagnostic only, can change G; roof and room unavailable','cases':report},indent=2,ensure_ascii=False,allow_nan=False))
 (OUT/'index.html').write_text((ROOT/'scripts/rb_factorial_viewer.html').read_text())
if __name__=='__main__':main()
