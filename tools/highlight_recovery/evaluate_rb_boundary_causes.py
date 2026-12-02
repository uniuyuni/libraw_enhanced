"""Causal boundary diagnostics from saved CPU stages, never a product candidate."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt,center_of_mass,binary_dilation
from PIL import Image,ImageDraw
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from evaluate_luminance_detail import encode
from export_highlight_recovery_gallery import orient
from evaluate_rb_factorial import Y
OUT=ROOT/'tests/results/rb-boundary-causes-v1';AUD=ROOT/'tests/results/rb-blend-support-v1';FACT=ROOT/'tests/results/rb-factorial-v1';SYN=ROOT/'tests/results/no-rb-synthetic';SUN=ROOT/'tests/results/sun-neutralisation-ablation/linear.npz';PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz');REAL=ROOT/'tests/results/no-rb-real-control';SUNRAW=ROOT/'tests/results/sun-no-rb-comparison/linear.npz'
def stat(v):
 return {'count':int(v.size),'mean':float(np.mean(v)) if v.size else None,'median':float(np.median(v)) if v.size else None,'p95_abs':float(np.percentile(abs(v),95)) if v.size else None,'max_abs':float(np.max(abs(v))) if v.size else None,'negative':int((v<0).sum()),'zero':int((v==0).sum()),'positive':int((v>0).sum())}
def main():
 OUT.mkdir(parents=True,exist_ok=True);cases=['sun','petals','leaves','warm_to_neutral','true_magenta','colour_boundary','no_op'];paths=[SUN,PROBE,SUNRAW,FACT/'sun/linear.npz']+[AUD/n/'maps.npz' for n in cases]+[REAL/n/'linear.npz' for n in ('petals','leaves')]+[SYN/f'{n}.npz' for n in cases[3:]];hashes={str(p):sha(p) for p in paths};reports={}
 for case in cases:
  src=SUNRAW if case=='sun' else REAL/case/'linear.npz' if case in ('petals','leaves') else SYN/f'{case}.npz'
  with np.load(src) as z: raw={k:z[k].copy() for k in z.files}
  with np.load(AUD/case/'maps.npz') as z:before=z['before'].copy();g=z['g_only'].copy();rb=z['rb_added'].copy();core=z['core'].copy()
  valid=raw['valid'];cfa=raw['cfa'];assert np.array_equal(before,raw['before']);assert valid.shape==core.shape
  if case=='sun':
   with np.load(PROBE) as p: transform=p['transform'].copy();wb=p['wb'].copy();exposure=float(p['exposure']);flip=int(p['flip']);assert np.array_equal(p['valid'],valid) and np.array_equal(p['cfa'],cfa) and list(p['box'])==[2590,1200,192,3600]
   with np.load(SUN) as p:
    assert np.array_equal(p['before'],before) and np.array_equal(p['g-only'],g) and np.array_equal(p['neutral-no-loca'],rb) and np.array_equal(p['core'],core) and np.array_equal(p['transform'],transform)
   with np.load(FACT/'sun/linear.npz') as p:
    for key,val in [('before',before),('valid',valid),('cfa',cfa),('core',core),('wb',wb),('transform',transform),('mosaic',raw['mosaic'])]:assert np.array_equal(p[key],val),key
    B=p['pure_B'].copy();N=p['pure_N'].copy();assert np.array_equal(B,raw['old_colour']) and np.array_equal(N,raw['new_colour'])
   bn=N.copy();bn[core]=B[core];gn=N.copy();gn[core]=g[core];images={'pre':before,'g':g,'rb':rb,'N':N,'B':B,'N_Bcore':bn,'N_Gcore':gn};coeff=Y@transform
   assert np.array_equal(bn[~core],N[~core]) and np.array_equal(gn[~core],N[~core]);assert np.array_equal(bn[core],B[core]) and np.array_equal(gn[core],g[core]);assert all(np.isfinite(v).all() for v in images.values())
   yy,xx=np.indices(core.shape);cy,cx=center_of_mass(core);distance=distance_transform_edt(~core);angle=(np.arctan2(yy-cy,xx-cx)+np.pi)/(2*np.pi);common=np.ones(core.shape,bool)
   for im in images.values():y=im@coeff;common &= np.isfinite(im).all(-1)&np.isfinite(y)&(y>0)
   edges=[(-1,0),(0,1),(1,2),(2,3),(3,4),(4,5),(5,8),(8,16)];sectors={}
   for name,img in images.items():
    lum=img@coeff;direction=(img@transform.T)/np.where(common,lum,1)[...,None];rows=[]
    for sec in range(16):
     angular=(angle>=sec/16)&(angle<(sec+1)/16);bins=[]
     for lo,hi in edges:
      mask=angular&common&(core if lo<0 else (~core&(distance>=lo)&(distance<hi)))
      bins.append({'distance':[lo,hi],'definition':'core' if lo<0 else 'core exterior', 'count':int(mask.sum()),'Y_median':float(np.median(lum[mask])) if mask.any() else None,'linear_srgb_over_Y_median':np.median(direction[mask],axis=0).tolist() if mask.any() else None})
     rows.append(bins)
    sectors[name]=rows
   (OUT/'sun-perimeter.json').write_text(json.dumps({'common_positive_count':int(common.sum()),'core_bin':'[-1,0] is core itself','exterior_bins':'distance in pixels; 0-1 is empty on a unit lattice; 1-2 is immediate exterior', 'sectors':sectors},indent=2,allow_nan=False))
   # All images use original matched full-strip exposure/transform and orientation.
   d=OUT/'sun';d.mkdir(exist_ok=True);panels=[]
   for name,img in images.items():
    for ev in (0,-4,-6):
     im=encode(img,{'transform':transform,'exposure':exposure,'flip':flip},ev);im.save(d/f'{name}-{ev}.png')
     if ev==-6:
      crop=im.crop((55,2650,155,2750)).resize((400,400),Image.Resampling.NEAREST);crop.save(d/f'{name}-roi-400.png');panels.append((name,crop))
   sheet=Image.new('RGB',(400*len(panels),430),(25,25,25));draw=ImageDraw.Draw(sheet)
   for i,(name,crop) in enumerate(panels):sheet.paste(crop,(400*i,30));draw.text((400*i+6,6),name,fill='white')
   sheet.save(d/'roi-contact-400.png');np.savez_compressed(d/'linear.npz',**images,core=core,common=common,transform=transform,wb=wb)
   def delta(im):return {'core_max_G_delta_vs_B':float(np.max(abs(im[...,1][core]-B[...,1][core]))),'core_max_RGB_delta_vs_B':float(np.max(abs(im[core]-B[core]))),'outside_core_max_G_delta_vs_B':float(np.max(abs(im[...,1][~core]-B[...,1][~core])))}
   sunpol={n:delta(v) for n,v in images.items()}
  else:
   transform=raw['transform'] if not case in cases[3:] else np.eye(3);wb=raw['wb'] if case in ('petals','leaves') else np.ones(3);coeff=Y@transform
  measured=raw['mosaic']*wb[cfa];dg=g[...,1]-before[...,1];isg=cfa==1;zones={}
  validg=isg&valid;nonzero=abs(dg[validg]);nonzero=nonzero[nonzero>0];threshold=float(np.percentile(nonzero,95)) if nonzero.size else None
  groups=[('valid',validg),('invalid',isg&~valid),('valid_zero',validg&(dg==0)),('valid_top5_nonzero_abs',validg&(abs(dg)>=threshold)&(dg!=0) if threshold is not None else np.zeros_like(validg))]
  for name,m in groups:
   zones[name]={'G_update':stat(dg[m]),'before_own_residual':stat((before[...,1]-measured)[m]),'g_own_residual':stat((g[...,1]-measured)[m])}
  truth=None
  if case in cases[3:]:
   target=raw['truth'];truth_y=target@coeff;yb=before@coeff;yg=g@coeff;mask=binary_dilation(~valid,iterations=8)&~(target.min(-1)>=1)&(truth_y>1e-8)&(yb>1e-8)&(yg>1e-8)
   truth={'common_mask_count':int(mask.sum())}
   for name,img in [('before',before),('g',g)]:
    y=img@coeff;truth[name]={'G_mae':float(np.mean(abs(img[...,1][mask]-target[...,1][mask]))) if mask.any() else None,'Y_mae':float(np.mean(abs(y[mask]-truth_y[mask]))) if mask.any() else None,'direction_mae':float(np.mean(abs(img[mask]/y[mask,None]-target[mask]/truth_y[mask,None]))) if mask.any() else None}
  reports[case]={'G_site_groups':zones,'top5_nonzero_threshold_absolute_G_update_descriptive_only':threshold,'synthetic_truth_supported_boundary':truth,'core_policies':sunpol if case=='sun' else None};print(case,flush=True)
 assert hashes=={p:sha(Path(p)) for p in hashes}
 (OUT/'results.json').write_text(json.dumps({'version':'0.1.0','input_sha256':hashes,'source_unchanged':True,'script_sha256':sha(Path(__file__)),'notes':'diagnostic comparisons; no change to measured CFA; geometric support is not calibrated and holdout is absent; core truth unknown; no G retention guaranteed for substituted core','cases':reports},indent=2,ensure_ascii=False,allow_nan=False))
 (OUT/'index.html').write_text((ROOT/'scripts/rb_boundary_causes_viewer.html').read_text())
if __name__=='__main__':main()
