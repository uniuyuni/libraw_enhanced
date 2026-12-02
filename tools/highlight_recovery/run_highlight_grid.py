"""Fixed, synthetic-only 9-candidate LoCA grid. CPU; diagnostic, not a product selection."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse,ctypes,csv,hashlib,json,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from PIL import Image
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from evaluate_sun_no_rb import apply
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
from local_highlight_fill import derive_preserve_mask
from evaluate_luminance_detail import encode
from evaluate_rb_factorial import Y
VERSION='0.1.0'; SYN=ROOT/'tests/results/no-rb-synthetic'; PREV=ROOT/'tests/results/rb-boundary-causes-v1'; LIB=ROOT/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib';ALT=PREV/'loca-ratio-control/ratio_control.dylib'
CANDIDATES=[{'id':'zero','policy':'legacy','strength':0.0}]+[{'id':f'{p}_{int(100*s):03d}','policy':p,'strength':s} for p in ('legacy','limitedratio') for s in (.25,.5,.75,1.)]
CASES=['warm_to_neutral','true_magenta','colour_boundary','no_op'];BASE='legacy_100'
SPEC={'version':VERSION,'scope':'synthetic known cases only; diagnostic, real image and LoCA positive cases not represented','candidate_ids':[x['id'] for x in CANDIDATES],'candidates':CANDIDATES,'case_ids':CASES,'RB':'existing B branch only','strength':'interpolate RGB stage2 to saved LoCA stage3 output; not in-loop alpha','postprocess':'headroom -> retain_green -> 24px field; fixed','primary_core':'B fixed; pure saved separately','outside':'weight==0 unchanged against before; B outside exact verified','truth_mask':'8px dilated invalid CFA, excluding truth.min>=1, all candidate/baseline positive Y; no_op excluded from ranking','rank':'Pareto 9 dimensions: per 3 cases q/Y/step; minimax of each metric divided by max(B metric,1e-8); tie=(mean ratios, ID, strength)','hard':'nonfinite, B core mismatch, outside!=B, no-op mismatch, failed endpoints, input hash mismatch, unexpected output clipping (checked with negative/HDR no-op sentinel)','budget':{'max_candidates':9,'cpu_time_target_seconds':300},'not_product_candidate':True}
def dumps(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def load(p):
 dll=ctypes.CDLL(str(p));a=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');dll.ablation.argtypes=[a,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_int];dll.ablation.restype=ctypes.c_int;return dll

def finish(before,stage,w):
 masked=masked_recovery(before,stage,w);ret,_=retain_green(before,stage,masked,w);final,_=refine_frame(ret,w,np.eye(3),prior_weakening=0);return final

def metric(img,truth,valid,cfa,mosaic,mask,before,core):
 yy=img@Y;ty=truth@Y;edges=mask[:,1:]&mask[:,:-1];res=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0]-mosaic;cs={}
 for c in range(3):
  v=res[valid&(cfa==c)];cs[str(c)]={'count':int(v.size),'bias':float(v.mean()) if v.size else None,'p95_abs':float(np.percentile(abs(v),95)) if v.size else None,'max_abs':float(np.max(abs(v))) if v.size else None}
 return {'samples':int(mask.sum()),'q_mae':float(np.mean(abs(img[mask]/yy[mask,None]-truth[mask]/ty[mask,None]))) if mask.any() else None,'Y_mae':float(np.mean(abs(yy[mask]-ty[mask]))) if mask.any() else None,'step_p95':float(np.percentile(abs(np.diff(yy,axis=1)-np.diff(ty,axis=1))[edges],95)) if edges.any() else None,'G_mae':float(np.mean(abs(img[...,1][mask]-truth[...,1][mask]))) if mask.any() else None,'CFA':cs,'G_below_before_count':int((img[...,1]<before[...,1]).sum()),'G_drop_max':float(np.max(np.maximum(before[...,1]-img[...,1],0))),'finite':bool(np.isfinite(img).all()),'range':[float(img.min()),float(img.max())],'core_count':int(core.sum())}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--candidate',choices=[x['id'] for x in CANDIDATES]);ap.add_argument('--out',type=Path,default=ROOT/'tests/results/highlight-grid-v1');args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
 paths=[Path(__file__),LIB,ALT,PREV/'loca-ratio-control/ratio_control.cpp',ROOT/'scripts/highlight_chroma_frame.py',ROOT/'scripts/highlight_chroma_field.py',ROOT/'scripts/highlight_gate_trials.py',ROOT/'scripts/evaluate_highlight_masked_rgb.py']+[SYN/f'{n}.npz' for n in CASES]+[PREV/'loca-ratio-control'/n/'linear.npz' for n in CASES]+[PREV/'synthetic-no-loca-controls'/n/'linear.npz' for n in CASES];hashes={str(p):sha(p) for p in paths}; spec_hash=hashlib.sha256(dumps(SPEC)).hexdigest();manifest={'spec':SPEC,'spec_sha256':spec_hash,'input_sha256':hashes,'command':'pixi run python scripts/run_highlight_grid.py'+(f' --candidate {args.candidate}' if args.candidate else '')+f' --out {out}','status':'prepared before execution'};(out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
 # Each stage is replayed once per case, before candidate evaluation; no RAW decode.
 base=load(LIB);limited=load(ALT);data={}
 for case in CASES:
  with np.load(SYN/f'{case}.npz') as z:d={k:z[k].copy() for k in z.files}
  with np.load(PREV/'loca-ratio-control'/case/'linear.npz') as z:prev={k:z[k].copy() for k in z.files}
  with np.load(PREV/'synthetic-no-loca-controls'/case/'linear.npz') as z:off=z['rb_no_loca'].copy()
  b=d['before'];w=headroom_weight(d['mosaic'],d['cfa'],~d['valid'],np.ones(3));core=derive_preserve_mask(d['valid'],d['cfa']);r=apply(base,b,.5,2);l=apply(base,b,.5,3);v=apply(limited,b,.5,3)
  assert np.array_equal(finish(b,l,w),d['old']);assert np.array_equal(finish(b,v,w),prev['control_B']);assert np.array_equal(finish(b,r,w),off)
  assert np.array_equal(d['old'][w==0],b[w==0]);ty=d['truth']@Y;eligible=binary_dilation(~d['valid'],iterations=8)&~(d['truth'].min(-1)>=1)&(ty>1e-8)
  # All stage outputs and all fixed candidates will be checked against this same predeclared truth mask.
  data[case]=dict(d=d,w=w,core=core,r=r,stages={'legacy':l,'limitedratio':v},mask=eligible)
  for image in (b,d['old'],r,l,v):assert np.isfinite(image).all()
 # Sentinel proves untouched negative/HDR is not clipped along either bridge and fixed postprocess.
 no=data['no_op'];sent=no['d']['before'].copy();sent[80,80]=[-.25,.2,1.4]
 for dll in (base,limited):
  for phase in (2,3):
   st=apply(dll,sent,.5,phase);v=finish(sent,st,no['w']);assert np.isfinite(v).all() and np.array_equal(v[80,80],sent[80,80])
 chosen=[c for c in CANDIDATES if args.candidate is None or c['id']==args.candidate]; ledger=[];allmetrics={}
 for c in chosen:
  start=time.monotonic();status='success';reason=None;records={}
  try:
   folder=out/c['id'];folder.mkdir(exist_ok=True)
   for case in CASES:
    x=data[case];d=x['d'];s=c['strength'];stage=x['r'] if s==0 else x['stages'][c['policy']] if s==1 else (x['r']+np.float32(s)*(x['stages'][c['policy']]-x['r'])).astype(np.float32)
    pure=finish(d['before'],stage,x['w']);fixed=pure.copy();fixed[x['core']]=d['old'][x['core']]
    if not np.isfinite(fixed).all() or not np.array_equal(fixed[x['core']],d['old'][x['core']]) or not np.array_equal(fixed[x['w']==0],d['old'][x['w']==0]):raise ValueError('finite/core/outside invariant')
    if case=='no_op' and not np.array_equal(fixed,d['before']):raise ValueError('no-op changed')
    mask=x['mask'];yb=d['old']@Y;yp=fixed@Y
    if np.any(mask&((yb<=1e-8)|(yp<=1e-8))):raise ValueError('candidate invalid on shared mask')
    records[case]={'fixed':metric(fixed,d['truth'],d['valid'],d['cfa'],d['mosaic'],mask,d['before'],x['core']),'pure':metric(pure,d['truth'],d['valid'],d['cfa'],d['mosaic'],mask,d['before'],x['core']),'outside_exact':True,'core_exact':True,'noop_exact':case=='no_op'}
    np.savez_compressed(folder/f'{case}.npz',fixed=fixed,pure=pure,core=x['core'],eligible=mask)
    if case=='true_magenta':encode(fixed,{'transform':np.eye(3),'exposure':1.,'flip':0},0).resize((768,768),Image.Resampling.NEAREST).save(folder/'true-magenta-400.png')
   if c['id']==BASE:
    for case in CASES:
     with np.load(folder/f'{case}.npz') as z:assert np.array_equal(z['fixed'],data[case]['d']['old'])
   if hashes!={p:sha(Path(p)) for p in hashes}:raise RuntimeError('input hash mismatch')
  except Exception as e:status='failed';reason=f'{type(e).__name__}: {e}';traceback.print_exc()
  output_hashes={str(p.relative_to(out)):sha(p) for p in (out/c['id']).glob('*') if p.is_file()} if (out/c['id']).exists() else {}
  ledger.append({'id':c['id'],'status':status,'reason':reason,'seconds':time.monotonic()-start,'output_sha256':output_hashes});allmetrics[c['id']]=records
  (out/'ledger.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in ledger));print(c['id'],status,flush=True)
 (out/'metrics.json').write_text(json.dumps({'spec_sha256':spec_hash,'candidates':allmetrics},indent=2,allow_nan=False))
 if args.candidate:return
 if len(ledger)!=9 or any(x['status']!='success' for x in ledger):
  (out/'summary.md').write_text('Incomplete or failed: consult ledger.jsonl; no ranking.\n');return
 basevals=[allmetrics[BASE][case]['fixed'][key] for case in CASES[:3] for key in ('q_mae','Y_mae','step_p95')]; vectors={};rows=[]
 for c in CANDIDATES:
  i=c['id'];raw=[allmetrics[i][case]['fixed'][key] for case in CASES[:3] for key in ('q_mae','Y_mae','step_p95')];ratio=[a/max(b,1e-8) for a,b in zip(raw,basevals)];vectors[i]=raw;rows.append({'id':i,'minimax':max(ratio),'mean_ratio':float(np.mean(ratio)),'worst_dimension':f'{CASES[:3][int(np.argmax(ratio))//3]}/{("q_mae","Y_mae","step_p95")[int(np.argmax(ratio))%3]}','G_worst_ratio':max(allmetrics[i][case]['fixed']['G_mae']/max(allmetrics[BASE][case]['fixed']['G_mae'],1e-8) for case in CASES[:3]),'CFA_p95_worst_ratio':max(allmetrics[i][case]['fixed']['CFA'][str(channel)]['p95_abs']/max(allmetrics[BASE][case]['fixed']['CFA'][str(channel)]['p95_abs'],1e-8) for case in CASES[:3] for channel in range(3))})
 pareto=[i for i in vectors if not any(j!=i and all(a<=b for a,b in zip(vectors[j],vectors[i])) and any(a<b for a,b in zip(vectors[j],vectors[i])) for j in vectors)];rows.sort(key=lambda r:(r['minimax'],r['mean_ratio'],r['id'],next(c['strength'] for c in CANDIDATES if c['id']==r['id'])))
 with (out/'candidates.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 (out/'pareto.json').write_text(json.dumps({'dimensions':[f'{c}/{k}' for c in CASES[:3] for k in ('q_mae','Y_mae','step_p95')],'pareto_ids':pareto,'ranking':rows},indent=2,allow_nan=False))
 (out/'summary.md').write_text('# 合成既知4例の固定探索\n\n9候補を実行。合成既知集合であり実写・LoCA真陽性は不足し、本番採用不可。最終G保持も一般には未達。基準B固定中心、対象外保持。参考順位は予め固定した9次元の最悪比であり、採点尺度に依存。no-opはhard確認のみ。\n\n'+''.join(f"- {r['id']}: 最悪比 {r['minimax']:.6g}（{r['worst_dimension']}）、平均比 {r['mean_ratio']:.6g}、G最悪比 {r['G_worst_ratio']:.6g}、CFA p95最悪比 {r['CFA_p95_worst_ratio']:.6g}\n" for r in rows)+'\nPareto: '+', '.join(pareto)+'\n')
if __name__=='__main__':main()
