"""Fixed 45-way local-fill experiment. Existing arrays only; CPU, no product integration."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse,csv,hashlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np,scipy
from scipy.ndimage import binary_dilation,gaussian_filter
from PIL import Image
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from evaluate_luminance_detail import encode
from export_highlight_recovery_gallery import orient
from local_highlight_fill import derive_preserve_mask,implement_local_fill
from analyze_matched_local_fill import ROIS
from evaluate_sun_no_rb import perimeter
from evaluate_rb_factorial import Y
VERSION='0.1.0';V=ROOT/'tests/results/local-fill-gallery-v2';SYN=ROOT/'tests/results/no-rb-synthetic';PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz'); OLD=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe');SOURCE={'sky':'IMGP1858','flower_petals':'_DSF4124','flower_leaf':'_DSF4124','room':'X-T5 Room'};REAL=list(ROIS);CASES=['warm_to_neutral','true_magenta','colour_boundary','no_op'];P=[0,.25,.5,.75,1.];CS=[{'id':f'{m}_a{int(a*100):03d}_b{int(b*100):03d}','mode':m,'alpha':a,'beta':b} for m in ('direct','gaussian') for a in P for b in P if b>0 or m=='direct'];BASE='direct_a000_b000'
SPEC={'version':VERSION,'candidate_count':45,'candidates':CS,'real_cases':REAL,'synthetic_cases':CASES,'Y':'linear sRGB luminance using camera transform','colour':'cameraRGB B + alpha*(C-B), C has B luminance','gain':'YB,YF positive finite; direct log(YF/YB) or gaussian sigma3 applied to zero outside valid affected; exp(beta*loggain)','fixed':'core and outside affected exact B; invalid gain falls back B; no clipping','truth_mask':'dilate invalid 8px; exclude truth.min>=1; truthY and baselineY >1e-8, fixed before candidates','ranking':'3 synthetic truth cases x q/Y/horizontal step, Pareto and minimax normalized to baseline with floor1e-8; tie mean ratios then ID; no-op hard only','real_metrics':'fixed ROIs; HF and gradient correlations, RGB/Y change and coverage; no RAW CFA residuals; no truth and excluded from ranking','budgets':{'max_candidates':45,'wall_seconds':300},'scope':'known synthetic examples and 5 real saved regions; diagnostic only; not product selection'}
def ser(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def prep(B,C,F,before,valid,cfa,coeff,core,affected):
 B=np.asarray(B,dtype=np.float64);C=np.asarray(C,dtype=np.float64);F=np.asarray(F,dtype=np.float64);by=B@coeff;fy=F@coeff;ok=affected&np.isfinite(B).all(-1)&np.isfinite(C).all(-1)&np.isfinite(F).all(-1)&np.isfinite(by)&np.isfinite(fy)&(by>0)&(fy>0);lg=np.zeros(by.shape);lg[ok]=np.log(fy[ok]/by[ok]);blur=gaussian_filter(lg,3);assert not np.any(core&affected);return {'B':B,'C':C,'F':F,'before':before,'valid':valid,'cfa':cfa,'coeff':coeff,'core':core,'affected':affected,'ok':ok,'direct':lg,'gaussian':blur,'by':by}
def mix(x,c):
 B=x['B'];ok=x['ok'];out=B.copy();a=c['alpha'];b=c['beta'];v=B[ok]+a*(x['C'][ok]-B[ok]);out[ok]=v*np.exp(b*x[c['mode']][ok,None]);return out

def metric(img,truth,mask,cfa,valid,mosaic):
 iy=img@Y;ty=truth@Y;edge=mask[:,1:]&mask[:,:-1];r=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0]-mosaic;cfa_res={}
 for c in range(3):
  a=r[valid&(cfa==c)];cfa_res[str(c)]={'count':int(a.size),'bias':float(a.mean()) if a.size else None,'p95_abs':float(np.percentile(abs(a),95)) if a.size else None,'max_abs':float(abs(a).max()) if a.size else None}
 return {'samples':int(mask.sum()),'q_mae':float(np.mean(abs(img[mask]/iy[mask,None]-truth[mask]/ty[mask,None]))) if mask.any() else None,'Y_mae':float(np.mean(abs(iy[mask]-ty[mask]))) if mask.any() else None,'step_p95':float(np.percentile(abs(np.diff(iy,axis=1)-np.diff(ty,axis=1))[edge],95)) if edge.any() else None,'cfa':cfa_res}
def corr(a,b):
 if a.size<2 or np.std(a)==0 or np.std(b)==0:return None
 return float(np.corrcoef(a,b)[0,1])
def realmetric(img,x,roi):
 B=x['B'];coeff=x['coeff'];by=x['by'];iy=img@coeff;use=roi&x['affected'];valid=use&(by>0)&(iy>0);changed=np.any(img!=B,axis=-1);bh=by-gaussian_filter(by,1);ih=iy-gaussian_filter(iy,1);byy,byx=np.gradient(by);iyy,iyx=np.gradient(iy);bg=np.hypot(byy,byx);ig=np.hypot(iyy,iyx);delta=(img-B)@x['transform'].T
 return {'roi_pixels':int(roi.sum()),'affected':int(use.sum()),'invalid_gain':int((use&~x['ok']).sum()),'changed':int((use&changed).sum()),'affected_coverage':float((use&changed).sum()/use.sum()) if use.any() else None,'Y_ratio_median':float(np.median(iy[valid]/by[valid])) if valid.any() else None,'Y_HF_RMS_ratio':float(np.sqrt(np.mean(ih[use]**2))/max(np.sqrt(np.mean(bh[use]**2)),1e-20)) if use.any() else None,'Y_HF_correlation':corr(bh[use],ih[use]),'Y_gradient_correlation':corr(bg[use],ig[use]),'linear_srgb_delta_rms':float(np.sqrt(np.mean(delta[use]**2))) if use.any() else None,'raw_CFA':'not evaluated; matching mosaic unavailable in this saved result'}
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--candidate',choices=[c['id'] for c in CS]);parser.add_argument('--out',type=Path,default=ROOT/'tests/results/local-fill-grid-v1');args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True);start=time.monotonic();paths=[Path(__file__),ROOT/'scripts/local_highlight_fill.py',ROOT/'scripts/highlight_luminance_colour.py',ROOT/'scripts/highlight_raw_luminance.py',ROOT/'scripts/saturated_core_gain.py',ROOT/'scripts/analyze_matched_local_fill.py',PROBE]+[V/n/'result.npz' for n in REAL]+[SYN/f'{n}.npz' for n in CASES]+[OLD/s/'source.json' for s in sorted(set(SOURCE.values()))];hashes={str(p):sha(p) for p in paths};spec_hash=hashlib.sha256(ser(SPEC)).hexdigest();(out/'manifest.json').write_text(json.dumps({'spec':SPEC,'spec_sha256':spec_hash,'input_sha256':hashes,'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()},'command':'pixi run python scripts/run_local_fill_grid.py'+(f' --candidate {args.candidate}' if args.candidate else '')+f' --out {out}','prepared_before_candidates':True},indent=2,ensure_ascii=False))
 synthetic={};real={}
 for n in CASES:
  with np.load(SYN/f'{n}.npz') as z:d={k:z[k].copy() for k in z.files}
  B=d['old'];valid=d['valid'];cfa=d['cfa'];core=derive_preserve_mask(valid,cfa);C,F,maps,_=implement_local_fill(B,d['before'],valid,cfa,Y,radius=3,preserve_mask=core);x=prep(B,C,F,d['before'],valid,cfa,Y,core,maps['affected']);ty=d['truth']@Y;mask=binary_dilation(~valid,iterations=8)&~(d['truth'].min(-1)>=1)&(ty>1e-8)&(x['by']>1e-8);x.update(d=d,mask=mask);synthetic[n]=x
  assert np.array_equal(mix(x,CS[0]),x['B']);c1=next(c for c in CS if c['id']=='direct_a100_b000');c2=next(c for c in CS if c['id']=='direct_a100_b100');assert np.allclose(mix(x,c1),C,atol=1e-12,rtol=0) and np.allclose(mix(x,c2),F,atol=1e-12,rtol=0)
 for n in REAL:
  with np.load(V/n/'result.npz') as z:d={k:z[k].copy() for k in ('new','colour_only','filled','before','valid','cfa','preserved','affected')}
  if n=='sun':
   with np.load(PROBE) as z:t=z['transform'].copy();flip=int(z['flip']);exp=float(z['exposure'])
  else:
   info=json.loads((OLD/SOURCE[n]/'source.json').read_text());t=np.array(info['transform']);flip=int(info['flip']);exp=float(info['exposure'])
  # Whole saved region generates the sigma3 gain; crop is only a computational ROI with 16px halo.
  full=prep(d['new'],d['colour_only'],d['filled'],d['before'],d['valid'],d['cfa'],Y@t,d['preserved'],d['affected']);x0,y0,w,h=ROIS[n];oriented=orient(np.arange(d['valid'].size).reshape(d['valid'].shape),flip);indices=oriented[y0:y0+h,x0:x0+w];ys,xs=np.unravel_index(indices, d['valid'].shape); y1=max(int(ys.min())-16,0);y2=min(int(ys.max())+17,d['valid'].shape[0]);x1=max(int(xs.min())-16,0);x2=min(int(xs.max())+17,d['valid'].shape[1]);sl=np.s_[y1:y2,x1:x2];roi=np.zeros(d['valid'].shape,bool);roi.ravel()[indices.ravel()]=True;x={k:(v[sl].copy() if isinstance(v,np.ndarray) and v.shape[:2]==d['valid'].shape else v) for k,v in full.items()};x.update(roi=roi[sl],transform=t,flip=flip,exposure=exp,raw_box=[y1,x1,y2,x2]);real[n]=x
  if n=='sun':sunfull=full;sunfull.update(transform=t,flip=flip,exposure=exp)
  del d,full
 ledger=[];metrics={};selected=[c for c in CS if args.candidate is None or c['id']==args.candidate]
 for c in selected:
  now=time.monotonic();cid=c['id'];status='success';reason=None;records={'synthetic':{},'real':{}}
  if now-start>=300:status='unexecuted';reason='300 second wall budget'
  else:
   try:
    for n,x in synthetic.items():
     img=mix(x,c);B=x['B'];mask=x['mask'];d=x['d'];assert np.isfinite(img).all() and np.array_equal(img[x['core']],B[x['core']]) and np.array_equal(img[~x['affected']],B[~x['affected']]) and np.array_equal(img[~x['ok']],B[~x['ok']]);assert not np.any(mask&((img@Y)<=1e-8));assert n!='no_op' or np.array_equal(img,B)
     records['synthetic'][n]={'truth':metric(img,d['truth'],mask,d['cfa'],d['valid'],d['mosaic']),'affected':int(x['affected'].sum()),'excluded_gain':int((x['affected']&~x['ok']).sum()),'core_exact':True,'outside_exact':True,'noop_exact':n=='no_op','range':[float(img.min()),float(img.max())]}
    for n,x in real.items():
     img=mix(x,c);assert np.isfinite(img).all() and np.array_equal(img[x['core']],x['B'][x['core']]) and np.array_equal(img[~x['affected']],x['B'][~x['affected']]);records['real'][n]=realmetric(img,x,x['roi'])
   except Exception as e:status='failed';reason=f'{type(e).__name__}: {e}';traceback.print_exc()
  ledger.append({'id':cid,'status':status,'reason':reason,'seconds':time.monotonic()-now});metrics[cid]=records;(out/'ledger.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in ledger));print(cid,status,flush=True)
 if hashes!={p:sha(Path(p)) for p in hashes}:
  (out/'summary.md').write_text('入力hashが変化したため評価無効。\n');raise RuntimeError('input hash mismatch')
 (out/'metrics.json').write_text(json.dumps({'spec_sha256':spec_hash,'candidates':metrics},indent=2,allow_nan=False))
 if args.candidate:
  c=selected[0];folder=out/c['id'];folder.mkdir(exist_ok=True)
  for n,x in synthetic.items():np.savez_compressed(folder/f'{n}.npz',image=mix(x,c),mask=x['mask'])
  return
 if len(ledger)!=45 or any(v['status']!='success' for v in ledger):
  (out/'summary.md').write_text('未完了または失敗。ledger.jsonlを参照。順位は作成しない。\n');return
 keys=('q_mae','Y_mae','step_p95');base=[metrics[BASE]['synthetic'][n]['truth'][k] for n in CASES[:3] for k in keys];vectors={};rows=[]
 for c in CS:
  cid=c['id'];raw=[metrics[cid]['synthetic'][n]['truth'][k] for n in CASES[:3] for k in keys];ratios=[v/max(b,1e-8) for v,b in zip(raw,base)];vectors[cid]=raw;i=int(np.argmax(ratios));rows.append({'id':cid,'minimax':max(ratios),'mean_ratio':float(np.mean(ratios)),'worst':f'{CASES[i//3]}/{keys[i%3]}'})
 pareto=[i for i in vectors if not any(j!=i and all(a<=b for a,b in zip(vectors[j],vectors[i])) and any(a<b for a,b in zip(vectors[j],vectors[i])) for j in vectors)];rows.sort(key=lambda r:(r['minimax'],r['mean_ratio'],r['id']))
 with (out/'candidates.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'pareto.json').write_text(json.dumps({'dimensions':[f'{n}/{k}' for n in CASES[:3] for k in keys],'pareto_ids':pareto,'ranking':rows},indent=2,allow_nan=False))
 # Review only top three and baseline. No claim that unchanged regions improved.
 review=list(dict.fromkeys([r['id'] for r in rows[:3]]+[BASE]));extra={}
 for cid in review:
  c=next(v for v in CS if v['id']==cid);folder=out/cid;folder.mkdir(exist_ok=True)
  for n,x in real.items():
   img=mix(x,c);oriented=orient(img,int(x['flip']));oroi=orient(x['roi'],int(x['flip']));yy,xx=np.nonzero(oroi);crop=oriented[yy.min():yy.max()+1,xx.min():xx.max()+1];np.savez_compressed(folder/f'{n}-roi.npz',image=crop,raw_box=x['raw_box']);enc=encode(crop,{'transform':x['transform'],'exposure':x['exposure'],'flip':0},0);enc.save(folder/f'{n}-roi.png')
  im=mix(sunfull,c);sectors=perimeter({'variant':im},sunfull['core'],sunfull['transform']);depth=[]
  for bins in sectors['variant']:
   for i in range(2,len(bins)-1):
    a,b,d=(bins[j]['y_median'] for j in (i-1,i,i+1))
    if None not in (a,b,d) and min(a,b,d)>0 and b<a and b<d:depth.append(float(np.log2(min(a,d)/b)))
  extra[cid]={'sun_16sector_valley_count':len(depth),'sun_max_depth_ev':max(depth) if depth else None,'sun_sum_depth_ev':sum(depth)}
 (out/'review-sun.json').write_text(json.dumps(extra,indent=2,allow_nan=False));(out/'summary.md').write_text('# 固定45候補：既知合成と実写ROI\n\n45件を固定条件で評価。順位は既知合成3例の9指標だけで、no-opはhard検査。実写ROIはmetrics.jsonに別掲し、順位に入れない。G保持・実写真値・RAW残差は未検証で、本番採用の判定ではない。\n\n'+''.join(f"- {r['id']}: 最悪比 {r['minimax']:.6g}、平均比 {r['mean_ratio']:.6g}、最悪 {r['worst']}\n" for r in rows[:10])+'\nPareto候補数 '+str(len(pareto))+'。値の厳密比較であり知覚的優位を意味しない。\n')
if __name__=='__main__':main()
