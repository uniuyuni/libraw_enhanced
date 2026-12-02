import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation,gaussian_filter
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');I=Path('/Users/uniuyuni/Prototype/raw-council-20261121');O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(P),str(R/'scripts')]
from ratio_evidence import propagate as evidence
from ratio_hull import propagate as hull
from ratio_fusion import propagate as fusion
from local_highlight_fill import implement_local_fill
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
report={'method':'q from each weighted propagate output, normalized by its Y; direct q or linear coverageG*q+(1-coverageG)*prior q. Current pre-floor Y and each q-specific G floor. Non-common pixels use exact current fusion for every condition. Truth loaded only after generation.','limitations':'Saved ROI plus halo; not full-frame equivalence. Sun reference is appearance target, not physical truth.','cases':{}}
for name in ('warm_to_neutral','true_magenta','sun','flower_leaf'):
 path=I/(name+'-colour-pair-inputs.npz') if name in ('warm_to_neutral','true_magenta') else I/'replay'/name/'inputs.npz'
 with np.load(path) as f: z={k:f[k].copy() for k in f.files}
 args=[z[k] for k in ('mosaic','cfa','valid','wb','before','base','weight','core')];mosaic,cfa,valid,wb,before,base,weight,core=args;coeff=z['y_coeff'];roi=z.get('roi',np.ones(weight.shape,bool))
 raw,_,ev=evidence(*args);h,_,supports=hull(*args);ref,_,_=fusion(*args,y_coeff=coeff);colour,filled,_,_=implement_local_fill(base,before,valid,cfa,coeff,radius=3,preserve_mask=core)
 sy=base@coeff;ry=raw@coeff;hy=h@coeff;fy=filled@coeff;cy=colour@coeff;g=ev['coverage'][1];t=np.zeros_like(sy)
 for k in range(3):
  info=ev['fit_infos'][k];scale=np.maximum(info['count']*before[...,k].astype(float)**2,np.finfo(float).tiny);flat=(abs(info['sst'])<=64*np.finfo(float).eps*scale)&(info['press']<=64*np.finfo(float).eps*scale);lack=np.where(flat,0.,1-ev['adequacy'][k]);t=np.maximum(t,np.where(ev['geometry'][k],lack*ev['coverage'][k],0.))
 eligible=(weight>0)&~core&np.isfinite(raw).all(-1)&np.isfinite(colour).all(-1)&(sy>0)&(ry>0)&(fy>0)&(cy>0)&(raw[...,1]>0)&(colour[...,1]>0)&(before[...,1]>0)
 current=base.copy();qraw=raw[eligible]/ry[eligible,None];qp=colour[eligible]/cy[eligible,None];q=g[eligible,None]*qraw+(1-g[eligible,None])*qp;L=g[eligible]*np.log(ry[eligible])+(1-g[eligible])*(t[eligible]*np.log(sy[eligible])+(1-t[eligible])*np.log(fy[eligible]));pre=np.exp(L);lower=before[...,1][eligible].astype(float)/q[:,1];y=np.maximum(pre,np.nextafter(lower,np.full_like(lower,np.inf)));current[eligible]=(q*y[:,None]).astype(base.dtype);bad=eligible&(current[...,1]<before[...,1]);current[bad,1]=before[...,1][bad];assert np.array_equal(current,ref)
 common=eligible&supports[1]&np.isfinite(h).all(-1)&(hy>0)&(h[...,1]>0)
 # Validate both direct and mixed q before including a pixel in common support.
 qh=np.zeros_like(h,dtype=float);qr=np.zeros_like(h,dtype=float);prior=np.zeros_like(h,dtype=float);qh[common]=h[common]/hy[common,None];qr[common]=raw[common]/ry[common,None];prior[common]=colour[common]/cy[common,None]
 common &= np.isfinite(qh).all(-1)&(qh[...,1]>0)&np.isfinite(qr).all(-1)&(qr[...,1]>0)
 prem=np.zeros(weight.shape);prem[eligible]=pre
 outputs={};floors={}
 for source,qq in [('hull',qh),('evidence',qr)]:
  for mode in ('direct','linear'):
   key=source+'_'+mode;out=ref.copy();v=qq[common] if mode=='direct' else g[common,None]*qq[common]+(1-g[common,None])*prior[common];assert np.isfinite(v).all() and (v[:,1]>0).all();lo=before[...,1][common].astype(float)/v[:,1];yy=np.maximum(prem[common],np.nextafter(lo,np.full_like(lo,np.inf)));out[common]=(v*yy[:,None]).astype(base.dtype);bad=common&(out[...,1]<before[...,1]);out[bad,1]=before[...,1][bad];assert np.isfinite(out).all() and np.array_equal(out[core],base[core]) and np.array_equal(out[weight==0],base[weight==0]) and (out[...,1][eligible]>=before[...,1][eligible]).all();outputs[key]=out;floors[key]=int((prem[common]<lo).sum())
 assert np.array_equal(outputs['evidence_linear'],ref)
 truth=None
 if name in ('warm_to_neutral','true_magenta'):
  with np.load(R/'tests/results/no-rb-synthetic'/(name+'.npz')) as f:truth=f['truth'].copy()
  score=binary_dilation(~valid,iterations=8)&(truth.min(-1)<1)&((truth@coeff)>1e-8)
 elif name=='sun':
  with np.load(P/'quality-targets/approved-sun-linear.npz') as f:truth=f['colour-y'].copy();score=f['affected'].copy()
 else:score=roi&(weight>0)&~core
 stats={}
 for key,im in outputs.items():
  stats[key]={};lum=im@coeff
  for label,region in [('fixed',score),('common',score&common)]:
   x={'count':int(region.sum())}
   if region.any():
    x.update(Y_p50=float(np.median(lum[region])),Y_p99=float(np.percentile(lum[region],99)),RGB_max=float(im[region].max()),HF_rms=float(np.sqrt(np.mean((lum-gaussian_filter(lum,1))[region]**2))))
    if truth is not None:
     ty=truth@coeff;pos=region&(lum>0)&(ty>0);x.update(RGB_MAE=float(abs(im[region]-truth[region]).mean()),Y_MAE=float(abs(lum[region]-ty[region]).mean()),q_MAE=float(abs(im[pos]/lum[pos,None]-truth[pos]/ty[pos,None]).mean()) if pos.any() else None)
   stats[key][label]=x
  stats[key].update(floor_common=floors[key],min=float(im.min()),max=float(im.max()),negative_count=int((im<0).sum()),above_one=int((im>1).sum()))
 np.savez_compressed(O/(name+'.npz'),**outputs,common=common,eligible=eligible,score=score,prefloor_y=prem)
 report['cases'][name]={'input':str(path),'input_sha256':sha(path),'eligible':int(eligible.sum()),'common':int(common.sum()),'application_rate_eligible':float(common.sum()/eligible.sum()) if eligible.any() else None,'fixed_score':int(score.sum()),'common_score':int((score&common).sum()),'application_rate_score':float((score&common).sum()/score.sum()) if score.any() else None,'current_replay_bit_identical':True,'evidence_linear_bit_identical':True,'core_and_outside_preserved':True,'G_floor_pass':True,'metrics':stats}
 print(name,report['cases'][name]['application_rate_eligible'],flush=True)
(O/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
