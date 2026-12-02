import sys,json,hashlib
from pathlib import Path
import numpy as np
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave'); P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117'); O=Path('/Users/uniuyuni/Prototype/raw-council-20261121')
sys.path[:0]=[str(P),str(R/'scripts')]
from ratio_evidence import propagate as raw_colour
from local_highlight_fill import implement_local_fill
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(name):
 folder=O/'replay'/name
 with np.load(folder/'inputs.npz') as f: z={k:f[k] for k in f.files}
 with np.load(folder/'result.npz') as f: saved={k:f[k] for k in f.files}
 mosaic,cfa,valid,wb,before,base,weight,core,coeff,roi=[z[k] for k in ('mosaic','cfa','valid','wb','before','base','weight','core','y_coeff','roi')]
 assert np.isin(cfa,[0,1,2]).all(), 'CFA values must be RGB 0..2'
 raw,_,ev=raw_colour(mosaic,cfa,valid,wb,before,base,weight,core)
 colour,filled,_,_=implement_local_fill(base,before,valid,cfa,coeff,radius=3,preserve_mask=core)
 source_y=base@coeff; raw_y=raw@coeff; fill_y=filled@coeff; colour_y=colour@coeff
 eligible=(weight>0)&~core&np.isfinite(raw).all(-1)&np.isfinite(colour).all(-1)&(source_y>0)&(raw_y>0)&(fill_y>0)&(colour_y>0)&(raw[...,1]>0)&(colour[...,1]>0)&(before[...,1]>0)
 g=ev['coverage'][1]; t=np.zeros_like(source_y)
 for k in range(3):
  info=ev['fit_infos'][k]; scale=np.maximum(info['count']*before[...,k].astype(float)**2,np.finfo(float).tiny)
  flat=(abs(info['sst'])<=64*np.finfo(float).eps*scale)&(info['press']<=64*np.finfo(float).eps*scale)
  lack=np.where(flat,0.,1-ev['adequacy'][k]);t=np.maximum(t,np.where(ev['geometry'][k],lack*ev['coverage'][k],0.))
 m=eligible; q_raw=raw[m]/raw_y[m,None]; q_prior=colour[m]/colour_y[m,None]; d=g[m,None];q=d*q_raw+(1-d)*q_prior
 prior_log=t[m]*np.log(source_y[m])+(1-t[m])*np.log(fill_y[m]); log_y=g[m]*np.log(raw_y[m])+(1-g[m])*prior_log
 y=np.exp(log_y); lower=before[...,1][m].astype(float)/q[:,1]; floor=y<lower; y=np.maximum(y,np.nextafter(lower,np.full_like(lower,np.inf))); candidate=q*y[:,None]
 assert np.isfinite(candidate).all() and np.all(abs(candidate)<=np.finfo(base.dtype).max)
 out=base.copy();out[m]=candidate.astype(base.dtype);bad=m&(out[...,1]<before[...,1]);out[bad,1]=before[bad,1]
 assert np.array_equal(out,saved['ratio']), 'saved fusion differs';assert np.array_equal(base,saved['base'])
 B=np.zeros_like(source_y,dtype=float);RR=B.copy();F=B.copy();S=B.copy();rounding=B.copy();fl=np.zeros_like(m)
 B[m]=np.log(source_y[m]);RR[m]=np.log(raw_y[m]);F[m]=np.log(fill_y[m]);S[m]=np.log(y)-log_y;fl[m]=floor
 out_y=out@coeff;assert np.all(out_y[m]>0);rounding[m]=np.log(out_y[m])-(g[m]*RR[m]+(1-g[m])*(t[m]*B[m]+(1-t[m])*F[m])+S[m])
 p=t*B+(1-t)*F; qfull=np.zeros_like(base,dtype=q.dtype);qfull[m]=q;Lpre=np.zeros_like(B);Lpre[m]=log_y;lowerfull=np.zeros_like(B);lowerfull[m]=lower;yfloor=np.zeros_like(B);yfloor[m]=y
 arrays={'eligible':m,'floor':fl,'g':g,'t':t,'B':B,'R':RR,'F':F,'S':S,'rounding':rounding,'q':qfull,'Lpre':Lpre,'lower':lowerfull,'Yfloor':yfloor}; results={}
 def stats(E,T,sel):
  e=E[sel]; x=T[:,sel];den=float(e@e);n=len(e)
  return {'count':n,'E_rms':float(np.sqrt(np.mean(e**2))) if n else None,'term_rms':np.sqrt(np.mean(x*x,axis=1)).tolist() if n else None,'projection':(x@e/den).tolist() if den else None,'closure_max':float(np.max(np.abs(e-x.sum(axis=0)))) if n else None}
 for axis in (0,1):
  s0=[slice(None)]*2;s1=s0.copy();s0[axis]=slice(None,-1);s1[axis]=slice(1,None);s0=tuple(s0);s1=tuple(s1)
  delta=lambda x:x[s1]-x[s0]; avg=lambda x:(x[s1]+x[s0])/2
  edge=m[s0]&m[s1]; fixed=roi[s0]&roi[s1]; use=edge&fixed
  terms=np.stack([avg(g)*(delta(RR)-delta(B)),(1-avg(g))*(1-avg(t))*(delta(F)-delta(B)),(avg(RR)-avg(p))*delta(g),(1-avg(g))*(avg(B)-avg(F))*delta(t),delta(S),delta(rounding)])
  actual_log=np.zeros_like(B);actual_log[m]=np.log(out_y[m]);E=delta(actual_log)-delta(B)
  terms[:,~edge]=0; E[~edge]=0
  key='vertical' if axis==0 else 'horizontal'; arrays[key+'_E']=E;arrays[key+'_terms']=terms;arrays[key+'_eligible']=edge;arrays[key+'_roi']=fixed
  pair=cfa[s0].astype(int)*3+cfa[s1].astype(int);groups={str(a)+'-'+str(b):stats(E,terms,use&(pair==a*3+b)) for a in range(3) for b in range(3)}
  # Each boundary category is independent of eligible-edge statistics.
  bc={}
  for k,v in [('core',core),('eligible',m),('weight_positive',weight>0),('weight_lt1',weight<1)]:
   b=(v[s0]!=v[s1])&fixed;bc[k]={'edge_count':int(b.sum()),'fraction_of_roi_edges':float(b.sum()/fixed.sum()) if fixed.any() else None}
   arrays[key+'_boundary_'+k]=b
  internal=(weight[s0]>0)&(weight[s1]>0)&((weight[s0]<1)!=(weight[s1]<1))&fixed
  bc['internal_partial_to_full']={'edge_count':int(internal.sum()),'fraction_of_roi_edges':float(internal.sum()/fixed.sum()) if fixed.any() else None}
  arrays[key+'_boundary_internal_partial_to_full']=internal
  # Boundary deltas are measured only where both original and output luminance are finite and positive.
  valid_log=np.isfinite(source_y)&np.isfinite(out_y)&(source_y>0)&(out_y>0)
  safe_base=np.zeros_like(B);safe_out=np.zeros_like(B);safe_base[valid_log]=np.log(source_y[valid_log]);safe_out[valid_log]=np.log(out_y[valid_log])
  boundary_E=delta(safe_out)-delta(safe_base);both_valid=valid_log[s0]&valid_log[s1]
  for boundary_name in bc:
   boundary_mask=arrays[key+'_boundary_'+boundary_name]&both_valid
   vals=boundary_E[boundary_mask];bc[boundary_name]['valid_log_edges']=int(vals.size);bc[boundary_name]['change_gradient_rms']=float(np.sqrt(np.mean(vals*vals))) if vals.size else None
  results[key]={'eligible_roi':stats(E,terms,use),'cfa_pairs':groups,'boundary':bc,'roi_edges':int(fixed.sum()),'eligible_roi_edges':int(use.sum()),'both_weight_lt1_fraction_of_eligible_roi_edges':float((use&(weight[s0]<1)&(weight[s1]<1)).sum()/use.sum()) if use.any() else None}
 arrays['replayed_output']=out
 npz=O/(name+'-decomposition-v2.npz');np.savez_compressed(npz,**arrays)
 u=roi&m
 return {'exact_saved_fusion':True,'eligible_roi_pixels':int(u.sum()),'rounding_max_abs':float(np.max(np.abs(rounding[m]))) if m.any() else None,'rounding_rms':float(np.sqrt(np.mean(rounding[m]**2))) if m.any() else None,'floor_fraction_eligible_roi_pixels':float(fl[u].mean()) if u.any() else None,'weight_lt1_fraction_eligible_roi_pixels':float((weight[u]<1).mean()) if u.any() else None,'boundary_note':'Boundary edge counts are reported separately, over ROI edges; decomposition uses both endpoints eligible only. CFA pair is ordered by edge orientation; CFA values are asserted to be RGB indices 0..2.','orientations':results,'input_hashes':{str(folder/'inputs.npz'):sha(folder/'inputs.npz'),str(folder/'result.npz'):sha(folder/'result.npz')},'npz_sha256':sha(npz)}
res={n:run(n) for n in ('sun','flower_petals')}
record={'terms':['gbar*(delta R-delta B)','(1-gbar)*(1-tbar)*(delta F-delta B)','(Rbar-Pbar)*delta g','(1-gbar)*(Bbar-Fbar)*delta t','delta S','rounding residual delta'], 'note':'S is post-floor log(y) minus pre-floor log(y); rounding covers exp/log and RGB cast and G rounding fix. No causal conclusion. Values on noneligible edges zeroed. Inputs are ROI plus halo; no full-frame equivalence asserted.','code_sha256':sha(__file__),'fusion_code_sha256':sha(P/'ratio_fusion.py'),'cases':res}
(O/'decomposition-v2.json').write_text(json.dumps(record,indent=2,allow_nan=False))
print(json.dumps(record,indent=2))
