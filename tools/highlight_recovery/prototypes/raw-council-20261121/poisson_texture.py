import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage,sparse
from scipy.sparse.linalg import spsolve
O=Path('/Users/uniuyuni/Prototype/raw-council-20261121')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(name):
 folder=O/'replay'/name; inp=folder/'inputs.npz'; result=folder/'result.npz'; dec=O/(name+'-decomposition-v2.npz')
 with np.load(inp) as f: z={k:f[k] for k in f.files}
 with np.load(result) as f: orig={k:f[k] for k in f.files}
 with np.load(dec) as f: d={k:f[k] for k in f.files}
 m=d['eligible'];base=z['base'];before=z['before'];q=d['q'];L=d['Lpre'];lower=d['lower'];cfa=z['cfa'];core=z['core'];weight=z['weight'];assert np.isin(cfa,[0,1,2]).all()
 labels,n=ndimage.label(m); fixed=np.zeros(n+1,bool)
 # In-image noneligible neighbours are Dirichlet zeros; image edges have no fictitious neighbour.
 for axis in (0,1):
  a=[slice(None)]*2;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None);a=tuple(a);b=tuple(b)
  aa=m[a];bb=m[b];fixed[labels[a][aa&~bb]]=True;fixed[labels[b][bb&~aa]]=True
 active=m&fixed[labels];abstain=m&~active;ids=np.full(m.shape,-1,dtype=np.int64);ids[active]=np.arange(active.sum());N=int(active.sum());rhs=np.zeros(N);diagonal=np.zeros(N);rows=[];cols=[];values=[]
 for axis,key in ((0,'vertical'),(1,'horizontal')):
  a=[slice(None)]*2;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None);a=tuple(a);b=tuple(b);ia=ids[a];ib=ids[b];aa=active[a];bb=active[b];both=aa&bb;crossa=aa&~m[b];crossb=bb&~m[a]
  p=ia[both];r=ib[both];T=d[key+'_terms'][3][both]
  np.add.at(diagonal,p,1);np.add.at(diagonal,r,1);np.add.at(rhs,p,T);np.add.at(rhs,r,-T)
  rows.extend([p,r]);cols.extend([r,p]);values.extend([-np.ones(len(p)),-np.ones(len(p))])
  np.add.at(diagonal,ia[crossa],1);np.add.at(diagonal,ib[crossb],1)
 if N:
  indices=np.arange(N);A=sparse.coo_matrix((np.concatenate(values+[diagonal]),(np.concatenate(rows+[indices]),np.concatenate(cols+[indices]))),shape=(N,N)).tocsr();uvec=spsolve(A,rhs);assert np.isfinite(uvec).all();res=A@uvec-rhs;resmax=float(np.max(np.abs(res)));resrms=float(np.sqrt(np.mean(res**2)))
 else:uvec=np.zeros(0);resmax=resrms=0.
 correction=np.zeros_like(L);correction[active]=uvec
 def reconstruct(factor):
  out=base.copy(); yy=np.exp(L[m]+factor*correction[m]); yy=np.maximum(yy,np.nextafter(lower[m],np.full_like(lower[m],np.inf))); candidate=q[m]*yy[:,None]
  assert np.isfinite(candidate).all() and np.all(np.abs(candidate)<=np.finfo(base.dtype).max)
  out[m]=candidate.astype(base.dtype);bad=m&(out[...,1]<before[...,1]);out[bad,1]=before[...,1][bad];return out,yy
 zero,zero_y=reconstruct(0);assert np.array_equal(zero,orig['ratio']), 'zero coefficient is not bit identical'
 out,y=reconstruct(1);assert np.isfinite(out).all();assert np.array_equal(out[core],base[core]);assert np.array_equal(out[weight==0],base[weight==0]);assert np.all(out[...,1][m]>=before[...,1][m])
 ideal=q[m]*y[:,None];err=np.abs(out[m].astype(float)-ideal);scale=np.maximum(np.abs(ideal),np.finfo(base.dtype).tiny);maxrel=float(np.max(err/scale)) if err.size else 0.;tol=8*np.finfo(base.dtype).eps;assert maxrel<=tol,(maxrel,tol)
 save=O/(name+'-poisson-texture.npz');np.savez_compressed(save,old=orig['ratio'],zero=zero,texture=out,correction=correction,mask=m,solver_active=active,solver_abstain=abstain,q=q,Lpre=L,lower=lower,roi=z['roi'])
 return {'exact_zero':True,'component_count':int(n),'abstained_component_count':int((~fixed[1:]).sum()),'abstained_pixels':int(abstain.sum()),'solver_active_pixels':N,'linear_residual_max':resmax,'linear_residual_rms':resrms,'finite':bool(np.isfinite(out).all()),'green_floor_ok':bool(np.all(out[...,1][m]>=before[...,1][m])),'core_preserved':bool(np.array_equal(out[core],base[core])),'weight_zero_preserved':bool(np.array_equal(out[weight==0],base[weight==0])),'changed_fraction_eligible':float(np.any(out[m]!=orig['ratio'][m],axis=-1).mean()) if m.any() else None,'changed_fraction_eligible_roi':float(np.any(out[m&z['roi']]!=orig['ratio'][m&z['roi']],axis=-1).mean()) if (m&z['roi']).any() else None,'relative_color_ratio_reconstruction_max_error':maxrel,'color_ratio_tolerance':float(tol),'max_abs_correction':float(np.max(np.abs(correction))) if correction.size else 0.,'output_npz_sha256':sha(save),'inputs_sha256':{str(p):sha(p) for p in (inp,result,dec)}}
cases={n:run(n) for n in ('sun','flower_petals')};report={'objective':'sum of squared (u_j-u_i+texture term) for eligible edges, plus squared u on edges to in-image noneligible pixels; image edge has no outside edge','limitations':'One coefficient, no threshold search. Prediction changes may be due to other terms through Poisson projection; constrained floor reapplied after correction. No quality claim.','code_sha256':sha(__file__),'decomposition_v2_code_sha256':sha(O/'decomposition_v2.py'),'cases':cases};(O/'poisson-texture.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
