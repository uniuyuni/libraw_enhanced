import sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path.insert(0,str(R/'scripts'))
from highlight_raw_luminance import local_plane
from hull import enclosed

def harmonic(anchor,values,guide):
 h,w=guide.shape;n=h*w;ids=np.arange(n).reshape(h,w);u=np.r_[ids[:,:-1].ravel(),ids[:-1].ravel()];v=np.r_[ids[:,1:].ravel(),ids[1:].ravel()];g=guide.ravel();d=np.abs(g[u]-g[v]);valid=np.isfinite(d);u=u[valid];v=v[valid];d=d[valid];pos=d[d>0];scale=float(np.median(pos)) if pos.size else 0.;weights=1/(1+(d/scale)**2) if scale else np.ones_like(d);nz=weights>0;u=u[nz];v=v[nz];weights=weights[nz]
 graph=coo_matrix((np.r_[weights,weights],(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr();num,labels=connected_components(graph,directed=False);a=anchor.ravel();supported=np.zeros(num,bool);supported[labels[a]]=True; unknown=(~a)&supported[labels];idsu=np.flatnonzero(unknown);out=np.full(n,np.nan);out[a]=values.ravel()[a]
 if len(idsu):
  degree=np.asarray(graph.sum(1)).ravel();lap=coo_matrix((degree,(np.arange(n),np.arange(n))),shape=(n,n)).tocsr()-graph;rhs=-(lap[idsu][:,a]@out[a]);out[idsu]=spsolve(lap[idsu][:,idsu],rhs)
 return out.reshape(h,w),{'anchor_count':int(a.sum()),'supported_count':int(supported[labels].sum()),'gradient_scale':scale,'weight':'1/(1+(gradient/median_positive_gradient)^2); all ones if no positive gradient'}

def propagate(mosaic,cfa,valid,wb,before,base,weight,core):
 planes=[];supports=[]
 for k in range(3):
  p,s,_=local_plane(mosaic*wb[k],(valid&(cfa==k)).astype(float),radius=3);planes.append(p);supports.append(s&(p>0)&np.isfinite(p)&enclosed(valid&(cfa==k),radius=3))
 logs=[];meta=[]
 for k in (0,2):
  a=supports[k]&supports[1];v=np.zeros_like(mosaic,dtype=float);v[a]=np.log(planes[k][a]/planes[1][a]);z,t=harmonic(a,v,before[...,1]);logs.append(z);meta.append(t)
 # Infer the scalar G-domain intensity from all surviving CFA colours.
 ratios=np.stack([np.exp(logs[0]),np.ones_like(mosaic),np.exp(logs[1])],axis=-1)
 model_valid=np.isfinite(ratios).all(-1)&(ratios>0).all(-1)
 active_obs=valid&model_valid
 modulation=np.take_along_axis(ratios,cfa[...,None],axis=-1)[...,0]/np.asarray(wb)[cfa]
 modulation=np.where(active_obs,modulation,1.)
 light,light_support,light_info=local_plane(mosaic,active_obs.astype(float),modulation=modulation,radius=3)
 light_support &= enclosed(active_obs,radius=3)&np.isfinite(light)&(light>0)
 ok=light_support&model_valid&(before[...,1]>0)&np.isfinite(before).all(-1)&np.isfinite(base).all(-1)&(weight>0)&~core
 # Existing G-preservation contract is a display constraint, not an observed value.
 gain_light=np.maximum(light,before[...,1])
 cand=ratios*gain_light[...,None]
 ok &= np.isfinite(cand).all(-1)
 out=base.copy();out[ok]=((1-weight[ok,None])*base[ok]+weight[ok,None]*cand[ok]).astype(base.dtype)
 return out,{'ratio_R':meta[0],'ratio_B':meta[1],'G_supported':int(supports[1].sum()),'all_CFA_light_supported':int(light_support.sum()),'G_floor_active':int((ok&(light<before[...,1])).sum()),'editable':int(ok.sum()),'changed':int(np.any(out!=base,axis=-1).sum())},supports
