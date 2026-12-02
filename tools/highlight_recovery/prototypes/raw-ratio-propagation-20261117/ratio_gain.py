import sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path.insert(0,str(R/'scripts'))
from highlight_raw_luminance import local_plane

def harmonic(anchor,values,guide,prior,strength):
 h,w=guide.shape;n=h*w;ids=np.arange(n).reshape(h,w);u=np.r_[ids[:,:-1].ravel(),ids[:-1].ravel()];v=np.r_[ids[:,1:].ravel(),ids[1:].ravel()];g=guide.ravel();d=np.abs(g[u]-g[v]);valid=np.isfinite(d);u=u[valid];v=v[valid];d=d[valid];pos=d[d>0];scale=float(np.median(pos)) if pos.size else 0.;weights=1/(1+(d/scale)**2) if scale else np.ones_like(d);nz=weights>0;u=u[nz];v=v[nz];weights=weights[nz]
 graph=coo_matrix((np.r_[weights,weights],(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr();num,labels=connected_components(graph,directed=False);a=anchor.ravel();supported=np.zeros(num,bool);supported[labels[a | (strength.ravel()>0)]]=True; unknown=(~a)&supported[labels];idsu=np.flatnonzero(unknown);out=np.full(n,np.nan);out[a]=values.ravel()[a]
 if len(idsu):
  degree=np.asarray(graph.sum(1)).ravel();lap=coo_matrix((degree,(np.arange(n),np.arange(n))),shape=(n,n)).tocsr()-graph;precision=degree*strength.ravel();rhs=-(lap[idsu][:,a]@out[a])+precision[idsu]*prior.ravel()[idsu];from scipy.sparse import diags;out[idsu]=spsolve(lap[idsu][:,idsu]+diags(precision[idsu]),rhs)
 return out.reshape(h,w),{'anchor_count':int(a.sum()),'supported_count':int(supported[labels].sum()),'gradient_scale':scale,'weight':'1/(1+(gradient/median_positive_gradient)^2); all ones if no positive gradient'}

def propagate(mosaic,cfa,valid,wb,before,base,weight,core):
 import cv2
 from predictive_fit import fit
 if not np.any(weight>0):return base.copy(),{'editable':0,'changed':0},[valid]*3
 complete=cv2.erode(valid.astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
 native_anchor=complete&np.isfinite(before).all(-1)&(before>0).all(-1)
 display=core&np.isfinite(base).all(-1)&(base>0).all(-1)
 planes=[];adequacy=[];geometry=[];cover=[];kernel=np.ones((7,7),float)
 for colour in range(3):
  sample=valid&(cfa==colour);plane,support,score,info=fit(mosaic*wb[colour],sample)
  planes.append(plane);adequacy.append(score);geometry.append(support&(plane>0)&np.isfinite(plane))
  count=cv2.filter2D(sample.astype(float),cv2.CV_64F,kernel,borderType=cv2.BORDER_CONSTANT);nominal=cv2.filter2D((cfa==colour).astype(float),cv2.CV_64F,kernel,borderType=cv2.BORDER_CONSTANT)
  cover.append(np.divide(count,nominal,out=np.zeros_like(count),where=nominal>0))
 fields=[];meta=[]
 for colour in (0,2):
  values=np.zeros_like(mosaic,dtype=float);values[native_anchor]=np.log(before[...,colour][native_anchor].astype(float)/before[...,1][native_anchor]);values[display]=np.log(base[...,colour][display].astype(float)/base[...,1][display])
  eligible=geometry[colour]&geometry[1]&~(native_anchor|display)
  prior=np.zeros_like(values);prior[eligible]=np.log(planes[colour][eligible]/planes[1][eligible])
  score=np.minimum(adequacy[colour],adequacy[1]);odds=np.divide(score,1-score,out=np.zeros_like(score),where=(score>0)&(score<1));odds[score>=1]=1/np.sqrt(np.finfo(float).eps);odds=np.minimum(odds,1/np.sqrt(np.finfo(float).eps))
  strength=np.where(eligible,odds*cover[colour]*cover[1],0.)
  field,info=harmonic(native_anchor|display,values,before[...,1],prior,strength);info.update(partial_model_priors=int((strength>0).sum()),max_model_influence=float(strength.max()),calibration='unknown; predictive model adequacy is not probability');fields.append(field);meta.append(info)
 gain_values=np.zeros_like(mosaic,dtype=float)
 gain_display=display&(before[...,1]>0)
 if np.any(base[...,1][gain_display]<before[...,1][gain_display]):raise ValueError('display source violates Green bound')
 gain_values[gain_display]=np.log(base[...,1][gain_display].astype(float)/before[...,1][gain_display])
 gain,gain_info=harmonic(native_anchor|gain_display,gain_values,before[...,1],np.zeros_like(gain_values),np.zeros_like(gain_values))
 tolerance=128*np.finfo(float).eps*max(1.,float(gain_values.max()))
 if np.any(gain[np.isfinite(gain)] < -tolerance):raise ValueError('nonnegative-gain maximum principle violated')
 gain=np.maximum(gain,0.)
 with np.errstate(over='ignore',invalid='ignore'):
  green=before[...,1].astype(float)*np.exp(gain)
  candidate=np.stack([np.exp(fields[0])*green,green,np.exp(fields[1])*green],axis=-1)
 candidate[native_anchor]=before[native_anchor]
 editable=(weight>0)&~core&np.isfinite(candidate).all(-1)&(abs(candidate)<=np.finfo(base.dtype).max).all(-1)&np.isfinite(before).all(-1)&(before[...,1]>0)
 out=base.copy();w=weight[editable,None].astype(float);out[editable]=(base[editable].astype(float)+w*(candidate[editable]-base[editable])).astype(base.dtype)
 return out,{'ratio_R':meta[0],'ratio_B':meta[1],'editable':int(editable.sum()),'changed':int(np.any(out!=base,axis=-1).sum()),'gain':gain_info,'model':'PRESS-weighted colour with harmonic nonnegative gain relative to uncorrected Green' },geometry
