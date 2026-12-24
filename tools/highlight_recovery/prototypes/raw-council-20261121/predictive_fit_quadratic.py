"""Quadratic local fit and exact PRESS; unsupported or untestable is explicitly flagged."""
from pathlib import Path
import cv2
import numpy as np
import sys
sys.path.insert(0,str(Path.home() / 'Prototype/raw-ratio-propagation-20261117'))
from hull import enclosed

def fit(observation,valid,radius=3):
 m=np.asarray(observation,float);w=np.asarray(valid,bool);r=radius
 if np.any(~np.isfinite(m[w])):raise ValueError('nonfinite sample')
 t=np.arange(-r,r+1,dtype=float)/r;x,y=np.meshgrid(t,t);one=np.ones_like(x);basis=(one,x,y,x*x,x*y,y*y)
 total=lambda a,k:cv2.filter2D(a,cv2.CV_64F,k,borderType=cv2.BORDER_CONSTANT)
 a=np.where(w,m,0.);count=total(w.astype(float),one);M=np.zeros(m.shape+(6,6));rhs=np.stack([total(a,k) for k in basis],axis=-1)
 for i in range(6):
  for j in range(i,6):M[...,i,j]=total(w.astype(float),basis[i]*basis[j]);M[...,j,i]=M[...,i,j]
 ev=np.linalg.eigvalsh(M);condition=np.divide(ev[...,0],ev[...,-1],out=np.zeros_like(m),where=ev[...,-1]>0);supported=(count>6)&(condition>=1e-6)&enclosed(w,r)
 beta=np.zeros_like(rhs);inverse=np.zeros_like(M)
 if supported.any():beta[supported]=np.linalg.solve(M[supported],rhs[supported][...,None])[...,0];inverse[supported]=np.linalg.inv(M[supported])
 press=np.zeros_like(m);loo=supported.copy();h,wid=m.shape
 for dy in range(-r,r+1):
  for dx in range(-r,r+1):
   y0=max(0,-dy);y1=min(h,h-dy);x0=max(0,-dx);x1=min(wid,wid-dx);sl=np.s_[y0:y1,x0:x1];ns=np.s_[y0+dy:y1+dy,x0+dx:x1+dx];use=supported[sl]&w[ns];xx=dx/r;yy=dy/r;v=np.array([1.,xx,yy,xx*xx,xx*yy,yy*yy]);lever=np.einsum('i,...ij,j->...',v,inverse[sl],v);den=1-lever;res=m[ns]-np.einsum('...i,i->...',beta[sl],v);bad=use&((den<=64*np.finfo(float).eps)|~np.isfinite(den));loo[sl][bad]=False
   z=np.zeros_like(res);np.divide(res,den,out=z,where=use&~bad);press[sl]+=z*z
 press[~loo]=np.inf;squares=total(a*a,one);sst=squares-np.divide(rhs[...,0]**2,count,out=np.zeros_like(m),where=count>0);adequate=loo&(sst>64*np.finfo(float).eps*np.maximum(squares,np.finfo(float).tiny))&np.isfinite(press);score=np.zeros_like(m);np.divide(press,sst,out=score,where=adequate);score=np.where(adequate,np.clip(1-score,0,1),0.)
 return beta[...,0],loo,score,{'count':count,'press':press,'sst':sst,'condition':condition,'geometric_supported':supported}
