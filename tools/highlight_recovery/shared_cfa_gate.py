"""Synthetic-only held-out residual and same-colour convex hull gate."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from shared_cfa_plane import fit
VERSION='0.1.0'

def features(mosaic,cfa,valid,sigma):
 mosaic=np.asarray(mosaic); cfa=np.asarray(cfa); valid=np.asarray(valid)
 if mosaic.shape!=(24,24) or cfa.shape!=mosaic.shape or valid.shape!=mosaic.shape or valid.dtype.kind!='b' or not np.isfinite(sigma) or sigma<0: raise ValueError('invalid input')
 yy,xx=np.indices(mosaic.shape); coords=np.stack((xx,yy),axis=-1); tile=(yy//6+xx//6)%2
 folds=[]; scores=[]; numerical=True; support=np.ones(mosaic.shape,bool); maxdist=np.zeros(mosaic.shape); negative=np.zeros(mosaic.shape,bool)
 for f in range(2):
  train=valid&(tile==f); hold=valid&(tile!=f); pred,info=fit(mosaic,cfa,train); isfinite=np.isfinite(pred).all(); numerical &= isfinite
  predicted=np.take_along_axis(pred,cfa[...,None],-1)[...,0]; residual=(predicted-mosaic)/max(float(sigma),1e-10)
  groups=[]; counts={}
  for color in range(3):
   mask=hold&(cfa==color); counts[f'colour_{color}']=int(mask.sum()); groups.append(residual[mask]); numerical &= bool(mask.any())
  for q in range(4):
   mask=hold&((xx>=12)+2*(yy>=12)==q); counts[f'quadrant_{q}']=int(mask.sum()); groups.append(residual[mask]); numerical &= bool(mask.any())
  for i in range(6):
   for j in range(6):
    mask=hold&(yy%6==i)&(xx%6==j); counts[f'phase_{i}_{j}']=int(mask.sum()); groups.append(residual[mask])
  group_scores=[float(np.sqrt(np.mean(g*g))) for g in groups if g.size] if isfinite else []
  scores.append(max(group_scores) if group_scores else None)
  for c in range(3):
   sv=info['singular_values'][c]; numerical &= info['rank'][c]==3 and len(sv)==3 and sv[-1]/sv[0]>1e-6
   pts=coords[train&(cfa==c)]
   try:
    hull=ConvexHull(pts); values=coords@hull.equations[:,:2].T+hull.equations[:,2]; signed=np.max(values,axis=-1); vertices=pts[hull.vertices]; end=np.roll(vertices,-1,axis=0); edge=end-vertices
    offset=coords[...,None,:]-vertices; t=np.clip(np.sum(offset*edge,axis=-1)/np.sum(edge*edge,axis=-1),0,1)
    dist=np.min(np.linalg.norm(offset-t[...,None]*edge,axis=-1),axis=-1); dist=np.where(signed<=1e-12,0,dist)
    maxdist=np.maximum(maxdist,dist); support &= signed<=1e-12
   except (QhullError, ValueError):
    numerical=False; support[:]=False; maxdist[:]=np.nan
  if isfinite: negative |= np.any(pred<0,axis=-1)
  else: support[:]=False
  folds.append({'prediction':pred,'training':train,'heldout':hold,'rank':info['rank'],'singular_values':info['singular_values'],'counts':counts})
 score=max(scores) if all(s is not None for s in scores) else None
 return {'folds':folds,'score':score,'numerical':bool(numerical),'support':support,'negative':negative,'outside_distance_pixels':maxdist}

def decide(result,threshold):
 passed=result['numerical'] and result['score'] is not None and result['score']<=threshold
 return bool(passed), result['support']&~result['negative']&bool(passed)
