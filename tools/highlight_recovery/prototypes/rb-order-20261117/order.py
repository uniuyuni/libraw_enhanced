import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def solve(ref,img,editable,coeff):
 h,w=ref.shape[:2];refy=ref@coeff; base=img@coeff; finite=np.isfinite(refy)&np.isfinite(base); allowed=editable&finite&np.isfinite(img).all(-1)&(img>0).all(-1)&(base>0); n=h*w
 idx=np.arange(n).reshape(h,w);u=np.concatenate((idx[:,:-1].ravel(),idx[:-1,:].ravel()));v=np.concatenate((idx[:,1:].ravel(),idx[1:,:].ravel()));r=refy.ravel();y=base.ravel(); good=finite.ravel(); active=good[u]&good[v]&(r[u]!=r[v]);u=u[active];v=v[active];swap=r[u]>r[v];lo=np.where(swap,v,u);hi=np.where(swap,u,v)
 graph=coo_matrix((np.ones(len(lo),dtype=np.uint8),(lo,hi)),shape=(n,n)).tocsr();_,labels=connected_components(graph,directed=False);hyp=y.copy();order=np.argsort(r,kind='stable'); allowed=allowed.ravel();
 # Sorted DAG recurrence over four lower neighbours, with full infeasibility propagation.
 for i in order:
  if not good[i]: continue
  row,col=divmod(int(i),w);best=hyp[i]
  for j in (i-1 if col else -1,i+1 if col+1<w else -1,i-w if row else -1,i+w if row+1<h else -1):
   if j>=0 and good[j] and r[j]<r[i] and hyp[j]>best:best=hyp[j]
  hyp[i]=best
 changed=hyp>y;failed=np.unique(labels[changed&~allowed]);accept=changed&allowed&~np.isin(labels,failed);out=img.copy();factor=np.ones(n);factor[accept]=hyp[accept]/y[accept];out.reshape(-1,3)[accept]=(img.reshape(-1,3)[accept]*factor[accept,None]).astype(img.dtype)
 return out,{'requested':int(changed.sum()),'fixed_requested':int((changed&~allowed).sum()),'failed_components':int(len(failed)),'accepted':int(accept.sum()),'failed_pixels':int(np.isin(labels,failed).sum()),'max_gain':float(factor.max()),'eligible':int(allowed.sum())}
