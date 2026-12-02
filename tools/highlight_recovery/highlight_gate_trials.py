"""Three independent diagnostic alternatives to the legacy highlight gate."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import cg
from evaluate_highlight_masked_rgb import masked_recovery

VERSION='0.1.0'


def upper_band(before,old,weight,threshold,width=.2):
    m=np.minimum(before[...,0],before[...,2])
    u=np.clip(np.log2(np.maximum(m,1e-12)/threshold)/width,0,1)
    alpha=u*u*(3-2*u)
    out=old.copy();off=(alpha==0)&(weight>0);middle=(alpha>0)&(alpha<1)&(weight>0)
    out[off]=before[off]
    out[middle]=before[middle]+alpha[middle,None]*(old[middle]-before[middle])
    return out,dict(direct_changed=int(np.any(out!=old,axis=-1).sum()))


def lower_band(before,old,weight,threshold,width=.2):
    """Extend the existing RGB correction below the gate by one harmonic field.

Legacy ON values remain exact. This is a spatial extension experiment, not
an analytic continuation of the C++ expression with its negative sl values.
"""
    m=np.minimum(before[...,0],before[...,2])
    unknown=(m<threshold)&(m>threshold*2**(-width))&(weight>0)
    out=old.copy();n=int(unknown.sum())
    if not n:return out,dict(direct_changed=0,relative_residual=0.)
    idx=np.full(unknown.shape,-1,np.int32);idx[unknown]=np.arange(n)
    delta=(old-before).astype(np.float64);rhs=np.zeros((n,3));degree=np.full(n,1e-4)
    rows=[];cols=[]
    for a,b in [(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])]:
        for left,right in ((a,b),(b,a)):
            ia,ib=idx[left],idx[right];use=ia>=0
            np.add.at(degree,ia[use],1.)
            boundary=use&(ib<0);np.add.at(rhs,ia[boundary],delta[right][boundary])
            both=use&(ib>=0);rows.append(ia[both]);cols.append(ib[both])
    rows=np.concatenate(rows);cols=np.concatenate(cols)
    matrix=coo_matrix((-np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr()+diags(degree)
    solution=np.zeros((n,3));residual=0.
    for c in range(3):
        x,status=cg(matrix,rhs[:,c],rtol=1e-7,atol=1e-10,maxiter=1500)
        if status:raise RuntimeError('Lower-band extension failed to converge')
        solution[:,c]=x
        residual=max(residual,float(np.linalg.norm(matrix@x-rhs[:,c])/max(np.linalg.norm(rhs[:,c]),1e-12)))
    out[unknown]=before[unknown]+solution.astype(np.float32)
    if not np.isfinite(out).all():raise ValueError('Nonfinite lower-band output')
    return out,dict(direct_changed=int(np.any(out!=old,axis=-1).sum()),relative_residual=residual)


def retain_green(before,current,old,weight):
    """Retain input G wherever legacy correction would reduce it; leave RB."""
    target=current.copy();target[...,1]=np.maximum(target[...,1],before[...,1])
    candidate=masked_recovery(before,target,weight)
    changed=(current[...,1]<before[...,1])&(weight>0)
    out=old.copy();out[changed]=candidate[changed]
    return out,dict(direct_changed=int(np.any(out!=old,axis=-1).sum()))
