"""ROI-only highlight experiment: one quadratic chromaticity field.

Camera RGB is WB-applied and linear. RAW observations remain pre-demosaic.
This is an independent prototype, not part of the application's RAW pipeline.
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg, LinearOperator

TRIAL_VERSION = '0.1.2'
# Orthonormal coordinates of log RGB with its achromatic component removed.
BASIS = np.array([[2/np.sqrt(6), 0], [-1/np.sqrt(6), 1/np.sqrt(2)],
                  [-1/np.sqrt(6), -1/np.sqrt(2)]], np.float64)


def single_clip_confidence(cfa, clipped, support, guide, weight):
    """Each missing colour can constrain the ratio of the other two only."""
    density=[]
    blur=lambda a: cv2.GaussianBlur(a, (0,0), 3., borderType=cv2.BORDER_REFLECT)
    for c in range(3):
        sites=(cfa==c).astype(np.float32)
        density.append(blur(sites*clipped)/np.maximum(blur(sites),1e-8))
    confidence=np.zeros_like(guide)
    for c in range(3):
        a,b=[k for k in range(3) if k!=c]
        confidence[...,c]=density[c]*(1-density[a])*(1-density[b])*weight
        confidence[...,c]*=np.minimum(support[...,a],support[...,b])
        confidence[...,c]*=(np.minimum(guide[...,a],guide[...,b])>.002)
    return confidence


def continuous_colour(baseline, weight, guide, confidence, transform, *,
                      radius=24., observation_strength=1., tolerance=1e-6,
                      fixed_mask=None, prior_weakening=.85):
    """Jointly fit two log-colour coordinates, preserving baseline linear Y.

Energy: baseline prior + edge-weighted spatial differences + soft surviving
pair log-ratios. Zero-weight sites are Dirichlet boundaries in the solve;
there is no mask blend after solving. All three single-channel cases use
the same energy. Two/three-channel clipping supplies no pair observation.
    Setting prior_weakening=0 keeps the baseline prior independent of RAW pair
    support. If observation_strength is also zero, guide/confidence may be None.
"""
    baseline=np.asarray(baseline,np.float32)
    if not 0<=prior_weakening<1:
        raise ValueError('Prior weakening must be in [0, 1)')
    weight=np.asarray(weight,np.float64)
    coeff=np.array([.2126,.7152,.0722])@transform
    luminance=baseline@coeff
    valid=(baseline.min(-1)>1e-6)&(luminance>1e-6)
    fixed=np.zeros(weight.shape,bool) if fixed_mask is None else np.asarray(fixed_mask,bool)
    if fixed.shape!=weight.shape:raise ValueError('Fixed mask must match the image')
    active=(weight>0)&valid&~fixed
    out=baseline.copy()
    n=int(active.sum())
    if n==0:
        return out, dict(active=0,iterations=0,relative_residual=0.,converged=True,
                         max_y_error=0.,fixed_pixels=int(fixed.sum()),changed_fixed=0,
                         changed_outside=0)
    z=np.log(np.maximum(baseline,1e-6)).astype(np.float64)@BASIS
    # Intensity edges reduce exchange between different surfaces. No hue-class
    # selector is involved; being magenta alone never selects a correction.
    intensity=cv2.GaussianBlur(np.log(np.maximum(luminance,1e-6)),(0,0),2.)
    horizontal=radius**2*np.exp(-np.square(np.diff(intensity,axis=1)/.12))
    vertical=radius**2*np.exp(-np.square(np.diff(intensity,axis=0)/.12))
    horizontal*=valid[:,:-1]&valid[:,1:]
    vertical*=valid[:-1]&valid[1:]
    degree=np.zeros(weight.shape,np.float64)
    lap=np.zeros_like(z)
    rows=[];cols=[];values=[]
    index=np.full(weight.shape,-1,np.int32);index[active]=np.arange(n)
    for a,b,edge in [(np.s_[:,:-1],np.s_[:,1:],horizontal),
                     (np.s_[:-1,:],np.s_[1:,:],vertical)]:
        degree[a]+=edge;degree[b]+=edge
        difference=edge[...,None]*(z[a]-z[b])
        lap[a]+=difference;lap[b]-=difference
        ia,ib=index[a],index[b];both=(ia>=0)&(ib>=0)
        for k in range(2):
            ra,rb=2*ia[both]+k,2*ib[both]+k
            rows.extend((ra,rb));cols.extend((rb,ra))
            values.extend((-edge[both],-edge[both]))
    # With both terms disabled the solve needs no interpolated RAW colour.
    conf=np.asarray(confidence,np.float64)[active] if prior_weakening or observation_strength else None
    weakening=prior_weakening*np.minimum(conf.sum(-1),1) if prior_weakening else 0.
    prior=(1-weakening)/np.maximum(weight[active],.01)**2
    diagonal=np.repeat((degree[active]+prior)[:,None],2,axis=1)
    off_diagonal=np.zeros(n,np.float64)
    rhs=-lap[active]
    if observation_strength:
        log_guide=np.log(np.maximum(np.asarray(guide)[active],1e-6))
        for c in range(3):
            a,b=[k for k in range(3) if k!=c]
            direction=BASIS[a]-BASIS[b]
            mass=observation_strength*conf[:,c]
            observed=log_guide[:,a]-log_guide[:,b]
            residual=observed-z[active]@direction
            rhs+=mass[:,None]*residual[:,None]*direction
            diagonal+=mass[:,None]*direction**2
            off_diagonal+=mass*direction[0]*direction[1]
    ids=np.arange(n)*2
    rows.extend((ids,ids+1));cols.extend((ids+1,ids))
    values.extend((off_diagonal,off_diagonal))
    matrix=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(2*n,2*n)).tocsr()
    matrix+=diags(diagonal.ravel())
    rhs=rhs.ravel()
    iterations=[0]
    def count(_): iterations[0]+=1
    preconditioner=LinearOperator(matrix.shape,matvec=lambda v:v/diagonal.ravel(),dtype=np.float64)
    delta,status=cg(matrix,rhs,M=preconditioner,rtol=tolerance,atol=1e-10,maxiter=1200,callback=count)
    residual=float(np.linalg.norm(matrix@delta-rhs)/max(np.linalg.norm(rhs),1e-12))
    if status!=0 or not np.isfinite(delta).all():
        raise RuntimeError(f'Colour field failed to converge: {status}, residual={residual}')
    colour=np.exp(np.clip((z[active]+delta.reshape(-1,2))@BASIS.T,-30,30))
    after_y=colour@coeff
    usable=after_y>1e-6
    pixels=out[active]
    pixels[usable]=colour[usable]*(luminance[active][usable]/after_y[usable])[:,None]
    out[active]=pixels
    if not np.isfinite(out).all():raise ValueError('Nonfinite colour field')
    return out,dict(active=n,iterations=iterations[0],relative_residual=residual,converged=True,
                    max_y_error=float(np.max(abs((out-baseline)@coeff))),
                    fixed_pixels=int(fixed.sum()),
                    changed_fixed=int(np.count_nonzero(out[fixed]!=baseline[fixed])),
                    changed_outside=int(np.count_nonzero(out[weight==0]!=baseline[weight==0])))
