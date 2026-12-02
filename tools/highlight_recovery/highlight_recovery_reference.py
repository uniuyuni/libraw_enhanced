"""Experimental, scene-linear highlight reconstruction. Not in the app pipeline.

The caller supplies *sensor-derived*, per-channel demosaic influence (0..1),
not a mask inferred from magenta or from post-WB brightness. A joint spatial
solve estimates log R/G and log B/G, using every surviving channel pair as a
constraint. Coarse-to-fine propagation has no fixed-radius fallback to white.
Only affected channels can be raised; rendering and desaturation are separate.

This is a NumPy/OpenCV reference for evaluating the model before a native port.
All-channel clipping remains underdetermined: its luminance is a conservative
smooth extension satisfying the observed lower bounds, not recovered texture.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from dataclasses import dataclass

REFERENCE_VERSION = "0.4.0"


@dataclass
class _EdgeLevel:
    shape: tuple
    wx: np.ndarray
    wy: np.ndarray


@dataclass
class _GuideLevels:
    levels: list


def _resize(a, shape):
    h, w = shape
    if a.ndim==3 and a.shape[-1]>4:
        return np.concatenate([cv2.resize(a[...,i:i+3],(w,h),interpolation=cv2.INTER_AREA)
                               for i in range(0,a.shape[-1],3)],axis=-1)
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)


def _pyramid(a, min_size=1):
    if isinstance(a,_GuideLevels):
        return a.levels
    levels = [np.asarray(a, np.float32)]
    while max(levels[-1].shape[:2]) > min_size:
        h, w = levels[-1].shape[:2]
        levels.append(_resize(levels[-1], (max(1, (h + 1) // 2), max(1, (w + 1) // 2))))
    return levels


def _edges(guide):
    """Positive symmetric conductance: preserve material/brightness edges."""
    if isinstance(guide,_EdgeLevel):
        return guide.wx,guide.wy
    if guide.ndim == 3 and guide.shape[-1] == 15:
        # Weighted colour-ratio observations, not the colour of clipped RGB.
        # A clipped channel must not create a false material boundary that
        # traps a magenta cast or directs filling toward a different object.
        ratios=guide[...,:3]/np.maximum(guide[...,3:6],1e-8)
        weights=guide[...,3:6]
        intensity=guide[...,6:9]/np.maximum(guide[...,9:12],1e-8)
        live=guide[...,9:12]
        def distance(axis):
            a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
            a,b=tuple(a),tuple(b)
            joint=weights[a]*weights[b]
            colour=((ratios[a]-ratios[b])**2*joint).sum(-1)/np.maximum(joint.sum(-1),1e-8)
            measured=live[a]*live[b]
            edge=((intensity[a]-intensity[b])**2*measured).sum(-1)/np.maximum(measured.sum(-1),1e-8)
            # With disjoint surviving channels there is no common ratio or
            # intensity to compare. Retain the bounded RGB silhouette as a
            # weak geometric cue rather than joining two different objects.
            fallback=((guide[a][...,12:15]-guide[b][...,12:15])**2).mean(-1)
            missing=(joint.sum(-1)==0)&(measured.sum(-1)==0)
            return np.where(missing,fallback,colour+.25*edge)
        dx,dy=distance(1),distance(0)
        return 1e-5+np.exp(-dx/.15**2),1e-5+np.exp(-dy/.15**2)
    dx = np.diff(guide, axis=1) ** 2
    dy = np.diff(guide, axis=0) ** 2
    if guide.ndim == 3:
        dx = dx.mean(-1)
        dy = dy.mean(-1)
    # A floor keeps the system connected even at a strong or clipped edge.
    return (1e-5 + np.exp(-dx / 0.15 ** 2),
            1e-5 + np.exp(-dy / 0.15 ** 2))


def _make_guide(logs,reliability):
    """Store full-resolution edges, not a 15-channel full-frame guide.

    Coarse levels retain averaged ratio numerators/weights, measured intensity
    numerators/weights, and the RGB silhouette. Full-resolution conductance is
    computed in strips with a one-row halo, so the result has no tile seam.
    """
    def pack(live_logs,live):
        pairs=np.stack((live[...,0]*live[...,1],live[...,2]*live[...,1],live[...,0]*live[...,2]),-1)
        ratios=np.stack((live_logs[...,0]-live_logs[...,1],live_logs[...,2]-live_logs[...,1],live_logs[...,0]-live_logs[...,2]),-1)
        bounds=live_logs-live_logs.mean(-1,keepdims=True)
        bounds/=np.maximum(np.linalg.norm(bounds,axis=-1,keepdims=True),.08)
        return np.concatenate((pairs*ratios,pairs,live*live_logs,live,bounds),-1)
    h,w=logs.shape[:2]
    wx=np.empty((h,max(w-1,0)),np.float32)
    wy=np.empty((max(h-1,0),w),np.float32)
    for y in range(0,h,32):
        end=min(h,y+32);stop=min(h,end+1)
        xedge,yedge=_edges(pack(logs[y:stop],reliability[y:stop]))
        wx[y:end]=xedge[:end-y]
        last=min(end,h-1)
        wy[y:last]=yedge[:last-y]
    full=_EdgeLevel((h,w),wx,wy)
    if max(h,w)==1:return _GuideLevels([full])
    shape=(max(1,(h+1)//2),max(1,(w+1)//2))
    coarse=np.empty((*shape,15),np.float32)
    for c,(u,v) in enumerate(((0,1),(2,1),(0,2))):
        weight=reliability[...,u]*reliability[...,v]
        coarse[...,c]=_resize(weight*(logs[...,u]-logs[...,v]),shape)
        coarse[...,c+3]=_resize(weight,shape)
        del weight
    for c in range(3):
        coarse[...,c+6]=_resize(reliability[...,c]*logs[...,c],shape)
        coarse[...,c+9]=_resize(reliability[...,c],shape)
    bounds=logs-logs.mean(-1,keepdims=True)
    bounds/=np.maximum(np.linalg.norm(bounds,axis=-1,keepdims=True),.08)
    coarse[...,12:15]=_resize(bounds,shape)
    return _GuideLevels([full]+_pyramid(coarse))


def _neighbor_sum(a, wx, wy):
    out = np.zeros_like(a)
    out[:, :-1] += wx * a[:, 1:]
    out[:, 1:] += wx * a[:, :-1]
    out[:-1] += wy * a[1:]
    out[1:] += wy * a[:-1]
    return out


def _joint_chroma(log_rgb, reliability, guide, iterations, diagnostics, skip_fine=0):
    """Solve consistent log-chroma with R/G, B/G and R/B observations.

    Unlike independently filling three pair ratios, two unknowns enforce the
    identity log(R/G)-log(B/G)=log(R/B) at every pixel. A live pair inside a
    one-channel-clipped region continues to constrain the solution there.
    """
    r, g, b = np.moveaxis(log_rgb, -1, 0)
    rr, rg, rb = np.moveaxis(reliability, -1, 0)
    weights = np.stack((rr * rg, rb * rg, rr * rb), -1)
    observed = np.stack((r - g, b - g, r - b), -1)
    nums = _pyramid(weights * observed)
    dens = _pyramid(weights)
    guides = _pyramid(guide)
    start=min(skip_fine,len(guides)-1)
    nums,dens,guides=nums[start:],dens[start:],guides[start:]
    del weights,observed
    x = y = None
    lam = 32.0
    for num, den, gd in zip(reversed(nums), reversed(dens), reversed(guides)):
        shape = gd.shape[:2]
        if x is None:
            x = np.zeros(shape, np.float32)
            y = np.zeros(shape, np.float32)
        else:
            x = cv2.resize(x, shape[::-1], interpolation=cv2.INTER_LINEAR)
            y = cv2.resize(y, shape[::-1], interpolation=cv2.INTER_LINEAR)
        wx, wy = _edges(gd)
        degree = _neighbor_sum(np.ones(shape, np.float32), wx, wy)
        a = degree + lam * (den[..., 0] + den[..., 2]) + 1e-8
        c = degree + lam * (den[..., 1] + den[..., 2]) + 1e-8
        off = -lam * den[..., 2]
        det = np.maximum(a * c - off * off, 1e-8)
        bx = lam * (num[..., 0] + num[..., 2])
        by = lam * (num[..., 1] - num[..., 2])
        for _ in range(iterations):
            sx = _neighbor_sum(x, wx, wy) + bx
            sy = _neighbor_sum(y, wx, wy) + by
            nx = (c * sx - off * sy) / det
            ny = (a * sy - off * sx) / det
            # Damped block-Jacobi is deterministic, independent of scan order.
            x = 0.25 * x + 0.75 * nx
            y = 0.25 * y + 0.75 * ny
        if 64 < max(shape) <= 512:
            # Relaxation alone can retain a coarse-level colour mixture far
            # from the seeds. Solve the actual coupled system at these levels
            # instead of accepting a visually plausible but incorrect fill.
            n = x.size
            def matvec(v):
                vx, vy = v[:n].reshape(shape), v[n:].reshape(shape)
                ax = a * vx + off * vy - _neighbor_sum(vx, wx, wy)
                ay = c * vy + off * vx - _neighbor_sum(vy, wx, wy)
                return np.concatenate((ax.ravel(), ay.ravel()))
            def precondition(v):
                vx, vy = v[:n].reshape(shape), v[n:].reshape(shape)
                return np.concatenate((((c * vx - off * vy) / det).ravel(),
                                       ((a * vy - off * vx) / det).ravel()))
            operator = LinearOperator((2*n, 2*n), matvec=matvec, dtype=np.float32)
            pre = LinearOperator(operator.shape, matvec=precondition, dtype=np.float32)
            rhs = np.concatenate((bx.ravel(), by.ravel()))
            start = np.concatenate((x.ravel(), y.ravel()))
            result, status = cg(operator, rhs, x0=start, M=pre, rtol=1e-7, atol=1e-8, maxiter=1024)
            residual = float(np.linalg.norm(operator @ result-rhs) / max(float(np.linalg.norm(rhs)),1e-8))
            diagnostics.append(dict(shape=list(shape), status=int(status), relative_residual=residual))
            if status < 0 or not np.isfinite(result).all() or residual > 1e-4:
                raise RuntimeError(f"Chroma solver failed at {shape}: status {status}, residual {residual}")
            x, y = result[:n].reshape(shape), result[n:].reshape(shape)
    z = (x + y) / 3.0
    return np.stack((x - z, -z, y - z), -1)


def _scalar_extension(observed, weight, guide, iterations):
    nums, dens, guides = _pyramid(observed * weight), _pyramid(weight), _pyramid(guide)
    value = None
    for num, den, gd in zip(reversed(nums), reversed(dens), reversed(guides)):
        shape = gd.shape[:2]
        if value is None:
            value = np.full(shape, float(num.sum() / max(float(den.sum()), 1e-8)), np.float32)
        else:
            value = cv2.resize(value, shape[::-1], interpolation=cv2.INTER_LINEAR)
        wx, wy = _edges(gd)
        degree = _neighbor_sum(np.ones(shape, np.float32), wx, wy)
        div = np.maximum(degree + 32.0 * den, 1e-8)
        for _ in range(iterations):
            nv = (_neighbor_sum(value, wx, wy) + 32.0 * num) / div
            value = 0.25 * value + 0.75 * nv
    return value


def _local_colour_planes(rgb, reliability):
    """Infer a missing channel from a locally observed two-colour subspace.

    Diffuse colour plus a changing specular component spans a plane through
    the origin in linear RGB. Fit that plane to real, un-clipped neighbours;
    reject a rank-deficient fit (constant colour), poor residual, or inadequate
    support. With two surviving channels this supplies an additional colour
    observation without assuming that the highlight is white. It is *not*
    treated as measured intensity when restoring texture.
    """
    support = reliability.prod(-1)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 8.0, borderType=cv2.BORDER_REFLECT)
    mass = blur(support)
    den = np.maximum(mass, 1e-8)
    observations = rgb.copy()
    confidence = reliability.copy()
    for c in range(3):
        u, v = [i for i in range(3) if i != c]
        x, y, z = rgb[..., u], rgb[..., v], rgb[..., c]
        xx, xy, yy = blur(support*x*x)/den, blur(support*x*y)/den, blur(support*y*y)/den
        xz, yz, zz = blur(support*x*z)/den, blur(support*y*z)/den, blur(support*z*z)/den
        determinant = np.maximum(xx*yy-xy*xy, 0)
        rank = determinant / np.maximum((xx+yy)**2, 1e-12)
        # A small ridge stabilises coefficients while preserving a clear
        # rank-two fit. It must not turn a rank-one fit into fake evidence.
        ridge = 1e-6 * np.maximum(xx+yy, 1e-8)
        a, b = xx+ridge, yy+ridge
        div = np.maximum(a*b-xy*xy, 1e-12)
        p, q = (b*xz-xy*yz)/div, (a*yz-xy*xz)/div
        residual = np.maximum(zz-2*p*xz-2*q*yz+p*p*xx+2*p*q*xy+q*q*yy, 0)
        error = np.sqrt(residual / np.maximum(zz, 1e-8))
        rank_weight = np.clip((rank-1e-5)/5e-4, 0, 1)
        fit_weight = np.clip((.025-error)/.015, 0, 1)
        w = (rank_weight*fit_weight*np.clip(mass/.1,0,1)
             * reliability[...,u]*reliability[...,v]*(1.-reliability[...,c]))
        predicted = p*x+q*y
        w *= (predicted > z) & (np.abs(p)+np.abs(q) < 12.)
        observations[...,c] = np.where(w>0, np.maximum(z,predicted), z)
        confidence[...,c] = np.maximum(reliability[...,c], .8*w)
    return observations, confidence


def _local_illumination_models(rgb,reliability,observations,confidence,diagnostics=None,
                        guide=None,iterations=48,solver_stats=None):
    """Use measured affine trajectories or a supported white-illumination plane.

    A constant base plus varying illumination is affine in RGB, so a fixed
    R/G or B/G ratio is wrong even when the light itself has a fixed colour.
    Fit the *joint* RGB covariance to reject mixed materials and rank-two
    colour distributions. Pool weighted first/second moments, not resized RGB:
    averaging RGB before squaring would manufacture a low residual.
    """
    h,w=rgb.shape[:2]
    support=reliability.prod(-1)
    linear_offsets=None
    one_live=(reliability>0).sum(-1)==1
    for scale in (4,16,64):
        shape=(max(1,(h+scale-1)//scale),max(1,(w+scale-1)//scale))
        blur=lambda a:cv2.GaussianBlur(_resize(a,shape),(0,0),8.,borderType=cv2.BORDER_REFLECT)
        mass=blur(support);den=np.maximum(mass,1e-8)
        means=[blur(support*rgb[...,c])/den for c in range(3)]
        covariance={}
        for u in range(3):
            for v in range(u,3):
                covariance[u,v]=blur(support*rgb[...,u]*rgb[...,v])/den-means[u]*means[v]
        if scale>=16 and guide is not None:
            # A rank-two colour plane can contain a changing diffuse base plus
            # white illumination even when it is not an affine line. Verify
            # both the plane and the direction of observed RGB variation.
            moment=np.empty((*mass.shape,3,3),np.float32)
            centred=np.empty_like(moment)
            for u in range(3):
                for v in range(3):
                    centred[...,u,v]=covariance[min(u,v),max(u,v)]
                    moment[...,u,v]=centred[...,u,v]+means[u]*means[v]
            eigen,axes=np.linalg.eigh(moment)
            _,variation=np.linalg.eigh(centred)
            residual=np.maximum(eigen[...,0],0)/np.maximum(eigen.sum(-1),1e-8)
            rank=eigen[...,1]/np.maximum(eigen[...,2],1e-8)
            neutral_error=np.abs(axes[...,0].sum(-1))/np.sqrt(3.)
            white_variation=variation[...,-1].sum(-1)**2/3.
            plane_fit=(np.clip((1e-4-residual)/5e-5,0,1)*np.clip((rank-1e-4)/3e-4,0,1)
                       *np.clip((.03-neutral_error)/.02,0,1)*np.clip((white_variation-.97)/.015,0,1)
                       *np.clip((mass-.1)/.1,0,1))
            if float(plane_fit.max())>.5:
                # Two surviving channels identify the third uniquely in the
                # supported plane, including broad one-channel highlights
                # with no complete RGB samples in the small local window.
                for target in range(3):
                    u,v=[c for c in range(3) if c!=target]
                    normal=axes[...,target,0]
                    valid=plane_fit*(np.abs(normal)>.15)
                    safe=np.where(np.abs(normal)>.15,normal,1.)
                    support_full=cv2.resize(valid,(w,h),interpolation=cv2.INTER_LINEAR)
                    p=cv2.resize(-axes[...,u,0]/safe*valid,(w,h),interpolation=cv2.INTER_LINEAR)/np.maximum(support_full,1e-8)
                    q=cv2.resize(-axes[...,v,0]/safe*valid,(w,h),interpolation=cv2.INTER_LINEAR)/np.maximum(support_full,1e-8)
                    predicted=p*rgb[...,u]+q*rgb[...,v]
                    weight=.75*support_full*reliability[...,u]*reliability[...,v]
                    replace=(weight>confidence[...,target])&(predicted>=rgb[...,target])
                    observations[...,target]=np.where(replace,predicted,observations[...,target])
                    confidence[...,target]=np.where(replace,weight,confidence[...,target])
                    if diagnostics is not None:
                        count=int(np.count_nonzero(replace))
                        if count:diagnostics.append(dict(kind='white_plane',scale=scale,target=target,pixels=count))
            if float(plane_fit.max())>.5 and np.any(one_live):
                if linear_offsets is None:
                    linear_offsets=_joint_chroma(rgb,reliability,guide,iterations,
                                                 solver_stats if solver_stats is not None else [],skip_fine=2)
                model=cv2.resize(plane_fit,(w,h),interpolation=cv2.INTER_LINEAR)*one_live
                for live in range(3):
                    weight=.65*model*reliability[...,live]
                    if not np.any(weight):continue
                    offsets=[]
                    feasible=np.ones((h,w),bool)
                    minimum=np.zeros((h,w),np.float32)
                    maximum=np.ones((h,w),np.float32)
                    for target in range(3):
                        offset=cv2.resize(linear_offsets[...,target]-linear_offsets[...,live],(w,h),interpolation=cv2.INTER_LINEAR)
                        offsets.append(offset)
                        bound=rgb[...,target]-rgb[...,live]
                        ratio=bound/np.where(np.abs(offset)>1e-6,offset,1.)
                        minimum=np.maximum(minimum,np.where(offset>1e-6,ratio,0.))
                        maximum=np.minimum(maximum,np.where(offset < -1e-6,ratio,1.))
                        feasible&=(np.abs(offset)>1e-6)|(bound<=1e-5)
                    # With one live channel the diffuse amplitude is not
                    # identifiable. In a measured white-illumination plane,
                    # choose the least diffuse colour compatible with every
                    # sensor lower bound, rather than importing a strong tint
                    # from a distant, darker surface. Affine evidence can
                    # override this conservative solution when identifiable.
                    feasible&=minimum<=maximum+1e-5
                    weight*=feasible
                    for target in range(3):
                        if target==live:continue
                        replace=weight>confidence[...,target]
                        predicted=rgb[...,live]+np.clip(minimum,0,1)*offsets[target]
                        observations[...,target]=np.where(replace,np.maximum(rgb[...,target],predicted),observations[...,target])
                        confidence[...,target]=np.where(replace,weight,confidence[...,target])
                        if diagnostics is not None:
                            count=int(np.count_nonzero(replace))
                            if count:diagnostics.append(dict(kind='white_bound',scale=scale,live=live,target=target,pixels=count))
            del moment,centred,eigen,axes,variation
        for live in range(3):
            variance=np.maximum(covariance[live,live],1e-10)
            cov=[covariance[min(live,c),max(live,c)] for c in range(3)]
            unexplained=[np.maximum(covariance[c,c]-cov[c]*cov[c]/variance,0)
                         /np.maximum(covariance[c,c],1e-8) for c in range(3)]
            error=np.maximum.reduce(unexplained)
            # Demand a common RGB trajectory, not a fit of just one pair.
            fit=np.clip((.002-error)/.0015,0,1)
            dynamic=variance/np.maximum(means[live]**2,1e-8)
            fit*=np.clip((dynamic-1e-4)/.002,0,1)*np.clip((mass-.1)/.1,0,1)
            offsets=[means[c]-cov[c]/variance*means[live] for c in range(3)]
            base_ratio=np.sqrt(sum(b*b for b in offsets)/np.maximum(sum(m*m for m in means),1e-8))
            # A near-origin line is ordinary diffuse shading; keep the spatial
            # colour-gradient model rather than extrapolating an affine offset
            # from a tiny local curvature of that gradient.
            fit*=np.clip((base_ratio-.05)/.05,0,1)
            def predict(target):
                slope=cov[target]/variance
                offset=means[target]-slope*means[live]
                valid_fit=fit*((slope>0)&(slope<12))
                support_full=cv2.resize(valid_fit,(w,h),interpolation=cv2.INTER_LINEAR)
                a=cv2.resize(slope*valid_fit,(w,h),interpolation=cv2.INTER_LINEAR)/np.maximum(support_full,1e-8)
                b=cv2.resize(offset*valid_fit,(w,h),interpolation=cv2.INTER_LINEAR)/np.maximum(support_full,1e-8)
                return a*rgb[...,live]+b,support_full
            consistency=np.ones((h,w),np.float32)
            for check in range(3):
                if check==live:continue
                predicted,_=predict(check)
                residual=np.abs(predicted-rgb[...,check])/np.maximum(rgb[...,check],1e-6)
                agrees=np.clip((.015-residual)/.01,0,1)
                consistency=np.minimum(consistency,np.where(reliability[...,check]>0,agrees,1.))
            for target in range(3):
                if target==live:continue
                predicted,support_full=predict(target)
                weight_target=.8*support_full*reliability[...,live]*consistency
                # A weak extrapolation repeated over a broad highlight can
                # outweigh its reliable boundary. Admit only well-supported
                # trajectories; smoothly fade the accepted model strength.
                weight_target*=np.clip((weight_target-.4)/.2,0,1)
                replace=(weight_target>confidence[...,target])&(predicted>rgb[...,target])
                if diagnostics is not None:
                    count=int(np.count_nonzero(replace))
                    if count:diagnostics.append(dict(scale=scale,live=live,target=target,pixels=count))
                observations[...,target]=np.where(replace,predicted,observations[...,target])
                confidence[...,target]=np.where(replace,weight_target,confidence[...,target])
    return observations,confidence


def reconstruct(rgb, influence, *, ceiling=(1.0, 1.0, 1.0), iterations=48, local_model=True, diagnostics=None):
    """Return reconstructed camera RGB, preserving unaffected channels exactly.

    rgb: linear, white-balanced camera RGB, with HDR values allowed.
    influence: (H,W,3), fraction of clipped CFA samples affecting each channel.
    ceiling: nominal white-balanced sensor ceiling for low-signal reliability.
    There is deliberately no nclip>=1/2/3 branch in the reconstruction formula.
    """
    src = np.asarray(rgb, np.float32)
    k = np.asarray(influence, np.float32)
    cap = np.asarray(ceiling, np.float32)
    if src.ndim != 3 or src.shape[-1] != 3 or k.shape != src.shape or min(src.shape[:2]) < 1:
        raise ValueError("rgb and influence must have matching, nonempty (H,W,3) shapes")
    if not np.isfinite(src).all() or not np.isfinite(k).all():
        raise ValueError("rgb and influence must be finite")
    if cap.shape != (3,) or not np.isfinite(cap).all() or np.any(cap <= 0):
        raise ValueError("ceiling must contain three positive finite values")
    if np.any(k < 0) or np.any(k > 1) or iterations < 1:
        raise ValueError("influence must be in [0,1] and iterations must be positive")
    stats = []
    if diagnostics is not None:
        diagnostics["linear_solves"] = stats
    if not np.any(k):
        return src.copy()
    positive = np.maximum(src, 1e-6)
    logs = np.log(positive)
    # A tiny/negative signal cannot supply a meaningful log colour ratio.
    snr = np.clip(positive / (cap * 0.01), 0, 1)
    # Any clipped CFA contribution biases the interpolated channel downward.
    # Its fractional footprint is not a probability that the RGB ratio is
    # correct. Keep such values as lower bounds, never as colour/texture seeds.
    reliability = (k == 0).astype(np.float32) * snr
    del snr
    guide=_make_guide(logs,reliability)
    if local_model:
        observations, confidence = _local_colour_planes(positive, reliability)
        affine_stats=[] if diagnostics is not None else None
        if diagnostics is not None:diagnostics['illumination_models']=affine_stats
        observations, confidence = _local_illumination_models(positive,reliability,observations,confidence,affine_stats,
                                                       guide,iterations,stats)
        chroma = _joint_chroma(np.log(np.maximum(observations,1e-6)), confidence, guide, iterations, stats)
        del observations,confidence
    else:
        chroma = _joint_chroma(logs, reliability, guide, iterations, stats)
    del positive
    total = reliability.sum(-1)
    exposure = ((logs - chroma) * reliability).sum(-1) / np.maximum(total, 1e-8)
    filled = _scalar_extension(exposure, np.minimum(total, 1.0), guide, iterations)
    # Do not smooth or copy texture where any channel still measures it.
    # Partial interpolation damage is not complete loss of all measurements.
    # Extend luminance only when every contributing channel is fully clipped;
    # otherwise retain the spatial variation present in the measured bounds.
    lower_bound=(logs-chroma).max(-1)
    exposure = np.where(np.all(k >= 1.,axis=-1), np.maximum(filled,lower_bound), lower_bound)
    est = np.exp(np.minimum(chroma + exposure[..., None], 80.0))
    return np.where(k > 0, np.maximum(src, est), src).astype(np.float32)


def cfa_influence(clipped, cfa, radius=2):
    """Map CFA clipping into per-channel demosaic influence without nclip gates."""
    m, colors = np.asarray(clipped, bool), np.asarray(cfa)
    if m.ndim != 2 or colors.shape != m.shape or np.any((colors < 0) | (colors > 2)):
        raise ValueError("clipped and cfa must match and CFA colours must be 0, 1 or 2")
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.float32)
    out = []
    for c in range(3):
        samples = (colors == c).astype(np.float32)
        den = cv2.filter2D(samples, -1, kernel, borderType=cv2.BORDER_REFLECT)
        num = cv2.filter2D(samples * m, -1, kernel, borderType=cv2.BORDER_REFLECT)
        out.append(num / np.maximum(den, 1.0))
    return np.stack(out, -1)
