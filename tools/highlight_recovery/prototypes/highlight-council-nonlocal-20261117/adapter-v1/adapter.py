"""Experimental RAW patch recovery. Returns estimates and evidence, never truth."""
import numpy as np

def recover(mosaic, cfa, valid, white, *, tile_size, phase, max_holdout_rmse=None, max_candidate_span=None, apply_provisional=False):
    a=np.asarray(mosaic); c=np.asarray(cfa); v=np.asarray(valid,dtype=bool)
    if a.ndim!=2 or c.shape!=a.shape or v.shape!=a.shape or not np.issubdtype(a.dtype,np.floating): raise ValueError('incompatible arrays')
    if not np.isfinite(white) or white<=0 or tile_size<1 or phase<1 or tile_size%phase: raise ValueError('invalid geometry or white')
    for val in (max_holdout_rmse,max_candidate_span):
        if val is not None and (not np.isfinite(val) or val<0): raise ValueError('invalid evidence limit')
    out=a.copy(); records=[]; h,w=a.shape; n=tile_size
    coords=[(y,x) for y in range(0,h-n+1,n) for x in range(0,w-n+1,n)]
    donors=[(y,x) for y,x in coords if np.all(v[y:y+n,x:x+n]) and np.all(np.isfinite(a[y:y+n,x:x+n])) and np.all(a[y:y+n,x:x+n]>0) and np.all(a[y:y+n,x:x+n]<white)]
    yy,xx=np.indices((n,n)); hold=(yy+2*xx)%4==0
    for y,x in coords:
        sl=np.s_[y:y+n,x:x+n]; t=a[sl]; colors=c[sl]; good=v[sl] & np.isfinite(t) & (t>0) & (t<white); missing=(~v[sl]) & np.isfinite(t) & (t>=white)
        if not missing.any(): continue
        fit=good & ~hold; test=good & hold
        record={'target':(y,x),'state':'unknown','reason':None,'candidate_span':None,'holdout_rmse':None,'noise_calibration':'unknown'}
        candidates=[(dy,dx) for dy,dx in donors if (abs(dy-y)>=2*n or abs(dx-x)>=2*n) and np.array_equal(c[dy:dy+n,dx:dx+n],colors)]
        if len(candidates)<3 or not test.any() or any(np.count_nonzero(fit & (colors==color))<2 for color in np.unique(colors)):
            record['reason']='insufficient support'; records.append(record); continue
        patches=np.array([a[dy:dy+n,dx:dx+n] for dy,dx in candidates],dtype=np.float64); matrix=patches[:,fit]; b=t[fit]
        ls=(matrix@b)/(matrix*matrix).sum(1); lower=(white/patches[:,missing]).max(1); scales=np.maximum(ls,lower)
        mse=((matrix*scales[:,None]-b)**2).mean(1); idx=np.argsort(mse,kind='stable')[:3]; predictions=patches[idx]*scales[idx,None,None]
        span=float(np.max(np.ptp(predictions[:,missing],axis=0))); err=float(np.sqrt(np.mean((predictions[0][test]-t[test])**2)))
        record.update(candidate_span=span,holdout_rmse=err,donors=[candidates[i] for i in idx],fit_mse=float(mse[idx[0]]))
        if max_candidate_span is not None and span>max_candidate_span: record['reason']='candidate span exceeds supplied limit'
        elif max_holdout_rmse is not None and err>max_holdout_rmse: record['reason']='held-out residual exceeds supplied limit'
        else:
            # With no calibrated limits this is a provisional estimate, not a confidence claim.
            record.update(state='provisional',reason='uncalibrated evidence' if max_candidate_span is None or max_holdout_rmse is None else 'within supplied limits')
            if apply_provisional:
                sub=out[sl]; sub[missing]=predictions[0][missing]
        records.append(record)
    return out,records
