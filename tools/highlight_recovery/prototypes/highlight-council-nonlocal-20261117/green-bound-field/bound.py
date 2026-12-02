import numpy as np

def bound(source,refined,before,active):
 s=np.asarray(source); r=np.asarray(refined); b=np.asarray(before); active=np.asarray(active,dtype=bool)
 if s.shape!=r.shape or s.shape!=b.shape or s.ndim!=3 or s.shape[-1]!=3 or active.shape!=s.shape[:2]: raise ValueError('shape')
 if not np.isfinite(s[active]).all() or not np.isfinite(r[active]).all() or not np.isfinite(b[active]).all(): raise ValueError('nonfinite active values')
 if np.any(s[...,1][active]<b[...,1][active]): raise ValueError('source violates G bound')
 out=r.copy(); select=active&(r[...,1]<b[...,1]); safe=np.zeros_like(select)
 if select.any():
  # Compute in float64, then round alpha toward zero before using source dtype.
  alpha=(s[...,1][select].astype('float64')-b[...,1][select])/(s[...,1][select].astype('float64')-r[...,1][select]); alpha=np.nextafter(alpha,np.zeros_like(alpha));
  out[select]=(s[select].astype('float64')+alpha[:,None]*(r[select].astype('float64')-s[select])).astype(s.dtype)
  safe=select & (out[...,1]<b[...,1]); out[safe]=s[safe]
 return out,{'limited':int(select.sum()),'rounding_fallback':int(safe.sum())}
