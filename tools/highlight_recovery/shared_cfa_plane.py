"""Independent per-channel affine fields learned only from marked CFA samples."""
import numpy as np
VERSION='0.1.1'
def fit(mosaic,cfa,training):
 mosaic=np.asarray(mosaic); cfa=np.asarray(cfa); training=np.asarray(training)
 if mosaic.ndim!=2 or cfa.shape!=mosaic.shape or training.shape!=mosaic.shape or training.dtype.kind!='b' or cfa.dtype.kind not in 'iu' or np.any((cfa<0)|(cfa>2)) or not np.isfinite(mosaic[training]).all():
  raise ValueError('invalid mosaic, CFA or training mask')
 h,w=mosaic.shape; yy,xx=np.indices((h,w)); u=(xx-(w-1)/2)/max(w-1,1); v=(yy-(h-1)/2)/max(h-1,1)
 features=np.stack([np.ones_like(u),u,v],axis=-1); coeff=np.full((3,3),np.nan); ranks=[]; singular=[]
 for channel in range(3):
  mask=training&(cfa==channel); design=features[mask]; values=mosaic[mask]
  solution,_,rank,sv=np.linalg.lstsq(design,values,rcond=None); ranks.append(int(rank)); singular.append(sv.tolist())
  if rank==3: coeff[channel]=solution
 return features@coeff.T, {'coefficients':coeff,'rank':ranks,'singular_values':singular}
