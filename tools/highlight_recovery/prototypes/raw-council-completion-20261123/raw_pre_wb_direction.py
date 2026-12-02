import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');sys.path.insert(0,str(O))
from appearance_core_majority import RAW,native,propagate,masked_recovery,retain_green,score,render
from appearance_local_curvature import scene

def filt(a,mask,sigma):
 den=gaussian_filter(mask.astype(float),sigma,truncate=2);num=gaussian_filter(np.where(mask,a,0.),sigma,truncate=2);return np.divide(num,den,out=np.zeros_like(num),where=den>1e-8),den>1e-8

def attempt(d,current):
 prior,info=render(d,current);active=np.any(prior!=current,axis=-1);g=d['valid']&(d['cfa']==1)&(d['mosaic']>0);raw=d['mosaic'].astype(float);l=np.log(np.maximum(raw,1e-30));baseline,s=filt(l,g,3);detail=np.where(g& s,l-baseline,0.);field,support=filt(detail,g& s,1.5);out=prior.copy();use=active&support&(prior>=0).all(-1);out[use]=prior[use]*np.exp(field[use,None]);bad=use&(~np.isfinite(out).all(-1)|(out<0).any(-1));out[bad]=current[bad];fix=use&(out[...,1]<d['before'][...,1]);out[fix,1]=d['before'][...,1][fix];assert np.array_equal(out[~active],current[~active]) and np.array_equal(out[d['core']],current[d['core']]) and np.array_equal(out[d['weight']==0],current[d['weight']==0]);return out,{'active':int(active.sum()),'green_support':int(use.sum()),'floor':int(fix.sum()),'fallback':int(bad.sum()),'raw_detail_p99':float(np.quantile(abs(detail[g]),.99)) if g.any() else None}

cases={}
for wb_control in (False,True):
 for kind in ('warm','reflection'):
  for sensor in ('bayer','xtrans'):
   for phase in (0,1):
    d,current,truth,mask,line=scene(sensor,phase,kind);coef=d['y_coeff'];wb=np.array([1.8,1.,1.65],np.float32) if wb_control else np.ones(3,np.float32)
    if wb_control:
     truth=truth*wb;path=RAW['_DSF4124' if sensor=='xtrans' else 'IMGP1858'];pad=((12+phase,12),(12+phase,12));before=native.demosaic(np.pad(d['mosaic'],pad,mode='reflect'),path,np.r_[wb,wb[1]],1.)[12+phase:-12,12+phase:-12];d={**d,'wb':wb,'before':before}
    before=d['before'];stage=native.recover(before,.5,white_average=True);masked=masked_recovery(before,stage,d['weight']);base,_=retain_green(before,stage,masked,d['weight']);d={**d,'base':base};current,_,_=propagate(d['mosaic'],d['cfa'],d['valid'],d['wb'],before,base,d['weight'],d['core'],y_coeff=coef);prior,_=render(d,current);out,meta=attempt(d,current);cases[f'{kind}_{sensor}_{phase}_'+('wb' if wb_control else 'unit')]={'stats':meta,'scores':{k:score(v,truth,mask,line,coef) for k,v in [('fusion',current),('prior',prior),('raw_green_detail',out)]}};print(kind,sensor,phase,wb_control,flush=True)
Path(sys.argv[1]).write_text(json.dumps({'method':'Pre-WB G-only log RAW residual from normalized Gaussian sigma3 smooth, interpolate sigma1.5 and apply as scalar luminance gain to appearance only; G floor. No threshold tuning; fixed raw samples independently of WB. Detail may include edges/noise, not calibrated direction or true reconstruction.','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':cases},indent=2,allow_nan=False)+'\n')
