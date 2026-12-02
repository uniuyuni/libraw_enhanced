import json,sys,hashlib
from pathlib import Path
import numpy as np
import cv2
P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');O=Path('/Users/uniuyuni/Prototype/raw-council-20261121');sys.path[:0]=[str(P),'/Users/uniuyuni/PythonProjects/ShadeWave/scripts']
from ratio_evidence import harmonic
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(name):
 folder=O/'replay'/name;inp=folder/'inputs.npz';res=folder/'result.npz';dec=O/(name+'-decomposition-v2.npz')
 with np.load(inp) as f:z={k:f[k] for k in f.files}
 with np.load(res) as f:old={k:f[k] for k in f.files}
 with np.load(dec) as f:d={k:f[k] for k in f.files}
 valid=z['valid']; core=z['core'];base=z['base'];before=z['before'];weight=z['weight'];roi=z['roi'];m=d['eligible'];t=d['t'];g=d['g'];B=d['B'];R=d['R'];F=d['F'];q=d['q'];lower=d['lower']
 complete=cv2.erode(valid.astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool);anchor=complete&~core&np.isfinite(t);zero=np.zeros_like(t,dtype=float)
 fit_min=float(np.min(t));fit_max=float(np.max(t)); guide64=before[...,1].astype(np.float64)
 estimate,info=harmonic(anchor,t,guide64,zero,zero); fallback=~np.isfinite(estimate)
 if anchor.any():
  amin=float(t[anchor].min());amax=float(t[anchor].max());finite=np.isfinite(estimate);raw_min=float(estimate[finite].min());raw_max=float(estimate[finite].max());overshoot=max(amin-raw_min,raw_max-amax,0.);tolerance=1e-10*max(1.,abs(amin),abs(amax));assert overshoot<=tolerance,(overshoot,tolerance)
  projected_count=int((finite&((estimate<amin)|(estimate>amax))).sum());estimate[finite]=np.clip(estimate[finite],amin,amax)
 else:amin=amax=raw_min=raw_max=None;overshoot=0.;tolerance=None;projected_count=0
 tnew=np.where(fallback,t,estimate)
 def reconstruct(tex):
  out=base.copy();prior=tex[m]*B[m]+(1-tex[m])*F[m];L=g[m]*R[m]+(1-g[m])*prior;y=np.exp(L);y=np.maximum(y,np.nextafter(lower[m],np.full_like(lower[m],np.inf)));candidate=q[m]*y[:,None];assert np.isfinite(candidate).all() and np.all(np.abs(candidate)<=np.finfo(base.dtype).max)
  out[m]=candidate.astype(base.dtype);bad=m&(out[...,1]<before[...,1]);out[bad,1]=before[...,1][bad];return out
 original=reconstruct(t);assert np.array_equal(original,old['ratio']), 'original texture reconstruction differs'
 out=reconstruct(tnew); assert np.array_equal(out[core],base[core]);assert np.array_equal(out[weight==0],base[weight==0]);assert np.all(out[...,1][m]>=before[...,1][m]);assert np.isfinite(out).all()
 path=O/(name+'-texture-support-v2.npz');np.savez_compressed(path,old=old['ratio'],original_reconstructed=original,texture_support=out,t_old=t,t_new=tnew,harmonic=estimate,anchor=anchor,complete=complete,fallback=fallback,mask=m,roi=roi,q=q,lower=lower)
 u=m&roi;dif=tnew-t
 return {'exact_original_t':True,'fit_t_original_min':fit_min,'fit_t_original_max':fit_max,'anchor_min':amin,'anchor_max':amax,'solution_preprojection_min':raw_min,'solution_preprojection_max':raw_max,'max_principle_overshoot':overshoot,'max_principle_error_threshold':tolerance,'projected_count':projected_count,'guide_dtype':str(guide64.dtype),'anchor_count':int(anchor.sum()),'anchor_roi':int((anchor&roi).sum()),'anchors_in_core':int((anchor&core).sum()),'harmonic':info,'fallback_pixels':int(fallback.sum()),'fallback_eligible_roi_pixels':int((fallback&u).sum()),'t_old_range':[float(np.min(t)),float(np.max(t))],'t_new_range':[float(np.min(tnew)),float(np.max(tnew))],'t_difference_eligible_roi_max':float(np.max(np.abs(dif[u]))) if u.any() else None,'t_difference_eligible_roi_rms':float(np.sqrt(np.mean(dif[u]**2))) if u.any() else None,'changed_fraction_eligible_roi':float(np.any(out[u]!=old['ratio'][u],axis=-1).mean()) if u.any() else None,'output_min':float(out.min()),'output_max':float(out.max()),'output_above_one_count':int((out>1).sum()),'finite':bool(np.isfinite(out).all()),'core_preserved':bool(np.array_equal(out[core],base[core])),'weight_zero_preserved':bool(np.array_equal(out[weight==0],base[weight==0])),'green_floor_ok':bool(np.all(out[...,1][m]>=before[...,1][m])),'input_sha256':{str(p):sha(p) for p in (inp,res,dec)},'output_sha256':sha(path)}
report={'description':'7x7 valid anchors excluding core, harmonic extension using existing green guide. Float64 guide; no prior or strength; unsupported or nonfinite estimates fallback to original t. Solution projected to global anchor min/max only when numerical error within declared tolerance; larger violation raises an error. Other fusion fields held fixed. Not a quality conclusion.','code_sha256':sha(__file__),'harmonic_code_sha256':sha(P/'ratio_evidence.py'),'cases':{name:run(name) for name in ('sun','flower_petals')}};(O/'texture-support-v2.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
