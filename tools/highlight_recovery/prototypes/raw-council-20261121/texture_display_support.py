import json,sys,hashlib
from pathlib import Path
import numpy as np
import cv2
P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');O=Path('/Users/uniuyuni/Prototype/raw-council-20261121');sys.path[:0]=[str(P),'/Users/uniuyuni/PythonProjects/ShadeWave/scripts']
from ratio_evidence import harmonic
from predictive_fit import fit
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(name):
 folder=O/'replay'/name;inp=folder/'inputs.npz';res=folder/'result.npz';dec=O/(name+'-decomposition-v2.npz')
 with np.load(inp) as f:z={k:f[k] for k in f.files}
 with np.load(res) as f:old={k:f[k] for k in f.files}
 with np.load(dec) as f:d={k:f[k] for k in f.files}
 valid=z['valid']; core=z['core'];base=z['base'];before=z['before'];weight=z['weight'];roi=z['roi'];m=d['eligible'];t=d['t'];g=d['g'];B=d['B'];R=d['R'];F=d['F'];q=d['q'];lower=d['lower']
 cfa=z['cfa'];assert np.isin(cfa,[0,1,2]).all();kernel=np.ones((7,7),float)
 display_mosaic=np.take_along_axis(base,cfa[...,None],axis=-1)[...,0];tcore=np.zeros_like(t);geometries=[];sample_counts=[]
 for k in range(3):
  sample=core&(cfa==k);assert np.array_equal(display_mosaic[sample],base[...,k][sample]);sample_counts.append(int(sample.sum()))
  plane,support,adequacy,detail=fit(display_mosaic,sample);geometry=support&(plane>0)&np.isfinite(plane);geometries.append(geometry)
  nominal=cv2.filter2D((cfa==k).astype(float),cv2.CV_64F,kernel,borderType=cv2.BORDER_CONSTANT);count=cv2.filter2D(sample.astype(float),cv2.CV_64F,kernel,borderType=cv2.BORDER_CONSTANT)
  coverage=np.divide(count,nominal,out=np.zeros_like(count),where=nominal>0);scale=np.maximum(detail['count']*base[...,k].astype(float)**2,np.finfo(float).tiny)
  flat=(abs(detail['sst'])<=64*np.finfo(float).eps*scale)&(detail['press']<=64*np.finfo(float).eps*scale);lack=np.where(flat,0.,1-adequacy);tcore=np.maximum(tcore,np.where(geometry,lack*coverage,0.))
 complete=cv2.erode(valid.astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool);core_complete=cv2.erode(core.astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
 observation_anchor=complete&~core&np.isfinite(t);display_anchor=core_complete&np.logical_and.reduce(geometries)&np.isfinite(tcore);anchor=observation_anchor|display_anchor;anchor_values=t.copy();anchor_values[display_anchor]=tcore[display_anchor];zero=np.zeros_like(t,dtype=float)
 fit_min=float(np.min(t));fit_max=float(np.max(t)); guide64=before[...,1].astype(np.float64)
 estimate,info=harmonic(anchor,anchor_values,guide64,zero,zero); fallback=~np.isfinite(estimate)
 if anchor.any():
  amin=float(anchor_values[anchor].min());amax=float(anchor_values[anchor].max());finite=np.isfinite(estimate);raw_min=float(estimate[finite].min());raw_max=float(estimate[finite].max());overshoot=max(amin-raw_min,raw_max-amax,0.);tolerance=1e-10*max(1.,abs(amin),abs(amax));assert overshoot<=tolerance,(overshoot,tolerance)
  projected_count=int((finite&((estimate<amin)|(estimate>amax))).sum());estimate[finite]=np.clip(estimate[finite],amin,amax)
 else:amin=amax=raw_min=raw_max=None;overshoot=0.;tolerance=None;projected_count=0
 tnew=np.where(fallback,t,estimate)
 def reconstruct(tex):
  out=base.copy();prior=tex[m]*B[m]+(1-tex[m])*F[m];L=g[m]*R[m]+(1-g[m])*prior;y=np.exp(L);y=np.maximum(y,np.nextafter(lower[m],np.full_like(lower[m],np.inf)));candidate=q[m]*y[:,None];assert np.isfinite(candidate).all() and np.all(np.abs(candidate)<=np.finfo(base.dtype).max)
  out[m]=candidate.astype(base.dtype);bad=m&(out[...,1]<before[...,1]);out[bad,1]=before[...,1][bad];return out
 original=reconstruct(t);assert np.array_equal(original,old['ratio']), 'original texture reconstruction differs'
 out=reconstruct(tnew); assert np.array_equal(out[core],base[core]);assert np.array_equal(out[weight==0],base[weight==0]);assert np.all(out[...,1][m]>=before[...,1][m]);assert np.isfinite(out).all()
 path=O/(name+'-texture-display-support.npz');np.savez_compressed(path,old=old['ratio'],original_reconstructed=original,texture_support=out,t_old=t,t_new=tnew,t_core=tcore,harmonic=estimate,anchor=anchor,observation_anchor=observation_anchor,display_anchor=display_anchor,display_mosaic=display_mosaic,core_complete=core_complete,complete=complete,fallback=fallback,mask=m,roi=roi,q=q,lower=lower)
 u=m&roi;dif=tnew-t
 return {'exact_original_t':True,'display_phase_samples_equal':True,'display_phase_sample_counts':sample_counts,'observation_anchor_count':int(observation_anchor.sum()),'display_anchor_count':int(display_anchor.sum()),'display_anchor_roi':int((display_anchor&roi).sum()),'display_anchor_min':float(tcore[display_anchor].min()) if display_anchor.any() else None,'display_anchor_max':float(tcore[display_anchor].max()) if display_anchor.any() else None,'fit_t_original_min':fit_min,'fit_t_original_max':fit_max,'anchor_min':amin,'anchor_max':amax,'solution_preprojection_min':raw_min,'solution_preprojection_max':raw_max,'max_principle_overshoot':overshoot,'max_principle_error_threshold':tolerance,'projected_count':projected_count,'guide_dtype':str(guide64.dtype),'anchor_count':int(anchor.sum()),'anchor_roi':int((anchor&roi).sum()),'anchors_in_core':int((anchor&core).sum()),'harmonic':info,'fallback_pixels':int(fallback.sum()),'fallback_eligible_roi_pixels':int((fallback&u).sum()),'t_old_range':[float(np.min(t)),float(np.max(t))],'t_new_range':[float(np.min(tnew)),float(np.max(tnew))],'t_difference_eligible_roi_max':float(np.max(np.abs(dif[u]))) if u.any() else None,'t_difference_eligible_roi_rms':float(np.sqrt(np.mean(dif[u]**2))) if u.any() else None,'changed_fraction_eligible_roi':float(np.any(out[u]!=old['ratio'][u],axis=-1).mean()) if u.any() else None,'output_min':float(out.min()),'output_max':float(out.max()),'output_above_one_count':int((out>1).sum()),'finite':bool(np.isfinite(out).all()),'core_preserved':bool(np.array_equal(out[core],base[core])),'weight_zero_preserved':bool(np.array_equal(out[weight==0],base[weight==0])),'green_floor_ok':bool(np.all(out[...,1][m]>=before[...,1][m])),'input_sha256':{str(p):sha(p) for p in (inp,res,dec)},'output_sha256':sha(path)}
report={'description':'7x7 complete valid observation anchors excluding core plus 7x7 complete core display RGB sampled on CFA phase anchors with all channel geometry, harmonic extension using existing green guide. Display RGB values are already white-balanced and are sampled without additional WB. Float64 guide; no prior or strength; unsupported or nonfinite estimates fallback to original t. Solution projected to global anchor min/max only when numerical error within declared tolerance; larger violation raises an error. Other fusion fields held fixed. Not a quality conclusion.','code_sha256':sha(__file__),'harmonic_code_sha256':sha(P/'ratio_evidence.py'),'fit_code_sha256':sha(P/'predictive_fit.py'),'cases':{name:run(name) for name in ('sun','flower_petals')}};(O/'texture-display-support.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
