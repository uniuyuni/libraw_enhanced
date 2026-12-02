"""Fuse an approved appearance prior with separate colour/structure evidence."""
import sys
from pathlib import Path
import numpy as np
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path.insert(0,str(R/'scripts'))
from ratio_evidence import propagate as raw_colour
from local_highlight_fill import implement_local_fill

def propagate(mosaic,cfa,valid,wb,before,base,weight,core,*,y_coeff=None):
 coeff=np.asarray([.2126,.7152,.0722] if y_coeff is None else y_coeff,float)
 if not np.any(weight>0):return base.copy(),{'editable':0,'changed':0},[valid]*3
 raw,raw_info,evidence=raw_colour(mosaic,cfa,valid,wb,before,base,weight,core)
 colour,filled,maps,fill_info=implement_local_fill(base,before,valid,cfa,coeff,radius=3,preserve_mask=core)
 source_y=base@coeff;raw_y=raw@coeff;fill_y=filled@coeff;colour_y=colour@coeff
 eligible=(weight>0)&~core&np.isfinite(raw).all(-1)&np.isfinite(colour).all(-1)&(source_y>0)&(raw_y>0)&(fill_y>0)&(colour_y>0)&(raw[...,1]>0)&(colour[...,1]>0)&(before[...,1]>0)
 green=evidence['coverage'][1];texture=np.zeros_like(source_y)
 for k in range(3):
  info=evidence['fit_infos'][k];scale=np.maximum(info['count']*before[...,k].astype(float)**2,np.finfo(float).tiny)
  flat=(abs(info['sst'])<=64*np.finfo(float).eps*scale)&(info['press']<=64*np.finfo(float).eps*scale)
  lack=np.where(flat,0.,1-evidence['adequacy'][k]);texture=np.maximum(texture,np.where(evidence['geometry'][k],lack*evidence['coverage'][k],0.))
 out=base.copy();mask=eligible
 q_raw=raw[mask]/raw_y[mask,None];q_prior=colour[mask]/colour_y[mask,None];d=green[mask,None];q=d*q_raw+(1-d)*q_prior
 t=texture[mask];prior_log=t*np.log(source_y[mask])+(1-t)*np.log(fill_y[mask]);log_y=green[mask]*np.log(raw_y[mask])+(1-green[mask])*prior_log
 y=np.exp(log_y);lower=before[...,1][mask].astype(float)/q[:,1];floor=y<lower;y=np.maximum(y,np.nextafter(lower,np.full_like(lower,np.inf)))
 candidate=q*y[:,None]
 if not np.isfinite(candidate).all() or np.any(abs(candidate)>np.finfo(base.dtype).max):raise ValueError('unrepresentable inferred HDR output; no clipping applied')
 out[mask]=candidate.astype(base.dtype)
 bad=mask&(out[...,1]<before[...,1]);out[bad,1]=before[bad,1]
 assert np.array_equal(out[core],base[core]);assert np.array_equal(out[weight==0],base[weight==0])
 return out,{'raw_colour':raw_info,'appearance_prior':fill_info,'editable':int(mask.sum()),'changed':int(np.any(out!=base,axis=-1).sum()),'G_luminance_floor_count':int(floor.sum()),'G_rounding_fix':int(bad.sum()),'texture_weight_mean':float(texture[mask].mean()) if mask.any() else None,'state':'Green coverage and PRESS nonplanarity are different relative evidence fields, not calibrated confidence'},evidence['geometry']
