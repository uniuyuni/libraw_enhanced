import sys,json,subprocess
from pathlib import Path
import numpy as np
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');sys.path[:0]=[str(R/'scripts'),str(O),str(P)]
import highlight_trial_native as native
from local_highlight_fill import implement_local_fill
def pin(d,current):
 edit=(d['weight']>0)&~d['core']; cfa=d['cfa']; obs=d['mosaic']*d['wb'][cfa]; eligible=edit&d['valid']&np.isfinite(obs)&(obs>=0)&(current>=0).all(-1); impossible=eligible&(cfa==1)&(obs<d['before'][...,1]); accept=eligible&~impossible; out=current.copy(); y,x=np.where(accept); out[y,x,cfa[accept]]=obs[accept]; assert np.array_equal(out[y,x,cfa[accept]],obs[accept]); return out,accept,impossible
root=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws');paths={'bayer':root/'IMGP1858/IMGP1858.PEF','xtrans':root/'_DSF4124/_DSF4124.RAF'};exe=P/'raw-reprojection-v1/real/cfa_color';results={}
for sensor in ('bayer','xtrans'):
 pat=np.array([[int(v) for v in row.split()] for row in subprocess.check_output([str(exe),str(paths[sensor])],text=True).splitlines()],np.uint8)
 for phase in (0,1):
  name=f'magenta_warm_line_{sensor}_p{phase}';d=dict(np.load(O/'holdout-padded'/(name+'-inputs.npz')));z=dict(np.load(O/'holdout-padded'/(name+'-truth.npz')));current=np.load(O/'holdout-padded'/(name+'-current.npz'))['current'];yy,xx=np.indices(d['cfa'].shape);assert np.array_equal(d['cfa'],pat[yy%6,xx%6]);original=native.demosaic(d['mosaic'],paths[sensor],np.ones(4,np.float32),1.);assert np.array_equal(original,d['before']);edit=(d['weight']>0)&~d['core'];replace=edit&~d['valid'];own=np.take_along_axis(current,d['cfa'][...,None],-1)[...,0];recovered=d['mosaic'].copy();recovered[replace]=np.maximum(recovered[replace],own[replace]/d['wb'][d['cfa'][replace]]);assert np.array_equal(recovered[~replace],d['mosaic'][~replace]);assert (recovered[replace]>=d['mosaic'][replace]).all();redem=native.demosaic(recovered,paths[sensor],np.ones(4,np.float32),1.);rest,accept,infeasible=pin(d,current)
  # Estimate a scalar intensity correction from actual surviving observations.
  # The candidate RGB direction stays frozen. Only interpolated, positive gains are used.
  from highlight_raw_luminance import local_plane
  from hull import enclosed
  scaled=d['mosaic'].astype(float)*d['wb'][d['cfa']]
  good=d['valid'] & (own>0) & (scaled>0) & np.isfinite(own) & np.isfinite(scaled)
  model=np.where(good,own,1.).astype(float)
  gain,support,_=local_plane(scaled,good.astype(float),modulation=model,radius=3)
  feasible=replace&support&enclosed(good,3)&np.isfinite(gain)&(gain>0)
  constrained=recovered.copy();candidate=own[feasible]*gain[feasible]/d['wb'][d['cfa'][feasible]]
  constrained[feasible]=np.maximum(d['mosaic'][feasible],candidate)
  assert np.isfinite(constrained).all() and np.array_equal(constrained[~replace],d['mosaic'][~replace])
  fit=native.demosaic(constrained,paths[sensor],np.ones(4,np.float32),1.)
  truth=z['truth']; actual=np.take_along_axis(truth,d['cfa'][...,None],-1)[...,0]
  missing_error=[float(abs(m[replace]-actual[replace]).mean()) for m in (d['mosaic'],recovered,constrained)]
  images={'current':current,'pin':rest};guards={}
  for key,cand in [('direct',redem),('raw_local_fit',fit)]:
   im=current.copy();im[edit]=cand[edit];bad=edit&(~np.isfinite(im).all(-1)|(im<0).any(-1));im[bad]=current[bad];gfix=edit&(im[...,1]<d['before'][...,1]);im[gfix,1]=d['before'][...,1][gfix];assert np.array_equal(im[~edit],d['base'][~edit]);images[key]=im;guards[key]={'negative_or_nonfinite_fallback':int(bad.sum()),'green_floor_fixes':int(gfix.sum())}
  truth=z['truth'];score=z['score'];coef=d['y_coeff'];off=60+phase;line=abs((yy-off)-(.32*(xx-off)+38))<=1.5;line &= score;metrics={}
  for key,im in images.items():
   y=im@coef;ty=truth@coef;positive=score&(y>0)&(ty>0);metrics[key]={'RGB_MAE':float(abs(im[score]-truth[score]).mean()),'q_MAE':float(abs(im[positive]/y[positive,None]-truth[positive]/ty[positive,None]).mean()),'line_Y_MAE':float(abs(y[line]-ty[line]).mean()),'line_n':int(line.sum()),'peak':float(im.max()),'negative_count':int((im<0).sum()),'above_one':int((im>1).sum()),'core_unchanged':bool(np.array_equal(im[d['core']],d['base'][d['core']])), 'outside_unchanged':bool(np.array_equal(im[d['weight']==0],d['base'][d['weight']==0]))}
  results[name]={'CFA_reader_COLOR_exact':True,'original_demosaic_bit_exact':True,'replaced_samples':int(replace.sum()),'others_mosaic_bit_exact':True,'missing_cfa_mae_original_vs_estimate':missing_error,'fit_support':int(feasible.sum()),'pin_fixed':int(accept.sum()),'pin_infeasible_G':int(infeasible.sum()),'guards':guards,'metrics':metrics};print(name,flush=True)
Path(sys.argv[1]).write_text(json.dumps({'method':'Fixed radius-3 local affine correction of brightness against surviving CFA with frozen model and spatial hull support; only clipped samples replaced above input proxy lower bound; comparison direct same CPU demosaic.','cases':results},indent=2,allow_nan=False)+'\n')
