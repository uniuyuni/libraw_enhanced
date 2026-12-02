"""Fixed synthetic provisional calibration; does not use real-image outcomes."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from highlight_luminance_colour import estimate_colour
from highlight_affine_luminance import estimate_affine,reconstruct_affine
from highlight_trial_native import demosaic

OUT=(_paths.SHADEWAVE / 'tests/results/joint-boundary-synthetic-calibration-v2');RAW=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/highlight recovery/_DSF3426.RAF')
Y=np.array([.16913836442641916,1.0422401742488145,-.2113785650789738]);WB=np.array([1.9966887,1.,1.7549669]);SEEDS=[93001+i for i in range(8)]
PATTERN=np.array([[1,1,0,1,1,2],[1,1,2,1,1,0],[2,0,1,0,2,1],[1,1,2,1,1,0],[1,1,0,1,1,2],[0,2,1,2,0,1]],np.uint8)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=False);sources=(RAW,Path(__file__),Path('scripts/highlight_luminance_colour.py'),Path('scripts/highlight_affine_luminance.py'),Path('scripts/highlight_joint_boundary.py'));hashes={str(p):sha(p) for p in sources};manifest={'calibration_seeds':SEEDS,'holdout_seeds':[94001+i for i in range(8)],'source_sha256':hashes,'noise_sigma_raw':.003,'wb':WB.tolist(),'y_coeff_after_wb':Y.tolist(),'disclosure':'Synthetic clipped CPU demosaic baseline; existing ③ stages are not reproduced. Relative metric trial only, not calibrated production ③.'}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)); y,x=np.indices((96,96));cfa=np.tile(PATTERN,(16,16));r=np.hypot(x-48,y-48);bright=.3+1.0*np.clip((38-r)/24,0,1); moments=[];observation=[];edges=[];gains=[];summary=[]
 for n,seed in enumerate(SEEDS):
  rng=np.random.default_rng(seed);colour=np.array([1.08,.78,1.04]) if n%2 else np.array([1.1,.95,.72]);brightness=bright*(1+.025*rng.standard_normal());truth=brightness[...,None]*colour
  if n%4==2:truth[:,48:]*=np.array([.68,1.,1.35])
  if n%4==3:truth[:,47:49]*=.65
  raw=np.take_along_axis(truth,cfa[...,None],-1)[...,0];noisy=raw+rng.normal(0,.003,raw.shape);mosaic=np.minimum(noisy,1.);valid=noisy<1.;coeff=Y*WB
  q,anchors,_,rgb,info=estimate_colour(mosaic,cfa,valid,coeff)
  if not info['available']:raise RuntimeError(f'{seed}: no q anchors')
  a,b,_,_,ainfo=estimate_affine(rgb,anchors,coeff)
  if not ainfo['available']:raise RuntimeError(f'{seed}: no affine anchors')
  ay,ysupport,_=reconstruct_affine(mosaic,cfa,valid,a,b,coeff)
  base=demosaic(mosaic.astype(np.float32),RAW,np.r_[WB,1].astype(np.float32),1.).astype(np.float64)
  y0=base@Y; yt=(truth*WB)@Y; qwb=q*WB; good=np.isfinite(qwb).all(-1)&(qwb>0).all(-1)&ysupport&np.isfinite(ay)&(ay>0)&(y0>0)&(yt>0)&(base>0).all(-1)
  region=binary_dilation(~valid,iterations=12)&~(truth.min(-1)>=1)&good
  if region.sum()<20:raise RuntimeError(f'{seed}: insufficient synthetic support')
  zq=np.log(qwb[..., [0,2]]/qwb[...,1,None]);truthwb=truth*WB;zt=np.log(truthwb[..., [0,2]]/truthwb[...,1,None]);e=np.concatenate((zq-zt,(np.log(ay/yt))[...,None]),axis=-1)[region];moments.append(e.T@e/len(e))
  prior=qwb*ay[...,None];own=np.take_along_axis(prior,cfa[...,None],-1)[...,0];observed=mosaic*WB[cfa];obs=[]
  for ch in range(3):
   mask=region&valid&(cfa==ch)
   if not mask.any():raise RuntimeError(f'{seed}: missing colour {ch}')
   obs.append(float(np.mean((own[mask]-observed[mask])**2)))
  observation.append(obs);zg=np.log(base[..., [0,2]]/base[...,1,None]);safe=anchors&good;ed=[]
  for s,t in ((np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])):
   use=safe[s]&safe[t]; ed.extend(np.sum((zg[s]-zg[t])[use]**2,axis=-1).tolist())
  edges.append(float(np.mean(ed)));gains.append(float(np.mean(np.log(yt[region]/y0[region])**2)));summary.append({'seed':seed,'supported_sites':int(region.sum()),'observation_mse':obs})
 M=np.mean(moments,axis=0);scale=float(np.sqrt(np.linalg.eigvalsh(M).max()));obs=np.sqrt(np.mean(observation,axis=0));edge=float(np.sqrt(np.mean(edges)));gain=float(np.sqrt(np.mean(gains)))
 if not np.isfinite(np.r_[obs,scale,edge,gain]).all() or np.any(np.r_[obs,scale,edge,gain]<=0):raise RuntimeError('calibration unavailable: zero or invalid scale')
 result={'version':'0.1.0','manifest_sha256':sha(OUT/'manifest.json'),'observation_scale':obs.tolist(),'prior_scale':scale,'edge_scale':edge,'gain_scale':gain,'joint_error_noncentered_moment':M.tolist(),'source':'synthetic proxy; clipped CPU demosaic baseline, not selected ③','units':{'observation_scale':'WB camera RAW linear units','prior_scale':'dimensionless log colour/log gain','edge_scale':'dimensionless log colour per pixel','gain_scale':'dimensionless log gain'},'scenes':summary}
 if hashes!={str(p):sha(p) for p in sources}:raise RuntimeError('input changed')
 (OUT/'calibration.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
