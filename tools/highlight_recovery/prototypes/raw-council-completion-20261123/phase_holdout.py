import sys,json,subprocess,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True);sys.path[:0]=[str(R/'scripts'),str(P)]
import highlight_trial_native as native
from evaluate_loca_ratio_control import load
from evaluate_sun_no_rb import apply
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from highlight_gate_trials import retain_green
from local_highlight_fill import derive_preserve_mask
from ratio_fusion import propagate
root=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws');paths={'bayer':root/'IMGP1858/IMGP1858.PEF','xtrans':root/'_DSF4124/_DSF4124.RAF'};cfaexe=P/'raw-reprojection-v1/real/cfa_color';lib=load(R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib');coeff=np.array([.2126,.7152,.0722]);wb=np.ones(3);report={}
for sensor,path in paths.items():
 pattern=np.array([[int(x) for x in row.split()] for row in subprocess.check_output([str(cfaexe),str(path)],text=True).splitlines()],dtype=np.uint8);assert pattern.shape==(6,6)
 for phase in (0,1):
  off=12+phase;yy,xx=np.indices((144,144));x=xx-off;y=yy-off;rr=((x-57)/35)**2+((y-61)/31)**2;brightness=.25+1.21*np.exp(-rr*.8);gradient=np.clip(x/119,0,1)
  for scene in ('warm_gradient','magenta_warm_line'):
   if scene=='warm_gradient':truth=np.stack([brightness*(1.18-.08*gradient),brightness*(.82+.1*gradient),brightness*(.54+.13*gradient)],-1)
   else:
    left=x<60;line=np.exp(-((y-(.32*x+38))/1.15)**2)*.55;v=brightness+line;truth=np.stack([v*np.where(left,1.18,1.17),v*np.where(left,.69,.86),v*np.where(left,1.12,.58)],-1)
   cfa=pattern[yy%6,xx%6];raw=np.take_along_axis(truth,cfa[...,None],-1)[...,0];mosaic=np.minimum(raw,1).astype(np.float32);valid=raw<1;before=native.demosaic(mosaic,path,np.ones(4,np.float32),1.);sl=np.s_[off:off+120,off:off+120];before=before[sl].copy();mosaic=mosaic[sl].copy();cfa=cfa[sl].copy();valid=valid[sl].copy();target=truth[sl].copy();assert np.array_equal(cfa,pattern[(np.arange(120)[:,None]+off)%6,(np.arange(120)[None,:]+off)%6]);weight=headroom_weight(mosaic,cfa,~valid,wb);core=derive_preserve_mask(valid,cfa);stage=apply(lib,before,.5,3);masked=masked_recovery(before,stage,weight);base,_=retain_green(before,stage,masked,weight);out,_,_=propagate(mosaic,cfa,valid,wb,before,base,weight,core,y_coeff=coeff);roi=np.ones(weight.shape,bool);score=binary_dilation(~valid,iterations=8)&(target.min(-1)<1)&((target@coeff)>1e-8);iy=out@coeff;ty=target@coeff;pos=score&(iy>0);key=f'{scene}_{sensor}_p{phase}';np.savez_compressed(O/(key+'-inputs.npz'),mosaic=mosaic,cfa=cfa,valid=valid,wb=wb,before=before,base=base,weight=weight,core=core,y_coeff=coeff,roi=roi);np.savez_compressed(O/(key+'-truth.npz'),truth=target,score=score);np.savez_compressed(O/(key+'-current.npz'),current=out);report[key]={'reader_COLOR_period6':pattern.tolist(),'crop_offset':[off,off],'cfa_verified':True,'score_n':int(score.sum()),'saturated_cfa':int((~valid).sum()),'core':int(core.sum()),'current_q_MAE':float(abs(out[pos]/iy[pos,None]-target[pos]/ty[pos,None]).mean()),'current_RGB_MAE':float(abs(out[score]-target[score]).mean()),'current_peak':float(out.max()),'center_outside_unchanged':bool(np.array_equal(out[core],base[core]) and np.array_equal(out[weight==0],base[weight==0])),'truth_sha256':hashlib.sha256(target.tobytes()).hexdigest()};print(key,flush=True)
(O/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
