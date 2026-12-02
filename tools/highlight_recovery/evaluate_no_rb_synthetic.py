"""Known-truth X-Trans clipped CFA experiment, same CPU colour demosaic."""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import binary_dilation
import highlight_trial_native as native
from evaluate_highlight_recovery import sensor_metadata
from evaluate_sun_no_rb import bridge,apply,cfa_residual
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame


def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 cv2.setNumThreads(2);dll=bridge(a.output/'bridge');meta=sensor_metadata(a.raw);pattern=np.asarray(meta['raw_pattern'],np.uint8)
 with np.load(a.input) as z:maximum=float(z['maximum'])
 n=192;yy,xx=np.indices((n,n));cfa=pattern[(yy+meta['top_margin'])%6,(xx+meta['left_margin'])%6]
 r=np.sqrt(((xx-96)/1.)**2+((yy-96)/1.)**2);strength=np.clip((62-r)/28,0,1);bright=.24+1.35*strength
 # Components all exceed one in the centre, while perimeter tests real hues.
 scenes={'warm_to_neutral':np.stack([bright*(1.25-.25*strength),bright*(.9+.1*strength),bright*(.62+.38*strength)],-1),
         'true_magenta':np.stack([bright*1.2,bright*.76,bright*1.13],-1),
         'colour_boundary':np.stack([np.where(xx<96,bright*1.2,bright*.7),bright*.9,np.where(xx<96,bright*.65,bright*1.22)],-1),
         'no_op':np.full((n,n,3),.2)}
 wb=np.ones(4,np.float32);threshold=.5;records={}
 for name,truth in scenes.items():
  raw=np.take_along_axis(truth,cfa[...,None],-1)[...,0];mosaic=np.minimum(raw,1.).astype(np.float32);valid=raw<1
  truth_demosaiced=native.demosaic(raw.astype(np.float32),a.raw,wb,maximum)
  before=native.demosaic(mosaic,a.raw,wb,maximum)
  old=apply(dll,before,threshold,3);new=apply(dll,before,threshold,4)
  weight=headroom_weight(mosaic,cfa,~valid,np.ones(3));images={'before':before}
  for label,current in (('old',old),('new',new)):
   masked=masked_recovery(before,current,weight);source,_=retain_green(before,current,masked,weight)
   images[label],_=refine_frame(source,weight,np.eye(3),prior_weakening=0)
  core=(truth.min(axis=-1)>=1); near=binary_dilation(~valid,iterations=8)&~core
  coeff=np.array([.2126,.7152,.0722]);true_y=truth@coeff;results={}
  for label,img in images.items():
   iy=img@coeff;eligible=near & (iy>1e-8)&(true_y>1e-8)
   direction=img[eligible]/iy[eligible,None];target=truth[eligible]/true_y[eligible,None]
   # Error in adjacent luminance steps measures false bands on the supported boundary.
   dy=truth_demosaiced@coeff; dem_eligible=eligible & (dy>1e-8)
   dem_direction=truth_demosaiced[dem_eligible]/dy[dem_eligible,None]
   edge=eligible[:,1:] & eligible[:,:-1]; step_error=np.abs(np.diff(iy,axis=1)-np.diff(true_y,axis=1))[edge]
   results[label]={'boundary_y_mae':float(np.mean(abs(iy[eligible]-true_y[eligible]))) if eligible.any() else None,
    'boundary_colour_direction_mae':float(np.mean(abs(direction-target))) if eligible.any() else None,
    'demosaiced_truth_y_mae':float(np.mean(abs(iy[dem_eligible]-dy[dem_eligible]))) if dem_eligible.any() else None,
    'demosaiced_truth_colour_direction_mae':float(np.mean(abs(img[dem_eligible]/iy[dem_eligible,None]-dem_direction))) if dem_eligible.any() else None,
    'boundary_y_step_error_p95':float(np.quantile(step_error,.95)) if step_error.size else None,
    'valid_cfa_residual':cfa_residual(img,mosaic,cfa,wb[:3],valid),'boundary_samples':int(eligible.sum()),
    'finite':bool(np.isfinite(img).all()),'peak':float(img.max())}
  if name=='no_op' and (not np.array_equal(images['old'],before) or not np.array_equal(images['new'],before)):raise ValueError('no-op changed')
  records[name]={'truth_sha256':hashlib.sha256(np.ascontiguousarray(truth).tobytes()).hexdigest(),'metrics':results,'valid_count':int(valid.sum()),'excluded_saturated_core_count':int(core.sum()),'noop_exact':name=='no_op'}
  np.savez_compressed(a.output/f'{name}.npz',truth=truth,truth_demosaiced=truth_demosaiced,mosaic=mosaic,cfa=cfa,valid=valid,**images)
 (a.output/'results.json').write_text(json.dumps({'scenes':records,'input_raw_sha256':hashlib.sha256(a.raw.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'bridge_cpp_sha256':hashlib.sha256((a.output/'bridge/ablation.cpp').read_bytes()).hexdigest(),'bridge_dylib_sha256':hashlib.sha256((a.output/'bridge/no-rb.dylib').read_bytes()).hexdigest(),'note':'Boundary truth is synthetic; saturated core excluded from accuracy. All scenarios use same X-Trans CPU native demosaic and fixed WB=1.'},indent=2,allow_nan=False));print(json.dumps(records,indent=2),flush=True)
if __name__=='__main__':main()
