"""Full-frame purple-flower control for the no-R/B diagnostic."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse,json
from pathlib import Path
import cv2,numpy as np
from evaluate_sun_no_rb import bridge,apply,cfa_residual
from evaluate_sun_colour_gain import prepare_cpu,sha
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_highlight_recovery import camera_to_srgb
from evaluate_luminance_detail import encode
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame

ROOT=_paths.SHADEWAVE
def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 entry=next(e for e in json.loads(a.manifest.read_text())['existing_test_raws'] if e['name']=='_DSF4124')
 paths=[Path(entry['path']),a.manifest,a.old/'source-linear.npy',a.old/'green-linear.npy',a.old/'weight.npy',a.old/'source.json',Path(__file__),ROOT/'scripts/evaluate_sun_no_rb.py']
 hashes={str(p):sha(p) for p in paths}
 if hashes[entry['path']]!=entry['sha256']:raise ValueError('source hash mismatch')
 dll=bridge(a.output/'bridge');cv2.setNumThreads(2)
 print('CPU fullframe purple control',flush=True)
 data,meta,cfa,clipped,mosaic,wb,before,current=prepare_cpu(entry);tr=camera_to_srgb(data['mat']);info=json.loads((a.old/'source.json').read_text())
 if not np.allclose(tr,info['transform'],rtol=0,atol=1e-12):raise ValueError('matrix mismatch')
 new=apply(dll,before,float(data['thr']));weight=headroom_weight(mosaic,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
 oldsource=np.load(a.old/'source-linear.npy',mmap_mode='r');oldcolour=np.load(a.old/'green-linear.npy',mmap_mode='r');oldweight=np.load(a.old/'weight.npy',mmap_mode='r')
 if not np.array_equal(weight,oldweight):raise ValueError('weight mismatch')
 source=np.lib.format.open_memmap(a.output/'source-linear.npy',mode='w+',dtype=np.float32,shape=before.shape); exact=True
 for row in range(0,len(weight),128):
  sl=np.s_[row:row+128];base=masked_recovery(before[sl],current[sl],weight[sl]);orig,_=retain_green(before[sl],current[sl],base,weight[sl]);exact &= np.array_equal(orig,oldsource[sl]);base=masked_recovery(before[sl],new[sl],weight[sl]);source[sl],_=retain_green(before[sl],new[sl],base,weight[sl])
 source.flush()
 if not exact:raise ValueError('old source replay mismatch')
 out=np.lib.format.open_memmap(a.output/'colour-linear.npy',mode='w+',dtype=np.float32,shape=before.shape)
 print('purple control full colour field',flush=True)
 _,field=refine_frame(source,weight,tr,prior_weakening=0,out=out,progress=lambda y,h:print(f'{y}/{h}',flush=True) if y%2048==0 or y==h else None);out.flush()
 records={};view=dict(transform=tr,exposure=info['exposure'],flip=info['flip'])
 for name,box in {'petals':(3168,6528,300,300),'leaves':(4300,1850,600,600)}.items():
  y,x,h,w=box;sl=np.s_[y:y+h,x:x+w];d=a.output/name;d.mkdir();valid=~clipped[sl];m=mosaic[sl];c=cfa[sl];images={'before':before[sl].copy(),'old':oldcolour[sl].copy(),'new':out[sl].copy()}
  np.savez_compressed(d/'linear.npz',**images,mosaic=m,cfa=c,valid=valid,transform=tr,wb=wb[:3])
  records[name]={'box':box,'valid_residual':{k:cfa_residual(v,m,c,wb[:3],valid) for k,v in images.items()},'old_new_abs_median':float(np.median(abs(images['old']-images['new']))),'old_new_abs_p99':float(np.quantile(abs(images['old']-images['new']),.99)),'old_new_abs_max':float(np.max(abs(images['old']-images['new'])))}
  for k,img in images.items():
   for ev in (0,-4,-6,-8):encode(img,view,ev).save(d/f'{k}-{ev}.png')
 after={str(p):sha(p) for p in paths}
 if hashes!=after:raise RuntimeError('input modified')
 (a.output/'results.json').write_text(json.dumps({'name':'_DSF4124','old_source_replay_exact':exact,'field':field,'regions':records,'sha256_before':hashes,'sha256_after':after},indent=2));print(json.dumps(records,indent=2),flush=True)
if __name__=='__main__':main()
