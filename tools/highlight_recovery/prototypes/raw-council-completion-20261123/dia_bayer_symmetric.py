import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');sys.path[:0]=[str(O),str(P),str(R/'scripts')]
from ratio_hull import harmonic
import highlight_trial_native as native
from dia_real_lowwhite import select,scores
from appearance_core_majority import C,read
from raw_first_real import demosaicer
rawpath=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws/IMGP1858/IMGP1858.PEF')
def predict(d,offset):
 raw=d['mosaic'];valid=d['valid'];cfa=d['cfa'];h,w=raw.shape;oy,ox=offset;rows=(h-oy)//2;cols=(w-ox)//2;sl=np.s_[oy:oy+2*rows,ox:ox+2*cols];m=raw[sl].reshape(rows,2,cols,2).transpose(0,2,1,3).reshape(rows,cols,4).astype(float);v=valid[sl].reshape(rows,2,cols,2).transpose(0,2,1,3).reshape(rows,cols,4);c=cfa[sl].reshape(rows,2,cols,2).transpose(0,2,1,3).reshape(rows,cols,4);assert all(np.unique(c[...,i]).size==1 for i in range(4));g=d['wb'][c];s=m*g;present=v&(s>0);partial=present.any(-1)&~present.all(-1);guide=np.divide(np.where(present,s,0).sum(-1),present.sum(-1),out=np.ones((rows,cols)),where=present.any(-1));estimated=np.zeros_like(s);cnt=np.zeros_like(s,dtype=int);anchors={}
 for a in range(4):
  for b in range(4):
   if a==b:continue
   anchor=present[...,a]&present[...,b];anchors[f'{a}{b}']=int(anchor.sum());vals=np.zeros((rows,cols));vals[anchor]=np.log(s[...,a][anchor]/s[...,b][anchor]);field,_=harmonic(anchor,vals,guide);eligible=partial&~v[...,a]&present[...,b]&np.isfinite(field);estimated[...,a][eligible]+=np.log(s[...,b][eligible])+field[eligible];cnt[...,a][eligible]+=1
 use=partial[...,None]&~v&(cnt>0);result=np.full_like(m,np.nan);result[use]=np.exp(estimated[use]/cnt[use])/g[use];back=result.reshape(rows,cols,2,2).transpose(0,2,1,3).reshape(2*rows,2*cols);out=np.full(raw.shape,np.nan);out[sl]=back;return out,{'partial_blocks':int(partial.sum()),'filled_samples':int(use.sum()),'unsupported_partial':int((partial[...,None]&~v&(cnt==0)).sum()),'anchors':anchors}

def run(d,truth,area,decode,scale=1.,transform=None,line=None,raw_truth=None):
 raw=d['mosaic'];valid=d['valid'];preds=[];outputs={};details={}
 for oy,ox in ((0,0),(0,1),(1,0),(1,1)):
  p,meta=predict(d,(oy,ox));preds.append(p);use=np.isfinite(p)&~valid;m=raw.copy();m[use]=np.maximum(m[use],p[use]);outputs[f'{oy}{ox}']=m;details[f'{oy}{ox}']=meta
 stack=np.stack(preds);count=np.isfinite(stack).sum(0);mean=np.divide(np.nansum(stack,axis=0),count,out=np.zeros(raw.shape),where=count>0);sym=raw.copy();use=(count>0)&~valid;sym[use]=np.maximum(raw[use],mean[use]);outputs['symmetric']=sym;outputs['clip']=raw
 for m in outputs.values():assert np.array_equal(m[valid],raw[valid]) and (m>=raw).all()
 supported=(count==4)&~valid;spread=np.zeros(raw.shape);spread[supported]=np.nanmax(stack[:,supported],axis=0)-np.nanmin(stack[:,supported],axis=0);metrics={}
 for k,m in outputs.items():
  im=decode(m)/scale
  if transform is not None:metrics[k]=scores(im,truth,area,transform)
  else:
   y=im@np.array([.2126,.7152,.0722]);ty=truth@np.array([.2126,.7152,.0722]);p=area&(y>0)&(ty>0);metrics[k]={'RGB_MAE':float(abs(im[area]-truth[area]).mean()),'q_MAE':float(abs(im[p]/y[p,None]-truth[p]/ty[p,None]).mean()),'line_Y_MAE':float(abs(y[line]-ty[line]).mean())}
 relation=None
 if raw_truth is not None:
  mask=supported & np.isfinite(raw_truth); err=abs(sym[mask]-raw_truth[mask]); width=spread[mask]; med=np.median(width); low=err[width<=med];high=err[width>med];relation={'low_width_raw_MAE':float(low.mean()) if low.size else None,'high_width_raw_MAE':float(high.mean()) if high.size else None,'n':int(mask.sum())}
 return {'width_vs_error':relation,'modes':metrics,'details':details,'valid_unchanged':True,'supported_all_four':int(supported.sum()),'four_origin_width_median':float(np.median(spread[supported])) if supported.any() else None}
if __name__ == '__main__':
 results={}
 for phase in (0,1):
  name=f'magenta_warm_line_bayer_p{phase}';d=dict(np.load(O/'holdout-padded'/(name+'-inputs.npz')));z=dict(np.load(O/'holdout-padded'/(name+'-truth.npz')));yy,xx=np.indices(d['cfa'].shape);off=60+phase;line=z['score']&(abs((yy-off)-(.32*(xx-off)+38))<=1.5);decode=lambda m:native.demosaic(m,rawpath,np.ones(4,np.float32),1.);assert np.array_equal(decode(d['mosaic']),d['before']);results[name]=run(d,z['truth'],z['score'],decode,line=line,raw_truth=np.take_along_axis(z['truth'],d['cfa'][...,None],axis=-1)[...,0]);print(name,flush=True)
 d=read(C/'sky/inputs.npz');_,y,x=select(d);sl=np.s_[y:y+96,x:x+96];original=d['mosaic'][sl].copy();cfa=d['cfa'][sl].copy();bright=original>=np.quantile(original,.75);threshold=np.float32(np.quantile(original[bright],.875));clipped=np.minimum(original,threshold).astype(np.float32);held=original>threshold;exposure=np.float32(1/threshold);m=clipped*exposure;run_native,_,_=demosaicer({**d,'cfa':cfa},'sky');reference=run_native(original*exposure)/exposure;yy,xx=np.indices(cfa.shape);area=binary_dilation(held,iterations=2)&(yy>=12)&(xx>=12)&(yy<84)&(xx<84);results['real_sky_artificial_white']=run({'mosaic':m,'valid':clipped<threshold,'cfa':cfa,'wb':d['wb']},reference,area,run_native,scale=exposure,transform=d['transform'],raw_truth=original*exposure);results['real_sky_artificial_white'].update(roi=[y,x,96,96],threshold=float(threshold),held=int(held.sum()))
 Path(sys.argv[1]).write_text(json.dumps({'method':'4 independent 2x2 origin predictions, average finite predictions before applying lower bound once; at unsupported origin no vote, full clipped blocks no prediction; only valid mask defines missing; no truth in reconstruction.','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':results},indent=2,allow_nan=False)+'\n')
