import sys,json,hashlib
from pathlib import Path
import numpy as np
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');sys.path[:0]=[str(O),str(P),str(R/'scripts')]
from ratio_hull import harmonic
import highlight_trial_native as native
rawpath=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws/IMGP1858/IMGP1858.PEF')
def reconstruct(d,offset):
 raw=d['mosaic'];valid=d['valid'];cfa=d['cfa'];h,w=raw.shape;rows=(h-offset)//2;cols=(w-offset)//2;sl=np.s_[offset:offset+2*rows,offset:offset+2*cols];m=raw[sl].reshape(rows,2,cols,2).transpose(0,2,1,3).reshape(rows,cols,4).astype(float);v=valid[sl].reshape(rows,2,cols,2).transpose(0,2,1,3).reshape(rows,cols,4);c=cfa[sl].reshape(rows,2,cols,2).transpose(0,2,1,3).reshape(rows,cols,4);assert all(np.unique(c[...,i]).size==1 for i in range(4));g=d['wb'][c];s=m*g;present=v&(s>0);partial=present.any(-1)&~present.all(-1);guide=np.divide(np.where(present,s,0).sum(-1),present.sum(-1),out=np.ones((rows,cols)),where=present.any(-1));estimated=np.zeros_like(s);cnt=np.zeros_like(s,dtype=int);anchors={}
 for a in range(4):
  for b in range(4):
   if a==b:continue
   anchor=present[...,a]&present[...,b];anchors[f'{a}{b}']=int(anchor.sum());vals=np.zeros((rows,cols));vals[anchor]=np.log(s[...,a][anchor]/s[...,b][anchor]);field,_=harmonic(anchor,vals,guide);eligible=partial&~v[...,a]&present[...,b]&np.isfinite(field);estimated[...,a][eligible]+=np.log(s[...,b][eligible])+field[eligible];cnt[...,a][eligible]+=1
 use=partial[...,None]&~v&(cnt>0);result=m.copy();result[use]=np.maximum(m[use],np.exp(estimated[use]/cnt[use])/g[use]);back=result.reshape(rows,cols,2,2).transpose(0,2,1,3).reshape(2*rows,2*cols);out=raw.copy();out[sl]=back.astype(np.float32);assert np.array_equal(out[valid],raw[valid]) and (out>=raw).all();return out,{'partial_blocks':int(partial.sum()),'filled_samples':int(use.sum()),'unsupported_partial':int((partial[...,None]&~v&(cnt==0)).sum()),'anchors':anchors}
if __name__ == '__main__':
 results={}
 for phase in (0,1):
  name=f'magenta_warm_line_bayer_p{phase}';d=dict(np.load(O/'holdout-padded'/(name+'-inputs.npz')));z=dict(np.load(O/'holdout-padded'/(name+'-truth.npz')));original=native.demosaic(d['mosaic'],rawpath,np.ones(4,np.float32),1.);assert np.array_equal(original,d['before']);truth=z['truth'];score=z['score'];yy,xx=np.indices(score.shape);off=60+phase;line=score&(abs((yy-off)-(.32*(xx-off)+38))<=1.5);coeff=d['y_coeff'];models={'unmodified':original};meta={};raws=[]
  for offset in (0,1):
   m,info=reconstruct(d,offset);raws.append(m);models[f'blocks_{offset}']=native.demosaic(m,rawpath,np.ones(4,np.float32),1.);meta[f'blocks_{offset}']=info
  measures={}
  for k,im in models.items():
   y=im@coeff;ty=truth@coeff;good=score&(y>0)&(ty>0);measures[k]={'RGB_MAE':float(abs(im[score]-truth[score]).mean()),'q_MAE':float(abs(im[good]/y[good,None]-truth[good]/ty[good,None]).mean()),'line_Y_MAE':float(abs(y[line]-ty[line]).mean()),'peak':float(im.max()),'negative_count':int((im<0).sum())}
  results[name]={'metrics':measures,'blocks':meta,'block_offsets_raw_differ':int((raws[0]!=raws[1]).sum()),'CFA_valid_bit_identical':True,'original_demosaic_bit_identical':True};print(name,flush=True)
 Path(sys.argv[1]).write_text(json.dumps({'method':'2x2 4-slot half-resolution sensor-domain input; WB normalized; pairwise harmonic log ratios anchored only at jointly valid positive blocks; interpolate supported pairs, average available log predictions for each missing slot; max with original; all-invalid blocks and pixels outside blocks unchanged; no mask blending, no all-saturated rendering, no 0.97 threshold. Native demosaic output is diagnostic and may change outside input correction. Truth scoring only.','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':results},indent=2,allow_nan=False)+'\n')
