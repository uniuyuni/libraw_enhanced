"""v0.1.0 block resampling sensitivity, existing saved ROIs only."""
import hashlib,json
from pathlib import Path
import numpy as np
O=Path('/Users/uniuyuni/Prototype/highlight-loca-statistics-20261115'); SRC=Path('/Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115');NAMES=('petals','leaves');BS=24;NBOOT=2000;SEED=20261115

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def compute(base,new,observed,cfa,valid,bs=BS,nboot=NBOOT,seed=SEED):
 h,w=valid.shape;bh=h//bs;bw=w//bs;uh=bh*bs;uw=bw*bs; old=np.abs(base-observed); newabs=np.abs(new-observed);delta=newabs-old;res={}
 for colour in range(3):
  mask=valid&(cfa==colour);used=mask[:uh,:uw]; vals=[];o=[];nn=[]
  for y in range(0,uh,bs):
   for x in range(0,uw,bs):
    sl=np.s_[y:y+bs,x:x+bs];m=mask[sl]
    if m.any():vals.append(float(delta[sl][m].mean(dtype=np.float64)));o.append(float(old[sl][m].mean(dtype=np.float64)));nn.append(float(newabs[sl][m].mean(dtype=np.float64)))
  vals=np.array(vals);oldv=old[mask];newv=newabs[mask];rng=np.random.default_rng(seed+colour)
  samples=rng.integers(0,len(vals),size=(nboot,len(vals))) if len(vals) else None
  means=vals[samples].mean(axis=1) if len(vals) else None
  res[str(colour)]={'valid_sites_all_roi':int(mask.sum()),'valid_sites_in_complete_blocks':int(used.sum()),'valid_sites_in_discarded_edges':int(mask.sum()-used.sum()),'nonempty_blocks':int(len(vals)),'empty_blocks':int(bh*bw-len(vals)),'block_equal_weight_legacy_mean':float(np.mean(o)) if len(vals) else None,'block_equal_weight_both_mean':float(np.mean(nn)) if len(vals) else None,'block_equal_weight_mean_difference':float(vals.mean()) if len(vals) else None,'improved_blocks_negative':int((vals<0).sum()),'worsened_blocks_positive':int((vals>0).sum()),'unchanged_blocks':int((vals==0).sum()),'bootstrap_sensitivity_2_5_97_5_percent':np.quantile(means,[.025,.975]).tolist() if len(vals) else None,'pixel_weighted_MAE_legacy_full_ROI':float(oldv.mean(dtype=np.float64)) if len(oldv) else None,'pixel_weighted_MAE_both_full_ROI':float(newv.mean(dtype=np.float64)) if len(newv) else None,'pixel_weighted_MAE_difference_full_ROI':float(newv.mean(dtype=np.float64)-oldv.mean(dtype=np.float64)) if len(oldv) else None}
 return {'roi_shape':[h,w],'complete_block_grid':[bh,bw],'covered_shape':[uh,uw],'discarded_bottom_rows':h-uh,'discarded_right_columns':w-uw,'complete_block_pixel_coverage':uh*uw,'discarded_edge_pixels':h*w-uh*uw,'colours':res}
def fixture():
 h=w=48;b=np.zeros((h,w),np.float32);obs=np.zeros_like(b);c=np.zeros((h,w),np.uint8);valid=np.ones((h,w),bool)
 zero=compute(b,b,obs,c,valid);v=zero['colours']['0'];assert v['nonempty_blocks']==4 and v['unchanged_blocks']==4 and v['block_equal_weight_mean_difference']==0 and v['bootstrap_sensitivity_2_5_97_5_percent']==[0,0]
 x=np.ones_like(b);pos=compute(b,x,obs,c,valid)['colours']['0'];assert pos['worsened_blocks_positive']==4 and pos['block_equal_weight_mean_difference']==1 and pos['bootstrap_sensitivity_2_5_97_5_percent']==[1,1]
 neg=compute(x,b,obs,c,valid)['colours']['0'];assert neg['improved_blocks_negative']==4 and neg['block_equal_weight_mean_difference']==-1 and neg['bootstrap_sensitivity_2_5_97_5_percent']==[-1,-1]
 assert zero['colours']['1']['nonempty_blocks']==0 and zero['colours']['1']['empty_blocks']==4
 return {'zero_equal':True,'positive_four_blocks':True,'negative_four_blocks':True,'empty_colour_excluded':True}
def main():
 paths=[Path(__file__)]+[SRC/n/'linear.npz' for n in NAMES]; hashes={str(p):sha(p) for p in paths};spec={'version':'0.1.0','inputs':'saved _DSF4124 factorial ROIs only','contrast':'absolute CFA residual both minus legacy; residual relative to mosaic*wb[cfa], empirical valid sites only','block':'fixed non-overlapping 24x24 ROI-aligned, complete blocks only, empty color blocks excluded; all-ROI pixel MAE separate','resampling':'2000 bootstrap resamples of nonempty block mean differences, equal block weighting, RNG numpy default_rng(seed+colour), reset per ROI','seed':SEED,'interval_percentiles':[2.5,97.5],'scope':'descriptive resampling sensitivity interval; spatial dependence remains, selected ROIs from one image; no 95% coverage/population CI, p-values, or adoption decision'};(O/'manifest.json').write_text(json.dumps({'spec':spec,'input_sha256':hashes},indent=2,ensure_ascii=False)+'\n');test=fixture();results={}
 for name in NAMES:
  with np.load(SRC/name/'linear.npz') as z:d={k:z[k] for k in ('legacy','both','mosaic','cfa','valid','wb')}
  c=d['cfa'];obs=d['mosaic']*d['wb'][c];base=np.take_along_axis(d['legacy'],c[...,None],-1)[...,0];new=np.take_along_axis(d['both'],c[...,None],-1)[...,0];results[name]=compute(base,new,obs,c,d['valid'])
 assert hashes=={str(p):sha(p) for p in paths};(O/'results.json').write_text(json.dumps({'fixture':test,'input_hashes_unchanged':True,'regions':results},indent=2,allow_nan=False)+'\n');print(json.dumps(results))
if __name__=='__main__':main()
