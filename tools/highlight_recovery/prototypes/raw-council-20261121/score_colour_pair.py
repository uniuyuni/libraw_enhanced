import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation,gaussian_filter
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).parent;R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');sys.path.insert(0,str(R/'scripts'))
from evaluate_sun_no_rb import perimeter
from evaluate_luminance_detail import encode
from export_highlight_recovery_gallery import orient
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();report={};pictures={}
for name in ('sun','flower_petals','warm_to_neutral','true_magenta','colour_boundary','no_op'):
 with np.load(O/(name+'-colour-pair.npz')) as z:images={k:z[k].copy() for k in ('current','logG','logPair')}
 with np.load(O/(name+'-colour-pair-inputs.npz')) as z:d={k:z[k].copy() for k in z.files}
 coeff=d['y_coeff'];roi=d.get('roi',np.ones(d['valid'].shape,bool));use=roi&(d['weight']>0)&~d['core'];base=d['base'];by=base@coeff;truth=None;mask=None
 if name=='sun':
  with np.load(P/'quality-targets/approved-sun-linear.npz') as z:truth=z['colour-y'].copy();mask=z['affected'].copy()
  assert np.array_equal(truth[d['core']],base[d['core']]);images['target']=truth
 elif name not in ('flower_petals',):
  with np.load(R/'tests/results/no-rb-synthetic'/(name+'.npz')) as z:truth=z['truth'].copy()
  ty=truth@coeff;mask=binary_dilation(~d['valid'],iterations=8)&(truth.min(-1)<1)&(ty>1e-8)
  for im in images.values():assert np.isfinite(im).all() and ((im@coeff)[mask]>1e-8).all()
 results={}
 for key,im in images.items():
  y=im@coeff;r=np.take_along_axis(im,d['cfa'][...,None],-1)[...,0]-d['mosaic']*d['wb'][d['cfa']];hf=y-gaussian_filter(y,1)
  result={'finite':bool(np.isfinite(im).all()),'peak':float(im.max()),'core_changed':int(np.any(im!=base,axis=-1)[d['core']].sum()),'weight_zero_changed':int(np.any(im!=base,axis=-1)[d['weight']==0].sum()),'CFA_valid_MAE':[float(abs(r[roi&d['valid']&(d['cfa']==k)]).mean()) if (roi&d['valid']&(d['cfa']==k)).any() else None for k in range(3)],'HF_rms_on_active_roi':float(np.sqrt(np.mean(hf[use]**2))) if use.any() else None}
  if truth is not None:
   ty=truth@coeff;positive=mask&(y>0)&(ty>0);result.update(score_count=int(mask.sum()),RGB_MAE=float(abs(im[mask]-truth[mask]).mean()) if mask.any() else None,Y_MAE=float(abs(y[mask]-ty[mask]).mean()) if mask.any() else None,q_MAE=float(abs(im[positive]/y[positive,None]-truth[positive]/ty[positive,None]).mean()) if positive.any() else None)
   if name=='sun':
    band=binary_dilation(d['core'],iterations=3)&~d['core'];result['core_band_RGB_MAE']=float(abs(im[band]-truth[band]).mean())
   elif mask.any():
    err=np.diff(y-ty,axis=1);edge=mask[:,1:]&mask[:,:-1];result['Y_step_error_p95']=float(np.percentile(abs(err[edge]),95)) if edge.any() else None
  results[key]=result
 if name=='sun':
  for k,rows in perimeter(images,d['core'],d['transform']).items():
   vals=[]
   for bins in rows:
    for i in range(2,len(bins)-1):
     a,b,c=[bins[j]['y_median'] for j in (i-1,i,i+1)]
     if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:vals.append(float(np.log2(min(a,c)/b)))
   results[k]['valleys']={'count':len(vals),'max_ev':max(vals) if vals else 0}
 if name in ('sun','flower_petals'):pictures[name]=(images,d)
 report[name]={'metrics':results,'input_sha256':sha(O/(name+'-colour-pair-inputs.npz')),'output_sha256':sha(O/(name+'-colour-pair.npz')),'score_mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest() if mask is not None else None}
font=ImageFont.truetype('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc',14);panel=Image.new('RGB',(1600,1305),(25,25,25));draw=ImageDraw.Draw(panel)
for row,(name,ev) in enumerate((('sun',-6),('flower_petals',0),('flower_petals',-4))):
 images,d=pictures[name];keys=['target' if name=='sun' else 'base','current','logG','logPair'];labels=['画質目標：承認済み③' if name=='sun' else '比較元：未修正','前回候補：線形G密度','対照：対数G密度','候補：対数色対密度']
 for col,(key,label) in enumerate(zip(keys,labels)):
  im=d['base'] if key=='base' else images[key];encoded=encode(im,{'transform':d['transform'],'exposure':float(d['exposure']),'flip':int(d['flip'])},ev);roi=orient(d['roi'],int(d['flip']));yy,xx=np.where(roi);encoded=encoded.crop((xx.min(),yy.min(),xx.max()+1,yy.max()+1)).resize((400,400),Image.Resampling.NEAREST);panel.paste(encoded,(400*col,435*row+30));draw.text((400*col+3,435*row+5),label+' '+str(ev)+'EV',font=font,fill='white')
panel.save(O/'colour-pair-review.png');report['limitations']='Fixed masks. Sun target is approved appearance, not scene radiance. Synthetic truth is scoring-only and excluded from input files. Real CFA residual and HF do not prove scene color. ROI+halo is not full-frame equivalence.';report['code_sha256']=sha(__file__);(O/'colour-pair-score.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));print(json.dumps({n:{k:{s:m[s] for s in ('q_MAE','Y_MAE','RGB_MAE','Y_step_error_p95','core_band_RGB_MAE','CFA_valid_MAE','valleys') if s in m} for k,m in v['metrics'].items()} for n,v in report.items() if isinstance(v,dict)},indent=2))
