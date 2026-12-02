import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,binary_dilation
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).parent;R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');sys.path[:0]=[str(O),str(P),str(R/'scripts')]
from ratio_fusion_once import propagate
from evaluate_sun_no_rb import perimeter
from evaluate_luminance_detail import encode
from export_highlight_recovery_gallery import orient
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
report={};allimages={}
for name in ('sun','flower_petals'):
 with np.load(O/'replay'/name/'inputs.npz') as z:d={k:z[k].copy() for k in z.files}
 with np.load(O/'replay'/name/'result.npz') as z:old=z['ratio'].copy();base=z['base'].copy()
 previous=json.loads((O/'small-results.json').read_text()) if (O/'small-results.json').exists() else {}
 cache_ok=(previous.get('once_code_sha256')==sha(O/'ratio_fusion_once.py') and previous.get(name,{}).get('input_sha256')==sha(O/'replay'/name/'inputs.npz') and (O/(name+'-once.npz')).exists())
 if cache_ok:
  with np.load(O/(name+'-once.npz')) as cached:once=cached['once'].copy()
  meta=previous[name]['once_meta']
 else:
  once,meta,_=propagate(*[d[k] for k in ('mosaic','cfa','valid','wb','before','base','weight','core')],y_coeff=d['y_coeff'])
 images={'base':base,'current':old,'once':once};np.savez_compressed(O/(name+'-once.npz'),once=once)
 texturepath=O/(name+'-poisson-texture.npz')
 if texturepath.exists():
  with np.load(texturepath) as z:images['texture']=z['texture'].copy()
 supportpath=O/(name+'-texture-support-v2.npz')
 if supportpath.exists():
  with np.load(supportpath) as z:images['support']=z['texture_support'].copy()
 displaypath=O/(name+'-texture-display-support.npz')
 if displaypath.exists():
  with np.load(displaypath) as z:images['display']=z['texture_support'].copy()
 quadraticpath=O/(name+'-texture-quadratic-support.npz')
 if quadraticpath.exists():
  with np.load(quadraticpath) as z:images['quadratic']=z['texture_support'].copy()
 coeff=d['y_coeff'];by=base@coeff;roi=d['roi'];use=roi&(d['weight']>0)&~d['core'];target=None
 if name=='sun':
  with np.load(P/'quality-targets/approved-sun-linear.npz') as z:target=z['colour-y'].copy();affected=z['affected'].copy()
  assert np.array_equal(base[d['core']],target[d['core']]);images['target']=target
 results={}
 for key,im in images.items():
  lum=im@coeff;hf=lum-gaussian_filter(lum,1);gy,gx=np.gradient(lum);bgy,bgx=np.gradient(by)
  def corr(a,b):
   return float(np.corrcoef(a,b)[0,1]) if a.size>1 and np.std(a)>0 and np.std(b)>0 else None
  residual=np.take_along_axis(im,d['cfa'][...,None],-1)[...,0]-d['mosaic']*d['wb'][d['cfa']]
  met={'HF_rms':float(np.sqrt(np.mean(hf[use]**2))),'grad_corr_yx':[corr(gy[use],bgy[use]),corr(gx[use],bgx[use])],'CFA_MAE':[float(abs(residual[roi&d['valid']&(d['cfa']==k)]).mean()) for k in range(3)],'finite':bool(np.isfinite(im).all()),'peak':float(im.max()),'core_changed':int(np.any(im!=base,axis=-1)[d['core']].sum()),'outside_changed':int(np.any(im!=base,axis=-1)[d['weight']==0].sum()),'active_G_below':int((im[...,1][use]<d['before'][...,1][use]).sum())}
  for axis in (0,1):
   sl0=[slice(None)]*2;sl1=sl0.copy();sl0[axis]=slice(None,-1);sl1[axis]=slice(1,None);sl0=tuple(sl0);sl1=tuple(sl1)
   em=(use[sl0]|use[sl1])&(roi[sl0]&roi[sl1]);de=np.diff(lum-by,axis=axis);met['change_gradient_rms_'+str(axis)]=float(np.sqrt(np.mean(de[em]**2)))
  if target is not None:
   ty=target@coeff;positive=affected&(lum>0)&(ty>0);band=binary_dilation(d['core'],iterations=3)&~d['core'];met.update(target_RGB_MAE=float(abs(im[affected]-target[affected]).mean()),target_Y_MAE=float(abs(lum[affected]-ty[affected]).mean()),target_q_MAE=float(abs(im[positive]/lum[positive,None]-target[positive]/ty[positive,None]).mean()),core_band_RGB_MAE=float(abs(im[band]-target[band]).mean()))
  results[key]=met
 if name=='sun':
  for k,rows in perimeter(images,d['core'],d['transform']).items():
   valleys=[]
   for bins in rows:
    for i in range(2,len(bins)-1):
     a,b,c=[bins[j]['y_median'] for j in (i-1,i,i+1)]
     if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:valleys.append(float(np.log2(min(a,c)/b)))
   results[k]['valleys']={'count':len(valleys),'max_ev':max(valleys) if valleys else 0}
 report[name]={'metrics':results,'once_meta':meta,'input_sha256':sha(O/'replay'/name/'inputs.npz')};allimages[name]=(images,d)
font=ImageFont.truetype('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc',14);panel=Image.new('RGB',(2400,870),(25,25,25));draw=ImageDraw.Draw(panel)
for row,name in enumerate(('sun','flower_petals')):
 images,d=allimages[name];keys=['target' if name=='sun' else 'base','current','once','texture','support','display'];labels=['画質目標：承認済み③' if name=='sun' else '比較元：未修正','前回の候補：未合格','候補：重み一度化','対照：構造重み勾配除去','候補：構造支持の延長','対照：表示中心の構造支点']
 for col,(key,label) in enumerate(zip(keys,labels)):
  if key not in images:continue
  ev=-6 if name=='sun' else 0;image=encode(images[key],{'transform':d['transform'],'exposure':float(d['exposure']),'flip':int(d['flip'])},ev);mask=orient(d['roi'],int(d['flip']));yy,xx=np.where(mask)
  image=image.crop((xx.min(),yy.min(),xx.max()+1,yy.max()+1)).resize((400,400),Image.Resampling.NEAREST);panel.paste(image,(400*col,435*row+30));draw.text((400*col+3,435*row+5),label+' '+str(ev)+'EV',font=font,fill='white')
panel.save(O/'small-review.png');report['limitations']='Fixed saved ROI+halo. HF/correlation to control is structure diagnostic, not scene truth. No causal claim from decomposition or scene truth for petals.';report['code_sha256']=sha(__file__);report['once_code_sha256']=sha(O/'ratio_fusion_once.py');(O/'small-results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));print(json.dumps({name:v['metrics'] for name,v in report.items() if isinstance(v,dict) and 'metrics' in v},indent=2))
