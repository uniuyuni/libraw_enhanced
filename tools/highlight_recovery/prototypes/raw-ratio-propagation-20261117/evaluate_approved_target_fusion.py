"""Compare automatic variants with the actual user-approved appearance target."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path(__file__).parent;O=P/'approved-target-fusion-v1';O.mkdir(exist_ok=True)
sys.path[:0]=[str(P),str(R/'scripts')]
from evaluate_highlight_masked_rgb import masked_recovery
from highlight_gate_trials import retain_green
from ratio_predictive import propagate as density
from ratio_fusion import propagate as _fusion
gain=lambda *args:_fusion(*args,y_coeff=np.array([.2126,.7152,.0722])@tr)
from evaluate_sun_no_rb import perimeter
from evaluate_luminance_detail import encode
with np.load(P/'quality-targets/approved-sun-linear.npz') as z:d={k:z[k].copy() for k in z.files}
with np.load(R/'tests/results/original-sun-comparison/linear.npz') as z:before=z['before'].copy();current=z['on'].copy();assert np.array_equal(current,d['original'])
with np.load(R/'tests/results/sun-no-rb-comparison/linear.npz') as z:w=z['weight'][:,634:1146].copy();assert np.array_equal(before,z['before'][:,634:1146])
with np.load('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz') as z:wb=z['wb'].copy();tr=z['transform'].copy();ex=float(z['exposure']);flip=int(z['flip'])
source,_=retain_green(before,current,masked_recovery(before,current,w),w);core=d['core'];target=d['colour-y'];assert np.array_equal(source[core],target[core])
images={'target':target,'control':current};meta={}
for name,fn in [('density',density),('gain',gain)]:
 images[name],meta[name],_=fn(d['mosaic'],d['cfa'],d['valid'],wb,before,source,w,core)
 assert np.isfinite(images[name]).all() and np.array_equal(images[name][core],target[core]);assert np.array_equal(images[name][w==0],source[w==0]);assert (images[name][...,1]>=before[...,1]).all()
coeff=np.array([.2126,.7152,.0722])@tr;affected=d['affected'];report={}
for name,a in images.items():
 y=a@coeff;ty=target@coeff;mask=affected&(y>0)&(ty>0);r=np.take_along_axis(a,d['cfa'][...,None],-1)[...,0]-d['mosaic']*wb[d['cfa']]
 report[name]={'target_RGB_MAE_in_affected':float(abs(a[affected]-target[affected]).mean()),'target_Y_MAE_in_affected':float(abs(y[affected]-ty[affected]).mean()),'target_q_MAE_in_affected':float(abs(a[mask]/y[mask,None]-target[mask]/ty[mask,None]).mean()),'CFA_MAE':[float(abs(r[d['valid']&(d['cfa']==k)]).mean()) for k in range(3)],'core_max_difference_to_target':float(abs(a[core]-target[core]).max()),'peak':float(a.max())}
sectors=perimeter(images,core,tr)
for name,rows in sectors.items():
 valleys=[]
 for bins in rows:
  for i in range(2,len(bins)-1):
   a,b,c=[bins[j]['y_median'] for j in (i-1,i,i+1)]
   if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:valleys.append(float(np.log2(min(a,c)/b)))
 report[name]['valleys']={'count':len(valleys),'max_ev':max(valleys) if valleys else 0}
font=ImageFont.truetype('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc',14);panel=Image.new('RGB',(1200,870),(25,25,25));draw=ImageDraw.Draw(panel)
for row,ev in enumerate((0,-6)):
 for col,(key,label) in enumerate([('target','画質目標：承認済み③'),('gain','自動候補：観測・構造統合'),('density','自動候補：観測密度接続')]):
  im=encode(images[key],{'transform':tr,'exposure':ex,'flip':flip},ev).crop((65,235,165,335)).resize((400,400),Image.Resampling.NEAREST);panel.paste(im,(400*col,435*row+30));draw.text((400*col+4,435*row+5),label+' '+str(ev)+'EV',font=font,fill='white')
panel.save(O/'review.png');np.savez_compressed(O/'arrays.npz',**images,core=core,affected=affected);(O/'results.json').write_text(json.dumps({'report':report,'meta':meta,'source':'original white-averaging ON, exact approved core replay','target_role':'approved appearance, not scene truth'},ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False))
