"""v0.1.0: fixed pre-LoCA neighbourhood diagnostic; no output correction."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/Users/uniuyuni/PythonProjects/ShadeWave'); SRC=ROOT/'tests/results/rb-blend-support-v1'; OUT=Path('/Users/uniuyuni/Prototype/highlight-council-loca-support-20261115')
CASES={'sun':('_DSF3426',None),'petals':('_DSF4124',None),'leaves':('_DSF4124',None),'true_magenta':('true_magenta',.5),'colour_boundary':('colour_boundary',.5)}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def audit(b,p,t):
 assert b.dtype==p.dtype==np.float32 and b.shape==p.shape and b.ndim==3 and b.shape[2]==3
 t=np.float32(t); h,w=b.shape[:2]; hi=(b[:,:,0]>=t)&(b[:,:,2]>=t); interior=np.zeros((h,w),bool);interior[2:-2,2:-2]=True
 lum=np.maximum(p[:,:,0],np.maximum(p[:,:,1],p[:,:,2])); localmax=np.zeros((h-4,w-4),np.float32);localmin=np.full_like(localmax,np.finfo(np.float32).max)
 for dy in (-1,0,1):
  for dx in (-1,0,1):
   a=lum[2+dy:h-2+dy,2+dx:w-2+dx];localmax=np.maximum(localmax,a);localmin=np.minimum(localmin,a)
 rb=np.float32(.5)*(p[2:-2,2:-2,0]+p[2:-2,2:-2,2]);g=p[2:-2,2:-2,1]
 gate=hi[2:-2,2:-2]&(lum[2:-2,2:-2]>=t*np.float32(.9))&((localmax-localmin)>=np.float32(.015))&(rb>g*np.float32(1.04))
 ys,xs=np.nonzero(gate);ys+=2;xs+=2; n=len(ys);s=np.zeros(n,np.float64);ws=np.zeros(n,np.float64)
 for dy in range(-2,3):
  for dx in range(-2,3):
   q=p[ys+dy,xs+dx]; qrb=np.float32(.5)*(q[:,0]+q[:,2]); ql=np.maximum(q[:,0],np.maximum(q[:,1],q[:,2])); ok=(ql>=t*np.float32(.75))&(qrb>np.float32(1e-6)); ratio=np.zeros(n,np.float32);np.divide(q[:,1],qrb,out=ratio,where=ok);ok &= (ratio>=np.float32(.7))&(ratio<=np.float32(1.35)); weight=1./(1+abs(dx)+abs(dy));s[ok]+=ratio[ok].astype(np.float64)*weight;ws[ok]+=weight
 has=ws>0;r=np.zeros(n,np.float32);r[has]=(s[has]/ws[has]).astype(np.float32); prb=np.float32(.5)*(p[ys,xs,0]+p[ys,xs,2]);pg=p[ys,xs,1]; old=np.where(has,np.clip(r,np.float32(.95),np.float32(1.08)),np.float32(1));lim=np.minimum(r,np.float32(1.08));oldg=prb*old;limg=prb*lim
 def signs(v):return {'negative':int((v<0).sum()),'zero':int((v==0).sum()),'positive':int((v>0).sum()),'min':float(v.min()) if len(v) else None,'max':float(v.max()) if len(v) else None}
 counts={'highlight':int(hi.sum()),'boundary_excluded':int((hi&~interior).sum()),'local_gate_ratio_search':n,'missing':int((~has).sum()),'ratio_below_095':int((has&(r<np.float32(.95))).sum()),'ratio_095_through_108':int((has&(r>=np.float32(.95))&(r<=np.float32(1.08))).sum()),'ratio_above_108':int((has&(r>np.float32(1.08))).sum())}
 assert counts['missing']+counts['ratio_below_095']+counts['ratio_095_through_108']+counts['ratio_above_108']==n
 return {'counts':counts,'missing_old_target_minus_current_G':signs((oldg-pg)[~has]),'supported_old_target_minus_limited_target':signs((oldg-limg)[has]),'positive_g_missing_old':int(((oldg-pg)>0).sum()),'positive_g_missing_supported_limited':int(((limg-pg)[has]>0).sum())},(ys,xs,has,r,oldg,limg)
def scalar(b,p,t,y,x):
 t=np.float32(t); f=np.float32
 if not (b[y,x,0]>=t and b[y,x,2]>=t and y>=2 and y<p.shape[0]-2 and x>=2 and x<p.shape[1]-2):return None
 z=p[y,x]; l=max(z); loc=[max(p[y+dy,x+dx]) for dy in (-1,0,1) for dx in (-1,0,1)]; mx=max(f(0),*loc);mn=min(loc);rb=f(f(.5)*f(z[0]+z[2]))
 if l<f(t*f(.9)) or f(mx-mn)<f(.015) or rb<=f(z[1]*f(1.04)):return None
 total=0.;weight=0.
 for dy in range(-2,3):
  for dx in range(-2,3):
   q=p[y+dy,x+dx]; qr=f(f(.5)*f(q[0]+q[2]));ql=max(q)
   if ql<f(t*f(.75)) or qr<=f(1e-6):continue
   ratio=f(q[1]/qr)
   if ratio<f(.7) or ratio>f(1.35):continue
   w=1./(1+abs(dx)+abs(dy));total+=float(ratio)*w;weight+=w
 r=f(total/weight) if weight>0 else None
 return r

def fixtures():
 # Neighbours are uniform, center fails support; expected weighted ratio is exact constant.
 for val,category in [(.5,'missing'),(.8,'ratio_below_095'),(1.2,'ratio_above_108')]:
  b=np.zeros((7,7,3),np.float32);b[3,3]=[1,.5,1];b[0,0]=[1,.5,1]
  p=np.empty_like(b);p[:]=[1,val,1];p[3,3]=[1,.5,1];p[2,2]=[.8,.5,.8];p[0,0]=[-.25,.1,2];before=b.copy();saved=p.copy();out,detail=audit(b,p,.5)
  assert out['counts']['highlight']==2 and out['counts']['boundary_excluded']==1 and out['counts'][category]==1
  if val==.8:assert abs(float(detail[3][0])-.8)<1e-6
  if val==1.2:assert abs(float(detail[3][0])-1.2)<1e-6 and detail[4][0]==detail[5][0]
  assert np.array_equal(b,before) and np.array_equal(p,saved)
 return 'passed: unsupported, floor, cap, 2px boundary, negative/HDR unchanged'

def main():
 paths=[Path(__file__),SRC/'results.json',SRC/'bridge/ablation.cpp',ROOT/'scripts/audit_rb_blend_support.py']+[SRC/n/'maps.npz' for n in CASES]
 hashes={str(p):sha(p) for p in paths};j=json.loads((SRC/'results.json').read_text()); thresholds={n:(float(j['cases'][source]['global']['threshold']) if t is None else t) for n,(source,t) in CASES.items()}
 spec={'version':'0.1.0','cases':list(CASES),'thresholds':thresholds,'synthetic_threshold_source':'scripts/audit_rb_blend_support.py fixed 0.5','highlight':'before R>=threshold and B>=threshold','boundary':'exclude 2 pixels each ROI edge','gate':'ablation.cpp local maximum, 3x3 contrast, RB/G','support':'fixed rb_added 5x5, same gates and float32 ratio, float64 weighted sum, float32 cast','ratio_categories':'missing; [0.70,0.95); [0.95,1.08]; (1.08,1.35]','target':'missing old target-current G; supported old target-limited target, before alpha; no correction','scope':'ROI from full-frame stage; fixed neighbourhood, not in-place trajectory; no RAW decode; no alpha or global ratio recomputation'}
 manifest={'spec':spec,'sha256_before':hashes};(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
 fixture=fixtures();results={}
 for n in CASES:
  with np.load(SRC/n/'maps.npz') as z:b=z['before'];p=z['rb_added']
  before=b.copy();saved=p.copy();v,d=audit(b,p,thresholds[n]); ys,xs,has,r,*_=d; indices=np.unique(np.linspace(0,len(ys)-1,min(12,len(ys)),dtype=int)) if len(ys) else []
  for i in indices:
   rr=scalar(b,p,thresholds[n],int(ys[i]),int(xs[i]));assert (rr is None)==(not has[i]);assert rr is None or rr==r[i],(n,i,rr,r[i])
  assert np.array_equal(b,before) and np.array_equal(p,saved);v['independent_scalar_sample_count']=len(indices);results[n]=v
 assert hashes=={str(p):sha(p) for p in paths}
 (OUT/'results.json').write_text(json.dumps({'version':'0.1.0','fixture':fixture,'hashes_unchanged':True,'cases':results},indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 print(json.dumps(results,ensure_ascii=False))
if __name__=='__main__':main()
