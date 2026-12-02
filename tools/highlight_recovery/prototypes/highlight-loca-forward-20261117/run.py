"""v0.1.0: fixed four-case X-Trans forward-model LoCA diagnostic."""
import json,hashlib,subprocess,sys,traceback
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw
ROOT=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import highlight_trial_native as native
from evaluate_sun_no_rb import apply
from evaluate_loca_ratio_control import load
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
from evaluate_luminance_detail import encode
OUT=Path('/Users/uniuyuni/Prototype/highlight-loca-forward-20261117');BASE=Path('/Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115');MAN=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json');REF=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz');PREFIX=ROOT/'.pixi/libraw-install'; N=192; THR=.5; NAMES=('legacy','skip_only','floor_only','both');COEF=np.array([.2126,.7152,.0722]);WB=np.ones(4,np.float32)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,a):p.write_text(json.dumps(a,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def calc(img,target,m):
 iy=img@COEF;ty=target@COEF;ok=m&(iy>1e-8)&(ty>1e-8);d=img[ok]/iy[ok,None]-target[ok]/ty[ok,None]
 return {'mask_count':int(m.sum()),'positive_Y_count':int(ok.sum()),'direction_mae':float(abs(d).mean()) if d.size else None,'Y_mae':float(abs(iy[m]-ty[m]).mean()) if m.any() else None,'G_mae':float(abs(img[...,1][m]-target[...,1][m]).mean()) if m.any() else None}
def stats(img,mosaic,cfa,valid,mask):
 e=np.take_along_axis(img,cfa[...,None],-1)[...,0]-mosaic;out={}
 for c in range(3):
  a=np.abs(e[mask&valid&(cfa==c)]);out[str(c)]={'count':int(a.size),'mae':float(a.mean()) if a.size else None,'p95':float(np.quantile(a,.95)) if a.size else None,'max':float(a.max()) if a.size else None}
 return out
HELPER=r'''#include <libraw/libraw.h>
#include <cstdio>
int main(int argc,char**argv){if(argc!=2)return 1;LibRaw r;if(r.open_file(argv[1]))return 2;if(r.imgdata.idata.filters!=9)return 3;for(int y=0;y<6;y++)for(int x=0;x<6;x++){int c=r.COLOR(y,x);std::printf("%d%c",c==3?1:c,x==5?'\n':' ');}return 0;}
'''
def main():
 entry=next(e for e in json.loads(MAN.read_text())['existing_test_raws'] if e['name']=='_DSF4124');raw=Path(entry['path']);lib=Path(native.bridge()._name); paths=[Path(__file__),MAN,raw,REF,lib,ROOT/'scripts/highlight_trial_native.py',ROOT/'scripts/evaluate_sun_no_rb.py',ROOT/'scripts/highlight_chroma_frame.py',ROOT/'scripts/highlight_chroma_field.py',ROOT/'scripts/highlight_gate_trials.py',ROOT/'scripts/evaluate_highlight_masked_rgb.py']+[BASE/(n+'.dylib') for n in NAMES];hashes={str(p):sha(p) for p in paths};assert hashes[str(raw)]==entry['sha256']; maximum=float(np.load(REF)['maximum']);assert maximum>0
 spec={'version':'0.1.0','size':[N,N],'scenes':{'neutral':{'dark':[.2,.2,.2],'bright':[1.5,1.5,1.5]},'magenta':{'dark':[.2,.2,.2],'bright':[1.5,.8,1.5]}},'edge_x':96,'PSF':{'common':[1,1,1],'chromatic':[2,1,2]},'blur':'scipy gaussian_filter, mode reflect, truncate 4','ideal':'all channels sigma=1 RGB before sampling, same for both PSF cases','sensor':'per-channel sigma RGB prior to sample/clip','sampling':'LibRaw COLOR(y,x), map code3 to G exactly as trial_demosaic','clip':'white 1; no black or noise; saturation mask is sampled preclip >=1','threshold':THR,'demosaic':'existing CPU trial_demosaic WB1, normalization maximum from existing _DSF3426 reference','eval_band':'y[12:180], x[80:112], excluding ideal RGB all >=1; count sensor all-saturated separately','policies':list(NAMES),'stages':'before,phase2,phase3,final phase3+headroom/retain+24px field','panel':'one panel 4 rows × 5 columns, central 48x48 nearest 4x, EV -2, exposure1, identity transform','scope':'arbitrary uncalibrated Gaussian model, not measured optical PSF or real camera positive; no search, noise, RAW decode, production changes'};write(OUT/'manifest.json',{'spec':spec,'input_sha256':hashes,'normalization_maximum':maximum})
 (OUT/'cfa_color.cpp').write_text(HELPER);exe=OUT/'cfa_color';subprocess.run(['/usr/bin/clang++','-O2',f'-I{PREFIX}/include',str(OUT/'cfa_color.cpp'),f'-L{PREFIX}/lib','-lraw',f'-Wl,-rpath,{PREFIX}/lib','-o',str(exe)],check=True);pat=np.array([int(x) for x in subprocess.check_output([str(exe),str(raw)],text=True).split()],dtype=np.uint8).reshape(6,6);assert set(pat.flat)=={0,1,2};yy,xx=np.indices((N,N));cfa=pat[yy%6,xx%6];libs={n:load(BASE/(n+'.dylib')) for n in NAMES};sentinel=np.empty((8,8,3),np.float32);sentinel[:]=[-.25,.2,1.4];noops={n:bool(np.array_equal(apply(libs[n],sentinel,THR,3),sentinel)) for n in NAMES};assert all(noops.values())
 # Assert identity for direct CFA sampling and clipping, with below/above-white sentinel.
 sample=np.array([[[.2,.4,.6],[1.2,.8,.3]]],np.float32);testcfa=np.array([[1,0]]);sampled=np.take_along_axis(sample,testcfa[...,None],-1)[...,0];assert np.array_equal(sampled,np.array([[.4,1.2]],np.float32));assert np.array_equal(np.minimum(sampled,1),np.array([[.4,1]],np.float32))
 fixtures={'sampling_and_clip':True,'bridge_noop_negative_HDR':noops,'common_psf_neutral_channels_exact':None,'cfa_pattern_libraw_COLOR':pat.tolist(),'cfa_helper_sha256':sha(OUT/'cfa_color.cpp'),'helper_binary_sha256':sha(exe)}; ledger={'status':'running','fixture':fixtures,'cases':{}};write(OUT/'ledger.json',ledger);cv2.setNumThreads(2);canvas=Image.new('RGB',(960,880),(20,20,20));draw=ImageDraw.Draw(canvas);indices={'neutral_common':0,'neutral_chromatic':1,'magenta_common':2,'magenta_chromatic':3}
 for scene in ('neutral','magenta'):
  rgb=np.full((N,N,3),.2,np.float32);rgb[:,96:]=[1.5,1.5,1.5] if scene=='neutral' else [1.5,.8,1.5];ideal=np.stack([gaussian_filter(rgb[...,c],1.,mode='reflect',truncate=4.) for c in range(3)],-1);band=(yy>=12)&(yy<180)&(xx>=80)&(xx<112); mask=band&~(ideal.min(-1)>=1.)
  if scene=='neutral':fixtures['common_psf_neutral_channels_exact']=bool(np.array_equal(ideal[...,0],ideal[...,1]) and np.array_equal(ideal[...,1],ideal[...,2]));assert fixtures['common_psf_neutral_channels_exact']
  for mode in ('common','chromatic'):
   name=scene+'_'+mode
   try:
    sigmas=(1.,1.,1.) if mode=='common' else (2.,1.,2.);sensor=np.stack([gaussian_filter(rgb[...,c],sigmas[c],mode='reflect',truncate=4.) for c in range(3)],-1);raw_cfa=np.take_along_axis(sensor,cfa[...,None],-1)[...,0];mosaic=np.minimum(raw_cfa,1.).astype(np.float32);valid=raw_cfa<1.;before=native.demosaic(mosaic,raw,WB,maximum);assert np.isfinite(before).all();weight=headroom_weight(mosaic,cfa,~valid,np.ones(3));results={};images={'scene':rgb,'ideal':ideal,'sensor':sensor,'mosaic':mosaic,'raw_cfa':raw_cfa,'cfa':cfa,'valid':valid,'evaluation_mask':mask,'weight':weight,'before':before}; commonphase=None
    def measures(a):return {'ideal':calc(a,ideal,mask),'sensor':calc(a,sensor,mask),'cfa':stats(a,mosaic,cfa,valid,mask),'G_below_before':int((a[...,1][mask]<before[...,1][mask]).sum()),'finite':bool(np.isfinite(a).all())}
    results['before']=measures(before)
    for policy in NAMES:
     pre=apply(libs[policy],before,THR,2);post=apply(libs[policy],before,THR,3)
     if commonphase is None:commonphase=pre
     assert np.array_equal(pre,commonphase);masked=masked_recovery(before,post,weight);ret,_=retain_green(before,post,masked,weight);final,field=refine_frame(ret,weight,np.eye(3),prior_weakening=0); assert np.isfinite(final).all();images[policy+'_phase2']=pre;images[policy+'_phase3']=post;images[policy+'_final']=final;delta=np.any(pre!=post,axis=-1);results[policy]={'phase2':measures(pre),'phase3':measures(post),'final':measures(final),'loca_changed_total':int(delta.sum()),'loca_changed_band':int((delta&mask).sum()),'field':field}
    hmask=(before[...,0]>=THR)&(before[...,2]>=THR);coverage={'highlight_total':int(hmask.sum()),'highlight_in_eval':int((hmask&mask).sum()),'eval_count':int(mask.sum()),'ideal_all_saturated_excluded_in_band':int((band&~mask).sum()),'sensor_all_saturated_in_eval':int((mask&(sensor.min(-1)>=1)).sum()),'saturated_cfa_in_eval':int((mask&~valid).sum())};np.savez_compressed(OUT/(name+'.npz'),**images);ledger['cases'][name]={'status':'success','coverage':coverage,'metrics':results}
    row=indices[name];panel=[ideal,sensor,before,images['legacy_final'],images['both_final']]
    for col,(im,label) in enumerate(zip(panel,('ideal','sensor','before','legacy','both'))):
     crop=im[72:120,72:120];p=encode(crop,{'transform':np.eye(3),'exposure':1.,'flip':0},-2).resize((192,192),Image.Resampling.NEAREST);canvas.paste(p,(col*192,row*220+22));draw.text((col*192+3,row*220+4),name+' '+label,fill='white')
   except Exception as e:
    ledger['cases'][name]={'status':'failure','error':str(e),'traceback':traceback.format_exc()}
   write(OUT/'ledger.json',ledger)
 canvas.save(OUT/'comparison.png');ledger['hashes_unchanged']=hashes=={str(p):sha(p) for p in paths};ledger['status']='complete' if len(ledger['cases'])==4 and all(c['status']=='success' for c in ledger['cases'].values()) and ledger['hashes_unchanged'] else 'incomplete';write(OUT/'ledger.json',ledger);print(json.dumps({k:{'status':v['status'],'coverage':v.get('coverage'),'changed':{n:v['metrics'][n]['loca_changed_band'] for n in NAMES} if v['status']=='success' else v['error']} for k,v in ledger['cases'].items()}))
if __name__=='__main__':main()
