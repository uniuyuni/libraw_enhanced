"""v0.1.0 Full bridge synthetic response / non-identifiability diagnostic."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from evaluate_sun_no_rb import apply
from evaluate_loca_ratio_control import load
SRC=Path('/Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115');OUT=Path('/Users/uniuyuni/Prototype/highlight-loca-identifiability-20261115');NAMES=('legacy','skip_only','floor_only','both');Y=np.array([.2126,.7152,.0722]);THRESHOLD=.5

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def metrics(a,t,m):
 aa=a[m].astype(np.float64);tt=t[m].astype(np.float64);ay=aa@Y;ty=tt@Y; assert (ay>0).all() and (ty>0).all()
 return {'color_direction_mae':float(np.mean(abs(aa/ay[:,None]-tt/ty[:,None]))),'Y_mae':float(np.mean(abs(ay-ty))),'G_mae':float(np.mean(abs(aa[:,1]-tt[:,1])))}
def main():
 paths=[Path(__file__),ROOT/'scripts/evaluate_sun_no_rb.py',ROOT/'scripts/evaluate_loca_ratio_control.py']+[SRC/(n+'.dylib') for n in NAMES];hs={str(p):sha(p) for p in paths};spec={'version':'0.1.0','dimensions':[64,64],'threshold':THRESHOLD,'observation':'background [0.35]*3; reference [0.8,0.6,0.8] rows 4:16 cols 4:16; central [1.2,0.65,1.2] rows 20:44 cols 20:44','truth_A':'central neutral [1.2,1.2,1.2], same other pixels','truth_B':'same as observed, central is true magenta','score':'central 24x24 only, fixed linear sRGB Y weights, abs Y, G and RGB/Y directional MAE','policies':list(NAMES),'bridge':'phase3 full original G/RB stages plus LoCA; phase2 scored as pre-LoCA control; same initial observation for all truth cases','nonphysical':'arbitrary RGB model; no CFA mosaic or lens/LoCA physics; no camera calibration; missing same observation ambiguity does not show real scene truth','outputs':'JSON only; no grid or product changes'};(OUT/'manifest.json').write_text(json.dumps({'spec':spec,'sha256_before':hs},indent=2)+'\n')
 b=np.empty((64,64,3),np.float32);b[:]=.35;b[4:16,4:16]=[.8,.6,.8];b[20:44,20:44]=[1.2,.65,1.2];neutral=b.copy();neutral[20:44,20:44]=[1.2]*3;magenta=b.copy();mask=np.zeros((64,64),bool);mask[20:44,20:44]=1
 # Hand-calculated exact identity and G difference in the scored region.
 assert np.array_equal(b,magenta) and np.allclose((neutral-b)[mask],[0,.55,0],atol=1e-7)
 sentinel=np.empty((8,8,3),np.float32);sentinel[:]=[-.25,.2,1.4];before=b.copy(); results={'observation':{'neutral':metrics(b,neutral,mask),'magenta':metrics(b,magenta,mask)}}; noops={};stages={}
 for n in NAMES:
  dll=load(SRC/(n+'.dylib'));noops[n]=bool(np.array_equal(apply(dll,sentinel,THRESHOLD,3),sentinel));assert noops[n];pre=apply(dll,b,THRESHOLD,2);post=apply(dll,b,THRESHOLD,3);assert np.isfinite(pre).all() and np.isfinite(post).all() and np.array_equal(before,b);stages[n]=(pre,post);diff=post-pre;results[n]={'phase2':{'neutral':metrics(pre,neutral,mask),'magenta':metrics(pre,magenta,mask)},'phase3':{'neutral':metrics(post,neutral,mask),'magenta':metrics(post,magenta,mask)},'LoCA_phase3_minus_phase2':{'central_changed_pixels':int(np.any(diff[mask]!=0,axis=-1).sum()),'full_changed_pixels':int(np.any(diff!=0,axis=-1).sum()),'central_max_abs':float(abs(diff[mask]).max())}}
 assert all(np.array_equal(stages['legacy'][0],stages[n][0]) for n in NAMES);assert hs=={str(p):sha(p) for p in paths};out={'fixture':{'observation_equals_magenta_truth':True,'central_neutral_minus_observed_G':float((neutral-b)[mask][:,1].mean()),'phase2_exact_common':True,'bridge_noop_negative_HDR':noops},'hashes_unchanged':True,'results':results};(OUT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
