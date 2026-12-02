"""CPU-only replay of original recovery function on full active sensor data."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=_paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
import libraw_enhanced as lre
from cores.sensor_evidence import cfa_crop_pattern
import highlight_trial_native as native
from evaluate_luminance_detail import encode

RAW=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/highlight recovery/_DSF3426.RAF')
PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')
ABL=ROOT/'tests/results/sun-neutralisation-ablation'
SUN=ROOT/'tests/results/sun-no-rb-comparison/linear.npz'
META=ROOT/'tests/results/sensor-evidence/xtrans-metadata.json'
OUT=ROOT/'tests/results/original-sun-comparison'
FONT='/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def compare(a,b):
 d=np.abs(a.astype(np.float64)-b.astype(np.float64))
 return {'exact':bool(np.array_equal(a,b)),'max_abs':float(d.max()),'p99_abs':float(np.quantile(d,.99)),'mean_abs':float(d.mean())}

def main():
 paths=[RAW,PROBE,ABL/'results.json',ABL/'linear.npz',SUN,META,Path(__file__),ROOT/'scripts/highlight_trial_native.py',ROOT/'external/libraw_enhanced/core/libraw_wrapper.cpp',ROOT/'external/libraw_enhanced/core/cpu_accelerator.cpp',ROOT/'external/libraw_enhanced/core/camera_matrices.cpp']
 hashes={str(p):sha(p) for p in paths};g=json.loads(META.read_text())['native']['geometry']
 threshold=json.loads((ABL/'results.json').read_text())['threshold']
 with np.load(PROBE) as p:
  box=list(map(int,p['box']));wb3=p['wb'].copy();black=p['black_levels'].copy();maximum=float(p['maximum']);transform=p['transform'].copy();exposure=float(p['exposure']);flip=int(p['flip']);cached_cfa=p['cfa'].copy();cached_raw=p['mosaic'].copy()
 wb=np.array([wb3[0],wb3[1],wb3[2],wb3[1]],np.float32)
 region=(g['top_margin'],g['left_margin'],g['active_height'],g['active_width'])
 start=time.monotonic();obs=lre.read_sensor_observation(str(RAW),region=region)
 geom=obs['metadata']['geometry']
 if any(geom[k]!=g[k] for k in ('top_margin','left_margin','active_height','active_width')):raise ValueError('geometry differs')
 cfa=cfa_crop_pattern(np.asarray(geom['active_origin_pattern'],np.uint8),0,0,*region[2:]);mapping=np.array([0,1,2,1],np.uint8);cfa3=mapping[cfa];del cfa
 y,x,h,w=box;sl=np.s_[y:y+h,x:x+w]
 mosaic=(obs['raw_dn'].astype(np.float32)-black[cfa3])/maximum
 rawdiff=compare(mosaic[sl],cached_raw)
 if not np.array_equal(cfa3[sl],cached_cfa) or rawdiff['max_abs']>1e-6:raise ValueError('RAW/CFA cache mismatch')
 del obs,cfa3
 before=native.demosaic(mosaic,RAW,wb,maximum);del mosaic
 with np.load(SUN) as z, np.load(ABL/'linear.npz') as a:
  bd=compare(before[sl],z['before']);abd=compare(before[sl],a['before']);old=z['old_colour'][:,634:1146].copy();legacy=a['legacy'].copy()
 if bd['max_abs']>1e-5 or abd['max_abs']>1e-5:raise ValueError(f'before replay mismatch {bd} {abd}')
 off=native.recover(before,threshold,white_average=False);offdiff=compare(off[sl],legacy)
 if offdiff['max_abs']>1e-5:raise ValueError(f'legacy OFF mismatch {offdiff}')
 on=native.recover(before,threshold,white_average=True)
 crop=np.s_[y:y+h,x+634:x+1146];arrays={'before':before[crop].copy(),'on':on[crop].copy(),'off':off[crop].copy(),'trial3':old}
 del before,on,off,legacy
 OUT.mkdir(parents=True,exist_ok=True);np.savez_compressed(OUT/'linear.npz',**arrays)
 labels={'before':'復元なし','on':'元処理・白均しON','off':'元処理・白均しOFF','trial3':'こちらの試作③'}
 params={'transform':transform,'exposure':exposure,'flip':flip}
 for ev in (0,-6):
  ims=[encode(arrays[k],params,ev) for k in labels];font=ImageFont.truetype(FONT,18);ww=max(i.width for i in ims);hh=max(i.height for i in ims)
  panel=Image.new('RGB',(ww*2+60,2*(hh+50)+20),'#202125');draw=ImageDraw.Draw(panel)
  for i,(key,im) in enumerate(zip(labels,ims)):
   xx=20+(i%2)*(ww+20);yy=15+(i//2)*(hh+50);draw.text((xx,yy),labels[key],font=font,fill='white');panel.paste(im,(xx,yy+30))
  panel.save(OUT/f'comparison-{ev}.png')
 if hashes!={str(p):sha(p) for p in paths}:raise RuntimeError('input changed')
 result={'scope':'original CPU colour recovery function only; not complete app decode or all settings','raw_sha256':hashes,'sources_unchanged':True,'raw_region':region,'probe_box_active':box,'crop_relative_to_probe':[0,634,192,512],
         'recovery_function_git_head':'e9debe501d87f5a6d6ccff4267e08eb6ee45c3b3', 'recovery_function_sha256':'4ef962dd2b4ed30bb6a2d2abe932ec6f518ce7618b5e185adc11b45db35a5c94', 'threshold':threshold,'wb4':wb.tolist(),'raw_cfa_match':True,'normalized_mosaic_comparison':rawdiff,'before_vs_sun':bd,'before_vs_ablation':abd,'off_vs_ablation_legacy':offdiff,'elapsed_seconds':time.monotonic()-start,
         'labels':labels,'display':'same transform/exposure; 0 EV tone-mapped and -6 EV linear display; probe orientation applied','note':'white averaging is computed over the full active frame; output is cropped afterward'}
 (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
