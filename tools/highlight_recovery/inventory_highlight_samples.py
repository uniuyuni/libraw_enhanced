#!/usr/bin/env python3
"""Read-only metadata and embedded preview inventory for the added RAW samples."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import csv, io, json, subprocess
import numpy as np
import libraw_enhanced as lre
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

BASE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw')
OUT=BASE/'outputs/added-samples-inventory'
FIELDS=['FileName','Model','DateTimeOriginal','ImageSize','RawImageSize','CFARepeatPatternDim','CFAPattern','ExposureTime','FNumber','ISO','ExposureCompensation','WhiteBalance','WhiteBalanceFineTune','ColorTemperature','Orientation']

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 records=json.loads((BASE/'inputs/raw-testset.json').read_text())['added_samples']
 files=[r['path'] for r in records['raw']]
 data=json.loads(subprocess.check_output(['exiftool','-j',*['-'+k for k in FIELDS],*files]))
 bypath={r['SourceFile']:r for r in data}
 helper=_paths.SHADEWAVE/'tests/results/highlight_recovery_v3/cache/sensor_metadata'
 if not helper.is_file(): raise RuntimeError('sensor_metadata executable missing')
 sheet=Image.new('RGB',(1200,4*270),(27,27,27)); d=ImageDraw.Draw(sheet)
 for i,path in enumerate(files):
  record=bypath[path]
  meta=json.loads(subprocess.check_output([str(helper),path])); pat=np.asarray(meta['raw_pattern']); period=meta['period']
  with lre.imread(path) as raw:
   sz=raw.sizes; a=np.asarray(raw.raw_image).reshape(sz.raw_height,sz.raw_width)
   y0,x0=meta['top_margin'],meta['left_margin']; h,w=meta['height'],meta['width']; hist=[np.zeros(65536,np.int64) for _ in range(3)]
   for yy in range(period):
    for xx in range(period):
     c=int(pat[(y0+yy)%period,(x0+xx)%period]); v=a[y0+yy:y0+h:period,x0+xx:x0+w:period]
     hist[c] += np.bincount(v.ravel(),minlength=65536)
   channel_stats={}
   for c,name in enumerate('RGB'):
    hh=hist[c]; hi=np.flatnonzero(hh); white=meta['white']; floor=int(np.ceil(.99*white)); top=hh[floor:white+1]
    channel_stats[name]={'max':int(hi[-1]),'fraction_at_or_above_99pct_nominal_white':float(hh[floor:].sum()/hh.sum()),'top_range_mode':int(floor+np.argmax(top)) if top.sum() else None,'top_range_mode_count':int(top.max()) if top.size else 0}
  record['libraw_metadata']=meta; record['raw_channel_stats']=channel_stats
  record['CFARepeatPatternDim']=f'{period}x{period}'; record['CFAPattern']=json.dumps(pat.tolist(),separators=(',',':'))
  record['RawImageSize']=f'{w}x{h}'; record['nominal_white']=meta['white']; record['raw_channel_stats_json']=json.dumps(channel_stats,separators=(',',':'))
  record['reference_jpeg']=next((r['path'] for r in records['jpeg'] if r['name']==Path(path).stem),None)
  binary=subprocess.check_output(['exiftool','-b','-PreviewImage',path])
  if not binary: raise RuntimeError('No embedded preview: '+path)
  with Image.open(io.BytesIO(binary)) as im:
   im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((385,235),Image.Resampling.LANCZOS)
   x=(i%3)*400+(400-im.width)//2; y=(i//3)*270
   sheet.paste(im,(x,y)); d.text(((i%3)*400+8,y+239),Path(path).stem+' | '+str(record.get('Model','')),fill='white')
  record['embedded_preview_size_bytes']=len(binary)
 sheet.save(OUT/'contact-sheet.jpg',quality=90)
 (OUT/'metadata.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
 with (OUT/'metadata.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['SourceFile',*FIELDS,'reference_jpeg','embedded_preview_size_bytes','nominal_white','raw_channel_stats_json'],extrasaction='ignore');w.writeheader();w.writerows(data)
 print('Saved metadata and contact sheet for',len(data),'RAWs')
if __name__=='__main__': main()
