"""Add visual review and solar perimeter summaries to generated controls."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from analyze_matched_local_fill import ROIS
from evaluate_local_fill_gallery import sha
from evaluate_sun_no_rb import perimeter
O=ROOT/'tests/results/local-fill-controls-v1';V=ROOT/'tests/results/local-fill-gallery-v2'; names=['new','filled','detail_y','detail_colour','band8','band16','band32']
r=json.loads((O/'results.json').read_text());r['version']='0.1.0';r['script_sha256']=sha(ROOT/'scripts/evaluate_local_fill_controls.py');r['finalizer_sha256']=sha(Path(__file__));r['viewer_sha256']=sha(ROOT/'scripts/local_fill_controls_viewer.html');r['note']='平滑化は対象外・保持中心のゼロlog比も混ぜるため、変化の弱化も含む。'
for case,(x,y,w,h) in ROIS.items():
 folder=O/case;canvas=Image.new('RGB',(600*len(names),640),(25,25,25));draw=ImageDraw.Draw(canvas)
 for i,name in enumerate(names):
  p=Image.open(folder/f'{name}-0.png').convert('RGB').crop((x,y,x+w,y+h)).resize((w*4,h*4),Image.Resampling.NEAREST);p.save(folder/f'{name}-roi-400.png');p.thumbnail((600,600));canvas.paste(p,(i*600,30));draw.text((i*600+5,5),name,fill='white')
 canvas.save(folder/'roi-overview.png')
with np.load(V/'sun/result.npz') as z, np.load(O/'sun/result.npz') as d, np.load(str(Path.home() / 'Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')) as p:
 images={'new':z['new'],'filled':z['filled'],**{n:d[n] for n in names[2:]}};sections=perimeter(images,z['preserved'],p['transform']);v={}
 for name,rows in sections.items():
  depths=[]
  for bins in rows:
   for i in range(2,len(bins)-1):
    a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
    if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:depths.append(float(np.log2(min(a,c)/b)))
  v[name]={'count':len(depths),'max_depth_ev':max(depths) if depths else None,'sum_depth_ev':sum(depths)}
 r['cases']['sun']['sun_valleys']=v
(O/'index.html').write_text((ROOT/'scripts/local_fill_controls_viewer.html').read_text());(O/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
