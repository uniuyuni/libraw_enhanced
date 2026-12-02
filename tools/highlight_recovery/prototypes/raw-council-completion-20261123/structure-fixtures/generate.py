import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True);P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117/raw-reprojection-v1/real/cfa_color');R=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws');paths={'bayer':R/'IMGP1858/IMGP1858.PEF','xtrans':R/'_DSF4124/_DSF4124.RAF'};n=108;y,x=np.indices((n,n));radius=((x-53.5)/29)**2+((y-53.5)/21)**2;light=.20+1.26*np.exp(-radius*.72);base=np.stack([light*1.12,light*.88,light*.67],-1);line=np.exp(-((y-(.47*x+28.2))/0.85)**2);scenes={'ellipse':base,'diagonal_line':base*(1-.34*line[...,None]),'colour_boundary':base*np.where((x<54)[...,None],np.array([1.,1.,1.]),np.array([.67,.99,1.62])),'warm_gradient':base*np.stack([1.06-.12*x/(n-1),.98+.04*x/(n-1),.79+.28*x/(n-1)],-1)};manifest={'description':'Synthetic noiseless direct clipped CFA, four scenes, two sensor patterns and two phases; truth and geometric line mask scoring only. WB=1; threshold=1.','scenes':{}}
for sensor,path in paths.items():
 pattern=np.array([[int(v) for v in row.split()] for row in subprocess.check_output([str(P),str(path)],text=True).splitlines()],np.uint8);assert pattern.shape==(6,6)
 for phase in (0,1):
  cfa=pattern[(y+phase)%6,(x+phase)%6]
  for name,truth in scenes.items():
   raw=np.take_along_axis(truth,cfa[...,None],-1)[...,0];mosaic=np.minimum(raw,1).astype(np.float32);valid=raw<1;key=f'{name}_{sensor}_p{phase}';np.savez_compressed(O/(key+'-input.npz'),mosaic=mosaic,valid=valid,cfa=cfa);np.savez_compressed(O/(key+'-truth.npz'),truth=truth,line_mask=(line>.5) if name=='diagonal_line' else np.zeros((n,n),bool),object_boundary=(abs(x-53.5)<1) if name=='colour_boundary' else np.zeros((n,n),bool));manifest['scenes'][key]={'sensor':sensor,'phase':[phase,phase],'cfa_reader_COLOR_verified':True,'clipped_count':int((~valid).sum()),'input_sha256':hashlib.sha256((O/(key+'-input.npz')).read_bytes()).hexdigest(),'truth_sha256':hashlib.sha256((O/(key+'-truth.npz')).read_bytes()).hexdigest()}
(O/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({k:v['clipped_count'] for k,v in manifest['scenes'].items()}))
