import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True);exe=Path.home() / 'Prototype/raw-ratio-propagation-20261117/raw-reprojection-v1/real/cfa_color';root=Path.home() / 'Documents/Codex/2026-11-14/raw/inputs/existing-test-raws';paths={'bayer':root/'IMGP1858/IMGP1858.PEF','xtrans':root/'_DSF4124/_DSF4124.RAF'};n=120;y,x=np.indices((n,n));dx=x-59.5;dy=y-58.;r2=(dx/30)**2+(dy/24)**2;blob=np.exp(-r2*.77);wavelength=np.stack([.18+1.22*np.exp(-r2*.57),.18+1.14*np.exp(-r2*.86),.18+1.10*np.exp(-r2*1.18)],-1);bg=.12+.36*x/(n-1)+.12*y/(n-1);directional=np.stack([bg+.98*blob,bg*.86+.92*blob,bg*.71+.87*blob],-1);line=np.exp(-((y-(.37*x+36.5))/1.1)**2);weak=directional*(1-.16*line[...,None]);object_brightness=.22+1.10*np.exp(-((dx/39)**2+(dy/28)**2)*.8);warm=np.stack([object_brightness*(1.16-.08*x/n),object_brightness*(.85+.06*x/n),object_brightness*(.57+.12*x/n)],-1);scenes={'wavelength_radius':wavelength,'directional_background':directional,'weak_diagonal_line':weak,'warm_object':warm};manifest={'description':'Independent noiseless direct-CFA test; threshold 1, WB 1; ground truth is scoring-only.','cases':{}}
for sensor,path in paths.items():
 p=np.array([[int(v) for v in row.split()] for row in subprocess.check_output([str(exe),str(path)],text=True).splitlines()],np.uint8);assert p.shape==(6,6)
 for phase in (0,1):
  cfa=p[(y+phase)%6,(x+phase)%6]
  for name,truth in scenes.items():
   raw=np.take_along_axis(truth,cfa[...,None],-1)[...,0];valid=raw<1;mosaic=np.minimum(raw,1).astype(np.float32);key=f'{name}_{sensor}_p{phase}';i=O/(key+'-input.npz');t=O/(key+'-truth.npz');np.savez_compressed(i,mosaic=mosaic,cfa=cfa,valid=valid);np.savez_compressed(t,truth=truth,line_mask=(line>.5) if name=='weak_diagonal_line' else np.zeros((n,n),bool));manifest['cases'][key]={'CFA_pattern_reader_COLOR':p.tolist(),'phase':[phase,phase],'clipped':int((~valid).sum()),'input_sha256':hashlib.sha256(i.read_bytes()).hexdigest(),'truth_sha256':hashlib.sha256(t.read_bytes()).hexdigest()}
(O/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print({k:v['clipped'] for k,v in manifest['cases'].items()})
