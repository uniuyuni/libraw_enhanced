"""Synthetic-only oracle-Y diagnosis from cached X-Trans experiments."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from cfa_y_constraints import solve, VERSION

ROOT=(_paths.SHADEWAVE / 'tests/results/no-rb-synthetic'); OUT=(_paths.SHADEWAVE / 'tests/results/cfa-y-oracle')
COEF=np.array([.2126,.7152,.0722])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(a):
 a=np.asarray(a); return None if not a.size else {'mean_abs':float(np.mean(abs(a))),'p95_abs':float(np.quantile(abs(a),.95)),'max_abs':float(np.max(abs(a)))}
def main():
 OUT.mkdir(parents=True,exist_ok=False); paths=sorted(ROOT.glob('*.npz')); hashes={str(p):sha(p) for p in paths}
 report={'version':VERSION,'input_sha256':hashes,'code_sha256':{str(p):sha(p) for p in (Path(__file__),Path('scripts/cfa_y_constraints.py'))},'scenes':{}}
 for path in paths:
  with np.load(path) as f: d={k:f[k] for k in f.files}
  truth=d['truth']; dem=d['truth_demosaiced']; valid=d['valid']; core=truth.min(axis=-1)>=1
  near=binary_dilation(~valid,iterations=8)&~core; eligible=valid & ~core & (d['mosaic']>=0)
  record={'valid_nonnegative_excluding_full_saturation':int(eligible.sum()),'previous_boundary_mask_count':int(near.sum()),'candidates':{}}; report['scenes'][path.stem]=record
  folder=OUT/path.stem; folder.mkdir(); arrays={'truth':truth,'truth_demosaiced':dem,'valid_domain':eligible,'boundary_previous':near}
  for name in ('old','new'):
   rgb=d[name].astype(np.float64); methods={'candidate':rgb}; feas={}; excluded={}
   for method,target in [('candidate_y',None),('analytic_y',truth@COEF),('demosaic_y',dem@COEF)]:
    methods[method],feas[method],excluded[method]=solve(rgb,d['mosaic'],d['cfa'],np.ones(3),valid,np.eye(3),target)
    arrays[name+'_'+method+'_feasible']=feas[method]; arrays[name+'_'+method+'_excluded']=excluded[method]
   common=eligible.copy()
   for f in feas.values(): common &= f
   arrays[name+'_common']=common; arrays[name+'_common_boundary']=common&near
   results={}; record['candidates'][name]={'feasibility':{k:{'valid':int(eligible.sum()),'feasible':int((eligible&v).sum()),'infeasible':int((eligible&~v).sum()),'excluded_negative':int(excluded[k].sum())} for k,v in feas.items()},'common':int(common.sum()),'common_boundary':int((common&near).sum()),'methods':results}
   for method,img in methods.items():
    arrays[name+'_'+method]=img; iy=img@COEF; ty=truth@COEF; dy=dem@COEF
    def metrics(mask):
     if not mask.any(): return None
     direction=mask & (iy>1e-8) & (ty>1e-8); md=mask & (iy>1e-8) & (dy>1e-8)
     return {'rgb_mae_truth':float(np.mean(abs(img-truth)[mask])),'y_mae_truth':float(np.mean(abs(iy-ty)[mask])), 'chroma_direction_mae_truth':float(np.mean(abs(img[direction]/iy[direction,None]-truth[direction]/ty[direction,None]))) if direction.any() else None,'rgb_mae_demosaic':float(np.mean(abs(img-dem)[mask])),'y_mae_demosaic':float(np.mean(abs(iy-dy)[mask])), 'chroma_direction_mae_demosaic':float(np.mean(abs(img[md]/iy[md,None]-dem[md]/dy[md,None]))) if md.any() else None,'delta_rgb':stats((img-rgb)[mask]),'max_rgb':float(img[mask].max()),'truth_error_6x6':[[float(np.mean(abs(img-truth)[i::6,j::6][mask[i::6,j::6]])) if mask[i::6,j::6].any() else None for j in range(6)] for i in range(6)]}
    results[method]={'common_valid':metrics(common),'common_boundary':metrics(common&near)}
    for ev in (0,-2,-4):
     for kind in ('color','gray'):
      x=img if kind=='color' else np.repeat(iy[...,None],3,axis=-1)
      x=np.clip(x*2.**ev,0,1); x=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
      Image.fromarray(np.uint8(np.rint(x*255))).save(folder/f'{name}-{method}-{kind}-{ev}.png')
  np.savez_compressed(folder/'diagnostic.npz',**arrays)
 if hashes!={str(p):sha(p) for p in paths}: raise RuntimeError('input changed')
 (OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 (OUT/'index.html').write_text(PAGE)
PAGE='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>合成真値Y診断</title><style>body{background:#222;color:#eee;font:15px system-ui}select{margin:5px;padding:5px}.pair{display:grid;grid-template-columns:1fr 1fr}.pane{height:75vh;overflow:auto}img{image-rendering:pixelated}</style><h1>合成真値Yによる原因分離</h1><p>左：元の候補、右：選択したYと実測CFAを同時拘束。真値Yは合成でのみ使える参考情報です。</p><select id="scene"><option> true_magenta </option><option> warm_to_neutral </option><option> colour_boundary </option><option> no_op </option></select><select id="candidate"><option>new</option><option>old</option></select><select id="method"><option value="analytic_y">解析真値Y</option><option value="demosaic_y">未クリップデモザイクY</option><option value="candidate_y">候補自身のY</option></select><select id="kind"><option value="color">カラー</option><option value="gray">輝度</option></select><select id="ev"><option>0</option><option>-2</option><option>-4</option></select><select id="zoom"><option value="4">400%</option><option value="8">800%</option><option value="1">100%</option></select><div class="pair"><div class="pane"><img></div><div class="pane"><img></div></div><script>const s=document.querySelector('#scene'),c=document.querySelector('#candidate'),m=document.querySelector('#method'),k=document.querySelector('#kind'),e=document.querySelector('#ev'),z=document.querySelector('#zoom'),im=[...document.images],pan=[...document.querySelectorAll('.pane')];function update(){im.forEach((v,i)=>{v.src=s.value.trim()+'/'+c.value+'-'+(i?m.value:'candidate')+'-'+k.value+'-'+e.value+'.png';v.style.width=192*+z.value+'px'})}[s,c,m,k,e,z].forEach(x=>x.onchange=update);let lock=false;pan.forEach(p=>p.onscroll=()=>{if(lock)return;lock=true;pan.filter(q=>q!==p).forEach(q=>{q.scrollTop=p.scrollTop;q.scrollLeft=p.scrollLeft});requestAnimationFrame(()=>lock=false)});update()</script></html>'''
if __name__=='__main__': main()
