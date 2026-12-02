"""Independent deterministic synthetic datasets for a shared-CFA gate."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np

VERSION='0.1.0'
PATTERN=np.array([[1,1,0,1,1,2],[1,1,2,1,1,0],[2,0,1,0,2,1],[1,1,2,1,1,0],[1,1,0,1,1,2],[0,2,1,2,0,1]],dtype=np.uint8)
SEEDS={'calibration':914130,'evaluation':831907}
SCENES=('affine_warm','affine_magenta','curvature','colour_boundary','biased_support','rank_failure')
SIGMAS=(0.,.002,.01)

def generate(group, count=128):
 """Fixed disjoint RNG streams; no gate sees scene identifiers or truth."""
 rng=np.random.default_rng(SEEDS[group]); y,x=np.indices((24,24)); u=(x-11.5)/23; v=(y-11.5)/23
 cfa=np.tile(PATTERN,(4,4)); output=[]
 labels=('affine_warm','affine_magenta') if group=='calibration' else SCENES
 for i in range(count):
   scene=labels[i%len(labels)]; sigma=SIGMAS[(i//len(labels))%len(SIGMAS)]; base=np.array([.92,.82,.76]) if scene!='affine_magenta' else np.array([.94,.74,.92])
   base=base+rng.uniform(-.035,.035,3); du=np.array([.35,.26,.34])+rng.uniform(-.025,.025,3); dv=np.array([.16,.13,.20])+rng.uniform(-.025,.025,3)
   truth=base+u[...,None]*du+v[...,None]*dv
   if scene=='curvature': truth += ((u*u-.06)[...,None])*np.array([.28,-.22,.35])
   if scene=='colour_boundary': truth += (x>=12)[...,None]*np.array([.10,-.13,.19])
   if scene=='rank_failure': truth[...,2]=1.4
   raw=np.take_along_axis(truth,cfa[...,None],-1)[...,0]; noise=rng.normal(0,sigma,raw.shape); noisy=raw+noise
   valid=noisy<1; mosaic=np.minimum(noisy,1)
   if scene=='biased_support': valid &= x<14
   output.append({'id':f'{group}-{scene}-{i:03d}', 'group':group, 'scene':scene,'sigma':sigma,'truth':truth,'mosaic':mosaic,'cfa':cfa.copy(),'valid':valid,'raw_noiseless':raw,'noise':noise})
 return output

def hidden_pair():
 y,x=np.indices((24,24));u=(x-11.5)/23;v=(y-11.5)/23; cfa=np.tile(PATTERN,(4,4))
 truth=np.stack([1.02+.48*u+.08*v,.77+.18*u+.08*v,.80+.20*u+.12*v],-1); raw=np.take_along_axis(truth,cfa[...,None],-1)[...,0]
 base={'id':'evaluation-hidden-base','group':'evaluation','scene':'hidden_base','sigma':0.,'truth':truth,'mosaic':np.minimum(raw,1),'cfa':cfa,'valid':raw<1,'raw_noiseless':raw,'noise':np.zeros(raw.shape)}
 altered=truth.copy(); bump=4*np.maximum(truth[...,0]-1,0)**2; altered[...,0]+=bump
 case=dict(base,id='evaluation-hidden-bump',scene='hidden_bump',truth=altered)
 raw2=np.take_along_axis(altered,cfa[...,None],-1)[...,0]
 assert np.array_equal(np.minimum(raw2,1),base['mosaic']) and np.array_equal(raw2<1,base['valid']) and bump.max()>.01
 return base,case,bump>0

def digest(case):
 h=hashlib.sha256()
 for k in ('truth','mosaic','valid','cfa','noise'): h.update(np.ascontiguousarray(case[k]).tobytes())
 return h.hexdigest()
def metrics(a):
 return None if not a.size else {'count':int(a.size),'mae':float(np.mean(abs(a))),'max':float(np.max(abs(a)))}
def main():
 from shared_cfa_gate import features,decide
 from PIL import Image
 out=(_paths.SHADEWAVE / 'tests/results/shared-cfa-gate'); out.mkdir(parents=True,exist_ok=False)
 calibration=generate('calibration'); evaluation=generate('evaluation',126); base,bump,bumpmask=hidden_pair(); evaluation.extend([base,bump])
 manifest={'version':VERSION,'seeds':SEEDS,'sigma':SIGMAS,'calibration':[{'id':c['id'],'scene':c['scene'],'sigma':c['sigma'],'sha256':digest(c)} for c in calibration], 'evaluation':[{'id':c['id'],'scene':c['scene'],'sigma':c['sigma'],'sha256':digest(c)} for c in evaluation], 'code_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path('scripts/shared_cfa_gate.py'),Path('scripts/shared_cfa_plane.py'))}}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); manifest_hash=hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest()
 calresults=[features(c['mosaic'],c['cfa'],c['valid'],c['sigma']) for c in calibration]
 scores=sorted(r['score'] for r in calresults if r['numerical'] and r['score'] is not None)
 if not scores: raise RuntimeError('no valid calibration data')
 threshold=float(np.quantile(scores,.99,method='higher')); rank=int(np.ceil(.99*(len(scores)-1)))+1
 frozen={'threshold':threshold,'eligible_calibration':len(scores),'total_calibration':len(calibration),'order_statistic_1based':rank,'method':'quantile .99 higher','manifest_sha256':manifest_hash,'calibration_scores':scores}
 (out/'threshold.json').write_text(json.dumps(frozen,indent=2)); threshold_hash=hashlib.sha256((out/'threshold.json').read_bytes()).hexdigest()
 records=[]; results=[]; (out/'patches').mkdir(); selected={}
 for case in evaluation:
  r=features(case['mosaic'],case['cfa'],case['valid'],case['sigma']); passed,trusted=decide(r,threshold); pred=np.stack([f['prediction'] for f in r['folds']]); validpred=np.isfinite(pred).all()
  err=np.max(abs(pred-case['truth'][None,...]),axis=(0,3)) if validpred else None
  clipped=case['truth']>=1; counts=[int(clipped[...,c].sum()) for c in range(3)]; trusted_clip=[int((clipped[...,c]&trusted).sum()) for c in range(3)]
  rec={'id':case['id'],'scene':case['scene'],'sigma':case['sigma'],'numerical':r['numerical'],'score':r['score'],'passed':passed,'trusted_count':int(trusted.sum()),'clipped_targets_by_colour':counts,'trusted_clipped_targets_by_colour':trusted_clip,'large_error_threshold':max(.01,3*case['sigma']),'false_accept_pixels':int((trusted&(err>max(.01,3*case['sigma']))).sum()) if validpred else 0,'trusted_error':metrics((pred-case['truth'][None,...])[:,trusted,:]) if validpred else None,'untrusted_error':metrics((pred-case['truth'][None,...])[:,~trusted,:]) if validpred else None,'missing_phase_counts':[sum(v==0 for k,v in f['counts'].items() if k.startswith('phase_')) for f in r['folds']],'folds':[{'rank':f['rank'],'singular_values':f['singular_values'],'coverage':f['counts']} for f in r['folds']]}
  arrays={'truth':case['truth'],'mosaic':case['mosaic'],'valid':case['valid'],'cfa':case['cfa'],'prediction':pred,'trusted':trusted,'support':r['support'],'negative':r['negative'],'outside_distance_pixels':r['outside_distance_pixels'],'training':np.stack([f['training'] for f in r['folds']]),'heldout':np.stack([f['heldout'] for f in r['folds']])}
  np.savez_compressed(out/'patches'/f"{case['id']}.npz",**arrays); records.append(rec); results.append((r,passed,trusted))
  key=case['scene']+'-'+('pass' if passed else 'reject')
  if key not in selected and validpred: selected[key]=(case,pred[0],rec)
 b,bp,bt=results[-2]; a,ap,at=results[-1]
 assert bp==ap and b['score']==a['score'] and np.array_equal(bt,at) and np.array_equal(b['folds'][0]['prediction'],a['folds'][0]['prediction'])
 assert not np.any(bt & bumpmask); assert np.max(bump['truth']-base['truth'])>.01
 summary={}
 for scene in sorted(set(r['scene'] for r in records)):
  rows=[r for r in records if r['scene']==scene]; summary[scene]={'patches':len(rows),'passed':sum(r['passed'] for r in rows),'target_pixels':len(rows)*576,'trusted_pixels':sum(r['trusted_count'] for r in rows),'clipped_targets_by_colour':[sum(r['clipped_targets_by_colour'][c] for r in rows) for c in range(3)],'trusted_clipped_targets_by_colour':[sum(r['trusted_clipped_targets_by_colour'][c] for r in rows) for c in range(3)],'false_accept_pixels':sum(r['false_accept_pixels'] for r in rows)}
 (out/'results.json').write_text(json.dumps({'version':VERSION,'manifest_sha256':manifest_hash,'threshold_sha256':threshold_hash,'threshold':threshold,'summary':summary,'hidden_pair':{'truth_max_difference':float(np.max(bump['truth']-base['truth'])),'bump_pixels':int(bumpmask.sum()),'trusted_bump_pixels':int((bt&bumpmask).sum()),'identical_decision':True},'patches':records},indent=2,allow_nan=False))
 (out/'images').mkdir(); opts=[]
 for key,(case,pred,rec) in selected.items():
  for tag,img in [('truth',case['truth']),('pred',pred)]:
   x=np.clip(img*.5,0,1); x=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055); Image.fromarray(np.uint8(np.rint(x*255))).save(out/'images'/f'{key}-{tag}.png')
  opts.append({'key':key,'id':case['id'],'score':rec['score'],'trusted_count':rec['trusted_count'],'passed':rec['passed'],'false_accept_pixels':rec['false_accept_pixels']})
 (out/'index.html').write_text(viewer(opts,threshold))

def viewer(opts,threshold):
 labels={'affine_warm':'一次・暖色','affine_magenta':'一次・マゼンタ','curvature':'滑らかな曲率','colour_boundary':'真の色境界','biased_support':'偏った支持','hidden_base':'同一観測・一次真値','hidden_bump':'同一観測・隆起真値'}
 for o in opts:
  scene=o['key'].rsplit('-',1)[0]; o['label']=labels.get(scene,scene)+'・'+('通過' if o['passed'] else '不通過')
 return '''<!doctype html><html lang="ja"><meta charset="utf-8"><title>共有CFA場の判定診断</title><style>body{background:#222;color:#eee;font:15px system-ui}select{padding:6px}.pair{display:grid;grid-template-columns:1fr 1fr}img{width:384px;image-rendering:pixelated}</style><h1>共有CFA場：合成ゲート</h1><p>左は合成真値、右はfold 0の予測。24×24の試験を1600%表示。パッチ通過と個々の対象画素の利用可否は別です。実写の採用判定ではありません。</p><select id="case"></select><p id="status"></p><div class="pair"><div>真値<br><img></div><div>予測<br><img></div></div><script>const data='''+json.dumps(opts,ensure_ascii=False)+''',T='''+str(threshold)+''',s=document.querySelector('#case'),p=document.querySelector('#status'),im=[...document.images];data.forEach((x,i)=>s.add(new Option(x.label,i)));function update(){let x=data[s.value];p.textContent='ID '+x.id+' / スコア '+x.score.toPrecision(4)+' / 閾値 '+T.toPrecision(4)+' / 利用可 '+x.trusted_count+'/576画素 / 誤受容 '+x.false_accept_pixels+'画素';im[0].src='images/'+x.key+'-truth.png';im[1].src='images/'+x.key+'-pred.png'}s.onchange=update;update()</script></html>'''
if __name__=='__main__':main()
