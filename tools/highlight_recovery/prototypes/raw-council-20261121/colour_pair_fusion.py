"""Fixed colour-fusion counterfactuals; all three modes share evidence and luminance."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');O=Path('/Users/uniuyuni/Prototype/raw-council-20261121');sys.path[:0]=[str(P),str(R/'scripts'),'/Users/uniuyuni/Prototype/highlight-council-nonlocal-20261117/green-bound-field']
from ratio_evidence import propagate as raw_colour
from ratio_fusion import propagate as original
from local_highlight_fill import implement_local_fill,derive_preserve_mask
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_loca_ratio_control import load
from evaluate_sun_no_rb import apply
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
from evaluate_rb_factorial import Y
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fuse(mosaic,cfa,valid,wb,before,base,weight,core,coeff):
 shape=weight.shape;outputs={k:base.copy() for k in ('current','logG','logPair')};maps={k:np.zeros(shape,dtype=float) for k in ('L','coverageR','coverageG','coverageB','floor_current','floor_logG','floor_logPair','fallback_logG','fallback_logPair','Yprefloor_current','Yprefloor_logG','Yprefloor_logPair','Yfloor_current','Yfloor_logG','Yfloor_logPair')};maps.update(q_raw=np.zeros(base.shape),q_prior=np.zeros(base.shape),q_current=np.zeros(base.shape),q_logG=np.zeros(base.shape),q_logPair=np.zeros(base.shape),eligible=np.zeros(shape,bool))
 if not np.any(weight>0):return outputs,maps
 raw,_,ev=raw_colour(mosaic,cfa,valid,wb,before,base,weight,core);colour,filled,_,_=implement_local_fill(base,before,valid,cfa,coeff,radius=3,preserve_mask=core)
 sy=base@coeff;ry=raw@coeff;fy=filled@coeff;cy=colour@coeff
 m=(weight>0)&~core&np.isfinite(raw).all(-1)&np.isfinite(colour).all(-1)&(sy>0)&(ry>0)&(fy>0)&(cy>0)&(raw[...,1]>0)&(colour[...,1]>0)&(before[...,1]>0)
 g=ev['coverage'][1];t=np.zeros_like(sy)
 for k in range(3):
  info=ev['fit_infos'][k];scale=np.maximum(info['count']*before[...,k].astype(float)**2,np.finfo(float).tiny);flat=(abs(info['sst'])<=64*np.finfo(float).eps*scale)&(info['press']<=64*np.finfo(float).eps*scale);lack=np.where(flat,0.,1-ev['adequacy'][k]);t=np.maximum(t,np.where(ev['geometry'][k],lack*ev['coverage'][k],0.))
 qr=raw[m]/ry[m,None];qp=colour[m]/cy[m,None];d=g[m,None];legacy=d*qr+(1-d)*qp;prior_log=t[m]*np.log(sy[m])+(1-t[m])*np.log(fy[m]);L=g[m]*np.log(ry[m])+(1-g[m])*prior_log;pre=np.exp(L)
 maps.update(eligible=m,texture=t,coverageR=ev['coverage'][0],coverageG=g,coverageB=ev['coverage'][2]);maps['q_raw'][m]=qr;maps['q_prior'][m]=qp;maps['L'][m]=L;maps['q_current'][m]=legacy
 for name in ('current','logG','logPair'):
  if name=='current':q=legacy
  else:
   cg=g[m];dr=cg if name=='logG' else np.minimum(ev['coverage'][0][m],cg);db=cg if name=='logG' else np.minimum(ev['coverage'][2][m],cg)
   validq=np.isfinite(qr).all(-1)&np.isfinite(qp).all(-1)&(qr>0).all(-1)&(qp>0).all(-1)
   with np.errstate(divide='ignore',invalid='ignore',over='ignore',under='ignore'):
    lr=dr*np.log(qr[:,0]/qr[:,1])+(1-dr)*np.log(qp[:,0]/qp[:,1]);lb=db*np.log(qr[:,2]/qr[:,1])+(1-db)*np.log(qp[:,2]/qp[:,1]);v=np.column_stack((np.exp(lr),np.ones(len(lr)),np.exp(lb)));den=v@coeff;ok=validq&np.isfinite(v).all(-1)&np.isfinite(den)&(den>0);q=legacy.copy();q[ok]=v[ok]/den[ok,None];ok &= np.isfinite(q).all(-1)&(q[:,1]>0);q[~ok]=legacy[~ok]
   maps['fallback_'+name][m]=~ok;maps['q_'+name][m]=q
  lower=before[...,1][m].astype(float)/q[:,1];floor=pre<lower;y=np.maximum(pre,np.nextafter(lower,np.full_like(lower,np.inf)));candidate=q*y[:,None]
  if not np.isfinite(candidate).all() or np.any(abs(candidate)>np.finfo(base.dtype).max):raise ValueError('unrepresentable output')
  out=outputs[name];out[m]=candidate.astype(base.dtype);bad=m&(out[...,1]<before[...,1]);out[bad,1]=before[...,1][bad]
  maps['floor_'+name][m]=floor;maps['Yprefloor_'+name][m]=pre;maps['Yfloor_'+name][m]=y
 return outputs,maps

def execute(name,z,baseold=None,source_file=None):
 coeff=z['y_coeff'];base=z['base'];weight=z['weight'];core=z['core'];before=z['before'];args=[z[k] for k in ('mosaic','cfa','valid','wb','before','base','weight','core')];out,maps=fuse(*args,coeff);ref,_,_=original(*args,y_coeff=coeff);assert np.array_equal(out['current'],ref),name+' original mismatch';m=maps['eligible'];summary={}
 for k,im in out.items():
  assert np.isfinite(im).all() and np.array_equal(im[core],base[core]) and np.array_equal(im[weight==0],base[weight==0]) and np.all(im[...,1][m]>=before[...,1][m]);q=maps['q_'+k];norm=q[m]@coeff;summary[k]={'floor_count':int(maps['floor_'+k].sum()),'fallback_count':int(maps['fallback_'+k].sum()) if k!='current' else 0,'finite':True,'core_preserved':True,'outside_preserved':True,'green_floor_ok':True,'q_normalization_max_error':float(np.max(abs(norm-1))) if m.any() else None,'min':float(im.min()),'max':float(im.max()),'above_one_count':int((im>1).sum())}
 path=O/(name+'-colour-pair.npz');np.savez_compressed(path,**out,**maps,base=base,baseold24field=baseold if baseold is not None else base,weight=weight,core=core,roi=z.get('roi',np.ones(weight.shape,bool)))
 inpath=O/(name+'-colour-pair-inputs.npz');np.savez_compressed(inpath,**z,baseold24field=baseold if baseold is not None else base)
 return {'legacy_bit_identical':True,'eligible':int(m.sum()),'modes':summary,'source_file_sha256':sha(source_file) if source_file else None,'output_sha256':sha(path),'input_sha256':sha(inpath)}
results={}
for name in ('sun','flower_petals'):
 folder=O/'replay'/name;path=folder/'inputs.npz'
 with np.load(path) as f:z={k:f[k] for k in f.files}
 results[name]=execute(name,z,source_file=path)
libpath=R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib';lib=load(libpath)
for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
 path=R/'tests/results/no-rb-synthetic'/(name+'.npz')
 with np.load(path) as f:d={k:f[k].copy() for k in ('before','old','mosaic','cfa','valid')}
 b=d['before'];m=d['mosaic'];c=d['cfa'];valid=d['valid'];wb=np.ones(3);core=derive_preserve_mask(valid,c);w=headroom_weight(m,c,~valid,wb);stage=apply(lib,b,.5,3);masked=masked_recovery(b,stage,w);source,_=retain_green(b,stage,masked,w);refined,_=refine_frame(source,w,np.eye(3),prior_weakening=0);assert np.array_equal(d['old'],refined)
 z={'mosaic':m,'cfa':c,'valid':valid,'wb':wb,'before':b,'base':source,'weight':w,'core':core,'y_coeff':Y}
 results[name]=execute(name,z,baseold=d['old'],source_file=path)
report={'description':'Only colour q differs; legacy linear q, logG and logPair use shared evidence and pre-floor L. Fallback uses current q for nonpositive inputs or nonfinite/invalid normalization. Synthetic truth never loaded. Scoring is separate.','code_sha256':sha(__file__),'original_fusion_sha256':sha(P/'ratio_fusion.py'),'evidence_sha256':sha(P/'ratio_evidence.py'),'synthetic_reference_code_sha256':sha(P/'evaluate_fusion.py'),'lib_sha256':sha(libpath),'cases':results};(O/'colour-pair-fusion.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
