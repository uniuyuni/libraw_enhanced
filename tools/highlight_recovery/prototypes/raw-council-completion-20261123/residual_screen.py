import sys,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.ndimage import binary_dilation
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');C=Path('/Users/uniuyuni/Prototype/raw-council-20261121');sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill

def run(d):
 base,before,valid,cfa,w,core,coeff=(d[k] for k in ('base','before','valid','cfa','weight','core','y_coeff'));_,filled,maps,_=implement_local_fill(base,before,valid,cfa,coeff,preserve_mask=core);active=maps['affected']&(w>0)&~core;prior=base.copy();proposal=filled[active]*np.maximum(1.,before[...,1][active]/filled[...,1][active])[:,None];prior[active]=(base[active]+w[active,None]*(proposal-base[active])).astype(base.dtype);bad=active&(prior[...,1]<before[...,1]);prior[bad,1]=before[bad,1]
 # Screen toward zero correction, Dirichlet residual at observed sites, zero-flux outside editable domain.
 out=prior.copy();ids=np.full(w.shape,-1,int);ids[active]=np.arange(active.sum());n=int(active.sum());ys,xs=np.where(active);u=[];v=[]
 for dy,dx in ((0,1),(1,0)):
  ay=ys+dy;ax=xs+dx;inside=(ay<w.shape[0])&(ax<w.shape[1]);a=ids[ys[inside],xs[inside]];b=ids[ay[inside],ax[inside]];ok=b>=0;u.extend(a[ok]);v.extend(b[ok])
 u=np.asarray(u,int);v=np.asarray(v,int);degree=np.bincount(np.r_[u,v],minlength=n);lap=coo_matrix((np.r_[degree,-np.ones(len(u)*2)],(np.r_[np.arange(n),u,v],np.r_[np.arange(n),v,u])),shape=(n,n)).tocsr()+diags(np.full(n,1/9));obs=d['mosaic']*d['wb'][cfa];anchors={}
 for k in range(3):
  known=valid[active]&(cfa[active]==k);anchors[str(k)]=int(known.sum());unknown=~known;delta=np.zeros(n);delta[known]=obs[active][known]-prior[...,k][active][known]
  if known.any() and unknown.any():delta[unknown]=spsolve(lap[unknown][:,unknown],-(lap[unknown][:,known]@delta[known]))
  out[...,k][active]=(prior[...,k][active]+delta).astype(base.dtype)
 # guard negative and green floor with fallback on each pixel to the prior.
 reject=active&(~np.isfinite(out).all(-1)|(out<0).any(-1)|(out[...,1]<before[...,1]));out[reject]=prior[reject];assert np.array_equal(out[core],base[core]) and np.array_equal(out[w==0],base[w==0]);assert (out[...,1][active]>=before[...,1][active]).all();return prior,out,active,reject,anchors

results={}
for name in ('sun','flower_petals','flower_leaf','magenta_warm_line_bayer_p0','magenta_warm_line_bayer_p1','magenta_warm_line_xtrans_p0','magenta_warm_line_xtrans_p1'):
 real=name in ('sun','flower_petals','flower_leaf');path=C/'replay'/name/'inputs.npz' if real else O/'holdout-padded'/(name+'-inputs.npz');d=dict(np.load(path));prior,out,active,reject,anchors=run(d)
 with np.load(C/'replay'/name/'result.npz' if real else O/'holdout-padded'/(name+'-current.npz')) as z:current=z['ratio' if real else 'current'].copy()
 truth=None
 if name=='sun':
  with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:truth=z['colour-y'].copy();score=z['affected'].copy()
 elif not real:
  with np.load(O/'holdout-padded'/(name+'-truth.npz')) as z:truth=z['truth'].copy();score=z['score'].copy()
 else:score=d['roi']&(d['weight']>0)&~d['core']
 metrics={};coeff=d['y_coeff'];raw=d['mosaic']*d['wb'][d['cfa']]
 for k,im in [('current',current),('prior',prior),('residual',out)]:
  y=im@coeff;pred=np.take_along_axis(im,d['cfa'][...,None],-1)[...,0];valid=d['valid']&score;v={'peak':float(im[score].max()),'negative_count':int((im<0).sum()),'valid_cfa_MAE':float(abs(pred[valid]-raw[valid]).mean()) if valid.any() else None}
  if truth is not None:
   ty=truth@coeff;pos=score&(y>0)&(ty>0);v.update(RGB_MAE=float(abs(im[score]-truth[score]).mean()),Y_MAE=float(abs(y[score]-ty[score]).mean()),q_MAE=float(abs(im[pos]/y[pos,None]-truth[pos]/ty[pos,None]).mean()))
  metrics[k]=v
 results[name]={'active':int(active.sum()),'fallback':int(reject.sum()),'anchors_by_colour':anchors,'score_count':int(score.sum()),'metrics':metrics};print(name,results[name],flush=True)
(Path(sys.argv[1])).write_text(json.dumps({'method':'Radius sqrt(9) screened Laplacian, exact valid CFA residual anchors in editable affected domain; zero-flux boundary and pixel fallback to prior for negative/nonfinite/G-floor violations. Truth only scores.','cases':results},indent=2,allow_nan=False)+'\n')
