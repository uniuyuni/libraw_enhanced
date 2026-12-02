"""CPU-only clipped-CFA reconstruction. Compare absolute output and paired decoder deltas."""
import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave')
P=O.parent/'raw-ratio-propagation-20261117'
C=O.parent/'raw-council-20261121'/'replay'
D=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw')
sys.path.insert(0,str(R/'scripts'))
import highlight_trial_native as native
from evaluate_luminance_detail import encode
from export_highlight_recovery_gallery import orient
from local_highlight_fill import implement_local_fill
from observed_gradient import score

EXE=P/'raw-reprojection-v1/real/cfa_color'
NAMES={'sun':'_DSF3426','flower_petals':'_DSF4124','flower_leaf':'_DSF4124','sky':'IMGP1858','room':'X-T5 Room'}
MANIFEST=json.loads((D/'inputs/raw-testset.json').read_text())
RAW={x['name']:Path(x['path']) for x in MANIFEST['existing_test_raws']+MANIFEST['added_samples']['raw']}
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def demosaicer(d, name):
    c=d['cfa']; h,w=c.shape; y,x=np.indices(c.shape); path=RAW[NAMES[name]]
    perm=np.array([int(v) for v in subprocess.check_output([str(EXE),str(path)],text=True).split()]).reshape(6,6)
    phases=[(iy,ix) for iy in range(6) for ix in range(6) if np.array_equal(c,perm[(y+iy)%6,(x+ix)%6])]
    if not phases:raise ValueError('CFA phase does not match the native header')
    dy,dx=phases[0]; wb=d['wb'];wb4=np.array([wb[0],wb[1],wb[2],wb[1]],np.float32)
    maxima=(D/'outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz' if name=='sun' else R/'tests/results/highlight_recovery_v3/cache'/(name+'.npz'))
    with np.load(maxima) as f:maximum=float(f['maximum'])
    # Same reflected context for every variant; enough to keep the kernel from using new edge handling.
    top=24+dy;left=24+dx
    def run(a):
        padded=np.pad(a,((top,24),(left,24)),mode='reflect').astype(np.float32)
        return native.demosaic(padded,path,wb4,maximum)[top:top+h,left:left+w].copy()
    return run, phases[0],maximum


def evaluate(name):
    inp=C/name/'inputs.npz';ref=C/name/'result.npz'
    with np.load(inp) as z:d=dict(z)
    with np.load(ref) as z:current=z['ratio']
    before,base,v,c,m,w,core,Y=(d[k] for k in ('before','base','valid','cfa','mosaic','weight','core','y_coeff'))
    active=(w>0)&~core&(base>=0).all(-1)&(current>=0).all(-1)
    observation=m*d['wb'][c]
    physical=current.copy();eligible=active&v&(observation>=0)&((c!=1)|(observation>=before[...,1]));y,x=np.nonzero(eligible)
    physical[y,x,c[eligible]]=observation[eligible]
    assert np.array_equal(physical[y,x,c[eligible]],observation[eligible])
    _,fill,info,_=implement_local_fill(base,before,v,c,Y,preserve_mask=core)
    gate=active&info['affected'];prior=current.astype(float).copy()
    f=fill[gate]*np.maximum(1.,before[...,1][gate]/fill[...,1][gate])[:,None]
    prior[gate]=base[gate]+w[gate,None]*(f-base[gate]);
    run,phase,native_max=demosaicer(d,name);control=run(m)
    diff=abs(control-before)[d['roi']]
    report=dict(phase=phase,normalization=native_max,comparison_max=float(diff.max()),comparison_p95=float(np.percentile(diff,95)),comparison_mean=float(diff.mean()),input_sha256=sha(inp),models={})
    images=dict(fusion=current,post_pin=physical,appearance=prior)
    raw_write=(~v)&active
    for label,model in [('fusion',current),('appearance',prior)]:
        source=m.copy(); pred=np.take_along_axis(model,c[...,None],axis=-1)[...,0]/d['wb'][c]
        source[raw_write]=np.maximum(source[raw_write],pred[raw_write])
        assert np.array_equal(source[~raw_write],m[~raw_write]) and (source[raw_write]>=m[raw_write]).all()
        raw=run(source);delta=raw.astype(float)-control.astype(float)
        report['models'][label]=dict(changed_raw=int((source!=m).sum()),max_written_raw=float(source[raw_write].max()) if raw_write.any() else None)
        # Use the same synthesized clipped values in both inputs. Only the valid-site residual differs.
        virtual=source.copy(); known=active&v&(pred>0)&np.isfinite(pred)
        virtual[known]=pred[known]
        assert np.array_equal(virtual[~known],source[~known])
        reference=run(virtual); residual=raw.astype(float)-reference.astype(float)
        report['models'][label]['changed_virtual_valid']=int(np.count_nonzero(virtual!=source))
        for kind,model_out in [('model_reference_delta',model.astype(float)+residual),
                                ('reference_delta_only',current.astype(float)+residual)]:
            out=current.astype(float).copy();out[active]=current[active]+w[active,None]*(model_out[active]-current[active]);
            out[...,1][active]=np.maximum(out[...,1][active],before[...,1][active]);
            assert np.array_equal(out[~active],current[~active]) and np.isfinite(out).all()
            assert np.array_equal(out[core|(w==0)],base[core|(w==0)])
            images[label+'_'+kind]=out
    roi=d['roi'];mask=roi&active;truth=None
    if name=='sun':
        with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:truth=z['colour-y'];mask=z['affected']
    met=score(images,mask,Y,truth)
    for label,im in images.items():
        cfa_residual=np.take_along_axis(im,c[...,None],axis=-1)[...,0]-observation
        met[label]['valid_CFA_MAE']=float(np.mean(abs(cfa_residual[mask&v])))
    report['metrics']=met
    if name in ('sun','flower_petals'):
        chosen=('fusion','post_pin','appearance','fusion_model_reference_delta','appearance_model_reference_delta')
        flip=int(d['flip']);roi=orient(d['roi'],flip); yy,xx=np.nonzero(roi);box=(xx.min(),yy.min(),xx.max()+1,yy.max()+1)
        args=dict(transform=d['transform'],exposure=float(d['exposure']),flip=flip)
        pictures=[encode(images[k],args,-6 if name=='sun' else -4).crop(box).resize((360,360),Image.Resampling.NEAREST) for k in chosen]
        board=Image.new('RGB',(360*len(chosen),384),(20,20,20));pen=ImageDraw.Draw(board)
        for i,(label,pic) in enumerate(zip(chosen,pictures)):
            board.paste(pic,(360*i,24));pen.text((360*i+6,6),label,fill='white')
        board.save(O/('raw-paired-'+name+'.png'))
    return report


if __name__=='__main__':
    results={}
    for name in NAMES:
        v=evaluate(name);results[name]=v
        print(name,v['comparison_max'],v['comparison_p95'],v['models'],{k:round(r.get('rgb_MAE',r['hf']),6) for k,r in v['metrics'].items()},flush=True)
    (O/'raw-paired-real.json').write_text(json.dumps(dict(cases=results,code_sha256=sha(Path(__file__)),CFA_helper_sha256=sha(EXE)),indent=2,allow_nan=False)+'\n')
