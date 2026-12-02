"""Fixed-width spatial blending with an optional observed-CFA constraint."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, minimum_filter

root = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root))
from review_local_holdout_1128 import read_case, decoder, candidates
from review_support_gate_1128 import orient, encode, Image, ImageDraw


def distance(valid,cfa):
    return np.maximum.reduce([distance_transform_edt(~(valid&(cfa==k))) for k in range(3)])


def smooth(x):
    x = np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def spatial_envelope(cap, width):
    """Largest blend under cap and with adjacent changes no greater than 1/width."""
    weights = cap.copy()
    for _ in range(width):
        np.minimum(weights,minimum_filter(weights,footprint=np.array(
            [[0,1,0],[1,1,1],[0,1,0]],bool))+1./width,out=weights)
    return weights


def blend_constraints(base, harmonic, use, valid, cfa, raw):
    baseline = base.astype(np.float64)
    delta = harmonic-baseline
    finite = (np.isfinite(harmonic).all(-1) & np.isfinite(baseline).all(-1))
    use = use & finite & ~np.signbit(baseline).any(-1) & ~np.signbit(harmonic).any(-1)
    # A valid pixel can change other channels, provided its sampled component
    # does not increase the existing discrepancy to the measured RAW.
    own = np.take_along_axis(baseline,cfa[...,None],axis=-1)[...,0]
    delta_own = np.take_along_axis(delta,cfa[...,None],axis=-1)[...,0]
    residual = own-raw
    constrained = valid & (delta_own!=0)
    limit = np.ones(valid.shape)
    moving_closer = constrained & (np.signbit(residual)!=np.signbit(delta_own))
    limit[constrained] = 0.
    limit[moving_closer] = np.minimum(1.,2*abs(residual[moving_closer]/delta_own[moving_closer]))
    return baseline, delta, use, residual, np.where(use,limit,0.)


def variants(base, harmonic, use, valid, cfa, raw):
    baseline, delta, use, residual, limit = blend_constraints(base,harmonic,use,valid,cfa,raw)
    support = distance(valid,cfa)
    wide = distance_transform_edt(support>2.)
    scores = {
        'fusion': np.zeros_like(limit),
        'harmonic': use.astype(float),
        'hard_2px': use & (support>2.),
        'support_ramp_2_6': np.where(use,smooth((support-2.)/4.),0.),
        'spatial_ramp_1_4': np.where(use,smooth((wide-1.)/3.),0.),
        'guarded_4px': spatial_envelope(np.where(use,limit,0.),4),
        'guarded_4px_support': spatial_envelope(np.where(use & (support>2.),limit,0.),4),
    }
    result = {}
    for key, weight in scores.items():
        m = weight>0
        out = baseline.copy()
        out[m] += weight[m,None]*delta[m]
        assert np.array_equal(out[~use].view(np.uint64),baseline[~use].view(np.uint64))
        assert np.isfinite(out[use]).all()
        if key.startswith('guarded'):
            actual = np.take_along_axis(out,cfa[...,None],axis=-1)[...,0]
            assert (abs(actual[valid]-raw[valid])<=abs(residual[valid])+1e-12).all()
        result[key] = out
    return result, support, {k:int((w>0).sum()) for k,w in scores.items()}


def target_bounds(base, harmonic, use, valid, cfa, raw, target, score):
    """Applies the target only to calculate the attainable error of this family."""
    baseline, delta, eligible, residual, limit = blend_constraints(base,harmonic,use,valid,cfa,raw)
    b, inc, ref, cap = baseline[score],delta[score],target[score],limit[score]
    # RGB L1 is convex piecewise-linear in alpha. An optimum is at a
    # channel crossing or one of the interval endpoints.
    def minimum(cap):
        crosses = np.divide(ref-b,inc,out=np.zeros_like(inc),where=inc!=0)
        alphas = np.column_stack([np.zeros(len(b)),cap,np.clip(crosses,0.,cap[:,None])])
        errors = abs(b[:,None,:]+alphas[...,None]*inc[:,None,:]-ref[:,None,:]).sum(-1)
        return float(np.min(errors,axis=1).mean()/3.)

    # Optimistic bound for any RGB direction even with the sampled component
    # restricted, while both unsampled components may be the exact target.
    px = score & valid
    own = np.take_along_axis(target,cfa[...,None],axis=-1)[...,0]
    violation = np.maximum(abs(own[px]-raw[px])-abs(residual[px]),0.)
    return {
        'blend_without_observation_constraint': minimum(eligible[score].astype(float)),
        'blend_with_no_worse_observed_sample': minimum(cap),
        'free_rgb_with_no_worse_observed_sample_lower_bound': float(violation.sum()/(3*score.sum())),
        'sample_sites_where_target_exceeds_original_residual':int((violation>1e-9).sum()),
        'valid_sample_sites':int(px.sum()),
    }


def seam_metrics(img,ref,Y,area,boundary):
    luma = (img-ref)@Y
    iy, refy = img@Y,ref@Y
    q_ok = area & (iy>0) & (refy>0) & (img>=0).all(-1) & (ref>=0).all(-1)
    q = np.divide(img,iy[...,None],out=np.zeros(img.shape),where=iy[...,None]>0)
    qt = np.divide(ref,refy[...,None],out=np.zeros(ref.shape),where=refy[...,None]>0)
    q_err = q-qt
    y_steps, q_steps = [], []
    for axis,first,second in ((0,np.s_[:-1,:],np.s_[1:,:]),(1,np.s_[:,:-1],np.s_[:,1:])):
        pair = area[first]&area[second]&(boundary[first]!=boundary[second])
        use_q = pair & q_ok[first] & q_ok[second]
        y_steps.extend(abs(np.diff(luma,axis=axis)[pair]))
        q_steps.extend(abs(np.diff(q_err,axis=axis)[use_q]).mean(-1))
    return {
        'pairs': len(y_steps),
        'rgb_mae': float(abs(img[area]-ref[area]).mean()),
        'high_pass_y_mae': float(abs((luma-gaussian_filter(luma,1.5))[area]).mean()),
        'luma_step_mae': float(np.mean(y_steps)) if y_steps else None,
        'q_step_mae': float(np.mean(q_steps)) if q_steps else None,
    }


def absolute(name, outdir, *, artificial=False):
    d,path = read_case(name)
    original = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    dn,valid,white = original.copy(),d['valid'],d['maximum']
    roi,Y,cfa = d['roi'],d['y_coeff'],d['cfa']
    area = roi & binary_dilation(~valid,iterations=2)
    decode = decoder(d,path)
    if artificial:
        known = roi & ~binary_dilation(~valid,iterations=4)
        white = int(np.floor(np.quantile(dn[known],.97)))
        hidden = valid & (dn>white)
        area = known & binary_dilation(hidden&known,iterations=2)
        dn[hidden] = white
        valid = valid & ~hidden
    pred,use = candidates(d,dn,valid,decode,white)
    own = (dn.astype(np.float64)/d['maximum'])*d['wb'][cfa]
    outputs,support,updated = variants(pred['fusion'],pred['harmonic'],use,valid,cfa,own)
    boundary = support<=2
    result = {}
    ref = decode(original).astype(np.float64) if artificial else d.get('target')
    for key,img in outputs.items():
        obs = np.take_along_axis(img,cfa[...,None],-1)[...,0]
        scores = {
            'edited_crop':updated[key],
            'edited_roi':int((np.any(img!=pred['fusion'],axis=-1)&roi).sum()),
            'raw_cfa_mae': [float(abs(obs-own)[area&valid&(cfa==k)].mean())
                            if (area&valid&(cfa==k)).any() else None for k in range(3)],
        }
        if artificial:
            scores.update(seam_metrics(img,ref,Y,area,boundary))
        elif ref is not None:
            target = d['target_area']
            scores['sun3_rgb_mae'] = float(abs(img[target]-ref[target]).mean())
        result[key] = scores
    if not artificial and ref is not None:
        result['target_bounds'] = target_bounds(
            pred['fusion'],pred['harmonic'],use,valid,cfa,own,ref,d['target_area'])
    if not artificial and name in ('sun','magenta'):
        picks = ['fusion','harmonic','spatial_ramp_1_4','guarded_4px']
        images = {'before':pred['clip'], **({'approved 3':ref} if name=='sun' else {}),
                  **{p:outputs[p] for p in picks}}
        iy,ix = np.where(orient(roi,int(d['flip'])))
        box=(ix.min(),iy.min(),ix.max()+1,iy.max()+1)
        panel=Image.new('RGB',(240*len(images),265),(25,25,25))
        label=ImageDraw.Draw(panel)
        for i,(k,img) in enumerate(images.items()):
            view=encode(img,d,-6 if name=='sun' else -4).crop(box)
            panel.paste(view.resize((240,240),Image.Resampling.NEAREST),(240*i,25))
            label.text((240*i+5,7),k,fill='white')
        panel.save(outdir/f'review-support-transition-{name}.png')
    return result


def invariants():
    source=np.full((19,19,3),2.,np.float64)
    source[3,3]=[-.01,2.,-0.]
    source[4,4]=[2.,-0.,2.]
    target=source*2.
    yy,xx=np.indices(source.shape[:2])
    cfa=(yy+xx)%3
    valid=~((yy>=5)&(yy<=13)&(xx>=5)&(xx<=13))
    use=~valid
    use[3,3]=True
    use[4,4]=True
    variants_out,_,_=variants(source,target,use,valid,cfa,np.full(valid.shape,2.))
    for image in variants_out.values():
        outside=~use|np.any(np.signbit(source),axis=-1)
        assert np.array_equal(image[outside].view(np.uint64),source[outside].view(np.uint64))
    assert variants_out['guarded_4px'][9,9].max()==4.
    return dict(signed_negative_and_zero_preserved=True,hdr_4_preserved=True,outside_bitwise=True)


if __name__=='__main__':
    product=Path(sys.argv[1])
    results={name:absolute(name,product) for name in ('sun','magenta','sky')}
    results['sun_holdout_97']=absolute('sun',product,artificial=True)
    (product/'review-support-transition.json').write_text(json.dumps(dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        invariants=invariants(),cases=results),indent=2,allow_nan=False)+'\n')
