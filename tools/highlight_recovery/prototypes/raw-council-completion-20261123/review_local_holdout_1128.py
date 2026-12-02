"""Compare fusion and harmonic restoration on known samples near real highlights."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

p = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(p))
from review_forward_real import load_sun, load_magenta
from raw_first_real import RAW, C, R
from raw_first_real import EXE, subprocess
from raw_first_attribution import read
from shadewave_bridge_native_dn_1124 import demosaic, recover
from appearance_core_majority import (
    propagate, headroom_weight, masked_recovery, retain_green,
    derive_preserve_mask, implement_local_fill,
)
from dia_real_lowwhite import scores
from dia_bayer_symmetric import predict


def read_case(name):
    if name == 'magenta':
        d, _, _ = load_magenta()
        path = Path('/Users/uniuyuni/PythonProjects/ShadeWave_proto/photos/X-T5/2026/2026-06-06 Shimomaruko/_DSF4164.RAF')
    else:
        if name == 'sun':
            d, _, _ = load_sun()
            probe='/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz'
            with np.load(probe) as z:
                d['maximum'] = float(z['maximum'])
            path = RAW['_DSF3426']
        else:
            d = read(C/'sky/inputs.npz')
            with np.load(R/'tests/results/highlight_recovery_v3/cache/sky.npz') as z:
                d['maximum'] = float(z['maximum'])
            path = RAW['IMGP1858']
    return d,path


def decoder(d,path):
    maximum = d['maximum']
    pattern = np.array([int(v) for v in subprocess.check_output([str(EXE),str(path)], text=True).split()]).reshape(6,6)
    y,x = np.indices(d['cfa'].shape)
    dy,dx = next((dy,dx) for dy in range(6) for dx in range(6)
                 if np.array_equal(d['cfa'],pattern[(y+dy)%6,(x+dx)%6]))
    # Native X-Trans tile validity depends on a halo. Measured sensor DN are
    # exactly integers, and the starting arrays had a single normalization.
    h,w = y.shape
    top,left = 30+dy,30+dx
    wb = d['wb'][[0,1,2,1]].astype(np.float32)

    def run(dn):
        buf = np.pad(dn,((top,30),(left,30)),mode='reflect')
        rgb = demosaic(buf,path,wb,maximum)
        return rgb[top:top+h,left:left+w].copy()
    return run


def candidates(d,dn,valid,decode,white, *, average=True):
    maximum, cfa, wb, y_coeff = (d[k] for k in ('maximum','cfa','wb','y_coeff'))
    raw = dn/maximum
    before = decode(dn)
    weight = headroom_weight(raw,cfa,~valid,np.full(3,white/maximum))
    core = derive_preserve_mask(valid,cfa)
    native = recover(before,.5*white/maximum,white_average=average)
    base,_ = retain_green(before,native,masked_recovery(before,native,weight),weight)
    fusion,_,_ = propagate(raw,cfa,valid,wb,before,base,weight,core,y_coeff=y_coeff)
    _, proposal, info, _ = implement_local_fill(base,before,valid,cfa,y_coeff,preserve_mask=core)
    use = info['affected'] & (weight>0) & ~core
    use &= (proposal>0).all(-1) & (before>=0).all(-1)
    fill = proposal[use]*np.maximum(1.,before[use,1]/proposal[use,1])[:,None]
    harmonic = fusion.astype(np.float64).copy()
    harmonic[use] = base[use] + weight[use,None]*(fill-base[use])
    assert np.array_equal(harmonic[~use],fusion[~use])
    assert np.array_equal(harmonic[core|(weight==0)],fusion[core|(weight==0)])
    return {'clip': before, 'masked_native': base, 'fusion': fusion, 'harmonic': harmonic}, use


def bayer_raw_first(d, clipped_dn, valid, decode):
    data = dict(mosaic=clipped_dn, valid=valid, cfa=d['cfa'], wb=d['wb'])
    predictions = np.stack([predict(data,(dy,dx))[0]
                            for dy in (0,1) for dx in (0,1)])
    count = np.count_nonzero(np.isfinite(predictions),axis=0)
    update = (count>0) & ~valid
    predicted = np.nansum(predictions[:,update],axis=0)/count[update]
    restored = clipped_dn.copy()
    restored[update] = np.maximum(clipped_dn[update],predicted)
    assert np.array_equal(restored[valid],clipped_dn[valid])
    assert not (restored < clipped_dn).any()
    before = decode(clipped_dn)
    output = decode(restored)
    area = binary_dilation(~valid,iterations=2)
    output[~area] = before[~area]
    assert np.array_equal(output[~area],before[~area])
    return output,restored


def errors(d, outputs, truth, held, area):
    cfa = d['cfa']
    coef = d['y_coeff']
    ty = truth@coef
    hf = ty-gaussian_filter(ty,1.5)
    qarea = area & (ty>0) & (truth>=0).all(-1)
    live = np.rint(d['mosaic']*d['maximum'])/d['maximum']*d['wb'][cfa]
    result = {}
    for key,rgb in outputs.items():
        y = rgb@coef
        assert (rgb[qarea]>=0).all() and (y[qarea]>0).all()
        residual = abs(np.take_along_axis(rgb,cfa[...,None],axis=-1)[...,0]-live)
        result[key] = scores(rgb,truth,area,d['transform'])
        result[key]['held_cfa_MAE_by_colour'] = [
            float(residual[held&(cfa==k)].mean()) if (held&(cfa==k)).any() else None for k in range(3)]
        result[key]['q_MAE'] = float(abs(rgb[qarea]/y[qarea,None]-truth[qarea]/ty[qarea,None]).mean())
        result[key]['hf_luma_MAE'] = float(abs((y-gaussian_filter(y,1.5)-hf)[area]).mean())
    return result


def run_case(name):
    d,path = read_case(name)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    measured = d['valid']
    before = d['before']
    roi = d['roi']
    # Lower-white tests compare to a native decode of the measured input in
    # the same local frame. Sites touching existing missing samples are excluded.
    known = roi & ~binary_dilation(~measured,iterations=4)
    decode = decoder(d,path)
    truth = decode(dn)
    report = {'roi_native_context_max':float(abs(truth[roi]-before[roi]).max()), 'holdout':{}}
    for quantile in (.9,.97):
        white = int(np.floor(np.quantile(dn[known],quantile)))
        held = measured & (dn>white)
        artificial = dn.copy()
        artificial[held] = white
        assert np.array_equal(artificial[~held],dn[~held])
        outputs,use = candidates(d,artificial,measured & ~held,decode,white)
        if name in ('sun','sky'):
            ablation,_ = candidates(d,artificial,measured & ~held,decode,white,average=False)
            for key in ('masked_native','fusion','harmonic'):
                outputs[key+'_no_average'] = ablation[key]
        scoring_held = held & known
        area = known & binary_dilation(scoring_held,iterations=2)
        extra = {}
        if name == 'sky':
            outputs['symmetric_raw'], restored = bayer_raw_first(d,artificial,measured & ~held,decode)
            extra['symmetric_held_raw_MAE_dn'] = float(abs(restored[scoring_held]-dn[scoring_held]).mean())
            extra['raw_clip_held_MAE_dn'] = float(abs(artificial[scoring_held]-dn[scoring_held]).mean())
        report['holdout'][str(quantile)] = {
            'white_dn': white, 'held_count': int(scoring_held.sum()), 'score_count':int(area.sum()),
            'harmonic_score_coverage':int((area & use).sum()),
            'scores': errors(d, outputs, truth, scoring_held, area),
            **extra,
        }
    if name == 'sun':
        outputs,use = candidates(d,dn,measured,decode,d['maximum'])
        m = d['target_area']
        report['native_dn_sun3'] = {k:float(abs(rgb[m]-d['target'][m]).mean()) for k,rgb in outputs.items()}
    return report


if __name__ == '__main__':
    result = {}
    for name in ('sun','magenta','sky'):
        result[name] = run_case(name)
        print(name,flush=True)
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases': result,
    },indent=2,allow_nan=False)+'\n')
