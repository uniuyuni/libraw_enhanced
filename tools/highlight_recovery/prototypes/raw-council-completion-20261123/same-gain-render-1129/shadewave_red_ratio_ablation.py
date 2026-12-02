"""Ablate the upper limit separately from the sign of the R increment."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123/same-gain-render-1129')
sys.path.insert(0,str(P))
import shadewave_four_origin_red_delta_only as prior

roof,red = prior.roof,prior.red
recovery = roof.previous.red


def estimate_red_limits(dn, valid, cfa, normalization):
    red_sites = valid & (cfa==0) & (dn>0)
    limits = []
    for color in (1,2):
        light, count = recovery.mean_on(valid & (cfa==color) & (dn>0),dn,5)
        usable = (count>=3) & (light>0.)
        anchors = usable & red_sites
        ratio = np.zeros_like(light)
        ratio[anchors] = np.log(dn[anchors]/light[anchors])
        average, supported = recovery.mean_on(anchors,ratio,11)
        limits.append(np.where(usable & (supported>=6),light*np.exp(average)*normalization,np.nan))
    return np.minimum(*limits),limits


def limits_for_case(case, mode):
    if case=='red':
        parts,setup = red.regions()
        normalization = setup['wb'][0]/setup['maximum']
    else:
        assert case in ('roof90', 'roof97')
        _,d,box = roof.rectangle(case)
        parts = {'roof':(box,{**d,'dn':np.rint(d['mosaic']*d['maximum']).astype(np.float32)})}
        normalization = d['wb'][0]/d['maximum']
    result = {}
    diagnostic = {}
    for name,(box,d) in parts.items():
        dn,valid,cfa = d['dn'].copy(),d['valid'].copy(),d['cfa']
        if case != 'red':
            allowed = d['roi'] & ~binary_dilation(~valid,iterations=4)
            known = allowed & valid & (cfa==0) & (dn>0)
            ceiling = np.floor(np.quantile(dn[known], .9 if case=='roof90' else .97))
            censored = valid & (cfa==0) & (dn>ceiling)
            dn[censored] = ceiling
            valid[censored] = False
        limit,models = estimate_red_limits(dn,valid,cfa,normalization)
        result[name] = (box, limit if mode=='bounded' else None)
        diagnostic[name] = {'rg_supported':int(np.isfinite(models[0]).sum()),
                            'rb_supported':int(np.isfinite(models[1]).sum()),
                            'both_supported':int(np.isfinite(limit).sum())}
    return result,diagnostic


def add_supported_delta(base, before, after, weight, patches):
    counters = {}
    for name,(box,limit) in patches.items():
        a,x,y,w = base[box],before[box],after[box],weight[box]
        supported = np.ones(w.shape,bool) if limit is None else np.isfinite(limit)
        proposed = w*(y[...,0]-x[...,0])
        room = np.inf if limit is None else np.maximum(limit-a[...,0],0.)
        eligible = (w>0) & ~np.signbit(a).any(-1)
        eligible &= ~np.signbit(x).any(-1) & ~np.signbit(y).any(-1)
        eligible_positive = eligible & (proposed>0.)
        increment = np.minimum(proposed,room)
        update = eligible_positive & supported & np.isfinite(increment) & (increment>0.)
        old_gb = a[...,1:].copy()
        a[...,0][update] += increment[update]
        assert np.array_equal(a[...,1:].view(np.uint32),old_gb.view(np.uint32))
        counters[name] = {
            'eligible_positive':int(eligible_positive.sum()),
            'eligible_supported':int((eligible_positive & supported).sum()),
            'updated':int(update.sum()),
            'positive_offered_sum':float(proposed[eligible_positive].sum()),
            'total_applied_increment':float(increment[update].sum()),
        }
    return base,counters


def run(case,mode,output):
    assert mode in ('bounded','positive_unbounded')
    patches,limits = limits_for_case(case,mode)
    original_adjust = roof.adjust
    calls = []

    def adjust(*args):
        calls.append(1)
        if len(calls)==1:
            return add_supported_delta(*args[:4],patches)
        return original_adjust(*args)

    roof.adjust = adjust
    try:
        if case=='red':
            red.run(output)
        else:
            roof.run(case,output)
    finally:
        roof.adjust = original_adjust
    assert len(calls)==2
    data = json.loads(output.read_text())
    data['ratio_gate_sha256'] = roof.sha(Path(__file__))
    data['ratio_support'] = limits
    data['ratio_cap_mode'] = mode
    output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
