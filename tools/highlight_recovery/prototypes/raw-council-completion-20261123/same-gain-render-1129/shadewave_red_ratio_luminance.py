"""Bound camera colour by near-CFA ratios while carrying the RAW Y difference."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123/same-gain-render-1129')
sys.path.insert(0,str(P))
import shadewave_red_ratio_ablation as prior

roof, red = prior.roof, prior.red


def witnesses(case):
    if case=='red':
        parts,setup = red.regions()
    else:
        _,setup,box = roof.rectangle(case)
        parts={'roof':(box,setup)}
    wb = setup['wb']
    result={}
    for name,(box,d) in parts.items():
        dn,valid,cfa = d['dn'].copy(),d['valid'].copy(),d['cfa']
        if case!='red':
            safe = d['roi'] & ~binary_dilation(~valid,iterations=4)
            known = safe & valid & (cfa==0) & (dn>0)
            level = np.floor(np.quantile(dn[known],.90 if case=='roof90' else .97))
            hidden = valid & (cfa==0) & (dn>level)
            dn[hidden] = level
            valid[hidden] = False
        sources=[]
        for k in (1,2):
            light,n = prior.recovery.mean_on(valid & (cfa==k) & (dn>0),dn,5)
            usable = (n>=3) & (light>0)
            anchors = usable & valid & (cfa==0) & (dn>0)
            logs = np.zeros_like(light)
            logs[anchors] = np.log(dn[anchors]/light[anchors])
            mean,count = prior.recovery.mean_on(anchors,logs,11)
            sources.append(np.where(usable & (count>=6), np.exp(mean)*wb[0]/wb[k],np.nan))
        result[name] = (box,np.stack(sources,axis=-1))
    return result


def apply(base,before,after,weight,coefficient,patches):
    counters={}
    coefficient = np.asarray(coefficient,np.float64)
    for name,(sl,ratios) in patches.items():
        a,x,z,w = base[sl],before[sl],after[sl],weight[sl]
        physical = np.isfinite(a).all(-1) & np.isfinite(x).all(-1) & np.isfinite(z).all(-1)
        physical &= ~np.signbit(a).any(-1) & ~np.signbit(x).any(-1) & ~np.signbit(z).any(-1)
        y0 = a@coefficient
        delta_y = w*((z-x)@coefficient)
        target_y = y0+delta_y
        use = (w>0) & physical & (y0>0) & (target_y>0) & np.isfinite(target_y)
        original = a.copy()
        offered = np.maximum(0.,w*(z[...,0]-x[...,0]))
        red_upper = np.min(a[...,1:]*ratios,axis=-1)
        # Respect both observed colour-ratio estimates before scaling to target Y.
        permitted = np.minimum(offered,np.maximum(red_upper-a[...,0],0.))
        permitted = np.where(np.isfinite(permitted),permitted,0.)
        chromatic = a.astype(np.float64)
        chromatic[...,0] += permitted
        intermediate = chromatic@coefficient
        use &= (intermediate>0) & np.isfinite(intermediate)
        q = chromatic[use]/intermediate[use,None]
        new = q*target_y[use,None]
        assert np.isfinite(new).all() and (new>=0).all()
        a[use] = new
        assert np.array_equal(a[~use].view(np.uint32),original[~use].view(np.uint32))
        rendered = a[use]@coefficient
        assert np.allclose(rendered,target_y[use],rtol=2e-7,atol=1e-7)
        nonzero = use & (offered>0)
        counters[name] = {
            'colour_updated':int((use & (permitted>0)).sum()),
            'luminance_updated':int((use & (delta_y!=0)).sum()),
            'positive_red_sum':float(offered[nonzero].sum()),
            'allowed_colour_red_sum':float(permitted[nonzero].sum()),
            'max_y_error':float(abs(rendered-target_y[use]).max()) if use.any() else 0.,
        }
    return base,counters


def run(case,output):
    patches = witnesses(case)
    original_adjust = roof.adjust
    calls=[]
    def adjust(*args):
        calls.append(1)
        return apply(*args,patches) if len(calls)==1 else original_adjust(*args)
    roof.adjust = adjust
    try:
        if case=='red':
            red.run(output)
        else:
            roof.run(case,output)
    finally:
        roof.adjust = original_adjust
    assert len(calls)==2
    data=json.loads(output.read_text())
    data['ratio_luminance_script_sha256']=roof.sha(Path(__file__))
    output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
