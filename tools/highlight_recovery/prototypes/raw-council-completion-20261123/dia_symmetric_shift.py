"""Audit how much residual frame-origin dependence survives four Bayer origins."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from appearance_core_majority import O,read
from dia_bayer_symmetric import predict


ORIGINS=((0,0),(0,1),(1,0),(1,1))


def repair(data):
    valid,m=data['valid'],data['mosaic']
    pred=np.stack([predict(data,o)[0] for o in ORIGINS])
    n=np.isfinite(pred).sum(0)
    q=np.divide(np.nansum(pred,axis=0),n,out=np.zeros_like(m,dtype=float),where=n>0)
    update=~valid&(n>0)
    result=m.copy()
    result[update]=np.maximum(m[update],q[update])
    assert np.array_equal(result[~update].view(np.uint32),m[~update].view(np.uint32))
    return result,update


def trial(path):
    d=read(path)
    no=d['mosaic'].copy()
    no[0,0]=-.5;no[0,1]=-0.
    assert d['valid'][0,0] and d['valid'][0,1]
    edit={**d,'mosaic':no}
    unchanged=repair({**edit,'valid':np.ones_like(edit['valid'])})[0]
    assert np.array_equal(unchanged.view(np.uint32),no.view(np.uint32))
    base,use=repair(d)
    core_updates=int(((d['mosaic']!=base)&d['core']).sum())
    results=[]
    region=d['roi']&(use|(~d['valid']&(d['weight']>0)))
    for shift in ((0,1),(1,0),(1,1)):
        data={**d,**{k:np.roll(d[k],shift,axis=(0,1)) for k in ('cfa','valid','mosaic')}}
        new,_=repair(data)
        output=np.roll(new,tuple(-i for i in shift),axis=(0,1))
        changes=abs(output-base)[region]
        results.append(dict(shift=shift,changed=int((changes>0.).sum()),
            max=float(changes.max()),p95=float(np.quantile(changes,.95)),
            mae=float(changes.mean())))
    return dict(positive_core_samples_changed=core_updates,roi_sites=int(region.sum()),translation=results)


if __name__=='__main__':
    cases={p.name:trial(p) for p in sorted((O/'holdout-padded').glob('magenta_warm_line_bayer_p*-inputs.npz'))}
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases),indent=2,allow_nan=False)+'\n')

