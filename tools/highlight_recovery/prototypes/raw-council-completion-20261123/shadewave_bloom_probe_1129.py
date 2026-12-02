"""Sensitivity of fixed red reconstruction to a hypothetical near-site signal bias."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from scipy.ndimage import binary_dilation, convolve

root=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root))
from shadewave_red_first import source, repair


def run(item,config):
    raw,valid,cfa,roi=(item[k] for k in ('dn','valid','cfa','roi'))
    known=roi&~binary_dilation(~valid,iterations=4)
    known &= valid&(cfa==0)&(raw>0)
    w=config['wb']
    results={}
    for percentile in (.9,.97):
        cap=float(np.floor(np.quantile(raw[known],percentile)))
        hidden=valid&(cfa==0)&(raw>cap)
        held=hidden&known
        clipped=raw.copy()
        clipped[hidden]=cap
        remain=valid&~hidden
        # Hypothetical leakage only, known because we imposed clipping.
        # The withheld source is never passed to the reconstruction itself.
        kernel=np.array([[0.,.25,0.],[.25,0.,.25],[0.,.25,0.]])
        leak=convolve(np.where(hidden,raw-cap,0.),kernel,mode='constant')
        bump=remain&(cfa==1)&(leak>0.)
        assert bump.any()
        record={}
        for fraction in (0.,.10,.25):
            corrupted=clipped.copy()
            corrupted[bump]+=fraction*leak[bump]
            np.testing.assert_array_equal(corrupted[cfa==0],clipped[cfa==0])
            restored, _=repair(corrupted,remain,cfa,w)
            record[str(fraction)]={tag:float(abs(r[held]-raw[held]).mean()) for tag,r in restored.items()}
        results[str(percentile)]={
            'held':int(held.sum()),'valid_green_sites_with_hypothetical_bias_in_roi':int((bump&roi).sum()),
            'clip_red_mae_dn':float(abs(clipped[held]-raw[held]).mean()),
            'green_bias_p95_dn_at_quarter':float(np.quantile(.25*leak[bump&roi],.95)),
            'mae_red_dn':record,
        }
    return results


if __name__=='__main__':
    items,config=source()
    result=run(items['red'],config)
    Path(sys.argv[1]).write_text(json.dumps(dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        purpose='Sensitivity, no inference of real K-70 blooming amplitude',cases=result),indent=2,allow_nan=False)+'\n')
