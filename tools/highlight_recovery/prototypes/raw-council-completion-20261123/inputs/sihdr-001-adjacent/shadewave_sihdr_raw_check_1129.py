"""Score raw R reconstruction against a qualified short exposure, at identical CFA sites."""
from pathlib import Path
import hashlib,json,sys

import numpy as np
from scipy.ndimage import binary_dilation

p=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(p))
from shadewave_sihdr_adjacent_1129 import image
from shadewave_red_first import repair


def check(short_path,long_path,audit):
    a,c,sa,a_white=image(short_path)
    b,cb,sb,b_white=image(long_path)
    assert a.shape==b.shape and np.array_equal(c,cb)
    assert audit['offset_yx']==[0,0]
    m=np.array([audit[str(k)]['scale'] for k in range(3)])
    ref=a*m[c]
    upper=b.astype(float)
    clipped_red=sb&(c==0)&~binary_dilation(sb&(c!=0),iterations=2)
    hits=clipped_red&~sa&(a>.08*a_white)&(a<.80*a_white)&(ref>=b)
    # The short frame calibrates/qualifies the evaluation only.
    # The estimator receives only the long-exposure copy.
    known=(~sa)&(~sb)&(a>.045*a_white)&(a<.8*a_white)&(b<.78*b_white)
    size,halo=144,24
    windows=[]
    rows=[]
    for y in range(halo,len(b)-halo-size+1,size):
        for x in range(halo,b.shape[1]-halo-size+1,size):
            sl=np.s_[y:y+size,x:x+size]
            n=int(hits[sl].sum())
            if n<16:
                continue
            both=known[sl]
            qa=ref[sl][both];qb=upper[sl][both]
            error=abs(qa-qb)/np.maximum(qb,.04*b_white)
            if error.size<120:
                continue
            med,p90=np.quantile(error,[.5,.9])
            rows.append(dict(hits=n,median=float(med),p90=float(p90),active_yx=[y,x]))
            if med<=.05 and p90<=.15:
                windows.append((-n,float(p90),y,x))
    rows.sort(key=lambda d:(d['median'],d['p90']))
    result=dict(available_red_sites_whole_frame=int(hits.sum()),regional_windows_passing=len(windows),
                candidate_windows=len(rows),best_matching_windows=rows[:4])
    if not windows:
        return result
    _,p90,y,x=min(windows)
    sl=np.s_[y-halo:y+size+halo,x-halo:x+size+halo]
    inside=np.s_[halo:-halo,halo:-halo]
    dn=b[sl]
    valid=~sb[sl]
    which=c[sl]
    estimates,_=repair(dn,valid,which,np.ones(3))
    selected=hits[sl][inside]
    truth=ref[sl][inside][selected]
    vals={'clip':dn,**estimates}
    scores={}
    for k,v in vals.items():
        r=v[inside][selected]-truth
        scores[k]=dict(mae_dn=float(abs(r).mean()),median_signed_dn=float(np.median(r)),
                       p90_dn=float(np.percentile(abs(r),90)))
    result.update(active_yx=[y,x],held_red=int(selected.sum()),qualification_p90=p90,
                  raw_red_reference=score_description(),scores=scores)
    return result


def score_description():
    return 'Same CFA positions, short exposure scaled by per-channel factors calibrated outside loss.'


if __name__=='__main__':
    a,b,audit,out=map(Path,sys.argv[1:])
    paired=json.loads(audit.read_text())['data']
    results={'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'cases':check(a,b,paired)}
    out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
