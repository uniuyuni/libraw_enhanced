"""Check same-scene CFA alignment and inspect near-saturation residuals."""
from pathlib import Path
import sys,json,hashlib

import numpy as np
from scipy.ndimage import binary_dilation
import libraw_enhanced as lre

p=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(p))
from shadewave_green_fullframe_confined import sensor, stream, classify_crop, native


def image(path):
    dn,cfa,g,black,white=sensor(path)
    peaks,levels,_=stream(dn,cfa,black,white)
    y,x=g['top_margin'],g['left_margin']
    h,w=g['active_height'],g['active_width']
    active=np.s_[y:y+h,x:x+w]
    dn,cfa=dn[active].copy(),cfa[active].copy()
    lost=classify_crop(dn,cfa,(y,x),peaks,levels,128)
    rgb,info,_=native(path,0)
    del rgb
    assert not info['spatial_black_levels']
    levels=np.asarray(info['black_levels'][:3],np.float32)
    return dn.astype(np.float32)-levels[cfa],cfa,lost,float(info['normalization_maximum'])


def run(short_p,long_p):
    a,c,sa,a_white=image(short_p)
    b,cc,sb,b_white=image(long_p)
    assert a.shape==b.shape and np.array_equal(c,cc)
    if np.median(a[::16,::16])>np.median(b[::16,::16]):
        a,b,sa,sb,a_white,b_white=b,a,sb,sa,b_white,a_white
        short_p,long_p=long_p,short_p
    h,w=a.shape
    ys,xs=np.mgrid[8:h-8:18,8:w-8:18]
    # Keep Bayer phase in the sparse alignment search.
    if np.unique(c[ys,xs]).size==1:
        ys,xs=np.mgrid[8:h-8:19,8:w-8:19]
    out={}
    for dy in (-4,-2,0,2,4):
        for dx in (-4,-2,0,2,4):
            va=a[ys+dy,xs+dx]
            vb=b[ys,xs]
            allowed=(va>.004*a_white)&(va<.80*a_white)&(vb<.78*b_white)
            if not allowed.any():
                continue
            k=float(np.median(vb[allowed]/va[allowed]))
            rel=abs(vb[allowed]-k*va[allowed])/np.maximum(vb[allowed],.03*b_white)
            out[(dy,dx)]=[float(np.median(rel)),k,int(allowed.sum())]
    dy,dx=min(out,key=lambda x:out[x][0])
    offset_stats=out[(dy,dx)]
    # Full-size align only when matching at the original raster coordinates.
    data={'short':short_p.name,'long':long_p.name,'offset_yx':[dy,dx],'ratio_global':offset_stats[1],
          'alignment_median_relative_error':offset_stats[0],
          'used_alignment_samples':offset_stats[2],
          'same_cfa_geometry':True,'long_saturation_RGB':np.bincount(c[sb],minlength=3).tolist()}
    if (dy,dx)!=(0,0):
        return data
    if offset_stats[0]>.05:
        data['alignment_residual_too_large_for_raw_site_scoring']=True
        return data
    clear=~binary_dilation(sa|sb,iterations=4)
    near=~sb&binary_dilation(sb&(c==0),iterations=2)
    for colour in range(3):
        k_index=c[ys,xs]==colour
        av=a[ys,xs][k_index];bv=b[ys,xs][k_index]
        u=(av>.004*a_white)&(av<.8*a_white)&(bv<.78*b_white)&clear[ys,xs][k_index]
        if not u.any():
            continue
        scale=float(np.median(bv[u]/av[u]))
        m=(c==colour)&~sa&(a>.004*a_white)&(a<.8*a_white)&(b<.92*b_white)
        subsets={}
        for label,zone in [('near_red_plateau',near),('clear',clear)]:
            chosen=m&zone
            if chosen.any():
                e=(b[chosen]-scale*a[chosen])/np.maximum(b[chosen],.04*b_white)
                subsets[label]={'count':int(chosen.sum()),'median_signed':float(np.median(e)),
                                'p95_abs':float(np.percentile(abs(e),95))}
        data[str(colour)]={'scale':scale,'subsets':subsets}
    return data


if __name__=='__main__':
    folder=Path(sys.argv[1])
    report=run(*map(Path,sys.argv[2:4]))
    (folder/'pair-audit.json').write_text(json.dumps(dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),data=report),
        indent=2,allow_nan=False)+'\n')
