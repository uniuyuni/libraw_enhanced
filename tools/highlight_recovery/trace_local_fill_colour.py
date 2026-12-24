"""Causal diagnostic: neutralize only purple external anchors, never production."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label, binary_dilation, find_objects
from highlight_luminance_colour import extend_fields
from evaluate_luminance_detail import encode

ROOT=_paths.SHADEWAVE
OUT=ROOT/'tests/results/local-fill-gallery-v2'

def main():
    meta=json.loads(Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/X-T5 Room/source.json').read_text())
    transform=np.array(meta['transform']);coeff=np.array([.2126,.7152,.0722])@transform
    roi_info=json.loads((OUT/'roi-analysis.json').read_text())['cases']['room']
    ids={c['id'] for c in roi_info['components']}
    with np.load(OUT/'room/result.npz') as z:
        base=z['new'];out=base.astype(float).copy()
        labels,_=label(z['expanded_invalid'],np.ones((3,3),bool))
        boxes=find_objects(labels)
        neutral=np.linalg.solve(transform,np.ones(3));neutral/=neutral[1]
        if np.any(neutral<=0):raise ValueError('neutral anchor not positive')
        records=[]
        for ident in ids:
            b=boxes[ident-1];ext=(slice(b[0].start-1,b[0].stop+1),slice(b[1].start-1,b[1].stop+1))
            local=(labels[ext]==ident)&z['affected'][ext]
            ring=binary_dilation(local,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],bool))&~local
            rgb=base[ext].astype(float);lum=rgb@coeff;srgb=rgb@transform.T
            purple=ring & ~z['preserved'][ext] & (np.minimum(srgb[...,0],srgb[...,2])>1.01*srgb[...,1]) & (srgb[...,1]>0)
            fields=np.zeros(local.shape+(2,))
            fields[ring,0]=np.log(rgb[ring,0]/rgb[ring,1]);fields[ring,1]=np.log(rgb[ring,2]/rgb[ring,1])
            solved,_,_=extend_fields(fields,~local)
            def reconstruct(field):
                u=np.stack((np.exp(field[local,0]),np.ones(local.sum()),np.exp(field[local,1])),axis=-1)
                return u/(u@coeff)[:,None]*lum[local,None]
            replay=reconstruct(solved)
            error=float(np.max(np.abs(replay-z['colour_only'][ext][local])))
            if error>1e-9:raise ValueError('anchor replay mismatch')
            fields[purple,0]=np.log(neutral[0]);fields[purple,1]=np.log(neutral[2])
            solved,_,_=extend_fields(fields,~local)
            out[ext][local]=reconstruct(solved)
            records.append({'component':ident,'outer_purple_anchors':int(purple.sum()),'all_anchors':int(ring.sum()),'replay_max_abs':error})
        # Same original luminance in all colour-only variants.
        x,y,w,h=roi_info['display_box_xywh'];roi=np.zeros(base.shape[:2],bool);roi[y:y+h,x:x+w]=True;use=roi&z['affected']
        def purple_strength(rgb):
            srgb=rgb[use]@transform.T
            return float(np.mean(np.maximum(np.minimum(srgb[:,0],srgb[:,2])-srgb[:,1],0)/np.maximum(srgb@np.array([.2126,.7152,.0722]),1e-12)))
        info={'version':'0.1.0','purple_anchor_rule':'linear sRGB min(R,B)>1.01*G and G>0; diagnostic threshold only',
              'components':records,'roi_mean_purple_over_Y':{'baseline':purple_strength(base),'colour_only':purple_strength(z['colour_only']),'purple_anchors_neutralized':purple_strength(out)}}
        encode(out,{'transform':transform,'flip':int(meta['flip']),'exposure':float(meta['exposure'])},0).save(OUT/'room/anchor-ablation-0.png')
    (OUT/'anchor-trace.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    print(json.dumps(info,indent=2))

if __name__=='__main__':main()
