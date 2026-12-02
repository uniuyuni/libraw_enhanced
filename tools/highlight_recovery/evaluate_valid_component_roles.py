"""Separate G and RB restoration on the two priority scenes, as diagnostics."""
import hashlib
import json

import cv2
import numpy as np

from evaluate_validity_ablation import INPUT, OUTPUT, restoration_amount, metrics
from evaluate_highlight_recovery import display
from export_highlight_recovery_gallery import linear_display, orient


def main():
    cv2.setNumThreads(1)
    for name in ('IMGP1858', '_DSF4124'):
        for path in sorted((INPUT / name).glob('roi*.npz')):
            dest = OUTPUT / name / path.stem
            if not (dest / 'metadata.json').exists():
                continue
            with np.load(path) as data:
                pack = {k:data[k] for k in data.files}
            before, final = pack['before'], pack['final']
            amount = restoration_amount(pack['cfa'], pack['clipped'].astype(bool), pack['mosaic'], pack['ceiling'])
            change = amount * (before-final)
            g = final.copy(); g[...,1] += change[...,1]
            rb = final.copy(); rb[...,0] += change[...,0]; rb[...,2] += change[...,2]
            # The interventions are disjoint; their combination is the existing
            # full valid-component restoration, without changing any estimate.
            np.testing.assert_allclose(g+rb-final, final+change, atol=1e-6)
            result = {}
            for key, image in [('valid_g_restored', g), ('valid_rb_restored', rb)]:
                for view, gain in [('ev0',1),('evm2',.25),('evm4',.0625)]:
                    encoded = (display(image, pack['transform'], float(pack['exposure'])) if view=='ev0'
                               else linear_display(image, pack['transform'], float(pack['exposure'])*gain))
                    encoded = orient(encoded, int(pack['flip']))
                    suffix = '' if view=='ev0' else '-'+view
                    cv2.imwrite(str(dest/(key+suffix+'.png')), cv2.cvtColor(encoded,cv2.COLOR_RGB2BGR))
                    h,w=encoded.shape[:2]; scale=min(1,900/max(h,w))
                    preview=cv2.resize(encoded,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA) if scale<1 else encoded
                    cv2.imwrite(str(dest/(key+suffix+'-preview.png')),cv2.cvtColor(preview,cv2.COLOR_RGB2BGR))
                    if view=='ev0': result[key]=metrics(image,final,pack,encoded)
                    result[key][view+'_channel_at_254_fraction']=float(np.mean(encoded>=254))
            (dest/'component-roles.json').write_text(json.dumps(dict(
                source_pack_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), variants=result,
                caveat='Only G or only RB restoration; missing components are not re-estimated. These disjoint interventions identify dependencies in the current model, not ground-truth corrections.'),indent=2))
            print(name,path.stem,flush=True)


if __name__=='__main__':
    main()
