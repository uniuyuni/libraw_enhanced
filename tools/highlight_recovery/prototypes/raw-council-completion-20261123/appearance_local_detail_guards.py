"""Check numerical contracts and render the fixed real solar comparison."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from appearance_core_majority import C, R, read, render
from appearance_local_detail import transfer
from raw_first_real import encode, orient


def bit_equal(a,b):
    return np.array_equal(np.asarray(a,dtype=np.float64).view(np.uint64),
                          np.asarray(b,dtype=np.float64).view(np.uint64))


def main():
    d = read(C/'sun/inputs.npz')
    current = read(C/'sun/result.npz')['ratio']
    original, _ = transfer(d,current)
    scaled = d.copy()
    for k in ('base','before','mosaic'):
        scaled[k] = 4. * d[k]
    output, _ = transfer(scaled,current*4.)
    scale_error = float(abs(output['local'] - 4.*original['local']).max())
    assert scale_error < 1e-5 and (output['local'] > 1.).any()
    modified = scaled.copy()
    modified['base'] = scaled['base'].copy()
    probe = (current*4.).copy()
    active = np.any(original['majority'] != current,axis=-1)
    ay,ax = np.argwhere(active)[len(np.argwhere(active))//2]
    outside = (scaled['weight'] == 0) & ~scaled['core']
    oy,ox = np.argwhere(outside)[0]
    probe[ay,ax,0] = -.25
    probe[oy,ox,0] = -.50
    probe[oy,ox,1] = -0.0
    modified['base'][oy,ox,:] = probe[oy,ox,:]
    negative, details = transfer(modified,probe)
    checked = negative['local']
    invariant = scaled['core'] | (scaled['weight']==0) | (probe<0).any(-1)
    assert bit_equal(checked[invariant],probe[invariant])
    assert details['changed'] > 0
    assert (checked > 1.).any() and np.isfinite(checked).all()
    no_op = C.parent
    untouched = read(no_op/'no_op-colour-pair.npz')['current']
    empty,_ = transfer(read(no_op/'no_op-colour-pair-inputs.npz'),untouched)
    assert bit_equal(empty['local'],untouched)
    fixed = read(R/'tests/results/local-highlight-fill-v2/linear.npz')
    original['reference'] = fixed['colour-y']
    flip = int(d['flip'])
    view = orient(d['roi'],flip)
    y,x = np.nonzero(view)
    box = (x.min(),y.min(),x.max()+1,y.max()+1)
    params = dict(transform=d['transform'],exposure=float(d['exposure']),flip=flip)
    names = [('fusion','Current fusion'),('local','Local detail'),('majority','Whole region'),('reference','Approved 3')]
    tiles = [encode(original[k],params,-6).crop(box) for k,_ in names]
    w,h = tiles[0].size
    zoom = 4
    panel = Image.new('RGB',(4*w*zoom,h*zoom+23),(22,22,22))
    writer = ImageDraw.Draw(panel)
    for i,(tile,(_,name)) in enumerate(zip(tiles,names)):
        panel.paste(tile.resize((w*zoom,h*zoom),Image.Resampling.NEAREST),(i*w*zoom,23))
        writer.text((i*w*zoom+8,5),name,fill='white')
    stats = dict(scale_RGB_max_error=scale_error,no_op_bit_equal=True,
                 protected_pixels=int(invariant.sum()), unchanged_negative_signed_zero=True,
                 above_one=int((checked>1.).sum()), active_with_probe=details['changed'])
    endpoint=Path(sys.argv[1])
    panel.save(endpoint.with_suffix('.png'))
    endpoint.write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=stats),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()

