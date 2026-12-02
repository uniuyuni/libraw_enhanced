"""Attribute reproduction of the approved solar appearance to channels."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from appearance_core_majority import C, R, read, render
from raw_first_real import encode, orient


def channel_diagnostics():
    reference = read(R/'tests/results/local-highlight-fill-v2/linear.npz')
    d = read(C/'sun/inputs.npz')
    fusion = read(C/'sun/result.npz')['ratio']
    proposal, metadata = render(d, fusion)
    target, region = reference['colour-y'], reference['affected']
    outputs = {'current': fusion, 'appearance': proposal, 'reference': target}
    for k, channel in enumerate('RGB'):
        image = fusion.astype(float).copy()
        image[..., k] = proposal[..., k]
        outputs['only_' + channel] = image
    results = {}
    for key, rgb in outputs.items():
        error = abs(rgb[region] - target[region])
        results[key] = dict(rgb_mae=float(error.mean()),
                            channel_mae=error.mean(axis=0).tolist())
    # Saving the same display transform for direct comparison with the fixed
    # reference. The tight box comes from the acquisition ROI, not the score.
    box_mask = orient(d['roi'], int(d['flip']))
    y, x = np.nonzero(box_mask)
    box = (x.min(), y.min(), x.max()+1, y.max()+1)
    parameters = dict(transform=d['transform'], exposure=float(d['exposure']),
                      flip=int(d['flip']))
    panels = [encode(outputs[key], parameters, -6).crop(box)
              for key in ('current','only_R','appearance','reference')]
    width, height = panels[0].size
    result = Image.new('RGB', (4*width, height))
    for i, panel in enumerate(panels):
        result.paste(panel, (i*width, 0))
    return results, result


if __name__ == '__main__':
    results, image = channel_diagnostics()
    path = Path(sys.argv[1])
    path.write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        purpose='Known solar target attribution. No automatic rule or generalization claim.',
        cases=results), indent=2, allow_nan=False) + '\n')
    image.save(path.with_suffix('.png'))

