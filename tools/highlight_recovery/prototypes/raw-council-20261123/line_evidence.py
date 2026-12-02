"""Fixed CFA geometry probe. The detector reads clipped observations only."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
XTRANS = ROOT.parent / 'raw-council-20261121' / 'replay' / 'sun' / 'inputs.npz'
y, x = np.mgrid[-48:48, -48:48]
light = .55 + .70 * np.exp(-((x*x+y*y)/25**2)**2)
headroom_gate = np.clip((.99-light)/.10, 0, 1)
clipped_gate = np.clip((light-1.02)/.08, 0, 1)
ridge = .10 * np.exp(-.5 * (y/1.5)**2) * np.maximum(headroom_gate, clipped_gate)
saturated = np.hypot(x, y) < 12
# Identical visible shoulders, but a line that fades out within the clipped interior.
ridge_interrupted = ridge * np.clip((np.hypot(x, y)-4)/6, 0, 1)
scenes = dict(smooth=light, continuous=light+ridge,
              one_sided=light+ridge*(x<0), interrupted=light+ridge_interrupted)


def detect(observed, valid, cfa):
    sites = valid & (cfa == 1)
    # Split by CFA repeat block rather than row parity so both splits sample the line.
    repeat = 2 if np.array_equal(cfa[:,2:], cfa[:,:-2]) else 6
    split = ((x+48)//repeat) % 2
    score = []
    for side in (-1, 1):
        for half in (0, 1):
            band = sites & (side*x >= 26) & (side*x < 44) & (split == half)
            # Compare matched columns to remove differences in radial brightness.
            diffs = []
            for col in np.unique(x[band]):
                selected = band & (x == col)
                center = selected & (abs(y) <= 2)
                above = selected & (y >= 5) & (y <= 9)
                below = selected & (y <= -5) & (y >= -9)
                if center.any() and above.any() and below.any():
                    diffs.append(float(observed[center].mean() - .5*(observed[above].mean()+observed[below].mean())))
            score.append(dict(columns=len(diffs), contrast=float(np.mean(diffs)) if diffs else None))
    found = all(z['columns'] >= 3 and z['contrast'] > .05 for z in score)
    return dict(detected=found, side_split_scores=score)


with np.load(XTRANS) as z:
    xtrans = z['cfa'][:96,:96]
results = {}
assert np.all(light[saturated] > 1)
for sensor, cfa in [('Bayer', (x%2+y%2)), ('X-Trans', xtrans)]:
    clipped = {key: np.minimum(value, 1.) for key,value in scenes.items()}
    original_mask = clipped['smooth'] < 1
    # Keep the noise-free forward model's saturation geometry exactly matched.
    for key, im in clipped.items():
        newly_clipped = original_mask & (im == 1)
        assert not newly_clipped.any(), (key, int(newly_clipped.sum()))
    assert np.array_equal(clipped['continuous'], clipped['interrupted'])
    by_case = {key: detect(im, original_mask, cfa) for key,im in clipped.items()}
    results[sensor] = dict(saturated_sites=int((~original_mask).sum()), cases=by_case,
                           center_truth_difference=float((scenes['continuous']-scenes['interrupted'])[48,48]))
report = dict(results=results, notes='Fixed alignment and contrast threshold; no orientation search, output restoration or camera noise. Repeat-block subsets are robustness checks rather than independent images.',
              code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              xtrans_source_sha256=hashlib.sha256(XTRANS.read_bytes()).hexdigest())
(ROOT/'line-evidence.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(results))
