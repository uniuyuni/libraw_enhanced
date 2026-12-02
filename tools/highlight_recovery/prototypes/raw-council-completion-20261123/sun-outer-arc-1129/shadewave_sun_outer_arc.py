"""Predict observed RAW from withheld angular sectors around clipped components."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0, str(ROOT))
from appearance_operator_holdout import C, main_island, read, reflection
from appearance_second_sun import saved_input
from review_local_holdout_1128 import read_case


def evaluate(mosaic, cfa, valid, angle_offset):
    island = main_island(~valid)
    distance = distance_transform_edt(~island)
    sample = valid & (mosaic > 0) & (distance > 0) & (distance <= 12)
    cy, cx = np.argwhere(island).mean(axis=0)
    y, x = np.nonzero(sample)
    theta = np.arctan2(y - cy, x - cx)
    sectors = ((theta - angle_offset) * (4 / np.pi)).astype(float)
    sectors = np.floor(sectors).astype(int) % 8
    dist = distance[sample] / 12.
    # Shape-aligned coordinates use only the observed saturation component.
    # An angle-dependent model allows chromatic gradient and anisotropic falloff.
    radial = np.column_stack((np.ones_like(dist), dist, dist**2))
    angular = np.column_stack((np.cos(theta), np.sin(theta),
                               np.cos(2*theta), np.sin(2*theta)))
    directional = np.column_stack((radial, angular, dist[:, None]*angular[:, :2]))
    values = np.log(mosaic[sample])
    colours = cfa[sample]
    report = []
    for colour in range(3):
        folds = []
        for sector in range(8):
            train = (colours == colour) & (sectors != sector)
            test = (colours == colour) & (sectors == sector)
            if test.sum() < 16 or train.sum() < 36:
                folds.append(None)
                continue
            targets = values[test]
            errors = {}
            for name, model in (('flat', radial[:, :1]), ('radial', radial),
                                ('directional', directional)):
                coeff, _, rank, _ = np.linalg.lstsq(model[train], values[train], rcond=None)
                assert rank == model.shape[1]
                errors[name] = float(np.mean(abs(model[test] @ coeff - targets)))
            folds.append({'n': int(test.sum()), 'log_mae': errors})
        scored = [fold for fold in folds if fold is not None]
        assert scored
        means = {method: float(np.mean([fold['log_mae'][method] for fold in scored]))
                 for method in ('flat', 'radial', 'directional')}
        report.append({'equal_sector_log_mae': means, 'folds': folds})
    return {'component_area': int(island.sum()), 'band_samples': int(sample.sum()),
            'by_colour': report}


def main():
    sun, _ = read_case('sun')
    assert np.array_equal(sun['mosaic'], read(C/'sun/inputs.npz')['mosaic'])
    known = sun['roi'] & ~binary_dilation(~sun['valid'], iterations=4)
    dn = np.rint(sun['mosaic'] * sun['maximum'])
    artificial = {}
    for quantile in (.90, .97):
        white = np.floor(np.quantile(dn[known], quantile))
        held = sun['valid'] & (dn > white)
        mosaic = sun['mosaic'].copy()
        mosaic[held] = white / sun['maximum']
        artificial[f'_DSF3426_holdout_{quantile}'] = dict(sun, mosaic=mosaic,
                                                         valid=sun['valid'] & ~held)
    second_sun, _ = saved_input()
    scenes = {'_DSF3426': sun, '_DSF5366': second_sun, **artificial,
              'warm': read(C.parent/'warm_to_neutral-colour-pair-inputs.npz'),
              'two_colour_reflection': reflection()}
    results = {name: [evaluate(d['mosaic'], d['cfa'], d['valid'], offset)
                      for offset in (0., np.pi / 8.)]
               for name, d in scenes.items()}
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'method': '12 px outer band; leave one of eight arcs out; two start angles; log RAW.',
        'results': results,
    }, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
