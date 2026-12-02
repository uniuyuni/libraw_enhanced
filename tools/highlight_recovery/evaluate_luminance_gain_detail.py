"""Compare direct Y replacement with smoothed-gain application, same models."""
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np

from evaluate_luminance_detail import BASE, LABELS, YCOEF, encode, section
from luminance_detail_metrics import context_metrics, detail_metrics
from luminance_gain_application import apply_low_frequency_gain

VERSION = '0.1.0'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=BASE/'comparison')
    parser.add_argument('--probes', type=Path, default=BASE/'probes')
    args = parser.parse_args()
    records = json.loads((args.directory/'results.json').read_text())
    all_metrics = []
    for group in records:
        name = group['name']
        group['label'] = LABELS.get(name, name)
        with np.load(args.probes/f'{name}.npz', allow_pickle=False) as z:
            probe = {k: z[k].copy() for k in z.files}
        reference = probe['reference'][section(probe['inner_box'])]
        gains = {}
        for context in ('halo96', 'crop-only'):
            original = args.directory/context/name
            output = args.directory/('gain-'+context)/name
            output.mkdir(parents=True, exist_ok=False)
            with np.load(original/'linear.npz') as z:
                direct = {k: z[k].copy() for k in z.files}
            r = copy.deepcopy(group['variants'][context])
            r.update(directory='gain-'+context+'/'+name, application='smoothed-log-gain',
                     version=VERSION, context_label=('周辺96px' if context == 'halo96' else '切り出し内のみ')+'・補正量を平滑化',
                     has_unrecovered=True)
            r['methods'] = {}
            saved = {'reference_y': direct['reference_y'], 'near_clip': direct['near_clip']}
            gains[context] = {}
            for method in ('ratio', 'affine'):
                y, use, info = apply_low_frequency_gain(direct['reference_y'], direct[method+'_y'],
                                                         direct[method+'_applied'], sigma=3.)
                if not np.array_equal(use, direct[method+'_applied']):
                    raise RuntimeError('Application support changed unexpectedly')
                candidate = reference.copy()
                candidate[use] *= (y[use]/direct['reference_y'][use])[..., None]
                if not np.isfinite(candidate).all():
                    raise RuntimeError('Nonfinite diagnostic RGB')
                r['methods'][method] = dict(application=info,
                    applied_fraction=float(use.mean()),
                    whole=detail_metrics(direct['reference_y'], y, use),
                    near_clip=detail_metrics(direct['reference_y'], y, use & direct['near_clip']),
                    away_from_clip=detail_metrics(direct['reference_y'], y, use & ~direct['near_clip']))
                saved.update({method+'_applied_y': y, method+'_applied': use})
                gains[context][method] = (y, use)
                for ev in (0, -2, -4):
                    encode(candidate, probe, ev).save(output/f'{method}-ev{ev}.png')
                shutil.copy2(original/f'{method}-status.png', output/f'{method}-status.png')
            for method in ('reference', 'unrecovered'):
                for ev in (0, -2, -4):
                    shutil.copy2(original/f'{method}-ev{ev}.png', output/f'{method}-ev{ev}.png')
            np.savez_compressed(output/'linear.npz', **saved)
            (output/'result.json').write_text(json.dumps(r, indent=2, ensure_ascii=False, allow_nan=False))
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 3))
            for method, values in [('reference', direct['reference_y']),
                                    ('ratio', saved['ratio_applied_y']), ('affine', saved['affine_applied_y'])]:
                ax.plot(values[len(values)//2], label=method)
            ax.set(title=name+' / smoothed gain', xlabel='Native central-row coordinate', ylabel='Profile-linear Y')
            ax.legend(fontsize=8); ax.grid(alpha=.2)
            fig.tight_layout(); fig.savefig(output/'profile.png', dpi=120); plt.close(fig)
            group['variants']['gain-'+context] = r
            all_metrics.append(r)
        group['gain_context_difference'] = {
            method: context_metrics(gains['halo96'][method][0], gains['crop-only'][method][0],
                                    gains['halo96'][method][1] & gains['crop-only'][method][1])
            for method in ('ratio', 'affine')}
        for context in ('halo96', 'crop-only'):
            direct_record = group['variants'][context]
            direct_record['context_label'] = ('周辺96px' if context == 'halo96' else '切り出し内のみ')+'・輝度を置換'
            direct_record['has_unrecovered'] = True
        # Keep seven locations in the menu, with application/context as variants.
        group['variants'] = {k: group['variants'][k] for k in
                             ('gain-halo96', 'halo96', 'gain-crop-only', 'crop-only')}
        print(name, 'gain variants done', flush=True)
    (args.directory/'results-with-gain.json').write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False))
    (args.directory/'gain-metrics.json').write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
