"""Add the earlier sky/sun/pink controls without re-estimating their colour."""
import copy
import json
import shutil
from pathlib import Path

import numpy as np

from evaluate_affine_luminance_real import old_probes
from evaluate_luminance_detail import BASE, encode
from luminance_detail_metrics import detail_metrics
from luminance_gain_application import apply_low_frequency_gain

EARLIER = BASE.parent/'raw-luminance-affine'
LABELS = {'IMGP1858-sky': '空の広い勾配・IMGP1858', '_DSF3426': '朝日と空・DSF3426',
          '_DSF3258': 'ピンクの夕空・DSF3258'}


def main():
    output = BASE/'comparison'
    records = json.loads((output/'results-with-gain.json').read_text())
    data_by_name = {name: data for name, data in old_probes() if name == 'IMGP1858-sky'}
    for name, folder in [('_DSF3426', 'real-inputs-center'), ('_DSF3258', 'real-inputs')]:
        with np.load(EARLIER/folder/f'{name}.npz', allow_pickle=False) as z:
            data_by_name[name] = {k: z[k].copy() for k in z.files}
    for name, data in data_by_name.items():
        source = EARLIER/'real-center'/name
        direct_path, gain_path = output/'overview-direct'/name, output/'overview-gain'/name
        direct_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, direct_path)
        gain_path.mkdir(parents=True, exist_ok=False)
        direct = json.loads((source/'result.json').read_text())
        direct.update(directory='overview-direct/'+name, context_label='輝度を置換')
        gain = copy.deepcopy(direct)
        gain.update(directory='overview-gain/'+name, context_label='補正量を平滑化', application='smoothed-log-gain')
        gain['methods'] = {}
        with np.load(source/'linear.npz') as z:
            arrays = {k: z[k].copy() for k in z.files}
        saved = {'reference_y': arrays['reference']}
        for method in ('ratio', 'affine'):
            y, use, info = apply_low_frequency_gain(arrays['reference'], arrays[method], arrays[method+'_applied'])
            image = data['before'].copy()
            image[use] *= (y[use]/arrays['reference'][use])[..., None]
            for ev in (0, -2, -4):
                encode(image, data, ev).save(gain_path/f'{method}-ev{ev}.png')
            shutil.copy2(source/f'{method}-status.png', gain_path/f'{method}-status.png')
            gain['methods'][method] = dict(application=info, whole=detail_metrics(arrays['reference'], y, use))
            saved[method+'_applied_y'], saved[method+'_applied'] = y, use
        for ev in (0, -2, -4):
            shutil.copy2(source/f'reference-ev{ev}.png', gain_path/f'reference-ev{ev}.png')
        np.savez_compressed(gain_path/'linear.npz', **saved)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3))
        average_axis = 0 if name == '_DSF3426' else 1
        for method, y in [('reference', arrays['reference']), ('ratio', saved['ratio_applied_y']),
                           ('affine', saved['affine_applied_y'])]:
            ax.plot(np.median(y, axis=average_axis), label=method)
        ax.set(title=name+' / smoothed gain, applied Y', xlabel='Native crop coordinate', ylabel='Profile-linear Y')
        ax.legend(fontsize=8); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(gain_path/'profile.png', dpi=120); plt.close(fig)
        (direct_path/'result.json').write_text(json.dumps(direct, indent=2, ensure_ascii=False, allow_nan=False))
        (gain_path/'result.json').write_text(json.dumps(gain, indent=2, ensure_ascii=False, allow_nan=False))
        records.append(dict(name=name, label=LABELS[name], variants={'gain': gain, 'direct': direct}))
    (output/'results-with-gain.json').write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False))
    print('Overview controls added; total locations:', len(records))


if __name__ == '__main__':
    main()
