"""Build the isolated SDR tone experiment's synchronized native-pixel viewer."""
import json
from pathlib import Path

ROOT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
OUT = ROOT / 'sky-tone-rendering'
LABELS = {'baseline': '③・元の参考表示', 'brightness': '明るさ変更',
          'colour': '色の移行変更', 'combined': '両方変更'}


def build():
    records = []
    for name in ('IMGP1858', '_DSF4124'):
        source = ROOT / 'highlight-green-fullframe' / name
        record = json.loads((source / 'result.json').read_text())
        sources = {key: {'label': label, 'path': f'{name}/{key}.png',
                         'preview': f'{name}/{key}-preview.png'}
                   for key, label in LABELS.items()}
        sources['lightroom'] = {'label': 'Lightroom・標準比較',
                               'path': f'../highlight-green-fullframe/{name}/lightroom-standard-ev0.png',
                               'preview': f'../highlight-green-fullframe/{name}/lightroom-standard-ev0.png'}
        if name == 'IMGP1858':
            sources['camera'] = {'label': 'カメラJPEG',
                                 'path': '../IMGP1858-highlight-display/camera.png',
                                 'preview': '../IMGP1858-highlight-display/camera-preview.jpg'}
            presets = [{'label': '上側の空', 'x': 5580, 'y': 500},
                       {'label': '空の移行部', 'x': 5580, 'y': 1400},
                       {'label': '明るい空', 'x': 5400, 'y': 2750}]
        else:
            presets = record['presets']
        records.append(dict(name=name, width=record['width'], height=record['height'],
                            presets=presets, sources=sources))
    template = Path(__file__).with_name('sky_tone_viewer.html').read_text()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'index.html').write_text(template.replace('__CATALOG__', json.dumps(records, ensure_ascii=False)))
    (OUT / 'catalog.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    build()
