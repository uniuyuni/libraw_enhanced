"""Export the selected trial-3 images at native resolution, with resumable stages."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from analyze_highlight_hydrangea import prepare
from evaluate_highlight_gate_trials import REGIONS
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from evaluate_highlight_recovery import camera_to_srgb, display
from export_highlight_recovery_gallery import export_fingerprint, inventory, linear_display, orient
from highlight_chroma_frame import FRAME_VERSION, refine_frame
from highlight_gate_trials import retain_green

ROOT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs')
CORE = ROOT / 'highlight-core-review'
REGRESSION = ROOT / 'highlight-green-regression'
BEST = ROOT / 'highlight-guided24-selected'
VIEWS = ('ev0', 'evm2', 'evm4')


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def fingerprint(entry):
    digest = hashlib.sha256(export_fingerprint().encode())
    for name in ('export_highlight_green_fullframe.py', 'highlight_chroma_frame.py',
                 'highlight_chroma_field.py', 'analyze_highlight_hydrangea.py',
                 'highlight_trial_native.py', 'evaluate_highlight_masked_rgb.py',
                 'highlight_gate_trials.py'):
        digest.update((Path(__file__).parent / name).read_bytes())
    path = Path(entry['path'])
    stat = path.stat()
    digest.update(str((path, stat.st_size, stat.st_mtime_ns)).encode())
    for path in (CORE / entry['name'] / 'result.json', BEST / entry['name'] / 'result.json'):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def regions(entry):
    if entry['name'] == '_DSF4124':
        return REGIONS
    old = json.loads((CORE / entry['name'] / 'result.json').read_text())
    return [(r['label'], *r['raw_box'], r['raw_box'][2]) for r in old['crops']]


def presets(entry, flip, h, w):
    old = json.loads((CORE / entry['name'] / 'result.json').read_text())
    output = []
    for region in old['crops']:
        y, x, size = region['raw_box']; cy, cx = y + size / 2, x + size / 2
        if flip == 5: px, py = cy, w - 1 - cx
        elif flip == 6: px, py = h - 1 - cy, cx
        elif flip == 3: px, py = w - 1 - cx, h - 1 - cy
        else: px, py = cx, cy
        output.append(dict(label=region['label'].replace('Claudeの', ''), x=px, y=py))
    return output


def evaluate(entry, output):
    directory = output / entry['name']; directory.mkdir(parents=True, exist_ok=True)
    key = fingerprint(entry); marker = directory / 'result.json'
    if marker.exists():
        record = json.loads(marker.read_text())
        if record.get('fingerprint') == key and all((directory / p).exists() for p in
            ['green-linear.npy'] + [f'green-{v}{suffix}' for v in VIEWS for suffix in ('.png', '-preview.jpg')]):
            print(entry['name'], 'already complete', flush=True)
            return record
    start = time.perf_counter(); cache = directory / 'source.json'
    valid = cache.exists() and (directory / 'source-linear.npy').exists() and (directory / 'weight.npy').exists()
    info = json.loads(cache.read_text()) if valid else {}
    valid = valid and info.get('fingerprint') == key
    if not valid:
        print(entry['name'], 'native decoding', flush=True)
        _, data, meta, cfa, clipped, raw, wb, before, current = prepare(entry)
        weight = headroom_weight(raw, cfa, clipped, (meta['white'] - data['black_levels']) / data['maximum'])
        del raw, cfa, clipped, wb; gc.collect()
        source = np.lib.format.open_memmap(directory / 'source-linear.npy', mode='w+', dtype=np.float32, shape=before.shape)
        changed = 0
        for y in range(0, len(weight), 128):
            sl = np.s_[y:y+128]
            old = masked_recovery(before[sl], current[sl], weight[sl])
            new, detail = retain_green(before[sl], current[sl], old, weight[sl])
            source[sl] = new; changed += detail['direct_changed']
        source.flush(); np.save(directory / 'weight.npy', weight)
        transform = camera_to_srgb(data['mat']); h, w = weight.shape
        info = dict(fingerprint=key, transform=transform.tolist(), flip=int(meta['flip']),
                    raw_height=h, raw_width=w, direct_changed=changed,
                    exposure=json.loads((BEST / entry['name'] / 'result.json').read_text())['exposure'],
                    decode_seconds=time.perf_counter()-start)
        write_json(cache, info)
        del source, weight, before, current, data; gc.collect()
    transform = np.asarray(info['transform']); h, w = info['raw_height'], info['raw_width']
    source = np.load(directory / 'source-linear.npy', mmap_mode='r')
    weight = np.load(directory / 'weight.npy', mmap_mode='r')
    field_marker = directory / 'field.json'
    field_info = json.loads(field_marker.read_text()) if field_marker.exists() else {}
    if field_info.get('fingerprint') != key or not (directory / 'green-linear.npy').exists():
        print(entry['name'], 'full-frame colour field', flush=True)
        destination = np.lib.format.open_memmap(directory / 'green-linear.npy', mode='w+', dtype=np.float32, shape=source.shape)
        def progress(y, height):
            if y % 2048 == 0 or y == height: print(entry['name'], f'{y}/{height}', flush=True)
        field_start = time.perf_counter()
        _, diagnostics = refine_frame(source, weight, transform, prior_weakening=0, out=destination, progress=progress)
        destination.flush(); del destination
        field_info = dict(fingerprint=key, diagnostics=diagnostics, filter_seconds=time.perf_counter()-field_start)
        write_json(field_marker, field_info)
    result = np.load(directory / 'green-linear.npy', mmap_mode='r')
    comparisons = []
    for i, (label, y, x, rh, rw) in enumerate(regions(entry)):
        with np.load(REGRESSION / entry['name'] / f'{i}-linear.npz') as saved:
            delta = np.abs(result[y:y+rh, x:x+rw] - saved['a'])
            comparisons.append(dict(label=label, raw_box=[y, x, rh, rw], max_abs=float(delta.max()),
                                    mean_abs=float(delta.mean()), tolerance=0.002))
    del source, weight; gc.collect()
    for view in VIEWS:
        print(entry['name'], view, 'lossless export', flush=True)
        encoded = np.empty((h, w, 3), np.uint8)
        for y in range(0, h, 128):
            rgb = result[y:y+128]
            encoded[y:y+128] = (display(rgb, transform, info['exposure']) if view == 'ev0' else
                linear_display(rgb, transform, info['exposure'] * (.25 if view == 'evm2' else .0625)))
        picture = Image.fromarray(orient(encoded, info['flip']))
        picture.save(directory / f'green-{view}.png', compress_level=1)
        picture.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        picture.save(directory / f'green-{view}-preview.jpg', quality=94)
        del picture, encoded; gc.collect()
    width, height = (h, w) if info['flip'] in (5, 6) else (w, h)
    record = dict(name=entry['name'], directory=entry['name'], version=FRAME_VERSION, fingerprint=key,
                  source_path=entry['path'], transform=info['transform'], flip=info['flip'], exposure=info['exposure'],
                  raw_width=w, raw_height=h, width=width, height=height, presets=presets(entry, info['flip'], h, w),
                  direct_changed=info['direct_changed'], diagnostics=field_info['diagnostics'],
                  roi_comparisons=comparisons, decode_seconds=info['decode_seconds'],
                  filter_seconds=field_info['filter_seconds'], elapsed_this_run=time.perf_counter()-start)
    write_json(marker, record)
    print(entry['name'], 'finished', 'ROI max', max((r['max_abs'] for r in comparisons), default=0), flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--names', nargs='+')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2); records = []
    for entry in sorted(inventory(), key=lambda e: e['name'] != '_DSF4124'):
        if args.names and entry['name'] not in args.names: continue
        records.append(evaluate(entry, args.output))
        write_json(args.output / 'results.json', records)
