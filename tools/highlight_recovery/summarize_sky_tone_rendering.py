"""Summarize the fixed-recovery display experiment without rerendering RAW."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
OUT = ROOT / 'sky-tone-rendering'
CASES = [('baseline', '③・元表示'), ('brightness', '明るさ変更'),
         ('colour', '色の移行変更'), ('combined', '両方変更')]


def contact_sheet(paths, labels, dest, columns, crop=None):
    font = ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc', 21)
    cells = []
    for path, label in zip(paths, labels):
        with Image.open(path) as original:
            image = original.convert('RGB')
            if crop:
                image = image.crop(crop)
            image.thumbnail((540, 450 if crop else 360), Image.Resampling.LANCZOS)
            cell = Image.new('RGB', (540, image.height + 40), '#191c20')
            cell.paste(image, ((540 - image.width)//2, 40))
            ImageDraw.Draw(cell).text((12, 6), label, font=font, fill='white')
            cells.append(cell)
    cell_h = max(cell.height for cell in cells)
    sheet = Image.new('RGB', (540 * columns, cell_h * ((len(cells)+columns-1)//columns)), '#191c20')
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % columns)*540, (i//columns)*cell_h))
    sheet.save(dest, quality=95)


def main():
    sky = OUT / 'IMGP1858'
    contact_sheet([sky / f'{key}-preview.png' for key, _ in CASES] +
                  [ROOT / 'highlight-green-fullframe/IMGP1858/lightroom-standard-ev0.png',
                   ROOT / 'IMGP1858-highlight-display/camera.png'],
                  [label for _, label in CASES] + ['Lightroom・標準比較', 'カメラJPEG'],
                  OUT / 'sky-overview.jpg', 2)
    # Oriented full-resolution crop spanning petals and the upper flower cluster.
    contact_sheet([OUT / '_DSF4124' / f'{key}.png' for key, _ in CASES],
                  [label for _, label in CASES], OUT / 'hydrangea-crop.jpg', 2,
                  crop=(2800, 750, 3800, 1650))
    with (sky / 'profile.csv').open() as f:
        rows = list(csv.DictReader(f))
    data = {}
    for key, _ in CASES:
        selected = [r for r in rows if r['variant'] == key]
        data[key] = {k: np.array([float(r[k]) for r in selected]) for k in selected[0] if k != 'variant'}
    measurements = {}
    for key, values in data.items():
        def sample(field, y):
            return float(np.median(values[field][np.abs(values['y'] - y) <= 10]))
        log_ratio = lambda y: float(np.log2(sample('after_b_over_r', y)))
        total = log_ratio(200) - log_ratio(1700)
        measurements[key] = dict(
            samples={str(y): {'Y': sample('after_y', y), 'B_over_R': sample('after_b_over_r', y),
                              'upper_scale': sample('upper_scale', y)}
                     for y in (200, 600, 1000, 1400, 1700)},
            fraction_log_ratio_drop_before_y1000=(log_ratio(200)-log_ratio(1000))/total)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for key, label, color in [('baseline', 'Original display', '#245e9a'),
                               ('brightness', 'Brightness only', '#c97819'),
                               ('colour', 'Channel tone only', '#5d8f51'),
                               ('combined', 'Both', '#b8494a')]:
        v = data[key]
        selected = (v['y'] >= 100) & (v['y'] <= 1800)
        axes[0].plot(v['y'][selected], v['after_y'][selected], label=label, color=color)
        axes[1].plot(v['y'][selected], np.log2(v['after_b_over_r'][selected]), color=color)
    for ax in axes:
        ax.set_xlabel('Native image y (pixels)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Linear display luminance Y')
    axes[1].set_ylabel('log2(B/R), linear display RGB')
    fig.suptitle('Same recovered RAW, four display conditions: IMGP1858 x=5580 +/-7 px')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4)
    fig.tight_layout(rect=(0, .08, 1, .93))
    fig.savefig(OUT / 'display-profiles.png', dpi=150)
    plt.close(fig)
    (OUT / 'summary.json').write_text(json.dumps(measurements, indent=2))
    print(json.dumps(measurements, indent=2))


if __name__ == '__main__':
    main()
