#!/usr/bin/env python3
"""Measure native CFA strip and compare existing stage profiles, read-only."""
import csv
import json
from pathlib import Path
import numpy as np
import libraw_enhanced as lre
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC = Path('/Users/uniuyuni/Pictures/Photos/K-70/2026/2026-11-06 Gumyouji/IMGP1858.PEF')
OLD = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/IMGP1858-sky-analysis/profiles.npz')
OUT = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-pilot/stage-audit')
BLACK, WHITE = 64., 16377.


def block(a, n):
    return a[:len(a)//n*n].reshape(-1, n).mean(axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with lre.imread(str(SRC)) as raw:
        sz = raw.sizes
        assert sz.raw_height >= 4048 and sz.raw_width >= 6080
        data = np.asarray(raw.raw_image).reshape(sz.raw_height, sz.raw_width)
        strip = data[32+400:32+2000, 60+5520:60+5640].copy()
    assert strip.shape == (1600, 120)
    # Native RAW CFA phase is verified against the metadata raw_pattern.
    # Read the exact pattern from the previous direct metadata audit.
    from evaluate_highlight_recovery import sensor_metadata
    m = sensor_metadata(SRC)
    assert (m['top_margin'], m['left_margin'], m['height'], m['width']) == (32, 60, 4016, 6020)
    pat = np.asarray(m['raw_pattern'])
    assert pat.shape == (2, 2) and sorted(pat.ravel().tolist()) == [0, 1, 1, 2]
    cfa = pat[(np.arange(400, 402)[:, None] + 32) % 2, (np.arange(5520, 5640)[None, :] + 60) % 2]
    pairs = (strip.astype(np.float64)-BLACK).reshape(800, 2, 120)/(WHITE-BLACK)
    channels = {name: pairs[:, cfa == i].mean(axis=1) for i, name in enumerate('RGB')}
    means = pairs.mean(axis=(1, 2))
    clipped = {name: (strip.reshape(800,2,120)[:, cfa == i] >= WHITE).mean(axis=1) for i, name in enumerate('RGB')}
    y = np.arange(400, 2000, 2)+.5
    with (OUT/'raw-cfa-2row.csv').open('w', newline='') as f:
        w=csv.writer(f); w.writerow(['y_center','R','G','B','CFA_mean','clip_R','clip_G','clip_B'])
        w.writerows(zip(y, *(channels[k] for k in 'RGB'), means, *(clipped[k] for k in 'RGB')))
    # Wider comparison uses equal 100-native-row bins and avoids every-other-row CFA phase.
    ds = {k:block(v,50) for k,v in {**channels,'CFA_mean':means, **{'clip_'+k:v for k,v in clipped.items()}}.items()}
    by = np.arange(450,2000,100)
    profile = np.load(OLD)
    stagekeys = ['before_linear_Y','current_linear_Y','green_linear_Y','green_low_Y','green_shoulder_Y','green_display_Y','weight']
    # Saved stage profiles are x=5580 +/-7, y=100..1800, row medians.
    def stage_bin(key):
        a=profile['x5580_'+key]
        return np.array([a[lo-100:lo].mean() for lo in range(400,1800,100)])
    stages={k:stage_bin(k) for k in stagekeys}
    with (OUT/'binned-comparison.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['y_center',*ds.keys(),*stagekeys]);
        for i, yy in enumerate(by):
            w.writerow([yy,*(ds[k][i] for k in ds),*(stages[k][i] if i < len(stages[k]) else '' for k in stagekeys)])
    # Positive block averaging cannot introduce a peak in a monotonic sequence.
    def peaks(a): return [int(by[i]) for i in range(1,len(a)-1) if a[i]>a[i-1] and a[i]>a[i+1]]
    raw_peaks={k:peaks(ds[k]) for k in ['R','G','B','CFA_mean']}
    test=np.linspace(0,1,1600); assert np.all(np.diff(block(test,100))>=0)
    # Compare same-width bins before and after positive averaging; report actual reversals.
    metrics={'scope':{'raw_x':'5520:5640 exclusive (120 pixels)', 'raw_y':'400:2000 exclusive', 'stage_x':'5573:5588 exclusive (15 pixels)', 'stage_y':'400:1800 exclusive', 'black':BLACK,'plateau':WHITE,'cfa_pattern_raw_origin':pat.tolist()},
             '100row_raw_strict_peaks_y':raw_peaks,
             '100row_raw_decreasing_steps':{k:int(np.sum(np.diff(ds[k]) < 0)) for k in ['R','G','B','CFA_mean']},
             'monotone_positive_box_average_test': 'pass',
             'raw_reversal_counts_by_native_row_bin': {str(n*2): {k:int(np.sum(np.diff(block(v,n)) < 0)) for k,v in {**channels,'CFA_mean':means}.items()} for n in (1,10,25,50)},
             'bins':[{ 'y':int(yy), **{k:float(ds[k][i]) for k in ds}, **{k:float(stages[k][i]) for k in stagekeys} } for i,yy in enumerate(by[:14])],
             'stage_max_increment':{k:{'y_start':int(450+100*np.argmax(np.diff(v))), 'difference':float(np.max(np.diff(v)))} for k,v in stages.items() if k!='weight'}}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    fig,ax=plt.subplots(3,1,figsize=(10,11),sharex=True)
    for k,c in [('R','#b54444'),('G','#408852'),('B','#5077b2')]:
        ax[0].plot(y,channels[k],color=c,alpha=.4,lw=.6); ax[0].plot(by,ds[k],color=c,label=k)
    ax[0].plot(by,ds['CFA_mean'],color='black',label='CFA 2x2 mean'); ax[0].set_ylabel('RAW normalized')
    for k in 'GB': ax[1].plot(by,ds['clip_'+k],label=k+' plateau fraction')
    ax[1].set_ylabel('Fraction');
    for k in stagekeys[:-1]: ax[2].plot(by[:14],stages[k],label=k)
    ax[2].set_ylabel('Y, linear sRGB'); ax[2].set_xlabel('visible RAW y (px)')
    for a in ax: a.grid(alpha=.2); a.legend(fontsize=8,ncol=2)
    fig.suptitle('IMGP1858: RAW x=5520:5640; existing stages x=5573:5588\nThin: 2-row means; thick: 100-row means. Different strip widths.')
    fig.tight_layout(); fig.savefig(OUT/'raw-band-stages.png',dpi=150); plt.close(fig)
    print(json.dumps(metrics,indent=2))

if __name__ == '__main__': main()
