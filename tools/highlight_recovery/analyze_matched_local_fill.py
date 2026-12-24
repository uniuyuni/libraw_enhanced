"""Diagnostic ROI comparison of matched baselines; does not change the fill."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label, binary_dilation, gaussian_filter, distance_transform_edt, maximum_filter
from PIL import Image, ImageDraw
from evaluate_local_fill_gallery import sha
from export_highlight_recovery_gallery import orient

VERSION = '0.1.0'
ROOT = _paths.SHADEWAVE
OUT = ROOT / 'tests/results/local-fill-gallery-v2'
# Native display coordinates (x,y,w,h), selected anatomical areas, not automatic classes.
ROIS = {'sun': (65,235,100,100), 'sky': (900,470,350,230),
        'flower_petals': (880,680,140,140),
        'flower_leaf': (790,1030,140,140), 'room': (1300,280,160,160)}

def main():
    summary = json.loads((OUT/'results.json').read_text())
    verification, records = {}, {}
    canvas = Image.new('RGB', (1280, len(ROIS)*350), (25,25,25))
    draw = ImageDraw.Draw(canvas)
    for row, (case, box) in enumerate(ROIS.items()):
        info = summary['cases'][case]
        for path, expected in info['hashes'].items():
            if path not in verification:
                actual = sha(Path(path))
                if actual != expected:
                    raise ValueError(f'input changed: {path}')
                verification[path] = actual
        if case == 'sun':
            probe = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')
            with np.load(probe) as p:
                transform, flip = p['transform'].copy(), int(p['flip'])
        else:
            source = {'sky':'IMGP1858','flower_petals':'_DSF4124',
                      'flower_leaf':'_DSF4124','room':'X-T5 Room'}[case]
            metadata = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe')/source/'source.json'
            meta = json.loads(metadata.read_text())
            transform, flip = np.array(meta['transform']), int(meta['flip'])
        coeff = np.array([.2126,.7152,.0722]) @ transform
        with np.load(OUT/case/'result.npz') as z:
            a, valid = z['affected'], z['valid']
            x,y,w,h = box
            display_mask = np.zeros(orient(a,flip).shape, bool)
            display_mask[y:y+h,x:x+w] = True
            # Invert the same discrete orientation by orienting an index array.
            indices = orient(np.arange(a.size).reshape(a.shape), flip)
            roi = np.zeros(a.size, bool)
            roi[indices[display_mask]] = True
            roi = roi.reshape(a.shape)
            use = roi & a
            n = int(use.sum())
            if not n:
                raise ValueError(f'ROI misses affected pixels: {case}')
            labs,_ = label(z['expanded_invalid'],np.ones((3,3),bool))
            components = []
            for ident in np.unique(labs[use]):
                if not ident: continue
                part = (labs == ident) & a
                ring = binary_dilation(part, structure=np.array([[0,1,0],[1,1,1],[0,1,0]],bool)) & ~part
                components.append({'id':int(ident),'roi_pixels':int((part&use).sum()),
                    'pixels':int(part.sum()),
                    'held_anchors':int((ring & z['preserved']).sum()),
                    'outer_anchors':int((ring & ~z['preserved']).sum())})
            values = {}
            new_y = z['new'] @ coeff
            for key in ('new','colour_only','y_only','filled'):
                rgb = z[key]
                lum = rgb @ coeff
                srgb = rgb[use] @ transform.T
                saturation = np.ptp(srgb,axis=-1)/np.maximum(np.max(np.abs(srgb),axis=-1),1e-8)
                values[key] = {'Y_ratio_p10_p50_p90':np.percentile(lum[use]/new_y[use],[10,50,90]).tolist(),
                    'Y_high_frequency_rms':float(np.sqrt(np.mean((lum-gaussian_filter(lum,1))[use]**2))),
                    'linear_srgb_saturation_median':float(np.median(saturation))}
                if key == 'colour_only':
                    if np.max(np.abs(lum[use]-new_y[use])) > 1e-10:
                        raise ValueError('colour-only changed luminance')
            held = z['display_held_boundary']
            distance = distance_transform_edt(~held) if held.any() else None
            sat_count = sum(maximum_filter((~valid & (z['cfa']==c)).astype(np.uint8),size=7) for c in range(3))
            records[case] = {'display_box_xywh':box,'affected_roi_pixels':n,
                'valid_raw_site_fraction':float(valid[use].mean()),
                'held_distance_p50_p95':np.percentile(distance[use],[50,95]).tolist() if distance is not None else None,
                'local_saturated_colour_count_hist':[int((use & (sat_count==c)).sum()) for c in range(4)],
                'components':components,'variants':values}
        for col, variant in enumerate(('new','colour','yonly','filled')):
            image = Image.open(OUT/case/f'{variant}-0.png').convert('RGB')
            # Scale for inspection; exact native box is retained in JSON.
            crop = image.crop((x,y,x+w,y+h)).resize((320,320),Image.Resampling.NEAREST)
            canvas.paste(crop,(col*320,row*350+25))
            draw.text((col*320+4,row*350+3),f'{case} {variant} ({x},{y},{w},{h})',fill='white')
    canvas.save(OUT/'roi-diagnostic.png')
    (OUT/'roi-analysis.json').write_text(json.dumps({'version':VERSION,
        'source_unchanged':True,'source_sha256':verification,
        'analysis_sha256':sha(Path(__file__)),'cases':records},indent=2,allow_nan=False))
    print(json.dumps({k:{'count':v['affected_roi_pixels'],
        'valid_fraction':v['valid_raw_site_fraction'],
        'Y_ratio_median':v['variants']['filled']['Y_ratio_p10_p50_p90'][1],
        'HF_ratio':v['variants']['filled']['Y_high_frequency_rms']/v['variants']['new']['Y_high_frequency_rms'],
        'held_anchors':sum(c['held_anchors'] for c in v['components'])}
        for k,v in records.items()},indent=2))

if __name__ == '__main__': main()
