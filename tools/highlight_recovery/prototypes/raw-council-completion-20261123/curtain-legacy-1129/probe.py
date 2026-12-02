"""Room curtain, full-frame native mode 0 and provisional old mode 3.

Run with pixi run python SCRIPT OUTPUT_DIR. No manual or synthetic saturation
is introduced. The reference data are descriptive, not unclipped ground truth.
"""
from pathlib import Path
import hashlib
import json
import sys

import libraw_enhanced as lre
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(ROOT), str(ROOT/'green-render-1129')]
import shadewave_green_fullframe_confined as stage
from shadewave_green_render_regression import stage_gen
from raw_plateau_stream import stream
from raw_plateau_crop import classify_crop
from raw_first_real import encode
from cores import decode_profile as dp
from evaluate_highlight_recovery import camera_to_srgb, display

OLD_GALLERY = Path('/Users/uniuyuni/Documents/Codex/2026-11-09/raw/outputs/highlight-recovery-all/46_X-T5_Room')


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def measured_metrics(reference, trial, mask, transform):
    a, b = reference @ transform.T, trial @ transform.T
    coef = np.array([.2126, .7152, .0722])
    ya, yb = a @ coef, b @ coef
    ha, hb = ya-gaussian_filter(ya, 1.5), yb-gaussian_filter(yb, 1.5)
    delta = np.abs(reference-trial)
    def purple(x):
        return int((mask & ((np.minimum(x[..., 0], x[..., 2])-x[..., 1]) >
                            .1*np.maximum(x.max(-1), .05))).sum())
    if not mask.any():
        return {'pixels': 0}
    valid = np.isfinite(ha[mask]) & np.isfinite(hb[mask])
    return {'pixels': int(mask.sum()), 'purple_mode0': purple(a), 'purple_mode3': purple(b),
            'luminance_highpass_rms_mode0': float(np.sqrt(np.mean(ha[mask]**2))),
            'luminance_highpass_rms_mode3': float(np.sqrt(np.mean(hb[mask]**2))),
            'luminance_highpass_difference_mae': float(np.abs(ha[mask]-hb[mask]).mean()),
            'luminance_highpass_correlation': float(np.corrcoef(ha[mask][valid], hb[mask][valid])[0,1])
                if valid.sum()>1 and np.std(ha[mask][valid])>0 and np.std(hb[mask][valid])>0 else None,
            'camera_rgb_difference_mae': float(delta[mask].mean()),
            'camera_rgb_difference_max': float(delta[mask].max()),
            'changed_pixels': int((np.any(reference.view(np.uint32)!=trial.view(np.uint32), axis=-1)&mask).sum())}


def main(out):
    if not out.is_dir():
        raise ValueError('output directory must exist')
    path = stage.CASES['room']
    source_hash = checksum(path)
    box = json.loads((ROOT/'review-20261123/review-refinement.json').read_text())['room']['active_box']
    y0,x0,y1,x1 = map(int,box)
    metadata = lre.read_sensor_metadata(str(path))
    geo = metadata['geometry']
    h,w = geo['active_height'],geo['active_width']
    margin = 52
    yy0,xx0,yy1,xx1=max(0,y0-margin),max(0,x0-margin),min(h,y1+margin),min(w,x1+margin)
    crop = np.s_[yy0:yy1,xx0:xx1]
    inner = np.zeros((yy1-yy0,xx1-xx0),bool)
    inner[y0-yy0:y1-yy0,x0-xx0:x1-xx0]=True
    # Reuse the same whole-sensor plateau peaks and tile-level clipping test
    # that originally located the curtain region.
    sensor,cfa,geometry,black,white=stage.sensor(path)
    peaks,levels,_=stream(sensor,cfa,black,white)
    top,left=geometry['top_margin']+yy0,geometry['left_margin']+xx0
    raw_crop=sensor[top:top+len(inner),left:left+inner.shape[1]]
    cfa_crop=cfa[top:top+len(inner),left:left+inner.shape[1]]
    clipped=classify_crop(raw_crop,cfa_crop,(top,left),peaks,levels,128)
    assert clipped.shape==inner.shape
    near=binary_dilation(clipped,iterations=2)
    stable=inner & ~near
    # Rectangular margin, not a segmentation of actual curtain fabric.
    border=(~inner) & binary_dilation(inner,iterations=32)
    del sensor,cfa,raw_crop,cfa_crop
    before,info,matrix=stage.native(path,0)
    cfg=stage.display_data('room',matrix)
    opts=dp.postprocess_kwargs(dp.get_profile(dp.PV2),lre)
    opts.update(lateral_ca_correction=False,use_gpu_acceleration=False)
    report={'source_sha256_before':source_hash,'script_sha256':checksum(Path(__file__)),
            'provenance':'Provisional old method = actual current PV2 native highlight mode 3; user-created historical method not independently identified.',
            'reference':'mode 0; native-saturated ground truth unavailable',
            'box_yx':[y0,x0,y1,x1], 'expanded_crop_yx':[yy0,xx0,yy1,xx1],
            'mask_definitions':{'inner':'fixed active_box rectangle',
                'near':'within two pixels of any classified saturated CFA in expanded crop',
                'valid_support':'fixed box excluding clipped CFA and two-pixel dilation, not proof of true colours',
                'outer_band':'32-pixel rectangular band outside fixed box; includes non-fabric'},
            'classified_saturated_inner':int((clipped&inner).sum()),
            'mode0_info':{'saturation_threshold':float(info['saturation_threshold'])},'stages':{}}
    output={}
    previews={}
    with lre.imread(str(path)) as raw:
        legacy=raw.postprocess(**opts)
        gallery = json.loads((OLD_GALLERY/'result.json').read_text())
        historical_source = Path(gallery['path'])
        assert checksum(historical_source) == source_hash
        spec = gallery['regions'][2]
        hy, hx, size = (spec[k] for k in ('y','x','size'))
        assert gallery['decode']['flip'] == 0 if 'decode' in gallery else int(cfg['flip']) == 0
        rgb = display(legacy[hy:hy+size,hx:hx+size], camera_to_srgb(matrix), .25*gallery['exposure'])
        with Image.open(OLD_GALLERY/'crop2_current_evm2.png') as old:
            saved = np.asarray(old.convert('RGB'))
        assert rgb.shape == saved.shape
        diff = np.abs(rgb.astype(np.int16)-saved.astype(np.int16))
        report['historical_gallery_spot_check'] = {
            'position_yx':[hy,hx], 'shapes_equal':True, 'equal_after_display':bool(not diff.any()),
            'different_pixels':int(diff.any(-1).sum()), 'mean_abs_8bit':float(diff.mean()),
            'max_abs_8bit':int(diff.max())}
        hm=raw.highlight_mask
        assert hm is not None and hm.shape == before.shape[:2] == legacy.shape[:2]
        assert float(raw.signal_metadata['saturation_threshold']) == float(info['saturation_threshold'])
        for name, image in stage_gen(raw,before,hm):
            print('mode0', name, flush=True)
            output[name]=image[crop].copy()
            if name in ('recovery','defringe'):
                previews[(name,'mode0')]=encode(output[name],cfg,-4)
        del before, image
        for name,image in stage_gen(raw,legacy,hm):
            print('mode3', name, flush=True)
            reference=output[name]
            trial=image[crop].copy()
            report['stages'][name]={key:measured_metrics(reference,trial,mask,np.asarray(cfg['transform']))
                for key,mask in [('box',inner),('near_saturated',inner&near),
                                 ('valid_support',stable),('outer_band',border)]}
            if name in ('recovery','defringe'):
                previews[(name,'mode3')]=encode(trial,cfg,-4)
            del reference,trial
    width,height=260,480
    panel=Image.new('RGB',(width*2,height*2),(25,25,25))
    draw=ImageDraw.Draw(panel)
    for row,name in enumerate(('recovery','defringe')):
        for col,method in enumerate(('mode0','mode3')):
            pic=previews[(name,method)].copy()
            pic.thumbnail((width-10,height-30))
            draw.text((col*width+5,row*height+5),name+' '+method,fill='white')
            panel.paste(pic,(col*width+(width-pic.width)//2,row*height+25))
    panel.save(out/'curtain-stages.png')
    report['source_sha256_after']=checksum(path)
    assert report['source_sha256_after']==source_hash
    (out/'curtain-stages.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
