"""Compare live native sensor evidence and normal CPU camera RGB with frozen ROIs."""
import hashlib
import json
from pathlib import Path
import sys

import libraw_enhanced as lre
import numpy as np

p = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0, str(p))
from raw_first_real import C, D, R, RAW, native
from raw_plateau_fullframe_control import load_sensor
from raw_plateau_crop import classify_crop
from raw_plateau_stream import stream
from cores import decode_profile


def origin(name):
    if name == 'sun':
        path = D/'outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz'
        with np.load(path) as z:
            y, x = z['box'][:2]
        return int(y), int(x)+634
    with np.load(R/'tests/results/highlight_recovery_v3/cache/sky.npz') as z:
        y, x = z['origin']
    offset_y, offset_x = json.loads((C/'results.json').read_text())['cases']['sky']['crop_yx_yx'][:2]
    return int(y)+offset_y, int(x)+offset_x


def run(name, stem):
    with np.load(C/name/'inputs.npz') as z:
        fixed = dict(z)
    y, x = origin(name)
    h, w = fixed['mosaic'].shape
    rgb_box = np.s_[y:y+h,x:x+w]
    dna, cfa, geo, black, white = load_sensor(stem)
    dy, dx = geo['top_margin']+y, geo['left_margin']+x
    raw_box = np.s_[dy:dy+h,dx:dx+w]
    dn_patch = dna[raw_box].copy()
    cc_patch = cfa[raw_box].copy()
    peaks, limits, _ = stream(dna,cfa,black,white)
    mask = classify_crop(dn_patch,cc_patch,(dy,dx),peaks,limits,128)
    bridge_requested = name == 'sun' and '--bridge' in sys.argv[2:]
    if bridge_requested:
        sy, sx = geo['top_margin'], geo['left_margin']
        active = np.s_[sy:sy+geo['active_height'],sx:sx+geo['active_width']]
        active_dn, active_cfa = dna[active].copy(), cfa[active].copy()
    del dna,cfa
    assert np.array_equal(cc_patch,fixed['cfa'])

    args = decode_profile.postprocess_kwargs(decode_profile.get_profile(decode_profile.PV1),lre)
    args.update(output_color=lre.ColorSpace.Raw,highlight_mode=0,
                defringe=False,defringe_green=False,axial_ca_correction=False,
                lateral_ca_correction=False,use_gpu_acceleration=False)
    with lre.imread(str(RAW[stem])) as raw:
        rgb_full = raw.postprocess(**args)
        assert rgb_full.shape[:2] == (geo['active_height'],geo['active_width'])
        rgb = rgb_full[rgb_box].copy()
        metadata = raw.signal_metadata
    del rgb_full
    levels = np.asarray(metadata['black_levels'][:3],np.float32)
    maximum = float(metadata['normalization_maximum'])
    wb = np.asarray(metadata['white_balance'][:3],np.float32)
    mosaic = (dn_patch.astype(np.float32)-levels[cc_patch])/maximum
    valid = fixed['valid']
    oy, ox = np.indices((h,w))
    obs = mosaic*wb[cc_patch]
    measured = rgb[oy,ox,cc_patch]
    mask_delta = mask != ~valid
    rgb_delta = rgb.astype(np.float64)-fixed['before']
    relative = abs(measured-obs)/np.maximum(abs(obs),.05)
    peak_y, peak_x, peak_colour = np.unravel_index(abs(rgb_delta).argmax(),rgb_delta.shape)
    changed = np.any(rgb_delta != 0,axis=-1)
    scores = {
        'active_origin_yx': [y,x], 'raw_origin_yx':[dy,dx], 'crop_shape': [h,w],
        'live_white': white,
        'live_black_levels': levels.tolist(), 'live_normalization':maximum, 'live_wb': wb.tolist(),
        'live_peaks': {int(k):v for k,v in peaks.items()},
        'frozen_and_live_cfa_exact': True, 'native_cpu_rgb_exact': bool(np.array_equal(rgb,fixed['before'])),
        'native_cpu_roi_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
        'native_cpu_rgb_max': float(abs(rgb_delta).max()),
        'native_cpu_rgb_mae': float(abs(rgb_delta).mean()),
        'native_rgb_changed_samples': int(np.count_nonzero(rgb_delta)),
        'native_rgb_changed_pixels': int(changed.sum()),
        'native_rgb_changed_pixels_in_subject_roi': int((changed & fixed['roi']).sum()),
        'native_rgb_diff_over_0_001': int(np.count_nonzero(abs(rgb_delta)>.001)),
        'peak_rgb_change': None if not changed.any() else {
            'active_yx': [y+peak_y,x+peak_x], 'colour': peak_colour,
            'cfa_colour': cc_patch[peak_y,peak_x], 'cfa_valid': bool(valid[peak_y,peak_x]),
            'live_rgb': rgb[peak_y,peak_x].tolist(),
            'frozen_rgb': fixed['before'][peak_y,peak_x].tolist(),
        },
        'mosaic_max_difference': float(abs(mosaic-fixed['mosaic']).max()),
        'capture_relative_residual_p95': float(np.percentile(relative[valid],95)),
        'capture_valid_samples': int(valid.sum()),
        'legacy_mask_xor_by_color': np.bincount(cc_patch[mask_delta],minlength=3).tolist(),
        'streaming_clipped_count': int(mask.sum()), 'frozen_clipped_count': int((~valid).sum()),
    }
    if bridge_requested:
        signed_dn = active_dn.astype(np.float32)-levels[active_cfa]
        mosaic_full = signed_dn/maximum
        del active_dn, active_cfa
        wb4 = wb[[0,1,2,1]]
        bridge_rgb_full = native.demosaic(mosaic_full, RAW[stem], wb4, maximum)
        bridge_rgb = bridge_rgb_full[rgb_box].copy()
        del mosaic_full, bridge_rgb_full
        scores['bridge_control'] = {
            'matches_frozen_exactly': bool(np.array_equal(bridge_rgb,fixed['before'])),
            'max_difference_to_frozen': float(abs(bridge_rgb-fixed['before']).max()),
            'max_difference_to_current_entry': float(abs(bridge_rgb-rgb).max()),
            'roi_sha256': hashlib.sha256(bridge_rgb.tobytes()).hexdigest(),
        }
        if '--dn-controls' in sys.argv[2:]:
            from shadewave_bridge_native_dn_1124 import demosaic
            for label in ('exact_signed_dn','exact_nonnegative_dn'):
                if label == 'exact_nonnegative_dn':
                    np.clip(signed_dn,0,maximum,out=signed_dn)
                full = demosaic(signed_dn, RAW[stem], wb4, maximum)
                crop = full[rgb_box].copy()
                del full
                scores[label] = {
                    'match_live': bool(np.array_equal(crop,rgb)),
                    'max_diff_live': float(abs(crop-rgb).max()),
                    'max_diff_frozen': float(abs(crop-fixed['before']).max()),
                    'sha256': hashlib.sha256(crop.tobytes()).hexdigest(),
                }
    return scores


if __name__ == '__main__':
    out = {}
    for label, stem in [('sun','_DSF3426'),('sky','IMGP1858')]:
        if len(sys.argv)>2 and label not in sys.argv[2:]:
            continue
        out[label] = run(label,stem)
        print(label, out[label],flush=True)
    Path(sys.argv[1]).write_text(json.dumps({
        'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases':out,
    },indent=2,default=int)+'\n')
