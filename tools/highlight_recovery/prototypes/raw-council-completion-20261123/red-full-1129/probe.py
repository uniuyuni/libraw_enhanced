"""CPU diagnostic, fixed padded prediction regions; full-frame downstream replay.

Usage: pixi run python /private/tmp/shadewave_red_full_1129.py OUTPUT_DIR CASE
CASE is 1299 or roof. The bridge is used only after strict phase and full-frame
baseline checks. Local-delta fallback is explicitly reported and never described
as a global RAW prediction. Output directory must already exist.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import sys

import libraw_enhanced as lre
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt, gaussian_filter

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(ROOT), str(ROOT/'red-independent-1129'), str(ROOT/'green-render-1129')]
import shadewave_red_first as red
import shadewave_red_independent_1129 as independent
import shadewave_green_fullframe_confined as stage
import shadewave_green_render_regression as render
from review_local_holdout_1128 import decoder, recover
from shadewave_bridge_native_dn_1124 import demosaic
from cores import decode_profile as dp
from raw_first_real import EXE, subprocess


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def region(y, x, shape):
    return np.s_[y:y+shape[0], x:x+shape[1]]


def bitstats(a, b, support):
    result = dict(changed_pixels=0, changed_components=0, changed_outside_support=0,
                  negative_components_changed=0, negative_zero_changed=0,
                  hdr_components_baseline=0, hdr_components_candidate=0,
                  new_nonfinite=0, max_abs=0., mean_abs=0.)
    total = 0.
    for y in range(0, a.shape[0], 96):
        sl = np.s_[y:y+96]
        aa, bb = a[sl], b[sl]
        changed = aa.view(np.uint32) != bb.view(np.uint32)
        result['changed_pixels'] += int(changed.any(-1).sum())
        result['changed_components'] += int(changed.sum())
        result['changed_outside_support'] += int((changed.any(-1) & ~support[sl]).sum())
        result['negative_components_changed'] += int((changed & (aa < 0)).sum())
        result['negative_zero_changed'] += int((changed & (aa == 0) & np.signbit(aa)).sum())
        result['hdr_components_baseline'] += int((aa > 1).sum())
        result['hdr_components_candidate'] += int((bb > 1).sum())
        result['new_nonfinite'] += int((np.isfinite(aa) & ~np.isfinite(bb)).sum())
        delta = np.abs(aa-bb)
        result['max_abs'] = max(result['max_abs'], float(delta.max()))
        total += float(delta.sum(dtype=np.float64))
    result['mean_abs'] = total/a.size
    return result


def roi_metrics(a, b, mask, transform):
    if not mask.any():
        return {'pixels': 0}
    ca, cb = a@transform.T, b@transform.T
    yy = np.array([.2126, .7152, .0722])
    ya, yb = ca@yy, cb@yy
    q = mask & (ya > 0) & (yb > 0) & (ca >= 0).all(-1) & (cb >= 0).all(-1)
    diff = yb-ya
    hf = diff-gaussian_filter(diff, 1.5)
    return dict(pixels=int(mask.sum()), rgb_mae=float(np.abs(a[mask]-b[mask]).mean()),
                colour_direction_mae=float(np.abs(ca[q]/ya[q,None]-cb[q]/yb[q,None]).mean()) if q.any() else None,
                luma_detail_change_mae=float(np.abs(hf[mask]).mean()),
                yellow_baseline=int((mask & (ca[...,0]>.10) & (ca[...,1]>ca[...,0]*.6) & (ca[...,1]>ca[...,2]*1.2)).sum()),
                yellow_candidate=int((mask & (cb[...,0]>.10) & (cb[...,1]>cb[...,0]*.6) & (cb[...,1]>cb[...,2]*1.2)).sum()))


def main(dest, name):
    if name == '1299':
        path = red.path
        items, cfg = red.source()
        intake = json.loads((path.parent/'IMGP1299-intake.json').read_text())
        boxes = {key: intake[field][:2] for key, field in [('red','red_subject_roi_yx_yx'),('mixed','roi_yx_yx')]}
    elif name == 'roof':
        path = independent.header
        item, cfg = independent.roof()
        items, boxes = {'roof': item}, {'roof': [1824,3744]}
    else:
        raise ValueError('CASE must be 1299 or roof')
    initial_hash = sha(path)
    base0, info, matrix = stage.native(path, 0)
    h, w = base0.shape[:2]
    opts = dp.postprocess_kwargs(dp.get_profile(dp.PV2), lre)
    opts.update(lateral_ca_correction=False, use_gpu_acceleration=False)
    data = {'flip':cfg['flip'], 'transform':cfg['transform'], 'exposure':cfg['exposure']}
    report = {'source_sha256_before':initial_hash, 'script_sha256':sha(Path(__file__)),
              'prediction_scope':'fixed padded regions only; not a full-frame automatic predictor',
              'evaluation_scope':'all active pixels through normal global downstream stages',
              'lateral_ca':'disabled for both paths', 'regions':{}}
    raised = np.zeros((h,w), bool)
    edits = []
    local = []
    for key, item in items.items():
        y, x = map(int, boxes[key]); y -= 36; x -= 36
        sl = region(y, x, item['dn'].shape)
        assert y >= 0 and x >= 0 and y+item['dn'].shape[0] <= h and x+item['dn'].shape[1] <= w
        repaired, isolated = red.repair(item['dn'], item['valid'], item['cfa'], cfg['wb'])
        fixed = repaired['four_origin']; change = fixed > item['dn']
        assert not np.any(raised[sl] & change)
        raised[sl] |= change
        edits.append((sl, item, fixed, change))
        dec = decoder({**cfg, 'cfa':item['cfa']},path)
        before, after = dec(item['dn']), dec(fixed)
        diff = np.abs(before-base0[sl])
        report['regions'][key] = {'fixed_padded_origin_yx':[y,x], 'fixed_padded_shape':list(item['dn'].shape),
            'roi_pixels':int(item['roi'].sum()), 'raised_cfa':int(change.sum()),
            'isolated_cfa':int(isolated.sum()), 'local_decode_vs_full_baseline_max':float(diff.max()),
            'local_decode_vs_full_roi_max':float(diff[item['roi']].max())}
        local.append((sl, before, after, item['roi']))
    # Check Bayer phase and every active pixel before treating the bridge as equivalent.
    dn, cfa, geo, _, _ = stage.sensor(path)
    assert not info['spatial_black_levels']
    ay, ax = geo['top_margin'], geo['left_margin']
    active = np.s_[ay:ay+h, ax:ax+w]
    cf = cfa[active]
    pattern = np.array([int(v) for v in subprocess.check_output([str(EXE),str(path)],text=True).split()]).reshape(6,6)
    phase_ok = np.array_equal(cf[:2,:2], pattern[:2,:2]) and np.array_equal(pattern[:2,:2],pattern[2:4,2:4])
    bl = np.asarray(info['black_levels'][:3],np.float32)
    mosaic = dn[active].astype(np.float32)-bl[cf]
    for sl, item, fixed, change in edits:
        assert np.array_equal(mosaic[sl],item['dn'])
        assert np.array_equal(cf[sl],item['cfa'])
    del dn, cfa, cf
    wb = np.asarray(info['white_balance'],np.float32)
    bridge0 = demosaic(mosaic,path,wb,float(info['normalization_maximum'])) if phase_ok else None
    bridge_exact = bridge0 is not None and np.array_equal(bridge0.view(np.uint32),base0.view(np.uint32))
    report['bridge'] = {'phase_ok':bool(phase_ok), 'full_baseline_bit_exact':bool(bridge_exact),
        'full_baseline_max_abs':float(np.max(np.abs(bridge0-base0))) if bridge0 is not None else None}
    del bridge0
    if bridge_exact:
        for sl, item, fixed, change in edits:
            view = mosaic[sl]; view[change] = fixed[change]
        raw_candidate = demosaic(mosaic,path,wb,float(info['normalization_maximum']))
        method = 'full active CFA injection and native bridge demosaic'
    else:
        raw_candidate = base0.copy()
        for sl, before, after, _ in local:
            raw_candidate[sl] += after-before
        method = 'local decoded RGB delta, confined to fixed padded regions; no full-frame CFA injection'
    del mosaic
    report['bridge']['method'] = method
    # The declared support covers both actual demosaic changes and the taper.
    delta = np.any(raw_candidate.view(np.uint32)!=base0.view(np.uint32),axis=-1)
    dist = distance_transform_cdt(~raised,metric='taxicab') if raised.any() else np.full((h,w),8,np.int32)
    t = np.clip((8.-dist)/6.,0.,1.).astype(np.float32)
    weight = t*t*(3.-2.*t)
    taper = weight > 0
    support = delta | taper
    del delta,dist,t
    with lre.imread(str(path)) as raw, TemporaryDirectory(prefix='shade-red-full-') as work:
        baseline = raw.postprocess(**opts)
        observed = raw.highlight_mask
        legacy_replay = recover(base0,float(info['saturation_threshold']))
        report['recovery_replay_vs_actual'] = bitstats(baseline,legacy_replay,np.ones((h,w),bool))
        del legacy_replay
        candidate = recover(raw_candidate,float(info['saturation_threshold']))
        # At raised R, blend the candidate's recovered value toward direct RAW
        # decode; outside the declared support, restore the actual legacy path.
        weight[np.signbit(raw_candidate).any(-1) | np.signbit(candidate).any(-1)] = 0
        for y in range(0,h,96):
            s = np.s_[y:y+96]; z = weight[s]; selected = z>0
            a = candidate[s]; b = raw_candidate[s]
            a[selected] += z[selected,None]*(b[selected]-a[selected])
            a[~support[s]] = baseline[s][~support[s]]
        del raw_candidate,weight
        report['support'] = {'raised_cfa':int(raised.sum()), 'taper_pixels':int(taper.sum()),
                             'combined_pixels':int(support.sum())}
        tmp = Path(work)
        for key, image in render.stage_gen(raw,baseline,observed):
            render.write_temp(tmp/(key+'.npy'),image)
        del baseline,image,base0
        report['stages'] = {}
        for key, image in render.stage_gen(raw,candidate,observed):
            ref = np.load(tmp/(key+'.npy'),mmap_mode='r')
            stats = bitstats(ref,image,support)
            stats['regions'] = {}
            for label, (sl, _, _, roi) in zip(items,local):
                stats['regions'][label] = roi_metrics(ref[sl],image[sl],roi,np.asarray(cfg['transform']))
                ring = binary_dilation(support[sl],iterations=2) & ~support[sl]
                stats['regions'][label]['seam_ring'] = roi_metrics(ref[sl],image[sl],ring,np.asarray(cfg['transform']))
            if key == 'defringe':
                # Profile is pointwise; stream both arrays to avoid allocating two full frames.
                totals = {'changed_pixels':0,'outside_support':0,'negative_baseline':0,'negative_candidate':0,
                          'hdr_baseline':0,'hdr_candidate':0}
                for y in range(0,h,96):
                    s=np.s_[y:y+96]; a=dp.apply_profile_stage(ref[s],matrix); b=dp.apply_profile_stage(image[s],matrix)
                    d=(a.view(np.uint32)!=b.view(np.uint32)).any(-1)
                    totals['changed_pixels']+=int(d.sum()); totals['outside_support']+=int((d&~support[s]).sum())
                    totals['negative_baseline']+=int((a<0).sum()); totals['negative_candidate']+=int((b<0).sum())
                    totals['hdr_baseline']+=int((a>1).sum()); totals['hdr_candidate']+=int((b>1).sum())
                stats['post_profile_whole_frame']=totals
            report['stages'][key]=stats
            del ref
    report['source_sha256_after']=sha(path)
    assert report['source_sha256_before']==report['source_sha256_after']
    (dest/('red-full-'+name+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]),sys.argv[2])
