"""Full-frame CPU pre-WB CFA injection diagnostic; fixed regions only.

Run one case per process from ShadeWave:
  pixi run python /private/tmp/shadewave_red_exact_1129.py 1299 OUTPUT_DIR
  pixi run python /private/tmp/shadewave_red_exact_1129.py roof OUTPUT_DIR
  pixi run python /private/tmp/shadewave_red_exact_1129.py roof90 OUTPUT_DIR
OUTPUT_DIR must exist. Temporary full-frame stage arrays are memory-mapped.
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
from review_local_holdout_1128 import recover
from shadewave_bridge_native_dn_1124 import demosaic
from cores import decode_profile as dp
from cores.highlight_shoulder import LUMA_PROPHOTO
from evaluate_highlight_recovery import camera_to_srgb
from raw_first_real import EXE, subprocess


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def stats(a, b, support):
    out = dict(changed_pixels=0, changed_components=0, outside_support=0,
               negative_baseline=0, negative_candidate=0, negative_changed=0,
               negative_zero_changed=0, hdr_baseline=0, hdr_candidate=0,
               nonfinite_baseline=0, nonfinite_candidate=0, new_nonfinite=0, max_abs=0.)
    for y in range(0, len(a), 96):
        sl = np.s_[y:y+96]
        x, z = a[sl], b[sl]
        d = x.view(np.uint32) != z.view(np.uint32)
        out['changed_pixels'] += int(d.any(-1).sum())
        out['changed_components'] += int(d.sum())
        out['outside_support'] += int((d.any(-1) & ~support[sl]).sum())
        for label, v in [('baseline', x), ('candidate', z)]:
            out['negative_'+label] += int((v < 0).sum())
            out['hdr_'+label] += int((v > 1).sum())
            out['nonfinite_'+label] += int((~np.isfinite(v)).sum())
        out['negative_changed'] += int((d & (x < 0)).sum())
        out['negative_zero_changed'] += int((d & (x == 0) & np.signbit(x)).sum())
        out['new_nonfinite'] += int((np.isfinite(x) & ~np.isfinite(z)).sum())
        delta = np.abs(x-z)
        finite = delta[np.isfinite(delta)]
        if finite.size:
            out['max_abs'] = max(out['max_abs'], float(finite.max()))
    return out


def metrics(a, b, mask, transform):
    if not mask.any():
        return {'pixels': 0}
    ca, cb = a @ transform.T, b @ transform.T
    lum = np.array([.2126, .7152, .0722])
    ya, yb = ca @ lum, cb @ lum
    q = mask & (ya > 0) & (yb > 0) & (ca >= 0).all(-1) & (cb >= 0).all(-1)
    difference = yb-ya
    detail = difference-gaussian_filter(difference, 1.5)
    def yellow(c):
        return int((mask & (c[..., 0] > .10) & (c[..., 1] > c[..., 0]*.6) &
                    (c[..., 1] > c[..., 2]*1.2)).sum())
    return dict(pixels=int(mask.sum()), rgb_mae=float(np.abs(a[mask]-b[mask]).mean()),
                colour_direction_mae=float(np.abs(ca[q]/ya[q,None]-cb[q]/yb[q,None]).mean()) if q.any() else None,
                luma_detail_change_mae=float(np.abs(detail[mask]).mean()),
                yellow_baseline=yellow(ca), yellow_candidate=yellow(cb))


def seam(a, b, support):
    # Difference of neighbouring Y jumps across the fixed support boundary.
    yy = np.asarray(LUMA_PROPHOTO, np.float32)
    values = []
    for axis in (0, 1):
        s0 = [slice(None), slice(None)]; s1 = s0.copy()
        s0[axis] = slice(None, -1); s1[axis] = slice(1, None)
        s0, s1 = tuple(s0), tuple(s1)
        edge = support[s0] != support[s1]
        if edge.any():
            da = (a[s1][edge]-a[s0][edge]) @ yy
            db = (b[s1][edge]-b[s0][edge]) @ yy
            values.append(np.abs(db-da))
    v = np.concatenate(values) if values else np.empty(0)
    return {'pairs': int(v.size), 'jump_error_p95': float(np.quantile(v, .95)) if v.size else None}


def main(case, dest):
    if case != 'roof90':
        raise ValueError('This comparison is fixed to roof90')
    if not dest.is_dir():
        raise ValueError('OUTPUT_DIR must already exist')
    path = red.path if case == '1299' else independent.header
    if case == '1299':
        items, cfg = red.source()
        intake = json.loads((path.parent/'IMGP1299-intake.json').read_text())
        boxes = {k: intake[v][:2] for k, v in [('red','red_subject_roi_yx_yx'), ('mixed','roi_yx_yx')]}
    else:
        item, cfg = independent.roof()
        items, boxes = {'roof': item}, {'roof': [1824,3744]}
    source_hash = sha(path)
    original, info, matrix = stage.native(path, 0)
    h, w = original.shape[:2]
    meta = lre.read_sensor_metadata(str(path))
    sensor, geo = meta['sensor'], meta['geometry']
    bits = int(sensor.get('raw_bits_per_sample', 0))
    denominator = float((1 << bits)-1 if bits > 0 else sensor['maximum'] if sensor['maximum'] > 0 else 16383)
    dn, cfa, _, _, _ = stage.sensor(path)
    top, left = geo['top_margin'], geo['left_margin']
    cf = cfa[top:top+h, left:left+w].copy()
    assert not info['spatial_black_levels']
    original_dn = dn[top:top+h, left:left+w].astype(np.float32)-np.asarray(info['black_levels'][:3], np.float32)[cf]
    del dn, cfa
    pattern = np.array([int(v) for v in subprocess.check_output([str(EXE), str(path)], text=True).split()]).reshape(6,6)
    assert np.array_equal(cf[:2,:2], pattern[:2,:2]) and np.array_equal(pattern[:2,:2], pattern[2:4,2:4])
    opts = dp.postprocess_kwargs(dp.get_profile(dp.PV1), lre)
    opts.update(output_color=lre.ColorSpace.Raw, highlight_mode=0, defringe=False, defringe_green=False,
                axial_ca_correction=False, lateral_ca_correction=False, use_gpu_acceleration=False,
                preprocess=True, no_auto_scale=True, use_camera_wb=False, output_bps=32)
    with lre.imread(str(path)) as raw:
        sparse = raw.postprocess(**opts)
    assert sparse.shape == (h,w,3) and sparse.dtype == np.float32
    selected = np.take_along_axis(sparse, cf[...,None], axis=-1)[...,0]
    assert np.count_nonzero(sparse) == np.count_nonzero(selected)
    processed_dn = np.rint(selected*np.float32(denominator)).astype(np.float32)
    grid_mismatch = int(np.count_nonzero(selected.view(np.uint32) != (processed_dn/np.float32(denominator)).view(np.uint32)))
    assert grid_mismatch == 0, 'Preprocessed DN grid is not exact'
    del sparse, selected
    wb = np.asarray(info['white_balance'], np.float32)
    normalizer = float(info['normalization_maximum'])
    replay = demosaic(processed_dn, path, wb, normalizer)
    parity = stats(original, replay, np.ones((h,w), bool))
    assert parity['changed_components'] == 0, 'No-edit AMaZE replay must match the actual entire frame bitwise'
    del replay
    report = dict(case=case, source=str(path), source_sha256_before=source_hash, script_sha256=sha(Path(__file__)),
                  denominator=denominator, raw_bits_per_sample=bits, grid_bit_mismatches=grid_mismatch,
                  no_edit_amaze_parity=parity, prediction_scope='existing fixed padded observation regions only',
                  mask_policy='same original highlight mask for all paired downstream stages', lateral_ca='disabled', regions={})
    raised = np.zeros((h,w), bool)
    edits = []
    for name, item in items.items():
        y, x = map(int, boxes[name]); y -= 36; x -= 36
        ih, iw = item['dn'].shape
        assert y >= 0 and x >= 0 and y+ih <= h and x+iw <= w
        sl = np.s_[y:y+ih,x:x+iw]
        assert np.array_equal(original_dn[sl], item['dn']) and np.array_equal(cf[sl], item['cfa'])
        # Keep the established predictor on black-subtracted observations.
        # Use the normal preprocessed mosaic when injecting its R predictions.
        local = item['dn'].copy()
        valid = item['valid'].copy()
        score = None
        if case == 'roof90':
            allowed = item['roi'] & ~binary_dilation(~valid, iterations=4)
            known = allowed & valid & (item['cfa']==0) & (item['dn']>0)
            limit = np.floor(np.quantile(item['dn'][known], .90))
            artificial = valid & (item['cfa']==0) & (item['dn']>limit)
            score = allowed & binary_dilation(artificial & known, iterations=2)
            assert np.array_equal(processed_dn[sl][artificial], item['dn'][artificial])
            local[artificial] = limit
            valid[artificial] = False
            processed_dn[sl][artificial] = limit
        repaired, isolated = red.repair(local, valid, item['cfa'], cfg['wb'])
        fixed = repaired['four_origin']
        change = fixed > local
        assert np.all(item['cfa'][change] == 0) and not np.any(raised[sl] & change)
        assert np.array_equal(processed_dn[sl][change], local[change])
        raised[sl] |= change
        edits.append((sl, fixed, change, item['roi'], score))
        report['regions'][name] = dict(origin_yx=[y,x], shape=[ih,iw], roi_pixels=int(item['roi'].sum()),
                                      raised_cfa=int(change.sum()), raised_in_roi=int((change & item['roi']).sum()),
                                      isolated_cfa=int(isolated.sum()), holdout_score_pixels=int(score.sum()) if score is not None else None)
    del original_dn, cf
    dist = distance_transform_cdt(~raised, metric='taxicab') if raised.any() else np.full((h,w),8,np.int32)
    support = dist < 8
    t = np.clip((8.-dist)/6.,0.,1.).astype(np.float32)
    weight = t*t*(3.-2.*t)
    del dist,t
    report['support'] = dict(raised_cfa=int(raised.sum()), pixels=int(support.sum()), distance='taxicab < 8 pixels')
    clipped_raw = demosaic(processed_dn, path, wb, normalizer) if case == 'roof90' else original
    for sl, fixed, change, _, _ in edits:
        view = processed_dn[sl]
        view[change] = fixed[change]
    candidate_raw = demosaic(processed_dn, path, wb, normalizer) if raised.any() else clipped_raw
    del processed_dn
    report['raw_linear_vs_clipped'] = stats(clipped_raw, candidate_raw, support)
    if case == 'roof90':
        sl, _, _, _, score = edits[0]
        report['raw_linear_holdout'] = {'clipped_vs_original':metrics(original[sl], clipped_raw[sl], score, np.asarray(cfg['transform'])),
                                        'candidate_vs_original':metrics(original[sl], candidate_raw[sl], score, np.asarray(cfg['transform']))}
    opts = dp.postprocess_kwargs(dp.get_profile(dp.PV2), lre)
    opts.update(lateral_ca_correction=False, use_gpu_acceleration=False)
    with lre.imread(str(path)) as raw, TemporaryDirectory(prefix='shade-red-exact-') as work:
        actual_legacy = raw.postprocess(**opts)
        observed = raw.highlight_mask.copy()
        threshold = float(info['saturation_threshold'])
        original_replay = recover(original, threshold)
        report['legacy_replay_vs_actual'] = stats(actual_legacy, original_replay, np.ones((h,w),bool))
        comparison = report['legacy_replay_vs_actual']
        assert comparison['changed_components'] <= 1 and comparison['max_abs'] <= 6e-8, 'Legacy replay differs from actual'
        baseline = recover(clipped_raw, threshold) if case == 'roof90' else actual_legacy
        candidate = recover(candidate_raw, threshold)
        # Alternative uses the actual CFA demosaic delta on the same clipped
        # legacy base. Both paths use the same raised-R geometric weight.
        alternative = baseline.copy()
        for y in range(0, h, 96):
            s = np.s_[y:y+96]
            z = weight[s]
            base, repaired, clipped = baseline[s], candidate_raw[s], clipped_raw[s]
            good = ((z > 0) & ~np.signbit(base).any(-1) &
                    ~np.signbit(repaired).any(-1) & ~np.signbit(clipped).any(-1))
            part = alternative[s]
            part[good] = base[good] + z[good, None] * (repaired[good] - clipped[good])
            assert np.array_equal(part[~good].view(np.uint32), base[~good].view(np.uint32))
        # Blend to direct candidate RAW near raised sites, clipped legacy elsewhere.
        for y in range(0,h,96):
            s = np.s_[y:y+96]; z = weight[s]
            a, b, ref = candidate[s], candidate_raw[s], baseline[s]
            good = (z > 0) & ~np.signbit(a).any(-1) & ~np.signbit(b).any(-1) & ~np.signbit(ref).any(-1)
            a[good] += z[good,None]*(b[good]-a[good])
            a[~support[s]] = ref[~support[s]]
        tmp = Path(work)
        print(case, 'rendering baseline', flush=True)
        for label, image in render.stage_gen(raw, baseline, observed):
            render.write_temp(tmp/('base-'+label+'.npy'),image)
        if case == 'roof90':
            for label, image in render.stage_gen(raw, actual_legacy, observed):
                render.write_temp(tmp/('truth-'+label+'.npy'),image)
        report['stages'] = {}
        print(case, 'rendering candidate', flush=True)
        for label, image in render.stage_gen(raw, candidate, observed):
            ref = np.load(tmp/('base-'+label+'.npy'),mmap_mode='r')
            entry = stats(ref,image,support)
            entry['regions'] = {}
            for name,(sl,_,_,roi,score) in zip(items,edits):
                entry['regions'][name] = metrics(ref[sl],image[sl],roi,np.asarray(cfg['transform']))
                entry['regions'][name]['support_pixels'] = int((support[sl] & roi).sum())
                if case == 'roof90':
                    truth = np.load(tmp/('truth-'+label+'.npy'),mmap_mode='r')
                    entry['regions'][name]['holdout_vs_original'] = {
                        'clipped':metrics(truth[sl],ref[sl],score,np.asarray(cfg['transform'])),
                        'candidate':metrics(truth[sl],image[sl],score,np.asarray(cfg['transform']))}
                    del truth
            if label == 'defringe':
                # Profile is pointwise; build mapped arrays in strips.
                aa = np.lib.format.open_memmap(tmp/'profile-base.npy',mode='w+',dtype=np.float32,shape=image.shape)
                bb = np.lib.format.open_memmap(tmp/'profile-candidate.npy',mode='w+',dtype=np.float32,shape=image.shape)
                for y in range(0,h,96):
                    s=np.s_[y:y+96]
                    aa[s]=dp.apply_profile_stage(ref[s],matrix)
                    bb[s]=dp.apply_profile_stage(image[s],matrix)
                entry['prophoto_unconfined'] = stats(aa,bb,support)
                if case == 'roof90':
                    truth = np.load(tmp/('truth-'+label+'.npy'),mmap_mode='r')
                    truth_roi = dp.apply_profile_stage(truth[sl],matrix)
                    display = camera_to_srgb(np.c_[np.eye(3), np.zeros(3)])
                    hard = np.lib.format.open_memmap(tmp/'profile-hard.npy',mode='w+',dtype=np.float32,shape=image.shape)
                    for yy in range(0,h,96):
                        strip = np.s_[yy:yy+96]
                        base, current = aa[strip], bb[strip]
                        keep = support[strip][...,None] & ~np.signbit(base) & np.isfinite(base) & np.isfinite(current)
                        hard[strip] = np.where(keep, current, base)
                    entry['prophoto_hard'] = stats(aa,hard,support)
                    entry['prophoto_hard']['seam'] = seam(aa,hard,support)
                    entry['prophoto_hard']['holdout_vs_original'] = metrics(truth_roi,hard[sl],score,display)
                    entry['prophoto_unconfined']['holdout_vs_original'] = metrics(truth_roi,bb[sl],score,display)
                    assert entry['prophoto_hard']['outside_support'] == 0
                    assert entry['prophoto_hard']['negative_changed'] == 0
                    assert entry['prophoto_hard']['negative_zero_changed'] == 0
                    del hard, truth
                # Final smooth taper; retain every original negative/signed-zero component.
                for y in range(0,h,96):
                    s=np.s_[y:y+96]; a,b=aa[s],bb[s]; z=weight[s]
                    valid = (z[...,None]>0) & ~np.signbit(a) & np.isfinite(a) & np.isfinite(b)
                    blended = a + z[...,None]*(b-a)
                    b[:] = a
                    b[valid] = blended[valid]
                entry['prophoto_confined'] = stats(aa,bb,support)
                entry['prophoto_confined']['seam'] = seam(aa,bb,support)
                assert entry['prophoto_confined']['outside_support'] == 0
                assert entry['prophoto_confined']['negative_changed'] == 0
                assert entry['prophoto_confined']['negative_zero_changed'] == 0
                display = camera_to_srgb(np.c_[np.eye(3), np.zeros(3)])
                for name,(sl,_,_,roi,score) in zip(items,edits):
                    entry['regions'][name]['prophoto_confined'] = metrics(aa[sl],bb[sl],roi,display)
                    if case == 'roof90':
                        truth = np.load(tmp/('truth-'+label+'.npy'),mmap_mode='r')
                        truth_roi = dp.apply_profile_stage(truth[sl],matrix)
                        entry['regions'][name]['prophoto_holdout_vs_original'] = {
                            'clipped':metrics(truth_roi,aa[sl],score,display),
                            'candidate':metrics(truth_roi,bb[sl],score,display)}
            report['stages'][label]=entry
        if case == 'roof90':
            report['alternative_delta'] = {}
            for label, image in render.stage_gen(raw, alternative, observed):
                reference = np.load(tmp/('base-'+label+'.npy'),mmap_mode='r')
                truth = np.load(tmp/('truth-'+label+'.npy'),mmap_mode='r')
                entry = stats(reference,image,support)
                entry['holdout_vs_original'] = {
                    'clipped': metrics(truth[sl], reference[sl], score, np.asarray(cfg['transform'])),
                    'candidate': metrics(truth[sl], image[sl], score, np.asarray(cfg['transform']))}
                if label == 'defringe':
                    base_pp = np.lib.format.open_memmap(tmp/'delta-profile-base.npy',mode='w+',dtype=np.float32,shape=image.shape)
                    raw_pp = np.lib.format.open_memmap(tmp/'delta-profile-raw.npy',mode='w+',dtype=np.float32,shape=image.shape)
                    confined = np.lib.format.open_memmap(tmp/'delta-profile-confined.npy',mode='w+',dtype=np.float32,shape=image.shape)
                    for yy in range(0,h,96):
                        strip=np.s_[yy:yy+96]
                        base_pp[strip]=dp.apply_profile_stage(reference[strip],matrix)
                        raw_pp[strip]=dp.apply_profile_stage(image[strip],matrix)
                    display = camera_to_srgb(np.c_[np.eye(3), np.zeros(3)])
                    truth_roi = dp.apply_profile_stage(truth[sl],matrix)
                    for policy in ('unconfined', 'hard', 'smooth'):
                        if policy == 'unconfined':
                            current = raw_pp
                        else:
                            for yy in range(0,h,96):
                                strip=np.s_[yy:yy+96]
                                base, trial = base_pp[strip], raw_pp[strip]
                                z = weight[strip] if policy == 'smooth' else support[strip].astype(np.float32)
                                keep = (z[...,None]>0) & ~np.signbit(base) & np.isfinite(base) & np.isfinite(trial)
                                blended = base + z[...,None]*(trial-base) if policy == 'smooth' else trial
                                confined[strip]=np.where(keep,blended,base)
                            current=confined
                        item = stats(base_pp,current,support)
                        item['seam'] = seam(base_pp,current,support)
                        item['holdout_vs_original'] = {
                            'clipped':metrics(truth_roi,base_pp[sl],score,display),
                            'candidate':metrics(truth_roi,current[sl],score,display)}
                        if policy != 'unconfined':
                            assert item['outside_support']==0
                            assert item['negative_changed']==0
                            assert item['negative_zero_changed']==0
                        entry['prophoto_'+policy]=item
                report['alternative_delta'][label]=entry
                del reference,truth
    report['source_sha256_after']=sha(path)
    assert report['source_sha256_before']==report['source_sha256_after']
    replay = json.loads((ROOT/'red-exact-1129'/'roof90.json').read_text())
    assert report['support'] == replay['support']
    for label, entry in report['stages'].items():
        old = replay['stages'][label]
        for field in ('changed_pixels', 'changed_components', 'outside_support', 'max_abs'):
            assert entry[field] == old[field], (label, field, entry[field], old[field])
        if label == 'defringe':
            assert entry['prophoto_confined'] == old['prophoto_confined']
            assert (entry['regions']['roof']['prophoto_holdout_vs_original'] ==
                    old['regions']['roof']['prophoto_holdout_vs_original'])
    report['saved_roof90_replay_equal'] = True
    (dest/f'red-exact-{case}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
