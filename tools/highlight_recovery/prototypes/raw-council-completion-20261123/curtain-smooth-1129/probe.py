"""Curtain log-gain smoothing constrained at observed green photosites."""
from pathlib import Path
import importlib.util
import json
import sys

import libraw_enhanced as lre
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_cdt, gaussian_filter

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
SOURCE = ROOT/'curtain-legacy-1129/probe.py'
spec = importlib.util.spec_from_file_location('curtain_legacy', SOURCE)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def main(out):
    if not out.is_dir():
        raise ValueError('Output directory must exist')
    path = old.stage.CASES['room']
    initial_hash = old.checksum(path)
    y0, x0, y1, x1 = map(int, json.loads(
        (ROOT/'review-20261123/review-refinement.json').read_text())['room']['active_box'])
    info = lre.read_sensor_metadata(str(path))['geometry']
    h, w = info['active_height'], info['active_width']
    margin = 52
    top, left, bottom, right = max(0,y0-margin), max(0,x0-margin), min(h,y1+margin), min(w,x1+margin)
    crop = np.s_[top:bottom,left:right]
    inner = np.zeros((bottom-top,right-left), bool)
    inner[y0-top:y1-top,x0-left:x1-left] = True
    sensor, cfa, geo, black, white = old.stage.sensor(path)
    peaks, levels, _ = old.stream(sensor,cfa,black,white)
    sy, sx = geo['top_margin']+top, geo['left_margin']+left
    raw = sensor[sy:sy+len(inner),sx:sx+inner.shape[1]]
    cf = cfa[sy:sy+len(inner),sx:sx+inner.shape[1]]
    clipped = old.classify_crop(raw,cf,(sy,sx),peaks,levels,128)
    green_sites = (cf == 1) & ~clipped & inner & binary_dilation(clipped,iterations=2)
    valid_green = (cf == 1) & ~clipped
    observed_green_dn = raw.astype(np.float32).copy()
    del sensor,cfa,raw,cf
    seeds = clipped & inner
    distance = distance_transform_cdt(~seeds, metric='taxicab')
    support = distance < 8
    t = np.clip((8.-distance)/6.,0.,1.)
    taper = (t*t*(3.-2.*t)).astype(np.float32)
    masks = {'box':inner,'near_saturated':inner & binary_dilation(clipped,iterations=2),
             'available':inner & ~binary_dilation(clipped,iterations=2),
             'support':support,'outer_band':(~inner) & binary_dilation(inner,iterations=32)}
    before, info, matrix = old.stage.native(path,0)
    assert not info['spatial_black_levels']
    green_dn = np.maximum(observed_green_dn - np.float32(info['black_levels'][1]), 0.)
    measured_green = green_dn * np.float32(info['white_balance'][1]) / np.float32(info['normalization_maximum'])
    del observed_green_dn, green_dn
    cfg = old.stage.display_data('room',matrix)
    opts = old.dp.postprocess_kwargs(old.dp.get_profile(old.dp.PV2),lre)
    opts.update(lateral_ca_correction=False,use_gpu_acceleration=False)
    report = {'script_sha256':old.checksum(Path(__file__)), 'source_sha256_before':initial_hash,
        'reference_note':'mode0 is not unclipped truth; mode3 is provisional curtain benchmark',
        'prediction_scope':'mode3/mode0 log luminance ratio; sigma3 normalized Gaussian on all positive finite samples in 52px padded crop',
        'support_note':'taxicab distance less than 8 from classified saturated sites inside fixed rectangular box',
        'box_yx':[y0,x0,y1,x1], 'seed_count':int(seeds.sum()),
        'support_count':int(support.sum()), 'stages':{}}
    stored = {}
    images = {}
    with lre.imread(str(path)) as raw_file:
        legacy = raw_file.postprocess(**opts)
        hm = raw_file.highlight_mask
        assert hm is not None and hm.shape == before.shape[:2] == legacy.shape[:2]
        for name,image in old.stage_gen(raw_file,before,hm):
            stored.setdefault(name,{})['mode0'] = image[crop].copy()
        before_crop = before[crop].copy()
        del before, image
        candidate = legacy.copy()
        before_colour = before_crop @ np.asarray(cfg['transform']).T
        legacy_colour = legacy[crop] @ np.asarray(cfg['transform']).T
        coeff = np.array([.2126,.7152,.0722])
        y_before = before_colour @ coeff
        y_legacy = legacy_colour @ coeff
        valid = (y_before>1e-6) & (y_legacy>1e-6)
        valid &= np.isfinite(before_crop).all(-1) & np.isfinite(legacy[crop]).all(-1)
        valid &= ~np.signbit(before_crop).any(-1) & ~np.signbit(legacy[crop]).any(-1)
        loggain = np.zeros_like(y_before, dtype=np.float64)
        loggain[valid] = np.log(y_legacy[valid] / y_before[valid])
        mass = gaussian_filter(valid.astype(np.float64), 3.)
        numer = gaussian_filter(loggain, 3.)
        smoothed = np.divide(numer,mass,out=np.zeros_like(numer),where=mass>1e-8)
        apply = valid & support & (mass>1e-8)
        exponent = taper[apply]*(smoothed[apply]-loggain[apply])
        gain = np.exp(exponent)
        assert np.isfinite(gain).all()
        original = legacy[crop]
        modified = candidate[crop]
        modified[apply] = original[apply]*gain[:,None]
        # Bound the interpolation along the legacy-to-proposal segment.
        # A three-step Manhattan lower envelope extends restrictions locally.
        guarded = apply & valid_green
        residual_before = np.abs(original[...,1] - measured_green)
        proposed_green = modified[...,1].copy()
        original_green = original[...,1].astype(np.float64)
        measured = measured_green.astype(np.float64)
        delta_green = proposed_green.astype(np.float64) - original_green
        low = measured - residual_before.astype(np.float64)
        high = measured + residual_before.astype(np.float64)
        bounded = np.clip(proposed_green.astype(np.float64), low, high)
        alpha_bound = np.ones(inner.shape, dtype=np.float64)
        movable = guarded & (delta_green != 0.)
        alpha_bound[movable] = np.clip(
            (bounded[movable] - original_green[movable]) / delta_green[movable], 0., 1.)
        alpha = alpha_bound.copy()
        for _ in range(3):
            previous = alpha.copy()
            alpha[1:,:] = np.minimum(alpha[1:,:], previous[:-1,:] + 1./3.)
            alpha[:-1,:] = np.minimum(alpha[:-1,:], previous[1:,:] + 1./3.)
            alpha[:,1:] = np.minimum(alpha[:,1:], previous[:,:-1] + 1./3.)
            alpha[:,:-1] = np.minimum(alpha[:,:-1], previous[:,1:] + 1./3.)
        assert np.all(alpha[guarded] <= alpha_bound[guarded])
        proposal = modified[apply].astype(np.float64)
        reference = original[apply].astype(np.float64)
        modified[apply] = reference + alpha[apply,None]*(proposal-reference)
        residual_after = np.abs(modified[...,1] - measured_green)
        rounding_fallback = guarded & (residual_after > residual_before)
        modified[rounding_fallback] = original[rounding_fallback]
        residual_after = np.abs(modified[...,1] - measured_green)
        assert np.all(residual_after[guarded] <= residual_before[guarded])
        attenuated = guarded & (alpha_bound < 1.)
        guard_edges = []
        for axis in (0, 1):
            first = [slice(None),slice(None)]
            second = first.copy()
            first[axis],second[axis] = slice(None,-1),slice(1,None)
            first,second=tuple(first),tuple(second)
            edge = guarded[first] != guarded[second]
            delta = (modified-original)[...,1]
            guard_edges.extend(np.abs((delta[second]-delta[first])[edge]).tolist())
        hard = json.loads((ROOT/'curtain-green-1129/curtain-green.json').read_text())
        hard_stats = hard['raw_green_constraint']
        assert hard_stats['valid_green_support'] == int(guarded.sum())
        assert hard_stats['guard_boundary_pairs'] == len(guard_edges)
        report['raw_green_constraint'] = {
            'scope':'all valid green sites in fixed support; 3-pixel Manhattan lower envelope',
            'valid_green_support':int(guarded.sum()),
            'valid_green_near_saturation':int(green_sites.sum()),
            'guarded_limited_sites':int(attenuated.sum()),
            'all_limited_sites':int((apply & (alpha < 1.)).sum()),
            'alpha_min_in_support':float(alpha[apply].min()) if apply.any() else None,
            'rounding_fallback_sites':int(rounding_fallback.sum()),
            'mode0_vs_actual_raw_mae':float(np.abs(before_crop[...,1][guarded]-measured_green[guarded]).mean()) if guarded.any() else None,
            'mode0_vs_actual_raw_max':float(np.abs(before_crop[...,1][guarded]-measured_green[guarded]).max()) if guarded.any() else None,
            'legacy_vs_actual_raw_mae':float(residual_before[guarded].mean()) if guarded.any() else None,
            'candidate_vs_actual_raw_mae':float(residual_after[guarded].mean()) if guarded.any() else None,
            'violations':int((residual_after[guarded]>residual_before[guarded]).sum()),
            'guard_boundary_pairs':len(guard_edges),
            'guard_boundary_green_delta_p95':float(np.quantile(guard_edges,.95)) if guard_edges else None,
            'hard_reference':hard_stats,
        }
        assert np.isfinite(modified[apply]).all()
        assert np.array_equal(modified[~apply].view(np.uint32),original[~apply].view(np.uint32))
        assert np.array_equal(modified[np.signbit(original).any(-1)].view(np.uint32),
                              original[np.signbit(original).any(-1)].view(np.uint32))
        difference = np.abs((modified[apply] @ np.asarray(cfg['transform']).T)/
                            (modified[apply] @ np.asarray(cfg['transform']).T @ coeff)[:,None] -
                            (original[apply] @ np.asarray(cfg['transform']).T)/
                            (original[apply] @ np.asarray(cfg['transform']).T @ coeff)[:,None])
        report['application'] = {'positive_finite_eligible':int((valid & support).sum()),
            'changed_pixels':int((np.any(modified.view(np.uint32)!=original.view(np.uint32),axis=-1)).sum()),
            'colour_ratio_max_abs':float(difference.max()) if difference.size else 0.,
            'gain_min':float(gain.min()) if gain.size else None,
            'gain_max':float(gain.max()) if gain.size else None}
        report['green_site_observation_proxy'] = {
            'count':int(green_sites.sum()),
            'legacy_vs_mode0_g_mae':float(np.abs(original[...,1][green_sites]-before_crop[...,1][green_sites]).mean()) if green_sites.any() else None,
            'candidate_vs_mode0_g_mae':float(np.abs(modified[...,1][green_sites]-before_crop[...,1][green_sites]).mean()) if green_sites.any() else None,
            'note':'mode0 demosaiced G is a proxy; true RAW agreement is not established by this metric'}
        for name,image in old.stage_gen(raw_file,legacy,hm):
            stored[name]['legacy'] = image[crop].copy()
            if name in ('recovery','defringe'):
                images[(name,'legacy')] = old.encode(stored[name]['legacy'],cfg,-4)
        reference_path = ROOT/'curtain-detail-1129/curtain-detail.json'
        prior = json.loads(reference_path.read_text())
        for stage_name in stored:
            for key, mask in masks.items():
                prior_key = 'valid_support' if key == 'available' else key
                if key not in ('box','near_saturated','available','outer_band'):
                    continue
                actual = old.measured_metrics(stored[stage_name]['mode0'],stored[stage_name]['legacy'],mask,np.asarray(cfg['transform']))
                expected = prior['stages'][stage_name][key]['legacy_vs_mode0']
                assert actual == expected, (stage_name, prior_key)
        report['saved_legacy_replay_equal'] = True
        del legacy,image,before_crop,before_colour,legacy_colour
        for name,image in old.stage_gen(raw_file,candidate,hm):
            trial = image[crop].copy()
            ref, prior = stored[name]['mode0'], stored[name]['legacy']
            report['stages'][name] = {
                key:{'legacy_vs_mode0':old.measured_metrics(ref,prior,mask,np.asarray(cfg['transform'])),
                     'candidate_vs_mode0':old.measured_metrics(ref,trial,mask,np.asarray(cfg['transform'])),
                     'candidate_vs_legacy':old.measured_metrics(prior,trial,mask,np.asarray(cfg['transform']))}
                for key,mask in masks.items()}
            if name in ('recovery','defringe'):
                images[(name,'candidate')] = old.encode(trial,cfg,-4)
            if name == 'defringe':
                baseline_pp = old.dp.apply_profile_stage(prior,matrix)
                candidate_pp = old.dp.apply_profile_stage(trial,matrix)
                valid_pp = (taper[...,None]>0) & ~np.signbit(baseline_pp)
                valid_pp &= np.isfinite(baseline_pp) & np.isfinite(candidate_pp)
                final = baseline_pp.copy()
                blend = baseline_pp + taper[...,None]*(candidate_pp-baseline_pp)
                final[valid_pp] = blend[valid_pp]
                assert np.array_equal(final[~support].view(np.uint32),baseline_pp[~support].view(np.uint32))
                negative = np.signbit(baseline_pp)
                assert np.array_equal(final[negative].view(np.uint32),baseline_pp[negative].view(np.uint32))
                transform = old.camera_to_srgb(np.c_[np.eye(3),np.zeros(3)])
                report['final_prophoto_crop'] = {
                    'baseline_negative_components':int((baseline_pp<0).sum()),
                    'negative_components_changed':int(((baseline_pp<0)&(baseline_pp.view(np.uint32)!=final.view(np.uint32))).sum()),
                    'outside_support_changed':int((np.any(baseline_pp.view(np.uint32)!=final.view(np.uint32),axis=-1)&~support).sum()),
                    'baseline_hdr_components':int((baseline_pp>1).sum()),'candidate_hdr_components':int((final>1).sum()),
                    'new_nonfinite':int((np.isfinite(baseline_pp)&~np.isfinite(final)).sum()),
                    'candidate_vs_legacy':{key:old.measured_metrics(baseline_pp,final,mask,transform) for key,mask in masks.items()}}
                report['final_prophoto_crop']['scope']='padded crop; pointwise final confinement, whole-frame final identity not explicitly counted'
                # Diagnostic only: project the confined final change to a
                # scalar along legacy ProPhoto, without rerendering stages.
                from cores.highlight_shoulder import LUMA_PROPHOTO
                y_legacy_pp = baseline_pp @ np.asarray(LUMA_PROPHOTO)
                yf = final @ np.asarray(LUMA_PROPHOTO)
                good = support & (y_legacy_pp>1e-8) & (yf>0) & np.isfinite(y_legacy_pp) & np.isfinite(yf)
                good &= ~np.signbit(baseline_pp).any(-1)
                colour_held = baseline_pp.copy()
                colour_held[good] = baseline_pp[good]*(yf[good]/y_legacy_pp[good])[:,None]
                assert np.isfinite(colour_held[good]).all()
                assert np.array_equal(colour_held[~support].view(np.uint32),baseline_pp[~support].view(np.uint32))
                report['final_colour_held_diagnostic'] = {
                    'note':'post-profile legacy chromaticity with candidate Y; downstream stages not recomputed',
                    'changed_pixels':int(np.any(colour_held.view(np.uint32)!=baseline_pp.view(np.uint32),axis=-1).sum()),
                    'legacy_negative_changed':int(((baseline_pp<0)&(colour_held.view(np.uint32)!=baseline_pp.view(np.uint32))).sum()),
                    'metrics':{key:old.measured_metrics(baseline_pp,colour_held,mask,transform) for key,mask in masks.items()}}
                mode0_pp = old.dp.apply_profile_stage(ref,matrix)
                report['final_detail_proxy'] = {
                    key:{variant:old.measured_metrics(mode0_pp,data,mask,transform)['luminance_highpass_correlation']
                         for variant,data in [('legacy',baseline_pp),('confined',final),('colour_held',colour_held)]}
                    for key,mask in masks.items()}
        del candidate,image
    panel=Image.new('RGB',(520,960),(25,25,25))
    draw=ImageDraw.Draw(panel)
    for row,name in enumerate(('recovery','defringe')):
        for col,method in enumerate(('legacy','candidate')):
            pic=images[(name,method)].copy()
            pic.thumbnail((250,450))
            draw.text((col*260+5,row*480+5),name+' '+method,fill='white')
            panel.paste(pic,(col*260+(260-pic.width)//2,row*480+25))
    panel.save(out/'curtain-smooth.png')
    report['source_sha256_after']=old.checksum(path)
    assert report['source_sha256_after']==initial_hash
    (out/'curtain-smooth.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
