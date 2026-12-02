"""CPU-only sensor-site diagnostics from bounded RAW regions; not confidence probabilities."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = _paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
import libraw_enhanced as lre
from highlight_evidence import ObservationEvidence, low_frequency

BASE = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw')
K70 = BASE / 'inputs/existing-test-raws/IMGP1858/IMGP1858.PEF'
XT5 = BASE / 'inputs/highlight recovery/_DSF3426.RAF'
SKY = ROOT / 'tests/results/highlight_recovery_v3/cache/sky.npz'
SUN = BASE / 'outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz'
XMETA = ROOT / 'tests/results/sensor-evidence/xtrans-metadata.json'
OLD = ROOT / 'tests/results/sensor-confidence-maps'
OUT = ROOT / 'tests/results/sensor-confidence-maps-v2'
FONT = '/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def picture(array, maximum=None):
    arr = np.asarray(array, dtype=float)
    if maximum is None:
        maximum = float(np.max(arr)) if arr.size else 0
    scaled = np.zeros(arr.shape, np.uint8) if maximum <= 0 else np.uint8(np.clip(arr / maximum, 0, 1) * 255)
    im = Image.fromarray(scaled).convert('RGB')
    im.thumbnail((820, 300), Image.Resampling.NEAREST)
    return im


def panel(path, sections):
    font = ImageFont.truetype(FONT, 18)
    small = ImageFont.truetype(FONT, 14)
    entries = [(title, note, picture(data, maximum)) for title, note, data, maximum in sections]
    canvas = Image.new('RGB', (900, sum(75 + im.height for _, _, im in entries) + 20), '#181a1f')
    draw = ImageDraw.Draw(canvas)
    y = 15
    for title, note, im in entries:
        draw.text((20, y), title, font=font, fill='white')
        draw.text((20, y + 27), note, font=small, fill='#cccccc')
        canvas.paste(im, (20, y + 50))
        y += 75 + im.height
    canvas.save(path)


def combine_candidates(candidate, empirical, reported_known, empirical_known):
    unknown = np.zeros(candidate.shape, dtype=bool)
    return lre.combine_censor_candidates([
        {'name': 'reported', 'source': 'LibRaw white threshold candidate', 'state': 'relative',
         'mask': candidate, 'known': reported_known},
        {'name': 'empirical', 'source': 'old cache per-colour censor candidate', 'state': 'empirical',
         'mask': empirical, 'known': empirical_known},
        {'name': 'missing_calibration', 'source': 'no calibrated classifier', 'state': 'unknown',
         'mask': None, 'known': unknown},
    ], candidate.shape)


def run(name, raw_path, region, reference):
    data = lre.read_sensor_observation(str(raw_path), region=tuple(map(int, region)))
    maps = lre.build_sensor_maps(data['raw_dn'], data['metadata'], data['raw_origin'])
    raw = np.asarray(maps['raw_dn'])
    cfa = np.asarray(maps['cfa'])
    measured = np.asarray(maps['measured'], dtype=bool)
    candidate = np.asarray(maps['reported_saturation_candidate'], dtype=bool)
    verified = np.asarray(maps['observation_valid'], dtype=bool)
    if verified.any() or np.asarray(maps['saturation_known']).any() or maps['variance'] is not None:
        raise ValueError('unverified levels must not establish validity or variance')
    # Both independent candidate policies are conservative, uncalibrated proxies.
    empirical = ~reference['valid']
    reported_known = measured & np.isfinite(maps['white_level'])
    empirical_known = measured
    combined = combine_candidates(candidate, empirical, reported_known, empirical_known)
    union, disagreement, censor_known = (combined[k] for k in ('candidate_union', 'disagreement', 'censor_known'))
    censor_unknown = ~censor_known
    optical_masked = np.asarray(maps['optically_masked'], dtype=bool)
    optical_known = np.asarray(maps['optical_mask_known'], dtype=bool)
    native_only_valid = measured & optical_known & ~optical_masked & ~candidate
    proxy_valid = measured & optical_known & ~optical_masked & ~union
    obs = ObservationEvidence(raw.astype(float), cfa, proxy_valid, union,
                              proxy_valid.astype(float), slot_count=4)
    levels = low_frequency(obs)
    mapping = np.array([0, 1, 2, 1], dtype=np.uint8)
    ref_cfa = reference['cfa']
    cfa_equal = bool(np.array_equal(mapping[cfa], ref_cfa))
    normalized = (raw.astype(float) - reference['black'][ref_cfa]) / reference['maximum']
    diff = np.abs(normalized - reference['mosaic'])
    comparison = {'cfa_matches_three_colour_cache': cfa_equal,
                  'normalized_mosaic_max_abs_difference': float(diff.max()),
                  'normalized_mosaic_matches_float_tolerance_1e-6': bool(np.all(diff <= 1e-6))}
    if not cfa_equal or not comparison['normalized_mosaic_matches_float_tolerance_1e-6']:
        raise ValueError(f'{name}: raw/CFA cache comparison failed: {comparison}')
    np.savez_compressed(OUT / f'{name}.npz', raw_dn=raw, cfa=cfa, measured=measured,
                        saturation_candidate=candidate, old_empirical_censor_candidate=empirical,
                        reported_vs_empirical_disagreement=disagreement, candidate_union=union,
                        censor_known=censor_known, censor_unknown=censor_unknown, native_only_valid=native_only_valid,
                        optically_masked=optical_masked,
                        optical_mask_known=optical_known, verified_valid=verified,
                        proxy_valid=proxy_valid, **{f'slot_{i}_support': x['support'] for i, x in enumerate(levels)},
                        **{f'slot_{i}_n_eff': x['n_eff'] for i, x in enumerate(levels)})
    with np.load(OLD / f'{name}.npz') as old:
        checks = {key: bool(np.array_equal(value, old[key], equal_nan=True)) for key, value in {
            'proxy_valid': proxy_valid, 'reported_vs_empirical_disagreement': disagreement,
            **{f'slot_{i}_support': x['support'] for i, x in enumerate(levels)},
            **{f'slot_{i}_n_eff': x['n_eff'] for i, x in enumerate(levels)}}.items()}
    if not all(checks.values()):
        raise AssertionError(f'{name}: old diagnostic changed: {checks}')
    sections = [('RAW 測定位置', '白：有効領域内の有限な観測位置。値の正確さは示しません。', measured, 1),
                ('飽和候補', '白：LibRaw 報告白レベル以上の候補。閾値の信号領域は未検証です。', candidate, 1),
                ('旧キャッシュの経験的な除外候補', '白：旧キャッシュの色別上限候補。校正された飽和判定ではありません。', empirical, 1),
                ('候補判定の不一致', '白：LibRaw 候補と旧経験的候補が異なる位置。', disagreement, 1),
                ('検証済みの観測支持', 'レベル領域が未検証のため、支持はありません。', verified, 1),
                ('分散：未知', '網模様は未知を表す表示で、数値やゼロ分散を意味しません。', (np.indices(raw.shape).sum(axis=0) // 8 % 2), 1)]
    for i, x in enumerate(levels):
        sections += [(f'スロット {i} の相対支持', '白：候補を除外する仮定の下で近傍に観測あり。', x['support'], 1),
                     (f'スロット {i} の有効サンプル数', '相対重みと独立性の仮定による局所 n_eff。白はこの図の最大値。', x['n_eff'], None)]
    crop_record = None
    if name == 'xt5':
        ys, xs = np.nonzero(candidate)
        cy = int(np.median(ys)) if ys.size else raw.shape[0] // 2
        cx = int(np.median(xs)) if xs.size else raw.shape[1] // 2
        h, w = min(192, raw.shape[0]), min(192, raw.shape[1])
        top = min(max(cy - h // 2, 0), raw.shape[0] - h)
        left = min(max(cx - w // 2, 0), raw.shape[1] - w)
        sl = np.s_[top:top+h, left:left+w]
        crop_record = {'roi_offset': [top, left], 'shape': [h, w],
                       'selection': 'median saturation candidate; native sensor coordinates'}
        panel(OUT / 'xt5-summary.png', [
            ('報告白レベルの候補', 'LibRaw の白レベル以上。閾値の領域は未検証。', candidate[sl], 1),
            ('旧経験的候補', '旧キャッシュの色別上限候補。校正値ではありません。', empirical[sl], 1),
            ('候補の不一致', '全 ROI では青スロット DN 16323 の 2185 サイト。', disagreement[sl], 1),
            ('両候補除外後の G 局所有効サンプル数', '相対重みと独立性を仮定。白はこの切り出しの最大値。', levels[1]['n_eff'][sl], None)])
        sections = [('太陽付近：飽和候補', '白：LibRaw 白レベル以上の未検証候補。', candidate[sl], 1),
                    ('太陽付近：スロット 1 の相対支持', '両候補と光学マスクを除外する仮定の下の近傍支持。', levels[1]['support'][sl], 1),
                    ('太陽付近：スロット 1 の n_eff', 'この切り出し内の最大値を白で表示。独立性と相対重みを仮定。', levels[1]['n_eff'][sl], None)] + sections
    panel(OUT / f'{name}.png', sections)
    disagreement_slots = []
    for i in range(4):
        values = raw[disagreement & (cfa == i)]
        disagreement_slots.append({'slot': i, 'count': int(values.size),
                                   'dn_min': int(values.min()) if values.size else None,
                                   'dn_max': int(values.max()) if values.size else None})
    return {'raw_origin': list(map(int, data['raw_origin'])), 'shape': list(raw.shape),
            'comparison': comparison, 'sun_detail_crop': crop_record, 'measured_count': int(measured.sum()),
            'optical_mask_known_count': int(optical_known.sum()), 'optically_masked_count': int(optical_masked.sum()),
            'candidate_union_count': int(union.sum()), 'censor_known_count': int(censor_known.sum()),
            'censor_unknown_count': int(censor_unknown.sum()), 'candidate_sources': combined['sources'],
            'censor_known_semantics': 'candidate classification only; not physical saturation',
            'unchanged_vs_previous': checks, 'candidate_count': int(candidate.sum()), 'empirical_candidate_count': int(empirical.sum()),
            'reported_vs_empirical_disagreement_count': int(disagreement.sum()),
            'disagreement_by_slot': disagreement_slots,
            'native_only_gained_over_old_valid_count': int((native_only_valid & empirical).sum()),
            'verified_valid_count': int(verified.sum()),
            'proxy_valid_count': int(proxy_valid.sum()), 'noise_state': maps['noise_state'],
            'level_state': maps['level_state'], 'level_reason': maps['level_reason'],
            'slot_support_counts': [int(x['support'].sum()) for x in levels],
            'slot_n_eff_max': [float(x['n_eff'].max()) for x in levels]}


def main():
    library = ROOT / 'external/libraw_enhanced'
    paths = [K70, XT5, SKY, SUN, XMETA, OLD / 'k70.npz', OLD / 'xt5.npz', Path(__file__),
             library / 'core/libraw_wrapper.cpp', library / 'libraw_enhanced/sensor_maps.py',
             library / 'libraw_enhanced/high_level_api.py', ROOT / 'scripts/highlight_evidence.py',
             Path(lre._core.__file__)]
    before = {str(p): sha(p) for p in paths}
    with np.load(SKY) as z:
        origin = z['origin'] + z['alignment']
        region_k = (*map(int, origin), 256, 256)
        rcfa = z['cfa'][:256, :256].copy()
        black, maximum = z['black_levels'].copy(), float(z['maximum'])
        r_k = {'cfa': rcfa, 'mosaic': (z['mosaic'][:256, :256].astype(float) - black[rcfa]) / maximum,
               'black': black, 'maximum': maximum, 'valid': ~z['clipped'][:256, :256].copy()}
    with np.load(SUN) as z:
        box = list(map(int, z['box']))
        geometry = json.loads(XMETA.read_text())['native']['geometry']
        region_x = (box[0] + geometry['top_margin'], box[1] + geometry['left_margin'], *box[2:])
        r_x = {'cfa': z['cfa'].copy(), 'mosaic': z['mosaic'].copy(),
               'black': z['black_levels'].copy(), 'maximum': float(z['maximum']), 'valid': z['valid'].copy()}
    OUT.mkdir(parents=True, exist_ok=True)
    result = {'policy': 'Union of unverified LibRaw white candidate and old cache empirical per-colour censor candidate excluded for relative support. Both are uncalibrated; strict validity remains unknown.',
              'n_eff': 'Gaussian sigma 3; fixed unit proxy weights; effective sample size assumes independent observations.',
              'xt5_coordinate_conversion': 'cache box is active-origin; add native top/left margins to obtain RAW-origin ROI',
              'library_version': lre.__version__, 'source_sha256': before, 'cases': {'k70': run('k70', K70, region_k, r_k),
                                                 'xt5': run('xt5', XT5, region_x, r_x)}}
    if before != {str(p): sha(p) for p in paths}:
        raise RuntimeError('source changed during export')
    result['source_hashes_unchanged'] = True
    (OUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (OUT / 'index.html').write_text('''<!doctype html><html lang="ja"><meta charset="utf-8"><title>センサー観測の診断</title><style>body{background:#181a1f;color:#eee;font-family:sans-serif;max-width:1000px;margin:auto}img{max-width:100%;height:auto}</style><h1>センサー観測の診断</h1><p>RAW サイトの測定、LibRaw の飽和候補、相対支持を別に表示しています。白レベルの信号領域は未検証のため、LibRaw 候補と旧キャッシュの経験的候補の両方、および光学マスクを除外した支持と n_eff は比較用の仮定です。センサー分散は未知であり、信頼度や確率ではありません。</p><h2>K-70</h2><img src="k70.png" alt="K-70 センサー診断"><h2>X-T5</h2><p><a href="xt5-summary.png">太陽付近の４項目の要約図</a>（未校正であり確率ではありません）</p><img src="xt5.png" alt="X-T5 センサー診断"></html>''')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=OUT)
    OUT = parser.parse_args().output_dir
    if OUT.resolve() == OLD.resolve():
        raise ValueError('output must not overwrite previous audit')
    main()
