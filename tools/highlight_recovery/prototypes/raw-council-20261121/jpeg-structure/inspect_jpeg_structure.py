"""Flower JPEG ordinal evidence availability, no RAW development or candidate scoring.

Reproduce from the ShadeWave workspace with:
pixi run python -B /Users/uniuyuni/Prototype/raw-council-20261121/jpeg-structure/inspect_jpeg_structure.py
"""
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import PIL
from PIL import Image
import scipy
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter


ROOT = Path('/Users/uniuyuni/PythonProjects/ShadeWave')
INPUTS = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs')
CASE_DIR = Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117/fusion-on-v1/real')
OUT = Path('/Users/uniuyuni/Prototype/raw-council-20261121/jpeg-structure')
FLOWER = '_DSF4124'
SUN = '_DSF3426'
BANDS = ('R', 'G', 'B')
DISPLAY_Y = np.array([0.2126, 0.7152, 0.0722])
SCALE = 4 / 7
# Top-left corners in cached RAW crop coordinates; all eight patches exclude the scored ROI.
MATCH_TILES = [(960,755), (1100,755), (1240,755), (960,885), (1240,885),
               (960,1035), (1100,1035), (1240,1035)]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def exif_binary(path, tag):
    return subprocess.check_output(['exiftool', '-b', '-' + tag, str(path)])


def inventory(path):
    metadata = json.loads(subprocess.check_output([
        'exiftool', '-j', '-n', '-Orientation', '-ImageSize', '-Model', '-Software',
        '-DateTimeOriginal', '-RawImageCroppedSize', '-RawImageCropTopLeft', str(path)
    ]))[0]
    data = exif_binary(path, 'PreviewImage')
    with Image.open(io.BytesIO(data)) as preview:
        metadata.update(preview_size=preview.size, preview_orientation=preview.getexif().get(274),
                        preview_bytes=len(data), preview_sha256=hashlib.sha256(data).hexdigest())
    return data, metadata


def highpass(image):
    return (image - gaussian_filter(image, 3)).astype('f')


def fit_alignment(luminance, camera_rgb, sensor_origin, roi_raw):
    camera_luma = camera_rgb.astype('f') @ DISPLAY_Y.astype('f')
    camera = highpass(np.log1p(camera_luma))
    raw = highpass(cv2.resize(np.log(np.maximum(luminance, 0.001)), None, fx=SCALE,
                              fy=SCALE, interpolation=cv2.INTER_AREA))
    y0, x0 = sensor_origin
    width, search = 54, 85
    raw0, raw1 = np.array(roi_raw[:2]), np.array(roi_raw[2:])
    centers, offsets, measurements = [], [], []
    for x, y in MATCH_TILES:
        low = np.array([x, y]); high = low + math.ceil(width / SCALE) + 2
        assert np.any(low >= raw1) or np.any(high <= raw0)
        sx, sy = np.rint(np.array([x,y]) * SCALE).astype(int)
        tx, ty = np.rint(np.array([x0-12+x, y0-13+y]) * SCALE).astype(int)
        template = raw[sy:sy+width,sx:sx+width]
        field = camera[ty-search:ty+width+search,tx-search:tx+width+search]
        response = cv2.matchTemplate(field, template, cv2.TM_CCOEFF_NORMED)
        _, ncc, _, peak = cv2.minMaxLoc(response)
        center = [sx+width/2,sy+width/2,1]
        offset = np.array([tx,ty])+peak-search-[sx,sy]
        centers.append(center)
        offsets.append(offset)
        measurements.append(dict(raw_crop_xy=[x,y], offset_xy=offset.tolist(), ncc=ncc))
    design, target = np.array(centers), np.array(offsets)
    errors = []
    for index, record in enumerate(measurements):
        include = np.arange(len(centers)) != index
        pred = design[index] @ np.linalg.lstsq(design[include], target[include], rcond=None)[0]
        error = float(np.linalg.norm(pred - target[index]))
        record['held_out_error_px'] = error
        errors.append(error)
    fit = np.linalg.lstsq(design, target, rcond=None)[0]
    return fit, dict(measurements=measurements, patch_preview_px=width,
                     search_radius_preview_px=search, seed_sensor_xy_subtract_before_resizing=[12,13],
                     held_out_median_px=float(np.median(errors)), held_out_max_px=max(errors),
                     formula='(Jx,Jy) = (u,v) + [u,v,1] @ fit; (u,v) are 4/7-scaled cached RAW crop coordinates, half-pixel center convention.',
                     fit=fit.tolist(), filter='log(positive linear Y), log1p(camera code Y), both minus gaussian sigma 3, normalized cross-correlation')


def channel_statistics(tile, sample):
    stats = {}
    for k, name in enumerate(BANDS):
        c = tile[...,k][sample]
        counts = {key: int(np.count_nonzero(mask)) for key, mask in {
            'zero':c==0, 'at_255':c==255, 'below_5':c<5, 'above_250':c>250,
            'outside_5_250':(c<5)|(c>250), 'in_5_250':(c>=5)&(c<=250)
        }.items()}
        stats[name] = dict(count=counts, fraction={key:n/len(c) for key,n in counts.items()},
                           min=int(c.min()), max=int(c.max()),
                           unique_values=int(np.unique(c).size),
                           p01_p50_p99=np.percentile(c,[1,50,99]).tolist())
    return stats


def eligible_orders(image, valid, ix, iy, active, radius):
    size = 2*radius+1
    lo = minimum_filter(image,size=size)[iy,ix]
    hi = maximum_filter(image,size=size)[iy,ix]
    ok = minimum_filter(valid.astype('B'),size=size)[iy,ix] > 0
    rows = []
    for distance in (2,4,8):
        for axis, name in enumerate(('vertical','horizontal')):
            b, c = [slice(None)]*2, [slice(None)]*2
            b[axis], c[axis] = slice(None,-distance), slice(distance,None)
            b, c = tuple(b), tuple(c)
            affected = active[b] | active[c]
            pair = ok[b] & ok[c] & affected
            rising = pair & (lo[c]-hi[b] > 2)
            falling = pair & (lo[b]-hi[c] > 2)
            keep = rising | falling
            yy,xx = np.nonzero(keep)
            occupied = set(zip(yy//20,xx//20))
            rows.append(dict(distance_px=distance, axis_on_unrotated_preview=name,
                             affected_pairs=int(affected.sum()), ordered_pairs=int(keep.sum()),
                             rising=int(rising.sum()), falling=int(falling.sum()),
                             occupied_start_blocks20=len(occupied)))
    return rows


def main():
    manifest_path = INPUTS / 'raw-testset.json'
    manifest = read_json(manifest_path)
    existing = {row['name']:Path(row['path']) for row in manifest['existing_test_raws']}
    new = manifest['added_samples']
    raw = {row['name']:Path(row['path']) for row in new['raw']}
    jpegs = {row['name']:Path(row['path']) for row in new['jpeg']}
    cache = ROOT / 'tests/results/highlight_recovery_v3/cache/flower_petals.npz'
    result = CASE_DIR / 'flower_petals/result.npz'
    case_json = CASE_DIR / 'results.json'
    src = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/_DSF4124/source.json')
    paths = [manifest_path, existing[FLOWER], raw[SUN], jpegs[SUN], cache, result, case_json, src]
    flower_bytes, flower_meta = inventory(existing[FLOWER])
    _, sun_meta = inventory(raw[SUN])
    camera = np.asarray(Image.open(io.BytesIO(flower_bytes)).convert('RGB'))
    with Image.open(jpegs[SUN]) as photo:
        sun_file_meta = dict(size=photo.size, camera_model=photo.getexif().get(272),
                             orientation=photo.getexif().get(274),
                             datetime_original=photo.getexif().get_ifd(34665).get(36867))
    source = read_json(src)
    with np.load(cache) as z:
        origin = list(map(int,z['origin']))
        luminance = z['rgb'] @ (DISPLAY_Y @ np.array(source['transform']))
    with np.load(result) as z:
        roi = z['roi']
        active = roi & (z['weight']>0) & ~z['core']
    top,left,_,_ = read_json(case_json)['cases']['flower_petals']['crop_yx_yx']
    sy, sx = np.nonzero(roi)
    y,x = sy.min(),sx.min()
    h,w = int(sy.max()-y+1), int(sx.max()-x+1)
    assert roi.sum() == h*w and h==w==140 and camera.shape==(2944,4416,3)
    rx, ry = int(left+x), int(top+y)
    fit, align = fit_alignment(luminance, camera, origin, [rx,ry,rx+w,ry+h])
    active = cv2.resize(active[y:y+h,x:x+w].astype('f'),(80,80),
                        interpolation=cv2.INTER_AREA)>=0.5
    gy,gx = np.mgrid[:80,:80]
    u = (rx+.5)*SCALE-.5+gx; v = (ry+.5)*SCALE-.5+gy
    off = np.stack((u,v,np.ones_like(u)),-1) @ fit
    ix = np.rint(u+off[...,0]).astype(int); iy = np.rint(v+off[...,1]).astype(int)
    tile = camera[iy,ix]
    pix_ok = ((tile>=5)&(tile<=250)).all(2)
    val = ((camera>=5)&(camera<=250)).all(2)
    Y = camera.astype('f') @ DISPLAY_Y.astype('f')
    G = camera[...,1].astype('f')
    green_valid = (G>=5)&(G<=250)
    reports = {}
    for radius in (2,math.ceil(align['held_out_max_px'])):
        reports[str(radius)] = dict(
            original_all_rgb_for_code_luma=eligible_orders(Y,val,ix,iy,active,radius),
            separate_green_code_only=eligible_orders(G,green_valid,ix,iy,active,radius))
    assert not np.any(pix_ok&active)
    Image.fromarray(np.rot90(tile)).save(OUT/'flower-camera-roi.png')
    Image.fromarray(np.rot90(active.astype(np.uint8)*255)).save(OUT/'flower-active-roi.png')
    info = dict(
        reproduce=__doc__, environment=dict(opencv=cv2.__version__,numpy=np.__version__,scipy=scipy.__version__,
                                            pillow=PIL.__version__,exiftool=subprocess.check_output(['exiftool','-ver'],text=True).strip()),
        inputs={str(p):sha(p) for p in paths}, inventory=dict(flower=flower_meta, sun=sun_meta,
            flower_standalone_jpeg_in_manifest=FLOWER in jpegs, sun_standalone=sun_file_meta),
        sensor_crop_origin_yx=origin, cache_roi_xywh=[rx,ry,w,h],
        full_visible_roi_xywh=[origin[1]+rx,origin[0]+ry,w,h],
        jpeg_nearest_sample_bounds_xyxy_inclusive=[int(ix.min()),int(iy.min()),int(ix.max()),int(iy.max())],
        size_before_display_rotation=[80,80], png_orientation='EXIF 8, rotate 90 degrees counterclockwise',
        roi_warp='Nearest camera samples to fitted unrotated JPEG positions. Active RAW mask area-averaged to 80x80, then >=0.5.',
        alignment=align, all_roi=channel_statistics(tile,np.ones_like(active)), active_roi=channel_statistics(tile,active),
        counts=dict(roi=tile.shape[0]*tile.shape[1],active=int(active.sum()),all_rgb_valid_in_roi=int(pix_ok.sum()),
                    all_rgb_valid_in_active=int((pix_ok&active).sum())),
        ordinal_protocol='Fixed [5,250] inclusive; endpoints within ROI, >=1 endpoint active; all samples within each endpoint square must pass required channel test; whole code intervals separated by >2; two radii include initial diagnostic and ceil(max held-out residual). Each listed pair counted once per axis/distance.',
        admissible_pairs_by_position_radius=reports,
        interpretation='Original all-channel diagnostic unknown. The G-only diagnostic measures camera JPEG green code ranks; neither recovery-candidate ranking nor ground truth. Overlapping pairs and blocks are not independent samples.',
    )
    dump('measurements.json',info)
    generated=[OUT/name for name in ('inspect_jpeg_structure.py','measurements.json','flower-camera-roi.png','flower-active-roi.png')]
    dump('output-sha256.json',{p.name:sha(p) for p in generated})
    print(info['counts'],info['active_roi']['G'])
    print('pairs at max holdout radius',reports[str(math.ceil(align['held_out_max_px']))]['separate_green_code_only'])


if __name__=='__main__':
    main()
