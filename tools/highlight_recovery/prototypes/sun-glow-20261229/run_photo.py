"""写真 1 枚で sun glow の off／on を比べる。CPU のみ。SHADEWAVE_ROOT が要る。
  python run_photo.py <raw-index の名前> [...]
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ['LIBRAW_ENHANCED_V10L'] = os.environ['LIBRAW_ENHANCED_V10L_DEBUG'] = '1'
os.environ['LIBRAW_ENHANCED_V10L_METAL'] = '0'
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from _paths import raw as raw_path, require_shadewave

ROOT = require_shadewave()
import libraw_enhanced as lre
from cores import core, decode_profile
from cores.highlight_shoulder import apply_highlight_shoulder
from evaluate_highlight_recovery import camera_to_srgb
import sun_exif
import sun_glow

OUT = Path.home() / 'Prototype/libraw_enhanced/sun-glow-20261229'
PROPHOTO_TO_SRGB = np.array([[2.0341926, -.7274198, -.3067655], [-.2288108, 1.2317292, -.0029216], [-.0085649, -.1532726, 1.1618390]], np.float32)
EVS = (0, -2, -4)


def clip_maps(label, sat):
    """色ごとの飽和サイトから半径内の画素（12/15 の試作 day3_clip と同じ半径）。"""
    bayer = all(len(np.unique(label[i::2, j::2])) == 1 for i in (0, 1) for j in (0, 1))
    radius = 1.5 if bayer else 2.0
    maps = []
    for k in range(3):
        s = sat & (label == k)
        maps.append(distance_transform_edt(~s) <= radius if s.any() else np.zeros(s.shape, bool))
    return tuple(maps)


def lateral_ca(img, f):
    """CPUAccelerator::ca_apply_lateral と同じ式（R・B を双線形でずらす）。"""
    if not f or f.get('status') != 'ok':
        return img
    H, W = img.shape[:2]
    mh, mw, lim = f['map_h'], f['map_w'], f['clamp_shift']
    out = img.copy()
    gx = np.arange(W, dtype=np.float32) / (W / mw) - .5
    x0 = np.clip(np.floor(gx).astype(int), 0, mw - 2)
    fx = np.clip(gx - x0, 0, 1).astype(np.float32)

    def shift(m, y0, fy):
        top = m[y0, x0] * (1 - fx) + m[y0, x0 + 1] * fx
        bottom = m[y0 + 1, x0] * (1 - fx) + m[y0 + 1, x0 + 1] * fx
        return np.clip(top * (1 - fy) + bottom * fy, -lim, lim)

    for k, dxm, dym in ((0, f['dx_r'], f['dy_r']), (2, f['dx_b'], f['dy_b'])):
        p = img[..., k]
        for y in range(H):
            gy = y / (H / mh) - .5
            y0 = int(np.clip(np.floor(gy), 0, mh - 2))
            fy = np.float32(np.clip(gy - y0, 0, 1))
            sx = np.clip(np.arange(W, dtype=np.float32) + shift(dxm, y0, fy), 0, W - 1)
            sy = np.clip(y + shift(dym, y0, fy), 0, H - 1)
            ax, ay = np.floor(sx).astype(int), np.floor(sy).astype(int)
            bx, by = np.minimum(ax + 1, W - 1), np.minimum(ay + 1, H - 1)
            tx, ty = sx - ax, sy - ay
            out[y, :, k] = (p[ay, ax] * (1 - tx) + p[ay, bx] * tx) * (1 - ty) + (p[by, ax] * (1 - tx) + p[by, bx] * tx) * ty
    return out


def view(pro, ev):
    """ProPhoto 線形 → 露出 → ShadeWave の肩 → sRGB 8bit (BGR)。"""
    lin = apply_highlight_shoulder(np.ascontiguousarray(pro * np.float32(2. ** ev))) @ PROPHOTO_TO_SRGB.T
    lin = np.clip(lin, 0, 1)
    enc = np.where(lin <= .0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - .055)
    return np.round(enc[..., ::-1] * 255).astype(np.uint8)


def decode(raw, log):
    """製品の現像（ShadeWave と同じ引数、GPU なし）。C++ の標準出力は log へ。"""
    kw = {**decode_profile.postprocess_kwargs(lre), 'use_gpu_acceleration': False}
    sys.stdout.flush()
    old = os.dup(1)
    with open(log, 'w') as f:
        os.dup2(f.fileno(), 1)
        try:
            return np.asarray(raw.postprocess(**kw), np.float32)
        finally:
            sys.stdout.flush()
            os.dup2(old, 1)
            os.close(old)


def orient(im, o):
    return cv2.rotate(im, {8: cv2.ROTATE_90_COUNTERCLOCKWISE, 6: cv2.ROTATE_90_CLOCKWISE, 3: cv2.ROTATE_180}[o]) if o in (3, 6, 8) else im


def run(name):
    path, tag = raw_path(name), name.replace(' ', '_')
    R = dict(name=name)
    with lre.imread(str(path)) as raw:
        lre._core.v10l_clear_debug()
        product = decode(raw, OUT / f'{tag}.decode.log')
        d = lre._core.v10l_last_debug()
        if d is None:
            R['note'] = 'V10L を使わない写真'
            return R
        bn, v1 = d['bn'], d['V1']
        H, W = v1.shape[:2]
        off_lca = lateral_ca(v1, raw.lateral_ca_field)
        e = np.abs(off_lca - product[:H, :W]) if off_lca.shape == product.shape else None
        R['product_match_max_abs'] = None if e is None else float(e.max())
        R['product_match_p999'] = None if e is None else float(np.percentile(e[::7, ::7], 99.9))
        del e
        clip = clip_maps(d['label'], d['sat0'].astype(bool))
        del d
        lre._core.v10l_clear_debug()   # デバッグの写しは数 GB あるのですぐ離す
        t0 = time.perf_counter()
        on, info, reason = sun_glow.apply(bn, v1, clip, camera_to_srgb(raw.color_matrix_prophoto), sun_exif.read_exif(path))
        R.update(sec_sun=time.perf_counter() - t0, white_reason=reason, finite=bool(np.isfinite(on).all()),
                 n_changed=int((on != v1).any(-1).sum()), n_px=H * W,
                 opened=[dict(branch=c['branch'], sg=float(c['sg']), s_size=float(c['s_size']), r_in=float(c['r_in']),
                              box=[c['sl'][0].start, c['sl'][0].stop, c['sl'][1].start, c['sl'][1].stop]) for c in info],
                 max_g=[float(v1[..., 1].max()), float(on[..., 1].max())])
        if R['n_changed'] == 0:
            return R
        pro_off = decode_profile.apply_chroma_stages(raw, off_lca, color_matrix=raw.color_matrix_prophoto)
        pro_on = decode_profile.apply_chroma_stages(raw, lateral_ca(on, raw.lateral_ca_field), color_matrix=raw.color_matrix_prophoto)
    ev = [0.75 * core.calc_raw_auto_ev(p) for p in (pro_off, pro_on)]
    R['auto_ev'] = [float(v) for v in ev]
    # 見比べる露出は off の自動露出にそろえる（on で自動露出が動く量は auto_ev で別に見る）
    big = max(info, key=lambda c: c['r_in'])['sl']
    cy, cx = (big[0].start + big[0].stop) // 2, (big[1].start + big[1].stop) // 2
    half = min(max(big[0].stop - big[0].start, big[1].stop - big[1].start, 900) // 2 + 150, H // 2, W // 2)
    y0, x0 = int(np.clip(cy - half, 0, H - 2 * half)), int(np.clip(cx - half, 0, W - 2 * half))
    o = json.loads(subprocess.check_output(['exiftool', '-j', '-n', '-Orientation', str(path)]))[0].get('Orientation', 1)
    for lbl, p in (('off', pro_off), ('on', pro_on)):
        s = 1600 / max(H, W)
        small = cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        crop = np.ascontiguousarray(p[y0:y0 + 2 * half, x0:x0 + 2 * half])
        crop = cv2.resize(crop, (800, 800), interpolation=cv2.INTER_AREA) if half > 400 else crop
        for dev in EVS:
            cv2.imwrite(str(OUT / f'{tag}_full_{lbl}_{-dev}.jpg'), orient(view(small, ev[0] + dev), o), [1, 92])
            cv2.imwrite(str(OUT / f'{tag}_crop_{lbl}_{-dev}.jpg'), orient(view(crop, ev[0] + dev), o), [1, 92])
    cv2.imwrite(str(OUT / f'{tag}_full_onauto_0.jpg'), orient(view(cv2.resize(pro_on, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), ev[1]), o), [1, 92])
    return R


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for n in sys.argv[1:]:
        t = time.perf_counter()
        r = run(n)
        r['sec_total'] = time.perf_counter() - t
        (OUT / f"{n.replace(' ', '_')}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
        print(json.dumps(r, ensure_ascii=False), flush=True)
