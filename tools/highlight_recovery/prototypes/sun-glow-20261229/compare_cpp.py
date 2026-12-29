"""C++ の sun glow（_core.sun_glow_apply）と Python の試作を、同じ入力で比べる。CPU のみ。
  python compare_cpp.py [--cpp-only] <raw-index の名前> [...]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ['LIBRAW_ENHANCED_V10L'] = os.environ['LIBRAW_ENHANCED_V10L_DEBUG'] = '1'
os.environ['LIBRAW_ENHANCED_V10L_METAL'] = '0'
import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from _paths import raw as raw_path
import libraw_enhanced as lre
from evaluate_highlight_recovery import camera_to_srgb
import sun_exif
import sun_glow


def clip_maps(label, sat):
    bayer = all(len(np.unique(label[i::2, j::2])) == 1 for i in (0, 1) for j in (0, 1))
    radius = 1.5 if bayer else 2.0
    return tuple(distance_transform_edt(~(sat & (label == k))) <= radius if (sat & (label == k)).any() else np.zeros(sat.shape, bool)
                 for k in range(3))


def decode_debug(name):
    with lre.imread(str(raw_path(name))) as raw:
        lre._core.v10l_clear_debug()
        kw = dict(highlight_mode=3, output_bps=32, use_camera_wb=True, gamma=(1., 1.), output_color=lre.ColorSpace.Raw,
                  demosaic_algorithm=lre.DemosaicAlgorithm.AMaZE, use_gpu_acceleration=False)
        sys.stdout.flush()
        old, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        try:
            raw.postprocess(**kw)
        finally:
            sys.stdout.flush()
            os.dup2(old, 1)
        d = lre._core.v10l_last_debug()
        lre._core.v10l_clear_debug()
        return {k: d[k] for k in ('bn', 'V1', 'label', 'sat0')}, camera_to_srgb(raw.color_matrix_prophoto)


def compare(name, cpp_only):
    d, to_srgb = decode_debug(name)
    exif = sun_exif.read_exif(raw_path(name))
    cpp = d['V1'].copy()
    t = time.perf_counter()
    r = lre._core.sun_glow_apply(d['bn'], cpp, d['label'], d['sat0'], list(map(float, to_srgb[1])), exif.focal35_mm or 0)
    out = dict(name=name, cpp_sec=round(time.perf_counter() - t, 3), cpp=r, cpp_changed=int((cpp != d['V1']).any(-1).sum()),
               finite=bool(np.isfinite(cpp).all()))
    if not cpp_only:
        ref, info, reason = sun_glow.apply(d['bn'], d['V1'], clip_maps(d['label'], d['sat0'].astype(bool)), to_srgb, exif)
        e = np.abs(cpp - ref).max(-1)
        ev = np.abs(np.log2(np.maximum(cpp[..., 1], 1e-3) / np.maximum(ref[..., 1], 1e-3)))
        out.update(py_reason=reason, py_changed=int((ref != d['V1']).any(-1).sum()), max_abs=float(e.max()), p999_abs=float(np.percentile(e, 99.9)),
                   max_ev=float(ev.max()), n_over_001ev=int((ev > .01).sum()), at=[int(v) for v in np.unravel_index(e.argmax(), e.shape)],
                   py=[(c['branch'], round(c['r_in'], 2), round(c['sg'], 4)) for c in info])
    return out


if __name__ == '__main__':
    cpp_only = '--cpp-only' in sys.argv
    for n in sys.argv[1:]:
        if n != '--cpp-only':
            print(json.dumps(compare(n, cpp_only), ensure_ascii=False), flush=True)
