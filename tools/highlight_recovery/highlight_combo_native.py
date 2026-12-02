"""Isolated A/B bridge extracted from the production recovery implementation."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import ctypes
from functools import lru_cache
import hashlib
import pathlib
import subprocess
import numpy as np

ROOT = _paths.SHADEWAVE
CORE = ROOT / 'external/libraw_enhanced/core'
VERSION = '0.1.0'

@lru_cache(maxsize=1)
def bridge():
    source = (CORE/'libraw_wrapper.cpp').read_text()
    start = source.index('  bool recover_highlights(ImageBufferFloat &rgb_buffer,')
    end = source.index('\n  // box_filter_normalized', start)
    recovery = source[start:end].replace('const float *wb_rgb = nullptr)',
        'const float *wb_rgb = nullptr, bool clamp_mix = false, bool snapshot_loca = false)')
    needle = '(std::min(sp, 1.f) - saturation_threshold) / (saturation_threshold);'
    assert recovery.count(needle) == 1
    recovery = recovery.replace(needle, needle + '\n      if (clamp_mix) sl = std::clamp(sl, 0.f, 1.f);')
    needle = 'corrections.reserve(white.size());'
    assert recovery.count(needle) == 1
    recovery = recovery.replace(needle, needle + ' white.clear();')
    needle = '    size_t loca_compensated = 0;'
    assert recovery.count(needle) == 1
    recovery = recovery.replace(needle, '''    std::vector<std::array<float, 3>> snapshot;
    if (snapshot_loca) {
      snapshot.resize(width * height);
      for (size_t i = 0; i < width * height; ++i)
        for (int c = 0; c < 3; ++c) snapshot[i][c] = image[i][c];
    }
''' + needle)
    needle = 'const float *np = image[nidx];'
    assert recovery.count(needle) == 2
    recovery = recovery.replace(needle, 'const float *np = (snapshot_loca && nidx != idx) ? snapshot[nidx].data() : image[nidx];')
    code = '''#include "cpu_accelerator.h"
#include "camera_matrices.h"
#include "metal/constants.h"
#include <libraw/libraw.h>
#include <iostream>
#include <deque>
#include <limits>
#include <algorithm>
#include <array>
using namespace libraw_enhanced;
''' + recovery + '''
extern "C" int combo_recover(float *rgb, int h, int w, float threshold, int a, int b) {
  ImageBufferFloat buffer{reinterpret_cast<float(*)[3]>(rgb),size_t(w),size_t(h),3};
  recover_highlights(buffer, threshold, nullptr, nullptr, a != 0, b != 0);
  return 0;
}
'''
    key = hashlib.sha256(code.encode() + (CORE/'accelerator.h').read_bytes() +
                         (CORE/'cpu_accelerator.h').read_bytes() +
                         (CORE/'camera_matrices.h').read_bytes()).hexdigest()[:16]
    cache = ROOT/'tests/results/highlight_simple/combo_bridge'/key
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache/'combo.dylib'
    if not lib.exists():
        cpp = cache/'combo.cpp'; cpp.write_text(code)
        prefix = ROOT/'.pixi/libraw-install'
        subprocess.run(['/usr/bin/clang++','-O2','-std=c++17','-dynamiclib',
                        f'-I{CORE}',f'-I{prefix}/include',str(cpp),'-o',str(lib)],check=True)
    dll = ctypes.CDLL(str(lib))
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    dll.combo_recover.argtypes = [array, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int]
    return dll

def recover(rgb, threshold, *, clamp_mix=False, snapshot_loca=False):
    out = np.array(rgb, dtype=np.float32, order='C', copy=True)
    if out.ndim != 3 or out.shape[2] != 3 or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Expected RGB and a positive finite threshold')
    if bridge().combo_recover(out, *out.shape[:2], threshold, int(clamp_mix), int(snapshot_loca)):
        raise RuntimeError('Native recovery failed')
    return out
