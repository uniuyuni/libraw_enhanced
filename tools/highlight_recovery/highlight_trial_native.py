"""Read-only native trial bridge. Builds from existing project C++ sources.

No changes to the installed extension. The exact current recovery function is
extracted at build time; its white averaging can be disabled independently.
"""
from __future__ import annotations

import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import ctypes
from functools import lru_cache
import hashlib
import pathlib
import subprocess

import numpy as np

ROOT = _paths.SHADEWAVE
CORE = ROOT / 'external/libraw_enhanced/core'


@lru_cache(maxsize=1)
def bridge():
    source = (CORE / 'libraw_wrapper.cpp').read_text()
    start = source.index('  bool recover_highlights(ImageBufferFloat &rgb_buffer,')
    end = source.index('\n  // box_filter_normalized', start)
    recovery = source[start:end].replace(
        'const float *wb_rgb = nullptr)',
        'const float *wb_rgb = nullptr, bool white_avg = true, bool green_compensation = true)')
    assert recovery.count('corrections.reserve(white.size());') == 1
    recovery = recovery.replace('corrections.reserve(white.size());',
                                'corrections.reserve(white.size()); if (!white_avg) white.clear();')
    green_stage = '    size_t loca_compensated = 0;'
    assert recovery.count(green_stage) == 1
    recovery = recovery.replace(green_stage, '    if (!green_compensation) return true;\n' + green_stage)
    code = r'''
#include "cpu_accelerator.h"
#include "camera_matrices.h"
#include "metal/constants.h"
#include <libraw/libraw.h>
#include <iostream>
#include <deque>
#include <limits>
#include <algorithm>
using namespace libraw_enhanced;
''' + recovery + r'''
extern "C" int trial_recover(float *rgb, int h, int w, float threshold, int average, int green) {
  ImageBufferFloat b{reinterpret_cast<float(*)[3]>(rgb),size_t(w),size_t(h),3};
  recover_highlights(b, threshold, nullptr, nullptr, average != 0, green != 0);
  return 0;
}
extern "C" int trial_demosaic(const float *mosaic, float *out, int h, int w,
                              const char *path, const float *wb, float maximum) {
  LibRaw reader;
  if(reader.open_file(path)) return 1;
  auto &id = reader.imgdata.idata;
  std::vector<float> packed(size_t(h)*w*3,0.f);
  for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
    int c=reader.COLOR(y,x);
    packed[(size_t(y)*w+x)*3+(c==3?1:c)]=mosaic[size_t(y)*w+x]*maximum*wb[c];
  }
  ImageBufferFloat input{reinterpret_cast<float(*)[3]>(packed.data()),size_t(w),size_t(h),3};
  ImageBufferFloat output{reinterpret_cast<float(*)[3]>(out),size_t(w),size_t(h),3};
  CPUAccelerator cpu; cpu.initialize();
  cpu.pre_interpolate(input,id.filters,id.xtrans,false);
  bool ok;
  if(id.filters==9) {
    auto matrix=compute_camera_transform(id.make,id.model,ColorSpace::XYZ);
    if(!matrix.valid) matrix.set_default();
    ok=cpu.demosaic_xtrans_3pass(input,output,id.xtrans,matrix.transform,maximum);
  } else ok=cpu.demosaic_bayer_amaze(input,output,id.filters,reader.imgdata.color.cam_mul,maximum);
  return ok ? 0 : 2;
}
'''
    native_sources = ['cpu_accelerator.cpp', 'camera_matrices.cpp']
    key = hashlib.sha256(code.encode() + b''.join((CORE/p).read_bytes() for p in
                         native_sources + ['accelerator.h','cpu_accelerator.h',
                                           'camera_matrices.h'])).hexdigest()[:16]
    cache = ROOT/'tests/results/highlight_simple/native_bridge'/key
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache/'trial.dylib'
    if not lib.exists():
        cpp = cache/'trial.cpp'; cpp.write_text(code)
        prefix = ROOT/'.pixi/libraw-install'
        subprocess.run(['/usr/bin/clang++', '-O2', '-std=c++17', '-dynamiclib',
                        f'-I{CORE}', f'-I{prefix}/include', str(cpp),
                        *(str(CORE/p) for p in native_sources),
                        f'-L{prefix}/lib', '-lraw', f'-Wl,-rpath,{prefix}/lib',
                        '-framework', 'Accelerate', '-o', str(lib)], check=True)
    dll = ctypes.CDLL(str(lib))
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    dll.trial_recover.argtypes = [array, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                                 ctypes.c_int, ctypes.c_int]
    dll.trial_demosaic.argtypes = [array, array, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                                   array, ctypes.c_float]
    return dll


def recover(rgb, threshold, *, white_average=True, green_compensation=True):
    out = np.array(rgb, dtype=np.float32, order='C', copy=True)
    if out.ndim != 3 or out.shape[2] != 3 or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Expected RGB and a positive finite threshold')
    if bridge().trial_recover(out, *out.shape[:2], threshold, int(white_average),
                              int(green_compensation)):
        raise RuntimeError('Native recovery bridge failed')
    return out


def demosaic(mosaic, path, wb, maximum):
    mosaic = np.ascontiguousarray(mosaic, dtype=np.float32)
    wb = np.ascontiguousarray(wb, dtype=np.float32)
    if mosaic.ndim != 2 or wb.shape != (4,) or not np.isfinite(maximum) or maximum <= 0:
        raise ValueError('Expected a CFA mosaic, four gains and a positive normalization')
    out = np.zeros(mosaic.shape+(3,), np.float32)
    if bridge().trial_demosaic(mosaic, out, *mosaic.shape, str(path).encode(),
                               wb, maximum):
        raise RuntimeError('Native demosaic bridge failed')
    return out
