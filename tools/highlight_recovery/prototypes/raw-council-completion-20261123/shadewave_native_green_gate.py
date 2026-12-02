"""Inject a tested input mask into the existing CPU green compensation loop."""
from functools import lru_cache
from pathlib import Path
import ctypes
import hashlib

import numpy as np
from evaluate_loca_ratio_control import compile_cpp, replace_once

ROOT = Path('/Users/uniuyuni/PythonProjects/ShadeWave')


@lru_cache(maxsize=1)
def library():
    text = (ROOT/'external/libraw_enhanced/core/libraw_wrapper.cpp').read_text()
    start = text.index('  bool recover_highlights(ImageBufferFloat &rgb_buffer,')
    end = text.index('\n  // box_filter_normalized', start)
    recovery = replace_once(text[start:end],'const float *wb_rgb = nullptr)',
                            'const float *wb_rgb = nullptr, const float *green_gate = nullptr)')
    recovery = replace_once(
        recovery,'const float alpha = std::clamp(0.30f + 0.55f * sat_w * edge_w, 0.0f, 0.90f);',
        '''const float scale = green_gate ? green_gate[idx] : 1.f;
      if (scale == 0.f) continue;
      const float alpha = scale * std::clamp(0.30f + 0.55f * sat_w * edge_w, 0.0f, 0.90f);''')
    source = r'''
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
extern "C" int trial_green_gate(float *rgb, int h, int w, float threshold, const float *map) {
  ImageBufferFloat b{reinterpret_cast<float(*)[3]>(rgb),size_t(w),size_t(h),3};
  recover_highlights(b, threshold, nullptr, nullptr, map);
  return 0;
}
'''
    key=hashlib.sha256(source.encode()).hexdigest()[:16]
    folder=Path('/tmp')/f'shadewave-green-gate-{key}'
    folder.mkdir(exist_ok=True)
    cpp,dylib=folder/'gate.cpp',folder/'gate.dylib'
    if not dylib.is_file():
        cpp.write_text(source)
        compile_cpp(cpp,dylib)
    obj=ctypes.CDLL(str(dylib))
    arr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    obj.trial_green_gate.argtypes=[arr,ctypes.c_int,ctypes.c_int,ctypes.c_float,arr]
    obj.trial_green_gate.restype=ctypes.c_int
    return obj


def apply(before, threshold, mask):
    out=np.array(before,dtype=np.float32,copy=True,order='C')
    weight=np.ascontiguousarray(mask,dtype=np.float32)
    assert weight.shape==out.shape[:2] and ((weight>=0)&(weight<=1)).all()
    assert library().trial_green_gate(out,*weight.shape,threshold,weight)==0
    return out
