// X-Trans 3-pass demosaic on Metal. Output is bit-identical to CPUAccelerator::demosaic_xtrans_3pass (the reference).
#pragma once
#include <string>

#include "accelerator.h"

namespace libraw_enhanced {

// Writes the pixels the CPU tiles write (the caller then runs the CPU border interpolation). Returns false (with
// the reason in err) when Metal cannot be used or the input is outside the range where the GPU reproduces the CPU
// bit for bit; the caller then runs the CPU version, which rewrites the whole output.
bool xtrans_metal_demosaic(const ImageBufferFloat& raw, ImageBufferFloat& rgb, const char (&xtrans)[6][6],
                           float maximum_value, std::string& err);

}  // namespace libraw_enhanced
