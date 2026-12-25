// AMaZE demosaic on Metal. Output is bit-identical to CPUAccelerator::demosaic_bayer_amaze (the reference).
#pragma once
#include <cstdint>
#include <string>

#include "accelerator.h"

namespace libraw_enhanced {

// Returns false (with the reason in err) when Metal cannot be used or the input is outside the range where the
// GPU reproduces the CPU bit for bit; the caller then runs the CPU version, which rewrites the whole output.
// With `only` (ny*nx flags over the 128 px grid, row-major) just the flagged tiles are computed and the rest of
// rgb is left as it is.  Each tile depends only on its own input window, so a flagged tile gets the same bits as
// in a full run.
bool amaze_metal_demosaic(const ImageBufferFloat& raw, ImageBufferFloat& rgb, uint32_t filters,
                          const float (&cam_mul)[4], float maximum_value, std::string& err,
                          const uint8_t* only = nullptr, int ny = 0, int nx = 0);

}  // namespace libraw_enhanced
