// AMaZE demosaic on Metal. Output is bit-identical to CPUAccelerator::demosaic_bayer_amaze (the reference).
#pragma once
#include <cstdint>
#include <string>

#include "accelerator.h"

namespace libraw_enhanced {

// Returns false (with the reason in err) when Metal cannot be used or the input is outside the range where the
// GPU reproduces the CPU bit for bit; the caller then runs the CPU version, which rewrites the whole output.
bool amaze_metal_demosaic(const ImageBufferFloat& raw, ImageBufferFloat& rgb, uint32_t filters,
                          const float (&cam_mul)[4], float maximum_value, std::string& err);

}  // namespace libraw_enhanced
