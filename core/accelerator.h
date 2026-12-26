//
// accelerator.h
// LibRaw Enhanced - Unified GPU/CPU Acceleration
// Common definitions and unified interface
//

#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>
#include "lateral_ca_info.h"

namespace libraw_enhanced {

// ===== PAGE-ALIGNED ALLOCATOR =====
// Used for image buffers passed to Metal via newBufferWithBytesNoCopy, which
// requires the pointer to be aligned to a page boundary (4096 bytes).
// Memory is allocated with posix_memalign and released with free().
template <typename T, std::size_t Alignment = 4096>
struct PageAlignedAllocator {
    using value_type = T;

    PageAlignedAllocator() noexcept = default;
    template <typename U>
    PageAlignedAllocator(const PageAlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, Alignment, n * sizeof(T)) != 0)
            throw std::bad_alloc();
        return static_cast<T*>(ptr);
    }

    void deallocate(T* ptr, std::size_t) noexcept {
        ::free(ptr);
    }

    template <typename U>
    struct rebind { using other = PageAlignedAllocator<U, Alignment>; };
};

template <typename T, typename U, std::size_t A>
bool operator==(const PageAlignedAllocator<T,A>&, const PageAlignedAllocator<U,A>&) noexcept { return true; }
template <typename T, typename U, std::size_t A>
bool operator!=(const PageAlignedAllocator<T,A>&, const PageAlignedAllocator<U,A>&) noexcept { return false; }

// Convenience alias
using AlignedFloatVec = std::vector<float, PageAlignedAllocator<float>>;

// ===== COMMON DEFINITIONS =====
// These definitions are shared across CPU, GPU, and wrapper components

// Core image buffer structure
struct ImageBuffer {
  uint16_t (*image)[4] = nullptr;
  size_t width = 0;
  size_t height = 0;
  size_t channels = 0;

  bool is_valid() const {
    return image != nullptr && width > 0 && height > 0 && channels > 0;
  }
};

// Float32 processing structures
struct ImageBufferFloat {
  float (*image)[3] = nullptr;
  size_t width = 0;
  size_t height = 0;
  size_t channels = 3; // Always 3 (RGB)

  bool is_valid() const {
    return image != nullptr && width > 0 && height > 0 && channels > 0;
  }
};

// Lateral CA shift field (output of lca2_estimate).  Maps are map_h*map_w
// nodes at ((i+0.5) W/map_w, (j+0.5) H/map_h), shifts in pixels.  The shift
// convention is R(p + d) ~ G(p).
struct LateralCaField {
  size_t width = 0, height = 0;   // image size the field was estimated on
  size_t map_w = 0, map_h = 0;
  float  clamp_shift = 0.f;
  std::vector<float> dx_r, dy_r, dx_b, dy_b;
  std::vector<float> weight;      // optional width*height factor on the shift (empty = 1)
  LateralCaInfo info;             // status and diagnostics of the estimate
  bool valid() const {
    return width > 0 && map_w >= 2 && map_h >= 2 && dx_r.size() == map_w * map_h;
  }
};

// Processing parameters for all components
// Fixed edge normalisation used by the in-decode defringe.  The decoder never
// derives it from the image: the Sobel edge of sqrt(G / reference_level) is
// divided by this constant (the reference level itself comes from
// LibRawWrapper's highlight-stage saturation level).  It is the median over the
// 18-image test set of the max edge the old image-global normalisation used
// (docs/chroma-correction-v2-design.md section 9.2).  Keep it equal to
// DefringeStage.edge_reference in ShadeWave's cores/decode_profile.py.
constexpr float kDefringeEdgeReference = 2.169f;

struct ProcessingParams {
  // Basic processing parameters
  bool use_camera_wb = true;
  bool half_size = false;
  bool four_color_rgb = false;
  int output_bps = 16;
  // Output orientation, LibRaw flip codes: 0 none (default), 3 = 180 deg,
  // 5 = 90 deg CCW, 6 = 90 deg CW (90/180/270 also accepted), -1 = use the
  // orientation stored in the file
  int user_flip = 0;

  // Demosaicing parameters
  int demosaic_algorithm = 1; // 0: bilinear, 1: VNG, 2: PPG, 3: AHD, 4: DCB
  int dcb_iterations = 0;
  bool dcb_enhance = false;
  bool green_matching = false; // Equalise G1/G2 before demosaic (Bayer only)

  // Noise reduction parameters
  int fbdd_noise_reduction = 0; // 0: off, 1: light, 2: full
  float noise_thr = 0.0f;
  int median_filter_passes = 0;

  // White balance parameters
  bool use_auto_wb = false;
  // RGBG multipliers; 0 = not set (camera/auto/daylight white balance applies)
  float user_wb[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // Color space and output parameters
  int output_color_space = 1;
  float color_matrix[9];

  // Brightness and exposure parameters
  float bright = 1.0f;
  bool no_auto_bright = false;
  float auto_bright_thr = 0.01f;
  float adjust_maximum_thr = 0.75f;

  // Highlight processing
  int highlight_mode = 0; // 0: clip, 1: unclip, 2: blend, 3+: rebuild

  // Exposure correction (new rawpy-compatible parameters)
  float exp_shift = 1.0f; // Linear exposure shift (0.25-8.0 range)
  float exp_preserve_highlights = 0.0f; // Highlight preservation (0.0-1.0)

  // Gamma correction parameters
  float gamma_power = 0.f; // 2.222f;
  float gamma_slope = 0.f; // 4.5f;
  bool no_auto_scale = false;

  // Color correction parameters
  float chromatic_aberration_red = 1.0f;
  float chromatic_aberration_blue = 1.0f;

  // User adjustments
  int user_black = -1; // -1: auto, or custom black level
  int user_sat = -1;   // -1: auto, or custom saturation

  // File-based corrections
  std::string bad_pixels_path;

  // Acceleration settings
  bool use_gpu_acceleration = false; // Use GPU Metal acceleration

  // LibRaw Enhanced extensions
  bool preprocess = false; // Skip demosaic and return raw Bayer/X-Trans data

  // Defringe (chromatic aberration fringe removal)
  bool defringe = false;
  bool defringe_green = false;
  float defringe_radius           = 10.0f;
  float defringe_edge_threshold   = 0.1f;
  float defringe_chroma_threshold = 0.15f;
  float defringe_strength         = 10.0f;
  float defringe_green_strength   = 0.3f;  // Green-branch amount multiplier [0,1]

  // Post-demosaic lateral CA correction (LCA2: radial model fitted on the
  // log-gradient magnitude; see lateral_ca_estimator.h).  Default off;
  // explicit opt-in.  The shifts are estimated right after highlight
  // reconstruction (before any highlight tone mapping) and applied before
  // defringe so the chroma suppression step sees properly aligned R/G/B
  // channels.
  bool  lateral_ca_correction       = false;
  // Keep the highlight soft mask and return it with the image.
  bool  return_highlight_mask       = false;
  // Build the soft highlight mask independently of highlight_mode and hand it
  // to the lateral CA estimate (clipped pixels excluded by the mask instead of
  // the coarse saturation level).  Default off: the mask then reaches the
  // estimate only when highlight_mode > 2, as before.  The same mask is the one
  // returned by return_highlight_mask.
  bool  lateral_ca_highlight_mask   = false;

  // Axial CA cleanup via cross-channel guided filter (post-demosaic).
  // Default off; opt-in.  Runs AFTER lateral_ca_correction and BEFORE
  // defringe so the chroma cleanup sees structurally-aligned channels.
  bool  axial_ca_correction         = false;
  int   axial_ca_radius             = 6;
  float axial_ca_epsilon            = 1e-4f;
  float axial_ca_strength           = 0.3f;

  ProcessingParams() {
    // Initialize color matrix to identity
    for (int i = 0; i < 9; i++) {
      color_matrix[i] = (i % 4 == 0) ? 1.0f : 0.0f;
    }
  }
};

#define FILTERS_XTRANS 9

// Custom gamma as LibRaw's gamma_curve(): encode(x) = x * slope below x0 and
// (1 + a) * x^(1/power) - a above it, with x0 and a solved (as LibRaw does, by
// bisection) so that value and slope join continuously.  Without a solution
// (slope <= 0, or power and slope on the same side of 1) x0 = a = 0, which is
// a pure power curve.
struct GammaCurve {
  float x0 = 0.f;
  float a = 0.f;
};

inline GammaCurve solve_gamma_curve(float power, float slope) {
  GammaCurve curve;
  if (!(power > 0.f) || !(slope > 0.f)) {
    return curve;
  }
  const double g0 = 1.0 / power, ts = slope;
  if ((ts - 1.0) * (g0 - 1.0) > 0.0) {
    return curve;
  }
  double bnd[2] = {0.0, 0.0};
  bnd[ts >= 1.0] = 1.0;
  double g2 = 0.0;
  for (int i = 0; i < 48; i++) {
    g2 = (bnd[0] + bnd[1]) / 2;
    bnd[(std::pow(g2 / ts, -g0) - 1) / g0 - 1 / g2 > -1] = g2;
  }
  curve.x0 = static_cast<float>(g2 / ts);
  curve.a = static_cast<float>(g2 * (1 / g0 - 1));
  return curve;
}

// Demosaicing algorithm enumeration - see constants.h for rawpy/LibRaw
// compatible definitions

// Generic memory manager with malloc/free for any data type
class BufferManager {
private:
  std::unordered_map<void *, size_t>
      allocated_blocks_;     // {pointer, size_in_bytes}
  mutable std::mutex mutex_; // Thread safety

public:
  BufferManager() = default;
  ~BufferManager() { clear(); }

  // Allocate memory block of specified size in bytes
  void *allocate(size_t bytes) {
    void *ptr = std::malloc(bytes);
    if (!ptr) {
      throw std::bad_alloc();
    }

    std::lock_guard<std::mutex> lock(mutex_);
    allocated_blocks_[ptr] = bytes;
    return ptr;
  }

  // Deallocate specific memory block
  void deallocate(void *ptr) {
    if (!ptr)
      return;

    std::lock_guard<std::mutex> lock(mutex_);
    auto it = allocated_blocks_.find(ptr);
    if (it != allocated_blocks_.end()) {
      std::free(ptr);
      allocated_blocks_.erase(it);
    }
  }

  // Clear all allocated memory (called by destructor)
  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &pair : allocated_blocks_) {
      std::free(pair.first);
    }
    allocated_blocks_.clear();
  }

  // Debug information
  size_t get_allocated_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocated_blocks_.size();
  }

  size_t get_total_memory() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t total = 0;
    for (const auto &pair : allocated_blocks_) {
      total += pair.second;
    }
    return total;
  }
};

// ===== UNIFIED ACCELERATOR INTERFACE =====

class Accelerator {
public:
  Accelerator();
  ~Accelerator();

  // Initialization and device info
  bool initialize();
  bool is_available() const;
  std::string get_device_info() const;

  // GPU acceleration control
  void set_use_gpu_acceleration(bool enable);

  // Bayer demosaicing methods
  bool demosaic_bayer_linear(const ImageBufferFloat &raw_buffer,
                             ImageBufferFloat &rgb_buffer, uint32_t filters,
                             float maximum_value);

  bool demosaic_bayer_aahd(const ImageBufferFloat &raw_buffer,
                           ImageBufferFloat &rgb_buffer, uint32_t filters,
                           float maximum_value);

  bool demosaic_bayer_dcb(const ImageBufferFloat &raw_buffer,
                          ImageBufferFloat &rgb_buffer, uint32_t filters,
                          float maximum_value,
                          int iterations = 1,       // デフォルト値
                          bool dcb_enhance = true); // デフォルト値

  bool demosaic_bayer_amaze(const ImageBufferFloat &raw_buffer,
                            ImageBufferFloat &rgb_buffer, uint32_t filters,
                            const float (&cam_mul)[4], float maximum_value);

  // Unified demosaic compute method with CPU/GPU selection
  bool demosaic_compute(const ImageBufferFloat &raw_buffer,
                        ImageBufferFloat &rgb_buffer, int algorithm,
                        uint32_t filters, const char (&xtrans)[6][6],
                        const float (&color_matrix)[3][4],
                        const float (&cam_mul)[4], float maximum_value);

  // Recompute only the flagged tiles of an AMaZE / X-Trans 3-pass demosaic into
  // rgb_buffer, which already holds the result for the unflagged ones.  Returns
  // false when there is no tile path (Bayer without Metal); rgb_buffer is then
  // to be rewritten by the caller.
  bool demosaic_tiles(const ImageBufferFloat &raw_buffer,
                      ImageBufferFloat &rgb_buffer, uint32_t filters,
                      const char (&xtrans)[6][6],
                      const float (&color_matrix)[3][4],
                      const float (&cam_mul)[4], float maximum_value,
                      const uint8_t *only, int ny, int nx);

  // X-Trans demosaicing methods
  bool demosaic_xtrans_3pass(const ImageBufferFloat &raw_buffer,
                             ImageBufferFloat &rgb_buffer,
                             const char (&xtrans)[6][6],
                             const float (&color_matrix)[3][4],
                             float maximum_value);

  bool demosaic_xtrans_1pass(const ImageBufferFloat &raw_buffer,
                             ImageBufferFloat &rgb_buffer,
                             const char (&xtrans)[6][6],
                             const float (&color_matrix)[3][4],
                             float maximum_value);

  // White balance methods
  bool apply_white_balance(const ImageBuffer &raw_buffer,
                           ImageBufferFloat &rgb_buffer,
                           const float wb_multipliers[4], uint32_t filters,
                           const char xtrans[6][6]);

  // Camera matrix-based color space conversion
  bool convert_color_space(const ImageBufferFloat &rgb_input,
                           ImageBufferFloat &rgb_output,
                           const float transform[3][4]);

  // Gamma correction method
  bool gamma_correct(const ImageBufferFloat &rgb_input,
                     ImageBufferFloat &rgb_output,
                     float gamma_power = 0.f,     // 2.2f,
                     float gamma_slope = 0.f,     // 4.5f,
                     int output_color_space = 1); // 1=sRGB, 2=Adobe RGB, etc.

  // Tone Mapping method
  bool tone_mapping(const ImageBufferFloat &rgb_input,
                    ImageBufferFloat &rgb_output, float after_scale);

  // Detail-preserving tone map (GPU path only).  Returns true on
  // success; returns false when GPU is unavailable so the caller can
  // run its own CPU implementation.  The CPU implementation stays in
  // LibRawWrapper for now.
  bool apply_detail_preserving_tonemap_gpu(const ImageBufferFloat &rgb_input,
                                           ImageBufferFloat &rgb_output);

  // Enhance Micro Contrast
  //
  // When `mask` is non-null it must point to a width*height float plane with
  // values in [0,1] representing the highlight confidence per pixel.  In that
  // mode the kernel uses mix(input, enhanced, mask[i]) and ignores `threshold`.
  // When `mask` is null the legacy threshold-based hard gate is used.
  bool enhance_micro_contrast(const ImageBufferFloat &rgb_input,
                              ImageBufferFloat &rgb_output, float threshold,
                              float strength, float target_contrast = 0.06,
                              const float *mask = nullptr);

  // Defringe: edge-gated Gaussian opponent-chroma suppression (HDR-safe)
  bool defringe(const ImageBufferFloat &rgb_input,
                ImageBufferFloat &rgb_output,
                float radius               = 10.0f,
                float edge_threshold       = 0.1f,
                float chroma_threshold     = 0.15f,
                float strength             = 10.0f,
                bool  defringe_green       = false,
                float green_strength_scale = 0.3f,
                // Fixed normalisation references (<= 0: derive from the image).
                float reference_level      = 0.f,
                float edge_reference       = 0.f);

  // Lateral CA: apply a shift field produced by lca2_estimate (CPU only).
  bool ca_apply_lateral(const ImageBufferFloat &rgb_input,
                        ImageBufferFloat &rgb_output,
                        const LateralCaField &field);

  // Axial CA cleanup via cross-channel guided filter.
  bool ca_axial_cleanup(const ImageBufferFloat &rgb_input,
                        ImageBufferFloat &rgb_output,
                        int   radius   = 6,
                        float epsilon  = 1e-4f,
                        float strength = 0.3f,
                        float reference_level = 0.f);

  // GPU/CPU selection logic（use_gpu_acceleration が立っていて Metal が使えるとき true。V10L の Metal 版も見る）
  bool should_use_gpu() const;

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};

} // namespace libraw_enhanced
