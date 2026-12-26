//
// lateral_ca_estimator.h
// LibRaw Enhanced - lateral chromatic aberration estimator (LCA2)
//
// Design: docs/chroma-correction-v2-design.md in ShadeWave.  The Python
// reference is effect_backends/lateral_ca_reference.py; this file keeps the
// constant names and the semantics of that reference.
//
// Method:
//   1. Per 128 px cell, measure how far R and B are shifted from G on the
//      log-gradient magnitude of each channel (so the colour of the subject
//      and the sign of the edge do not matter): phase correlation, then
//      Lucas-Kanade.
//   2. Fit, per channel, d = (a1 + a3 rn^2)(p - c0)/hd + (tx, ty) with a Huber
//      IRLS on the 2D shift vector, plus a coarse local residual grid (clamped
//      to +-LOCAL_LIMIT px).
//   3. On a poor fit with broad evidence (see Lca2::FALLBACK_*), the radial +
//      translation part alone is applied.  On any other poor fit, or when the
//      correction would gain too little, the field is zero (no correction).
//
// Output is a LateralCaField sampled from the model at the field nodes, so
// ca_apply_lateral is unchanged.
//
// Speed / determinism: cells are independent and processed in parallel
// (OpenMP); every reduction is either inside one cell, integer, or done
// sequentially in cell order, so the output is bit-identical between runs
// regardless of the thread count.
//

#pragma once

#include "accelerator.h"

namespace libraw_enhanced {

// All tunable constants in one place (names follow the Python reference).
struct Lca2 {
  // Measurement per cell
  static constexpr int    CELL_SIZE = 128;        // cell edge (px); power of two
  static constexpr double MIN_VALID_FRACTION = 0.5;
  static constexpr double TEXTURE_MIN = 0.05;     // 90th percentile of the G log-gradient
  static constexpr double GRAD_BLUR_SIGMA = 0.8;
  static constexpr double LOG_EPS_RATIO = 0.02;   // log offset = median(G) * ratio
  static constexpr double LOG_EPS_MIN = 1e-5;
  static constexpr double PHASE_MAX_SHIFT = 8.0;  // px
  static constexpr int    LK_ITERATIONS = 6;
  static constexpr double LK_STEP_STOP = 0.002;   // px
  static constexpr double LK_MIN_EIGEN_RATIO = 1e-6;
  static constexpr int    INVALID_DILATE = 3;     // px grown around clipped pixels
  // Cells whose weight (phase response x texture) is below this fraction of
  // the median usable weight are dropped: their measurement is mostly noise
  // and would pull weakly supported local-grid nodes.
  static constexpr double MIN_WEIGHT_RATIO = 0.05;

  // Model fit
  static constexpr int    MIN_CELLS = 24;
  static constexpr double MAX_ROBUST_RESIDUAL = 0.5;   // px
  static constexpr double MIN_USEFUL_REDUCTION = 0.05; // px
  static constexpr double OUTER_RN_MIN = 0.5;
  static constexpr double MAX_EDGE_SHIFT = 4.0;        // px
  static constexpr double HUBER_K = 1.5;
  static constexpr double SCALE_FLOOR = 0.03;          // px
  static constexpr int    IRLS_ITERATIONS = 12;

  // Fallback when only the fit residual is above MAX_ROBUST_RESIDUAL: apply
  // the radial + translation model alone (no local grid), channel by channel,
  // if the evidence is broad: many cells, spread over the radius, and a
  // residual that is not far above the normal limit.
  static constexpr double FALLBACK_MAX_RESIDUAL = 0.65;          // px
  static constexpr int    FALLBACK_MIN_CELLS = 10 * MIN_CELLS;   // per channel
  static constexpr double FALLBACK_INNER_RN = 0.35;              // >= MIN_CELLS cells inside this radius
  static constexpr double FALLBACK_OUTER_RN = 0.7;               // >= MIN_CELLS cells outside this radius

  // Local residual grid (long side x short side)
  static constexpr int    LOCAL_GRID_LONG = 12;
  static constexpr int    LOCAL_GRID_SHORT = 8;
  static constexpr double LOCAL_LIMIT = 0.5;           // px
  static constexpr double LOCAL_SIGMA_NODES = 1.0;
  static constexpr double LOCAL_SHRINK = 2.0;
  static constexpr double LOCAL_MIN_SUPPORT = 1.0;
  static constexpr int    LOCAL_IRLS_ITERATIONS = 3;

  // Field handed to ca_apply_lateral.  The field grid is FIELD_OVERSAMPLE
  // times finer than the local grid in each direction.  FIELD_OVERSAMPLE must
  // be odd: then every local-grid node falls exactly on a field node, so the
  // bilinear interpolation in ca_apply_lateral reproduces the piecewise
  // bilinear local grid exactly and only approximates the smooth cubic model
  // (error far below 0.01 px at this density).
  static constexpr int    FIELD_OVERSAMPLE = 33;
  static constexpr double FIELD_CLAMP = MAX_EDGE_SHIFT + 2.0;  // never reached by a valid model
};

// Pixels the estimate must not use.
struct Lca2Source {
  const float (*rgb)[3] = nullptr;   // camera RGB, width*height, before any tone mapping
  size_t width = 0, height = 0;
  // Soft highlight mask (width*height).  When given, pixels with mask > 0.5
  // are invalid (grown by INVALID_DILATE px).  Same semantics as the Python
  // reference's make_valid_mask().
  const float *highlight_mask = nullptr;
  // Used only when highlight_mask is null: pixels where any channel is at or
  // above clip_level are invalid (grown likewise).  <= 0 disables.
  float clip_level = 0.f;
};

// Estimates the lateral CA shift field.  Always fills `field` (a zero field
// with info.status "failed"/"skipped" when no correction is warranted).
// Returns false only on invalid input.
bool lca2_estimate(const Lca2Source &src, LateralCaField &field);

} // namespace libraw_enhanced
