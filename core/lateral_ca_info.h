//
// lateral_ca_info.h
// LibRaw Enhanced - diagnostics of the lateral CA (LCA2) estimate
//
// Plain data only, so that both accelerator.h and libraw_wrapper.h can carry
// it without pulling in each other.
//

#pragma once

#include <array>
#include <limits>
#include <string>
#include <vector>

namespace libraw_enhanced {

struct LateralCaInfo {
  static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

  // "ok"      : the model is applied.  A non-empty reason then means the
  //             fallback: poor fit, radial + translation only.
  // "skipped" : the correction would gain less than MIN_USEFUL_REDUCTION, so
  //             the shift field is zero.
  // "failed"  : too few cells / bad fit, so the shift field is zero.
  // ""        : lateral CA did not run.
  std::string status;
  std::string reason;

  int n_cells = 0;                       // usable cells (smaller of R and B)
  std::array<double, 2> coef_r{0, 0};    // (a1, a3) px; s(r) = a1 r + a3 r^3
  std::array<double, 2> coef_b{0, 0};
  std::array<double, 2> shift_r{0, 0};   // uniform translation (tx, ty) px
  std::array<double, 2> shift_b{0, 0};
  std::array<double, 2> edge_shift{0, 0};          // radial shift at r = 1 (R, B)
  double robust_residual = kNaN;         // px, per component (larger of R, B)
  double tangential_residual = kNaN;     // px (larger of R, B)
  double edge_max = 0;                   // largest model shift at the edge points
  std::array<double, 2> scale{kNaN, kNaN};         // robust scale (R, B)
  std::array<double, 2> before{kNaN, kNaN};        // outer-cell median misalignment (R, B)
  std::array<double, 2> after{kNaN, kNaN};
  std::array<double, 2> reduction{0, 0};

  // Local residual grid, (grid_h, grid_w, 2) row-major.
  int grid_h = 0, grid_w = 0;
  std::vector<float> grid_r, grid_b;

  // Per-cell measurements that fed the fit (weight 0 = unusable).
  std::vector<float> cell_x, cell_y;
  std::vector<float> cell_dx_r, cell_dy_r, cell_w_r;
  std::vector<float> cell_dx_b, cell_dy_b, cell_w_b;
};

} // namespace libraw_enhanced
