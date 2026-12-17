// V10L 段 A のテスト・デバッグ用 pybind11 バインディング（libraw_enhanced._core.v10l_*）。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <stdexcept>

#include "highlight_v10l.h"

namespace py = pybind11;
using namespace libraw_enhanced::v10l;

namespace {
using U8 = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using F32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
using F64 = py::array_t<double, py::array::c_style | py::array::forcecast>;

void check2d(const py::buffer_info& b, const char* name) {
  if (b.ndim != 2) throw std::invalid_argument(std::string(name) + " must be 2-D");
}
void check_same(const py::buffer_info& a, const py::buffer_info& b, const char* name) {
  if (a.shape[0] != b.shape[0] || a.shape[1] != b.shape[1]) throw std::invalid_argument(std::string(name) + " shape mismatch");
}
SatLevels levels_from(const F64& s) {
  if (s.size() != 3) throw std::invalid_argument("s must have 3 elements");
  SatLevels lv;
  for (int k = 0; k < 3; k++)
    if (std::isfinite(s.at(k))) { lv.s[k] = float(s.at(k)); lv.has[k] = true; }
  return lv;
}
}  // namespace

void bind_v10l(py::module_& m) {
  m.def("v10l_build_label", [](unsigned filters, py::object xtrans, int H, int W, int row0, int col0) {
    py::array_t<uint8_t> out({H, W});
    if (xtrans.is_none()) {
      build_label_bayer(filters, H, W, row0, col0, out.mutable_data());
    } else {
      auto xt = py::array_t<int8_t, py::array::c_style | py::array::forcecast>::ensure(xtrans);
      if (!xt || xt.ndim() != 2 || xt.shape(0) != 6 || xt.shape(1) != 6) throw std::invalid_argument("xtrans must be 6x6");
      char t[6][6];
      for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) t[r][c] = char(xt.data()[r * 6 + c]);
      build_label_xtrans(t, H, W, row0, col0, out.mutable_data());
    }
    return out;
  }, py::arg("filters"), py::arg("xtrans"), py::arg("H"), py::arg("W"), py::arg("row0") = 0, py::arg("col0") = 0);

  m.def("v10l_plateau_visible", [](py::array raw, U8 label, double black, double white) {
    auto lb = label.request(); check2d(lb, "label");
    py::array_t<uint8_t> clipped({lb.shape[0], lb.shape[1]});
    PlateauDiag diag; int H = int(lb.shape[0]), W = int(lb.shape[1]);
    if (raw.ndim() != 2 || raw.shape(0) != H || raw.shape(1) != W) throw std::invalid_argument("raw shape mismatch");
    if (raw.dtype().is(py::dtype::of<uint16_t>())) {
      auto r = py::array_t<uint16_t, py::array::c_style>::ensure(raw);
      plateau_visible<uint16_t>(r.data(), label.data(), H, W, black, white, clipped.mutable_data(), &diag);
    } else {
      auto r = py::array_t<int32_t, py::array::c_style | py::array::forcecast>::ensure(raw);
      plateau_visible<int32_t>(r.data(), label.data(), H, W, black, white, clipped.mutable_data(), &diag);
    }
    py::dict peaks;
    for (int c = 0; c < 3; c++) peaks[py::int_(c)] = py::cast(diag.peaks[c]);
    return py::make_tuple(clipped, peaks);
  }, py::arg("raw"), py::arg("label"), py::arg("black"), py::arg("white"));

  // 戻り値：float64[3]（値は f32 の s_k、無いチャンネルは NaN）
  m.def("v10l_sat_levels", [](F32 mm, U8 label, U8 clipped) {
    if (mm.size() != label.size() || mm.size() != clipped.size()) throw std::invalid_argument("size mismatch");
    SatLevels lv = sat_levels(mm.data(), label.data(), clipped.data(), size_t(mm.size()));
    py::array_t<double> s(3);
    for (int k = 0; k < 3; k++) s.mutable_at(k) = lv.has[k] ? double(lv.s[k]) : std::nan("");
    return s;
  }, py::arg("m"), py::arg("label"), py::arg("clipped"));

  m.def("v10l_site_sat", [](F32 mm, U8 label, F64 s) {
    auto b = mm.request(); check2d(b, "m"); auto lb = label.request(); check_same(b, lb, "label");
    py::array_t<uint8_t> sat0({b.shape[0], b.shape[1]});
    SiteSatResult r = site_sat(mm.data(), label.data(), int(b.shape[0]), int(b.shape[1]), levels_from(s), sat0.mutable_data());
    py::array_t<double> tau(3);
    for (int k = 0; k < 3; k++) tau.mutable_at(k) = r.has_tau[k] ? r.tau[k] : std::nan("");
    return py::make_tuple(sat0, tau);
  }, py::arg("m"), py::arg("label"), py::arg("s"));

  m.def("v10l_near_clip", [](F32 mm, U8 label, F64 s, U8 sat0, F64 tau, double k) {
    auto b = mm.request(); check2d(b, "m"); check_same(b, label.request(), "label"); check_same(b, sat0.request(), "sat0");
    if (tau.size() != 3) throw std::invalid_argument("tau must have 3 elements");
    SiteSatResult ss;
    for (int c = 0; c < 3; c++) if (std::isfinite(tau.at(c))) { ss.tau[c] = tau.at(c); ss.has_tau[c] = true; }
    py::array_t<uint8_t> sat({b.shape[0], b.shape[1]});
    NearClipInfo info[3];
    near_clip(mm.data(), label.data(), int(b.shape[0]), int(b.shape[1]), levels_from(s), sat0.data(), ss, k, sat.mutable_data(), info);
    py::list out;
    for (int c = 0; c < 3; c++) {
      if (!info[c].present) { out.append(py::none()); continue; }
      py::dict d; d["lam"] = info[c].lam; d["band"] = info[c].band; d["n"] = info[c].n; out.append(d);
    }
    return py::make_tuple(sat, out);
  }, py::arg("m"), py::arg("label"), py::arg("s"), py::arg("sat0"), py::arg("tau"), py::arg("k") = 3.0);
}
