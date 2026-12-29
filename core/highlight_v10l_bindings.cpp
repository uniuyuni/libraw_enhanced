// V10L 段 A のテスト・デバッグ用 pybind11 バインディング（libraw_enhanced._core.v10l_*）。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <stdexcept>

#include "highlight_v10l.h"
#include "highlight_v10l_metal.h"
#include "highlight_v10l_ops.h"
#include "highlight_v10l_pipeline.h"
#include "highlight_v10l_stage1.h"
#include "sun_glow.h"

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
// {色: {peaks, a_added: (値, 数) か None, hump: {value, z, S, L, U, T, adopted} か None, near_white_adjacent}}
py::dict plateau_diag_dict(const PlateauDiag& d) {
  py::dict out;
  for (int c = 0; c < 3; c++) {
    py::dict e;
    e["peaks"] = py::cast(d.peaks[c]);
    e["a_added"] = d.a_count[c] ? py::object(py::make_tuple(d.a_value[c], d.a_count[c])) : py::object(py::none());
    const PlateauDiag::Hump& h = d.hump[c];
    py::object hump = py::none();
    if (h.fired) {
      py::dict o;
      o["value"] = h.value; o["z"] = h.z; o["S"] = h.S; o["L"] = h.L; o["U"] = h.U; o["adopted"] = h.adopted;
      o["T"] = h.adopted ? py::object(py::int_(h.T)) : py::object(py::none());
      hump = o;
    }
    e["hump"] = hump;
    e["near_white_adjacent"] = d.near_white_adjacent[c];
    out[py::int_(c)] = e;
  }
  return out;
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

  // 戻り値：(clipped, 色ごとの山)。with_diag=True なら 3 番目に判定の記録（v10l_last_plateau_diag と同じ形）
  m.def("v10l_plateau_visible", [](py::array raw, U8 label, double black, double white, bool with_diag) -> py::tuple {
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
    if (with_diag) return py::make_tuple(clipped, peaks, plateau_diag_dict(diag));
    return py::make_tuple(clipped, peaks);
  }, py::arg("raw"), py::arg("label"), py::arg("black"), py::arg("white"), py::arg("with_diag") = false);

  // 戻り値：float64[3]（値は f32 の s_k、無いチャンネルは NaN）
  m.def("v10l_sat_levels", [](F32 mm, U8 label, U8 clipped) {
    if (mm.size() != label.size() || mm.size() != clipped.size()) throw std::invalid_argument("size mismatch");
    SatLevels lv = sat_levels(mm.data(), label.data(), clipped.data(), size_t(mm.size()));
    py::array_t<double> s(3);
    for (int k = 0; k < 3; k++) s.mutable_at(k) = lv.has[k] ? double(lv.s[k]) : std::nan("");
    return s;
  }, py::arg("m"), py::arg("label"), py::arg("clipped"));

  // 戻り値：int64[3]。raw は uint16 [H,W]、black・white は plateau と同じもの。
  m.def("v10l_missed_plateau_counts", [](py::array_t<uint16_t, py::array::c_style | py::array::forcecast> raw, U8 label, U8 clipped,
                                         double black, double white, F64 s) {
    auto rb = raw.request(); check2d(rb, "raw"); check_same(rb, label.request(), "label"); check_same(rb, clipped.request(), "clipped");
    int64_t c[3];
    missed_plateau_counts(raw.data(), label.data(), clipped.data(), int(rb.shape[0]), int(rb.shape[1]), black, white, levels_from(s), c);
    py::array_t<int64_t> out(3);
    for (int k = 0; k < 3; k++) out.mutable_at(k) = c[k];
    return out;
  }, py::arg("raw"), py::arg("label"), py::arg("clipped"), py::arg("black"), py::arg("white"), py::arg("s"));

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

  // ---- 段 B1：cv2 同等の基本演算（単体テスト用）----
  m.def("v10l_op_kernel", [](int n, double sigma) { return py::cast(gaussian_kernel_f32(n, sigma)); });
  m.def("v10l_op_sep_e", [](F32 a) { auto b = a.request(); check2d(b, "a"); py::array_t<float> o({b.shape[0], b.shape[1]});
    sep_e(a.data(), int(b.shape[0]), int(b.shape[1]), o.mutable_data()); return o; });
  m.def("v10l_op_blur", [](F32 a) { auto b = a.request(); check2d(b, "a"); py::array_t<float> o({b.shape[0], b.shape[1]});
    blur_s2(a.data(), int(b.shape[0]), int(b.shape[1]), o.mutable_data()); return o; });
  m.def("v10l_op_resize_area", [](F32 a, int dh, int dw) { auto b = a.request(); check2d(b, "a"); py::array_t<float> o({dh, dw});
    resize_area(a.data(), int(b.shape[0]), int(b.shape[1]), o.mutable_data(), dh, dw); return o; });
  m.def("v10l_op_resize_linear", [](F32 a, int dh, int dw) { auto b = a.request(); check2d(b, "a"); py::array_t<float> o({dh, dw});
    resize_linear(a.data(), int(b.shape[0]), int(b.shape[1]), o.mutable_data(), dh, dw); return o; });
  m.def("v10l_op_histogram", [](F32 x, F64 w, int nbins) {
    std::vector<double> hh; std::vector<float> ed;
    np_histogram_f32(x.data(), w.data(), int64_t(x.size()), nbins, hh, ed);
    return py::make_tuple(py::cast(hh), py::cast(ed)); });
  // pyramid（5.6）の Q を idx の位置で読む。planes＝[a, ch...]（各 [H,W]）。戻り：(q[np,n] f64, Metal で作ったか)
  // テスト・計測用：psync_sync_batch（use_metal で Metal を試す）。jobs＝[(a_vals, w_vals か None, w_bytes か None)]。戻り＝([res...], Metal で作ったか)
  m.def("v10l_psync_sync", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> label, bool bycol,
                              py::array_t<int64_t, py::array::c_style | py::array::forcecast> idx2, py::array_t<int64_t, py::array::c_style | py::array::forcecast> sites,
                              py::object need, std::vector<py::tuple> jobs, bool use_metal, int ds, bool sparse) {
    auto lb = label.request(); check2d(lb, "label");
    const int H = int(lb.shape[0]), W = int(lb.shape[1]);
    std::vector<int64_t> i2(idx2.data(), idx2.data() + idx2.size()), st(sites.data(), sites.data() + sites.size());
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> nd;
    const uint8_t* np_ = nullptr;
    if (!need.is_none()) { nd = need.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>(); np_ = nd.data(); }
    std::vector<py::array_t<float, py::array::c_style | py::array::forcecast>> av(jobs.size()), wv(jobs.size());
    std::vector<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>> wb(jobs.size());
    std::vector<PsyncSyncJob> js; std::vector<py::array_t<float>> outs;
    for (size_t k = 0; k < jobs.size(); k++) {
      av[k] = jobs[k][0].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
      const float* wvp = nullptr; const uint8_t* wbp = nullptr;
      if (!jobs[k][1].is_none()) { wv[k] = jobs[k][1].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>(); wvp = wv[k].data(); }
      else { wb[k] = jobs[k][2].cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>(); wbp = wb[k].data(); }
      outs.emplace_back(py::array_t<float>(py::ssize_t(st.size())));
      js.push_back({av[k].data(), wvp, wbp, outs.back().mutable_data()});
    }
    bool used;
    { py::gil_scoped_release rel; used = psync_sync_batch(label.data(), H, W, bycol, i2, st, np_, js, nullptr, use_metal, ds, sparse); }
#ifdef __APPLE__
    metal_release_buffers();   // テスト用なので残さない
#endif
    py::list o; for (auto& a : outs) o.append(a);
    return py::make_tuple(o, used); }, py::arg("label"), py::arg("bycol"), py::arg("idx2"), py::arg("sites"), py::arg("need"), py::arg("jobs"), py::arg("use_metal"), py::arg("ds") = 1, py::arg("sparse") = false);
#ifdef __APPLE__
  m.def("v10l_metal_psync_stats", [](bool reset) { double g, w; int c; psync_metal_stats(g, w, c, reset); return py::make_tuple(g, w, c); }, py::arg("reset") = true);
#else
  m.def("v10l_metal_psync_stats", [](bool) { return py::make_tuple(0.0, 0.0, 0); }, py::arg("reset") = true);
#endif
#ifdef __APPLE__
  m.def("v10l_metal_front_bad", [](bool reset) { size_t b[4]; front_metal_bad(b, reset); return py::make_tuple(b[0], b[1], b[2], b[3]); }, py::arg("reset") = true);
  m.def("v10l_metal_selfcheck", []() { std::string why; size_t nb = 0; const bool ok = front_metal_selfcheck(why, &nb); return py::make_tuple(ok, why, nb); });
  m.def("v10l_metal_front_stats", [](bool reset) { double g[5], w[5]; int c[5]; size_t listed; front_metal_stats(g, w, c, &listed, reset);
    return py::make_tuple(py::make_tuple(g[0], g[1], g[2], g[3], g[4]), py::make_tuple(w[0], w[1], w[2], w[3], w[4]), py::make_tuple(c[0], c[1], c[2], c[3], c[4]), listed); }, py::arg("reset") = true);
#else
  m.def("v10l_metal_front_bad", [](bool) { return py::make_tuple(0, 0, 0, 0); }, py::arg("reset") = true);
  m.def("v10l_metal_selfcheck", []() { return py::make_tuple(false, std::string("Metal is not available"), 0); });
  m.def("v10l_metal_front_stats", [](bool) { return py::make_tuple(py::make_tuple(0.0, 0.0, 0.0, 0.0, 0.0), py::make_tuple(0.0, 0.0, 0.0, 0.0, 0.0), py::make_tuple(0, 0, 0, 0, 0), 0); }, py::arg("reset") = true);
#endif
  m.def("v10l_pyramid", [](std::vector<F32> planes, py::array_t<int64_t, py::array::c_style | py::array::forcecast> idx, bool use_metal) {
    if (planes.size() < 2) throw std::invalid_argument("need a and at least one channel");
    auto b0 = planes[0].request(); check2d(b0, "a");
    std::vector<const float*> in;
    for (auto& p : planes) { check_same(b0, p.request(), "plane"); in.push_back(p.data()); }
    std::vector<int64_t> vi(idx.data(), idx.data() + idx.size());
    std::vector<std::vector<double>> q; bool used = false;
    {
      py::gil_scoped_release nogil;
      q = pyramid_q(in, int(b0.shape[0]), int(b0.shape[1]), vi, use_metal, &used);
    }
    py::array_t<double> o({py::ssize_t(q.size()), py::ssize_t(vi.size())});
    for (size_t i = 0; i < q.size(); i++) std::copy(q[i].begin(), q[i].end(), o.mutable_data() + i * vi.size());
    return py::make_tuple(o, used);
  }, py::arg("planes"), py::arg("idx"), py::arg("use_metal") = false);
  m.def("v10l_op_np_sum", [](F64 a) { return np_sum(a.data(), int64_t(a.size())); });

  // ---- 段 B1：段 1 と post（中間値も返す）----
  m.def("v10l_stage1", [](F32 mm, U8 label, F64 s, U8 sat, F32 bn, bool use_metal) {
    auto b = mm.request(); check2d(b, "m"); check_same(b, label.request(), "label"); check_same(b, sat.request(), "sat");
    const int H = int(b.shape[0]), W = int(b.shape[1]);
    if (bn.ndim() != 3 || bn.shape(0) != H || bn.shape(1) != W || bn.shape(2) != 3) throw std::invalid_argument("bn must be [H,W,3]");
    Stage1Result r;
    {
      py::gil_scoped_release nogil;
      r = stage1(mm.data(), label.data(), H, W, levels_from(s), sat.data(), bn.data(), true, use_metal);
    }
    py::dict d;
    d["no_sat"] = r.no_sat;
    if (r.no_sat) { d["xp"] = mm; return d; }
    const py::ssize_t n = py::ssize_t(r.idx.size()), n2 = py::ssize_t(r.idx2.size());
    auto cp = [](auto& v, std::vector<py::ssize_t> shape) {
      using T = typename std::decay_t<decltype(v)>::value_type;
      py::array_t<T> a(shape); std::copy(v.begin(), v.end(), a.mutable_data()); return a; };
    d["idx"] = cp(r.idx, {n}); d["idx2"] = cp(r.idx2, {n2}); d["phi"] = cp(r.phi, {n, 3}); d["l"] = cp(r.l, {n2, 3});
    d["delta"] = cp(r.delta, {n}); d["x"] = cp(r.x, {H, W}); d["xp"] = cp(r.xp, {H, W});
    // 共有の面（Metal 版との比較用）：idx2 の順の [3,n2]
    for (const char* nm : {"ssat", "slab", "pf"}) {
      const auto* src = nm[1] == 's' ? r.shared.ssat2 : (nm[1] == 'l' ? r.shared.slab2 : r.shared.pf2);
      py::array_t<float> a({py::ssize_t(3), n2});
      for (int k = 0; k < 3; k++) std::copy(src[k].begin(), src[k].end(), a.mutable_data() + py::ssize_t(k) * n2);
      d[nm] = a;
    }
    py::dict t; for (auto& kv : r.timings) t[py::str(kv.first)] = kv.second;
    d["timings"] = t;
    return d;
  }, py::arg("m"), py::arg("label"), py::arg("s"), py::arg("sat"), py::arg("bn"), py::arg("use_metal") = false);

  // テスト用：共有の面を全面で [3,H,W]（stage1 の idx2 の順の値と比べる）
  m.def("v10l_shared_planes", [](F32 mm, U8 label, F64 s, U8 sat) {
    auto b = mm.request(); check2d(b, "m"); check_same(b, label.request(), "label"); check_same(b, sat.request(), "sat");
    const int H = int(b.shape[0]), W = int(b.shape[1]);
    FullPlanes f;
    {
      py::gil_scoped_release nogil;
      f = make_shared_planes(mm.data(), label.data(), H, W, levels_from(s), sat.data());
    }
    py::dict d;
    for (const char* nm : {"ssat", "slab", "pf"}) {
      const auto* src = nm[1] == 's' ? f.Ssat : (nm[1] == 'l' ? f.Slab : f.Pf);
      py::array_t<float> a({py::ssize_t(3), py::ssize_t(H), py::ssize_t(W)});
      for (int k = 0; k < 3; k++) std::copy(src[k].begin(), src[k].end(), a.mutable_data() + size_t(k) * H * W);
      d[nm] = a;
    }
    return d;
  }, py::arg("m"), py::arg("label"), py::arg("s"), py::arg("sat"));

  m.def("v10l_post", [](F32 v6s, F32 mm, U8 label, F64 s, U8 sat, py::array_t<int64_t, py::array::c_style | py::array::forcecast> idx,
                        py::array_t<int64_t, py::array::c_style | py::array::forcecast> idx2, F32 l, F32 delta, bool own_floor, bool lattice_fix, bool case_a, float luma_match, py::object pd_bn_obj, bool use_metal) {
    auto b = mm.request(); check2d(b, "m"); check_same(b, label.request(), "label"); check_same(b, sat.request(), "sat");
    const int H = int(b.shape[0]), W = int(b.shape[1]);
    if (v6s.ndim() != 3 || v6s.shape(0) != H || v6s.shape(1) != W || v6s.shape(2) != 3) throw std::invalid_argument("V6s must be [H,W,3]");
    std::vector<int64_t> vi(idx.data(), idx.data() + idx.size()), vi2(idx2.data(), idx2.data() + idx2.size());
    std::vector<float> vl(l.data(), l.data() + l.size()), vd(delta.data(), delta.data() + delta.size());
    if (vl.size() != vi2.size() * 3 || vd.size() != vi.size()) throw std::invalid_argument("l/delta size mismatch");
    F32 pd_bn;
    if (!pd_bn_obj.is_none()) {
      pd_bn = pd_bn_obj.cast<F32>();
      if (pd_bn.ndim() != 3 || pd_bn.shape(0) != H || pd_bn.shape(1) != W || pd_bn.shape(2) != 3) throw std::invalid_argument("bn must be [H,W,3]");
    }
    PostResult r;
    {
      py::gil_scoped_release nogil;
      MetalScope metal_scope(use_metal);   // post の sepE（Metal 版）を試すため
      r = post(v6s.data(), mm.data(), label.data(), H, W, levels_from(s), sat.data(), vi, vi2, vl, vd, own_floor, lattice_fix, case_a, luma_match,
               pd_bn_obj.is_none() ? nullptr : pd_bn.data());
    }
    py::array_t<float> P({H, W, 3}), V1({H, W, 3});
    std::copy(r.P.begin(), r.P.end(), P.mutable_data()); std::copy(r.V1.begin(), r.V1.end(), V1.mutable_data());
    py::dict t; for (auto& kv : r.timings) t[py::str(kv.first)] = kv.second;
    return py::make_tuple(P, V1, t);
  }, py::arg("V6s"), py::arg("m"), py::arg("label"), py::arg("s"), py::arg("sat"), py::arg("idx"), py::arg("idx2"), py::arg("l"), py::arg("delta"), py::arg("own_floor") = true, py::arg("lattice_fix") = true, py::arg("case_a") = true, py::arg("luma_match") = LUMA_MATCH, py::arg("bn") = py::none(), py::arg("use_metal") = false);

  // 5.13d PD の埋め（案 G の持ち上げ＋同期除去）。x＝v10l_stage1 の "x"（N1L の前）。戻り (xd, moved, timings)
  m.def("v10l_pd_fill", [](F32 mm, U8 label, F64 s, U8 sat, F32 bn, py::array_t<int64_t, py::array::c_style | py::array::forcecast> idx2, F32 l, F32 x, bool use_metal) {
    auto b = mm.request(); check2d(b, "m"); check_same(b, label.request(), "label"); check_same(b, sat.request(), "sat"); check_same(b, x.request(), "x");
    const int H = int(b.shape[0]), W = int(b.shape[1]);
    if (bn.ndim() != 3 || bn.shape(0) != H || bn.shape(1) != W || bn.shape(2) != 3) throw std::invalid_argument("bn must be [H,W,3]");
    std::vector<int64_t> vi2(idx2.data(), idx2.data() + idx2.size());
    std::vector<float> vl(l.data(), l.data() + l.size()), vx(x.data(), x.data() + x.size());
    if (vl.size() != vi2.size() * 3) throw std::invalid_argument("l size mismatch");
    PdFillResult r;
    {
      py::gil_scoped_release nogil;
      MetalScope metal_scope(use_metal);   // N1L の sepE・psync を Metal で（CPU 版とビット一致）
      r = pd_fill(mm.data(), label.data(), H, W, levels_from(s), sat.data(), bn.data(), vi2, vl, vx);
    }
    py::array_t<float> xd({H, W}); py::array_t<uint8_t> mv({H, W});
    std::copy(r.xd.begin(), r.xd.end(), xd.mutable_data()); std::copy(r.moved.begin(), r.moved.end(), mv.mutable_data());
    py::dict t; for (auto& kv : r.timings) t[py::str(kv.first)] = kv.second;
    return py::make_tuple(xd, mv, t);
  }, py::arg("m"), py::arg("label"), py::arg("s"), py::arg("sat"), py::arg("bn"), py::arg("idx2"), py::arg("l"), py::arg("x"), py::arg("use_metal") = false);

  // ref.psync と ref.phase_period の単体テスト用
  m.def("v10l_psync", [](F32 h, F32 w0, U8 label, int P, bool bycol, py::object need) {
    auto b = h.request(); check2d(b, "h"); check_same(b, w0.request(), "w0"); check_same(b, label.request(), "label");
    if (P < 1) throw std::invalid_argument("P must be >= 1");
    U8 nd; const uint8_t* np_ = nullptr;   // need：out を読む画素（None なら全部）
    if (!need.is_none()) { nd = need.cast<U8>(); check_same(b, nd.request(), "need"); np_ = nd.data(); }
    py::array_t<float> o({b.shape[0], b.shape[1]});
    { py::gil_scoped_release nogil; psync(h.data(), w0.data(), label.data(), int(b.shape[0]), int(b.shape[1]), P, bycol, o.mutable_data(), np_); }
    return o; }, py::arg("h"), py::arg("w0"), py::arg("label"), py::arg("P"), py::arg("bycol") = false, py::arg("need") = py::none());
  m.def("v10l_phase_period", [](U8 label) { auto b = label.request(); check2d(b, "label"); return phase_period(label.data(), int(b.shape[0]), int(b.shape[1])); });
  m.def("v10l_op_gauss", [](F32 a, double sigma) { auto b = a.request(); check2d(b, "a"); py::array_t<float> o({b.shape[0], b.shape[1]});
    gaussian_blur_r101(a.data(), int(b.shape[0]), int(b.shape[1]), sigma, o.mutable_data()); return o; });

  // ---- 段 B2：パイプラインのデバッグ出口（環境変数 LIBRAW_ENHANCED_V10L_DEBUG=1 のときだけ中身が入る）----
  m.def("v10l_last_timings", []() {
    py::dict t; for (auto& kv : last_timings()) t[py::str(kv.first)] = kv.second;
    return t; });
  m.def("v10l_last_missed", []() { const int64_t* p = last_missed(); return py::make_tuple(p[0], p[1], p[2]); });
  m.def("v10l_last_plateau_diag", []() { return plateau_diag_dict(last_plateau_diag()); });
  m.def("v10l_last_debug", []() -> py::object {
    const DebugStore& d = last_debug();
    if (!d.valid) return py::none();
    const py::ssize_t H = d.H, W = d.W;
    auto cp = [](const auto& v, std::vector<py::ssize_t> shape) {
      using T = typename std::decay_t<decltype(v)>::value_type;
      py::array_t<T> a(shape); std::copy(v.begin(), v.end(), a.mutable_data()); return a; };
    py::dict o;
    o["H"] = H; o["W"] = W; o["no_sat"] = d.no_sat; o["black"] = d.black; o["white"] = d.white; o["maximum"] = d.maximum;
    py::array_t<double> s(3), tau(3);
    for (int k = 0; k < 3; k++) { s.mutable_at(k) = d.lv.has[k] ? double(d.lv.s[k]) : std::nan(""); tau.mutable_at(k) = d.ss.has_tau[k] ? d.ss.tau[k] : std::nan(""); }
    o["s"] = s; o["tau"] = tau;
    o["missed"] = py::make_tuple(d.missed[0], d.missed[1], d.missed[2]);
    py::list nc;
    for (int c = 0; c < 3; c++) {
      if (!d.nc[c].present) { nc.append(py::none()); continue; }
      py::dict e; e["lam"] = d.nc[c].lam; e["band"] = d.nc[c].band; e["n"] = d.nc[c].n; nc.append(e);
    }
    o["near_clip"] = nc;
    o["label"] = cp(d.label, {H, W}); o["clipped"] = cp(d.clipped, {H, W}); o["sat0"] = cp(d.sat0, {H, W}); o["sat"] = cp(d.sat, {H, W});
    o["m"] = cp(d.m, {H, W});
    if (!d.bn.empty()) o["bn"] = cp(d.bn, {H, W, 3});
    if (!d.V1.empty()) o["V1"] = cp(d.V1, {H, W, 3});
    if (!d.no_sat) {
      const py::ssize_t n = py::ssize_t(d.idx.size()), n2 = py::ssize_t(d.idx2.size());
      o["idx"] = cp(d.idx, {n}); o["idx2"] = cp(d.idx2, {n2}); o["phi"] = cp(d.phi, {n, 3}); o["l"] = cp(d.l, {n2, 3}); o["delta"] = cp(d.delta, {n});
      o["x"] = cp(d.x, {H, W}); o["xp"] = cp(d.xp, {H, W}); o["V6s"] = cp(d.V6s, {H, W, 3}); o["P"] = cp(d.P, {H, W, 3});
    }
    return o; });
  // ---- パイプライン全体（prepare → G1≠G2 の頭打ち → 1 回目のデモザイク → finish）を Python のデモザイクで流す（tests/v10l/test_g1g2_split.py）----
  // rgb2：[H,W,3] 黒引き・WB 後（サイトの自色の欄だけ値）、raw：[H,W] uint16（黒込み）。demosaic(rgb[H,W,3])→[H,W,3] float32。
  // 戻り：(ok, 理由, V1[H,W,3] または None)。wrapper の呼び順と同じ（頭打ちは rgb2 のコピーに対して。finish にもその頭打ち後を渡す）。
  m.def("v10l_pipeline_run", [](F32 rgb2, py::array_t<uint16_t, py::array::c_style | py::array::forcecast> raw, unsigned filters, double black, double white,
                                float maximum, bool g_split, bool use_metal, py::function demosaic) -> py::object {
    auto b = rgb2.request(); auto br = raw.request();
    if (b.ndim != 3 || b.shape[2] != 3 || br.ndim != 2 || br.shape[0] != b.shape[0] || br.shape[1] != b.shape[1]) throw std::invalid_argument("rgb2 [H,W,3] and raw [H,W] required");
    const py::ssize_t H = b.shape[0], W = b.shape[1], N = H * W;
    PipelineConfig cfg; cfg.H = int(H); cfg.W = int(W); cfg.filters = filters; cfg.raw = raw.data(); cfg.raw_stride = size_t(W);
    cfg.black = black; cfg.white = white; cfg.maximum = maximum; cfg.use_metal = use_metal; cfg.g_split = g_split;
    std::vector<float> work(rgb2.data(), rgb2.data() + N * 3);
    Pipeline pipe; std::string why;
    if (!pipe.prepare(cfg, work.data(), why)) return py::make_tuple(false, why, py::none());
    pipe.clamp_rgb2_for_demosaic(work.data());
    auto run = [&](const float* in, float* out) {
      py::array_t<float> a({H, W, py::ssize_t(3)}); std::copy(in, in + N * 3, a.mutable_data());
      F32 r = demosaic(a).cast<F32>(); if (r.size() != N * 3) return false;
      std::copy(r.data(), r.data() + N * 3, out); return true; };
    py::array_t<float> V1({H, W, py::ssize_t(3)});
    if (!run(work.data(), V1.mutable_data())) return py::make_tuple(false, std::string("demosaic callback failed"), py::none());
    if (!pipe.finish(work.data(), V1.mutable_data(), run)) return py::make_tuple(false, std::string("finish failed"), py::none());
    return py::make_tuple(true, std::string(), V1); });
  // 太陽を明るくする処理だけを、デバッグ出口の bn・V1・label・sat0 に掛ける（テスト用）。image を書き換える。
  m.def("sun_glow_apply", [](py::array_t<float, py::array::c_style> before, py::array_t<float, py::array::c_style> image,
                             py::array_t<uint8_t, py::array::c_style> label, py::array_t<uint8_t, py::array::c_style> sat0,
                             std::array<float, 3> green, float focal_35mm, float strength_ev, int margin) {
    const int H = int(label.shape(0)), W = int(label.shape(1));
    for (const auto* a : {&before, &image})
      if (a->ndim() != 3 || a->shape(0) != H || a->shape(1) != W || a->shape(2) != 3) throw std::invalid_argument("before/image must be (H, W, 3)");
    if (sat0.ndim() != 2 || sat0.shape(0) != H || sat0.shape(1) != W) throw std::invalid_argument("sat0 must be (H, W)");
    libraw_enhanced::sun_glow::SunGlow glow;
    libraw_enhanced::sun_glow::Before undo;
    glow.find(label.data(), sat0.data(), H, W);
    glow.capture(before.data(), green, libraw_enhanced::sun_glow::sun_radius_px(focal_35mm, H, W));
    const libraw_enhanced::sun_glow::Report r = glow.apply(image.mutable_data(), strength_ev, margin, &undo);
    py::list lifted;
    for (const auto& l : r.lifted) {
      py::dict d;
      d["white"] = l.white; d["box"] = py::make_tuple(l.y0, l.x0, l.y1, l.x1); d["r_in"] = l.r_in; d["gate"] = l.gate;
      lifted.append(d);
    }
    py::dict o;
    o["lifted"] = lifted; o["white_reason"] = r.white_reason; o["undo_box"] = py::make_tuple(undo.y0, undo.x0, undo.h, undo.w);
    return o;
  }, py::arg("before"), py::arg("image").noconvert(), py::arg("label"), py::arg("sat0"), py::arg("green"), py::arg("focal_35mm"),
     py::arg("strength_ev") = libraw_enhanced::sun_glow::kStrengthEv, py::arg("margin") = 0);
  m.def("v10l_clear_debug", []() { last_debug() = DebugStore(); });
}
