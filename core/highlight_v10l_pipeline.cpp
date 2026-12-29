// V10L 段 B2：パイプラインの入口。-ffp-contract=off・fast-math 無しが前提。
#pragma clang fp contract(off)
#ifdef __FAST_MATH__
#error "highlight_v10l_pipeline.cpp must be compiled without fast-math"
#endif
#include "highlight_v10l_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <unistd.h>

#include "accelerator.h"   // PageAlignedAllocator

#ifdef __APPLE__
#include "highlight_v10l_metal.h"
#endif
#include "highlight_v10l_ops.h"
#include "highlight_v10l_stage1.h"

namespace libraw_enhanced {
namespace v10l {
namespace {
DebugStore g_debug;
std::vector<std::pair<std::string, double>> g_timings;
int64_t g_missed[3] = {0, 0, 0};
PlateauDiag g_plateau;
// 「[v10l] plateau: rule=a R: peaks=… a=値x数 near_white=数 G: … B: …」
void log_plateau(const PlateauDiag& d) {
  std::string rule;
  if (d.a_count[0] || d.a_count[1] || d.a_count[2]) rule += "a";
  if (d.hump[0].adopted || d.hump[1].adopted || d.hump[2].adopted) rule += rule.empty() ? "c" : ",c";
  if ((d.hump[0].fired && !d.hump[0].adopted) || (d.hump[1].fired && !d.hump[1].adopted) || (d.hump[2].fired && !d.hump[2].adopted))
    rule += rule.empty() ? "b" : ",b";
  std::string s = "[v10l] plateau: rule=" + (rule.empty() ? std::string("none") : rule);
  for (int c = 0; c < 3; c++) {
    s += std::string(" ") + "RGB"[c] + ": peaks=";
    for (size_t j = 0; j < d.peaks[c].size(); j++) s += (j ? "," : "") + std::to_string(d.peaks[c][j]);
    if (d.a_count[c]) s += " a=" + std::to_string(d.a_value[c]) + "x" + std::to_string(d.a_count[c]);
    const PlateauDiag::Hump& h = d.hump[c];
    if (h.fired) {
      char buf[160];
      std::snprintf(buf, sizeof buf, " hump=%lld z=%.1f S/L/U=%lld/%lld/%lld %s", (long long)h.value, h.z,
                    (long long)h.S, (long long)h.L, (long long)h.U,
                    h.adopted ? ("T=" + std::to_string(h.T)).c_str() : "rejected");
      s += buf;
    }
    s += " near_white=" + std::to_string(d.near_white_adjacent[c]);
  }
  std::cout << s << std::endl;
}
using clk = std::chrono::steady_clock;
double since(clk::time_point& t) {
  auto n = clk::now();
  double s = std::chrono::duration<double>(n - t).count();
  t = n;
  return s;
}
// 中身を初期化しないページ境界の面（長さもページの倍数。Metal にコピー無しで渡せる）
template <class T>
std::unique_ptr<T, void (*)(void*)> page_plane(size_t n) {
  const size_t page = size_t(getpagesize());
  return {PageAlignedAllocator<T, 16384>().allocate((n * sizeof(T) + page - 1) / page * page / sizeof(T)), &std::free};
}
}  // namespace

DebugStore& last_debug() { return g_debug; }
bool debug_enabled() {
  const char* e = std::getenv("LIBRAW_ENHANCED_V10L_DEBUG");
  return e && e[0] == '1';
}
const std::vector<std::pair<std::string, double>>& last_timings() { return g_timings; }
const int64_t* last_missed() { return g_missed; }
const PlateauDiag& last_plateau_diag() { return g_plateau; }

bool Pipeline::prepare(const PipelineConfig& cfg, const float* rgb2, std::string& reason) {
  cfg_ = cfg;
  timings_.clear();
  g_timings.clear();
  g_debug = DebugStore();
  for (int k = 0; k < 3; k++) g_missed[k] = 0;
  g_plateau = PlateauDiag();
  auto t = clk::now();
  const int H = cfg.H, W = cfg.W;
  const size_t N = size_t(H) * W;
  label_.assign(N, 0);
  if (cfg.is_xtrans) build_label_xtrans(cfg.xtrans, H, W, 0, 0, label_.data());
  else build_label_bayer(cfg.filters, H, W, 0, 0, label_.data());
  // m＝f32(rgb_buffer2/maximum)（11.1）。自色の欄以外が 0 でなければラベルの位相が合っていない（退避）
  m_.assign(N, 0.f);
  size_t off_label = 0;
  bool bad_label = false;
  // 区画ごと・色ごとの m の最大も取る (site_sat が届かない区画を飛ばすのに使う)
  const int tw = (W + kBlock - 1) / kBlock, th = (H + kBlock - 1) / kBlock;
  std::vector<float> mmax(size_t(th) * tw * 3, -std::numeric_limits<float>::infinity());
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : off_label) reduction(|| : bad_label)
  for (int ty = 0; ty < th; ty++)
    for (int y = ty * kBlock; y < std::min((ty + 1) * kBlock, H); y++)
      for (int tx = 0; tx < tw; tx++) {
        float mx[3];
        std::copy_n(&mmax[(size_t(ty) * tw + tx) * 3], 3, mx);
        for (size_t p = size_t(y) * W + tx * kBlock, e = size_t(y) * W + std::min((tx + 1) * kBlock, W); p < e; p++) {
          const uint8_t c = label_[p];
          if (c > 2) { bad_label = true; continue; }
          m_[p] = rgb2[p * 3 + c] / cfg.maximum;
          mx[c] = std::max(mx[c], m_[p]);
          for (int k = 0; k < 3; k++)
            if (k != c && rgb2[p * 3 + k] != 0.f) off_label++;
        }
        std::copy_n(mx, 3, &mmax[(size_t(ty) * tw + tx) * 3]);
      }
  if (bad_label) { reason = "label 255 (not a colour site)"; return false; }
  if (off_label) { reason = "label phase mismatch (" + std::to_string(off_label) + " off-label non-zero values)"; return false; }
  timings_.emplace_back("setup", since(t));
  // plateau（可視範囲）→ s_k → site_sat → near-clip
  std::vector<uint8_t> clipped(N, 0), sat0(N, 0), hot;
  // 修復したサイトがある時だけ raw を写して書き換える。無ければ raw をそのまま読む
  const uint16_t* raw = cfg.raw;
  size_t stride = cfg.raw_stride;
  std::vector<uint16_t> raw_fixed;
  if (!cfg.hot_pixels.empty()) {
    raw_fixed.resize(N);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) std::memcpy(&raw_fixed[size_t(y) * W], cfg.raw + size_t(y) * cfg.raw_stride, size_t(W) * sizeof(uint16_t));
    for (const auto& h : cfg.hot_pixels) raw_fixed[size_t(h[0]) * W + h[1]] = uint16_t(h[2]);
    raw = raw_fixed.data();
    stride = size_t(W);
  }
  plateau_visible<uint16_t>(raw, label_.data(), H, W, cfg.black, cfg.white, clipped.data(), &g_plateau, stride, &hot);
  lv_ = sat_levels(m_.data(), label_.data(), clipped.data(), N, W, hot.data());
  if (cfg.g_split && !cfg.is_xtrans) {
    // G1/G2 の WB が違う Bayer（設計 7 節）：G の飽和の水準が 2 つある。s_G は 2 つの水準の低い方にし、
    // G で m が s_G 以上のサイトは全部 clipped として扱う（高い方の G の s_G 以上の実測も sat になるが、sat は自色 ≥ m に保たれ、実測を下げない）。
    // 実カメラでは未確認。合成データ 1 枚（a=0.97）と tests/v10l/test_g1g2_split.py で確認。
    std::vector<float> g1v, g2v;
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        const size_t i = size_t(y) * W + x;
        if (label_[i] != 1 || !clipped[i]) continue;
        ((cfg.filters >> (((y << 1 & 14) | (x & 1)) << 1) & 3) == 3 ? g2v : g1v).push_back(m_[i]);   // build_label_bayer と同じ FC
      }
    auto med = [](std::vector<float>& v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
    if (!g1v.empty() && !g2v.empty()) {
      const float s = std::min(med(g1v), med(g2v));
      lv_.s[1] = s; lv_.has[1] = true;
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < N; i++) if (label_[i] == 1 && m_[i] >= s) clipped[i] = 1;
    }
  }
  timings_.emplace_back("plateau", since(t));
  const bool any_level = lv_.has[0] || lv_.has[1] || lv_.has[2];
  // 山の無いチャンネルで、他色の飽和の隣で白に届くサイトの数（記録だけ。退避には使わない）
  missed_plateau_counts(raw, label_.data(), clipped.data(), H, W, cfg.black, cfg.white, lv_, g_missed, stride);
  for (int k = 0; k < 3; k++) g_plateau.near_white_adjacent[k] = g_missed[k];
  log_plateau(g_plateau);
  // 退避（設計 10 節 (b)）：幅のある盛り上がりがあるのに、張り付き値として採れなかった色がある
  std::string rejected;
  for (int k = 0; k < 3; k++) {
    const PlateauDiag::Hump& h = g_plateau.hump[k];
    if (!h.fired || h.adopted) continue;
    char buf[64];
    std::snprintf(buf, sizeof buf, " %c value=%lld z=%.1f", "RGB"[k], (long long)h.value, h.z);
    rejected += buf;
  }
  if (!rejected.empty()) { reason = "plateau humps disagree:" + rejected; return false; }
  if (any_level) ss_ = site_sat(m_.data(), label_.data(), H, W, lv_, sat0.data(), mmax.data());
  no_sat_ = true;
  for (size_t i = 0; i < N; i++) if (sat0[i]) { no_sat_ = false; break; }
  if (no_sat_) sat_ = sat0;
  else sat_.resize(N);   // near_clip が sat0 を写してから広げる
  if (!no_sat_) near_clip(m_.data(), label_.data(), H, W, lv_, sat0.data(), ss_, 3.0, sat_.data(), nc_);
  m_real_.clear();
  if (cfg.g_split && !cfg.is_xtrans && lv_.has[1] && !no_sat_) {
    // x＝m·up は自サイトの m を土台にするので、s_G を超える G の sat サイトの m は s_G で頭打ちにして解析する。
    // 実測の m への下限は finish の最後で戻す。
    m_real_ = m_;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) if (label_[i] == 1 && sat_[i] && m_[i] > lv_.s[1]) m_[i] = lv_.s[1];
  }
  timings_.emplace_back("site_sat_near_clip", since(t));
  if (cfg.sun && !no_sat_) {
    cfg.sun->find(label_.data(), sat0.data(), H, W);
    timings_.emplace_back("sun_find", since(t));
  }
  g_timings = timings_;
  if (debug_enabled()) {
    DebugStore& d = g_debug;
    d.valid = true; d.H = H; d.W = W; d.no_sat = no_sat_; d.black = cfg.black; d.white = cfg.white; d.maximum = cfg.maximum;
    d.lv = lv_; for (int k = 0; k < 3; k++) d.missed[k] = g_missed[k]; d.ss = ss_; for (int k = 0; k < 3; k++) d.nc[k] = nc_[k];
    d.label = label_; d.clipped = clipped; d.sat0 = sat0; d.sat = sat_; d.m = m_real_.empty() ? m_ : m_real_;
  }
  return true;
}

// G1≠G2 のとき、1 回目のデモザイクの入力から s_G を超える G の sat サイトを s_G に頭打ちにする（rgb_buffer2 を直接書き換える）。
// 理由：デモザイクは G サイトの R・B を「自サイトの G＋近傍の色差」で補間するので、G1 と G2 の sat の水準の差が bn（段 1 の色比の源）に載り、
// 復元後に G1/G2 の市松が残る。sat のサイトは finish が x で置き換えるので、finish の入力は変わらない。G1＝G2 のときは何もしない。
void Pipeline::clamp_rgb2_for_demosaic(float* rgb2) const {
  if (m_real_.empty()) return;
  const size_t N = size_t(cfg_.H) * cfg_.W;
  const float lim = lv_.s[1] * cfg_.maximum;
  for (size_t p = 0; p < N; p++)
    if (label_[p] == 1 && sat_[p] && rgb2[p * 3 + 1] > lim) rgb2[p * 3 + 1] = lim;
}

bool Pipeline::finish(const float* rgb2, float* bn, const DemosaicFn& demosaic, const SparseDemosaicFn& sparse,
                      const std::function<void()>& before_write) {
  const int H = cfg_.H, W = cfg_.W;
  const size_t N = size_t(H) * W;
  auto t = clk::now();
  const bool dbg = debug_enabled();
  MetalScope metal_scope(cfg_.use_metal && !no_sat_);   // PD の埋め・post の psync（nblur を含む）を Metal で（CPU 版とビット一致）
  if (no_sat_) {  // V1＝bn
    if (dbg) { g_debug.bn.assign(bn, bn + N * 3); g_debug.V1 = g_debug.bn; }
    return true;
  }
  if (dbg) g_debug.bn.assign(bn, bn + N * 3);
  Stage1Result r = stage1(m_.data(), label_.data(), H, W, lv_, sat_.data(), bn, !cfg_.pd, cfg_.use_metal);
  timings_.emplace_back("stage1", since(t));
  // PD：案 G の持ち上げ＋同期除去の埋め。x_pd を x'（N1L の結果）の代わりに使い、持ち上げた実測サイト（moved）にも置く
  PdFillResult pdf;
  if (cfg_.pd) {
    pdf = pd_fill(m_.data(), label_.data(), H, W, lv_, sat_.data(), bn, r.idx2, r.l, dbg ? r.x : std::move(r.x), &r.shared);
    timings_.emplace_back("pd_fill", since(t));
    for (auto& kv : pdf.timings) timings_.emplace_back("pdf_" + kv.first, kv.second);
  }
  const std::vector<float>& xfill = cfg_.pd ? pdf.xd : r.xp;
#ifdef __APPLE__
  metal_release_buffers();   // psync・sepE の GPU 作業面は 2 回目のデモザイクの間は使わない（post が取り直す）
#endif
  // 2 回目のデモザイクの入力：x を使うサイト（sat、PD は sat|moved）の自色の欄だけ f32(x·maximum)、他の 2 欄は 0、他は rgb_buffer2 と同じ
  // sparse は out の全画素を書くので、V6s はゼロ埋めしない
  auto V6s_plane = page_plane<float>(sparse ? N * 3 : 1);
  std::vector<float> V6s_full(sparse ? 0 : N * 3);
  float* const V6s = sparse ? V6s_plane.get() : V6s_full.data();
  auto release_x = [&] {   // xfill と moved は入力を作った後は読まないので、デモザイクの前に返す
    if (dbg) return;
    std::vector<float>().swap(pdf.xd); std::vector<uint8_t>().swap(pdf.moved);
    std::vector<float>().swap(r.x); std::vector<float>().swap(r.xp);
  };
  if (sparse) {
    auto changed = page_plane<uint8_t>(N);
    auto own = page_plane<float>(N);
    uint8_t* const ch = changed.get();
    float* const ow = own.get();
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < N; p++) {
      ch[p] = 0;
      if (!sat_[p] && !(cfg_.pd && pdf.moved[p])) continue;
      float in2[3] = {0.f, 0.f, 0.f};
      in2[label_[p]] = ow[p] = float(xfill[p] * cfg_.maximum);
      ch[p] = std::memcmp(in2, rgb2 + p * 3, sizeof(in2)) != 0;
    }
    release_x();
    if (!sparse(ch, ow, label_.data(), V6s)) return false;
  } else {
    std::vector<float> in2(rgb2, rgb2 + N * 3);
    for (size_t p = 0; p < N; p++) {
      if (!sat_[p] && !(cfg_.pd && pdf.moved[p])) continue;
      const int c = label_[p];
      for (int k = 0; k < 3; k++) in2[p * 3 + k] = (k == c) ? float(xfill[p] * cfg_.maximum) : 0.f;
    }
    release_x();
    if (!demosaic(in2.data(), V6s)) return false;
  }
  timings_.emplace_back("demosaic2", since(t));
  // V1 は bn に直接書く（post は bn を案 H の下限に使い終えてから上書きする）。デバッグ以外は P を作らず、下限は V6s の面の上で作る
  if (before_write) before_write();
  PostResult pr = post(V6s, m_.data(), label_.data(), H, W, lv_, sat_.data(), r.idx, r.idx2, r.l, r.delta, true, true, true, LUMA_MATCH,
                       cfg_.pd ? bn : nullptr, &r.shared, dbg, bn, dbg ? nullptr : V6s);
  timings_.emplace_back("post", since(t));
  if (!m_real_.empty())   // G の sat サイトの自色は実測の m 以上（解析は s_G で頭打ちにしていた）
    for (size_t p = 0; p < N; p++) if (label_[p] == 1 && sat_[p] && bn[p * 3 + 1] < m_real_[p]) bn[p * 3 + 1] = m_real_[p];
  for (auto& kv : r.timings) timings_.emplace_back("s1_" + kv.first, kv.second);
  for (auto& kv : pr.timings) timings_.emplace_back("post_" + kv.first, kv.second);
  g_timings = timings_;
  if (dbg) {
    DebugStore& d = g_debug;
    d.idx = std::move(r.idx); d.idx2 = std::move(r.idx2); d.phi = std::move(r.phi); d.l = std::move(r.l); d.delta = std::move(r.delta);
    d.x = std::move(r.x); d.xp = cfg_.pd ? std::move(pdf.xd) : std::move(r.xp); if (sparse) d.V6s.assign(V6s, V6s + N * 3); else d.V6s = std::move(V6s_full); d.P = std::move(pr.P); d.V1.assign(bn, bn + N * 3);
  }
  std::vector<uint8_t>().swap(label_); std::vector<uint8_t>().swap(sat_);   // 現像の残りの段の間は抱えない
  std::vector<float>().swap(m_); std::vector<float>().swap(m_real_);
  return true;
}

}  // namespace v10l
}  // namespace libraw_enhanced
