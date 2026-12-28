// 段 A のカーネル。-ffp-contract=off（FMA 無し）・fast-math 無しが前提。
#pragma clang fp contract(off)
#ifdef __FAST_MATH__
#error "highlight_v10l.cpp must be compiled without fast-math (bit-exact reference match)"
#endif
#include "highlight_v10l.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace libraw_enhanced {
namespace v10l {
namespace {

// 定数は Python 参照（plateau.py / ref.py）と同じ。
constexpr double TOP_RANGE = 0.02;
constexpr int MIN_PEAK = kMinPeak, PEAK_RATIO_WIN = 16, TILE = 128, MIN_TILE = 4;
constexpr double PEAK_RATIO = 6.0;
constexpr double HUMP_DIV = 447.0;                  // ≈√200000（白の電子数の上限）。(white−black)/447 は白の雑音 σ の下限
constexpr int HUMP_MIN_D = 4;
constexpr double HUMP_BETA = 0.6065306597126334;    // e^(-1/2)
constexpr double HUMP_Z = 5.0;
constexpr double BIN = 0.002, TOP_EPS = 2e-5, BASE0 = 0.90, BASE1 = 0.96, HILL_MULT = 2.0, HILL_MIN = 16;
constexpr double NC_STEP = 0.0005, NC_RANGE = 0.03, NC_FIT0 = 0.015, NC_Z = 3.0;
constexpr int NC_NBIN = 60;
constexpr int64_t kInf = std::numeric_limits<int64_t>::max();

uint8_t map_color(int c) { return (c >= 0 && c <= 2) ? uint8_t(c) : (c == 3 ? uint8_t(1) : kLabelNone); }

// numpy の add.reduce（f64、連続）と同じ順序の和（pairwise、ブロック 128 まで。n<=128 のみ使う）。
double np_sum(const double* a, int n) {
  if (n < 8) {
    double res = 0.;
    for (int i = 0; i < n; i++) res += a[i];
    return res;
  }
  double r[8];
  for (int j = 0; j < 8; j++) r[j] = a[j];
  int i;
  for (i = 8; i < n - (n % 8); i += 8)
    for (int j = 0; j < 8; j++) r[j] += a[i + j];
  double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  for (; i < n; i++) res += a[i];
  return res;
}

// i の周り ±PEAK_RATIO_WIN の、i 自身と山を除いた度数の平均（無ければ 0）。
double local_base(const std::vector<int64_t>& cnt, int N, int i, const std::vector<uint8_t>& is_peak) {
  int lo = std::max(0, i - PEAK_RATIO_WIN), hi = std::min(N, i + PEAK_RATIO_WIN + 1);
  int64_t sum = 0; int64_t cntsel = 0;
  for (int j = lo; j < hi; j++)
    if (!is_peak[j] && j != i) { sum += cnt[j]; cntsel++; }
  return cntsel ? double(sum) / double(cntsel) : 0.0;
}

// find_peaks：色の画素の整数値から山の値（高い順）。cnt は span+1 個、is_peak を返す。
void find_peaks(const std::vector<int64_t>& cnt_full, int span, std::vector<uint8_t>& is_peak) {
  const int N = span + 1;
  is_peak.assign(N, 0);
  for (int pass = 0; pass < 8; pass++) {
    bool added = false;
    for (int i = 0; i < N; i++) {
      if (is_peak[i] || cnt_full[i] < MIN_PEAK) continue;
      if (double(cnt_full[i]) > PEAK_RATIO * std::max(local_base(cnt_full, N, i, is_peak), 1.0)) { is_peak[i] = 1; added = true; }
    }
    if (!added) break;
  }
}

// 天井ちょうどの少数サイト（設計 10 節 (a)）：色の最大値（窓の中の最小 index）が、MIN_PEAK を外した 6 倍の判定を満たすか、
// 満たさなくても同じ値にある他色がその判定か山の判定を満たせば、その値を山にする。cnt は色ごと、is_peak に足す。
void add_ceiling_peaks(const std::vector<int64_t> (&cnt)[3], int N, int64_t top, std::vector<uint8_t> (&is_peak)[3], PlateauDiag* diag) {
  int iM[3];
  bool tie[3], conf[3];
  for (int c = 0; c < 3; c++) {
    iM[c] = 0;
    while (iM[c] < N && !cnt[c][iM[c]]) iM[c]++;
    const bool found = iM[c] < N;
    tie[c] = found && double(cnt[c][iM[c]]) > PEAK_RATIO * std::max(local_base(cnt[c], N, iM[c], is_peak[c]), 1.0);
    conf[c] = found && (is_peak[c][iM[c]] || tie[c]);
  }
  for (int c = 0; c < 3; c++) {
    if (iM[c] >= N || is_peak[c][iM[c]]) continue;
    bool confirmed = tie[c];
    for (int o = 0; o < 3; o++) confirmed = confirmed || (o != c && iM[o] == iM[c] && conf[o]);
    if (!confirmed) continue;
    is_peak[c][iM[c]] = 1;
    if (diag) { diag->a_value[c] = top - iM[c]; diag->a_count[c] = cnt[c][iM[c]]; }
  }
}

// 幅のある盛り上がりの走査（設計 10 節 (c)）。雑音 σ≥d の場面の度数は f(v−d)+f(v+d) ≥ 2β·f(v) を満たすので、
// これを Z 以上の有意さで破る盛り上がりは張り付き。発火した色の i* が全て d 以内なら、各色の下側の縁 T を採る。
void curvature_scan(const std::vector<int64_t> (&cnt)[3], int N, int64_t top, int d,
                    const std::vector<uint8_t> (&is_peak)[3], PlateauDiag::Hump (&hump)[3]) {
  const int h = d / 4;
  std::vector<int64_t> res[3], cs[3];   // res：山の欄を周りの非山の平均に置き換えた度数。cs：その累積和
  for (int c = 0; c < 3; c++) {
    res[c].assign(cnt[c].begin(), cnt[c].begin() + N);
    for (int i = 0; i < N; i++) {
      if (!is_peak[c][i]) continue;
      int64_t sum = 0, n = 0;
      for (int j = std::max(0, i - PEAK_RATIO_WIN), hi = std::min(N, i + PEAK_RATIO_WIN + 1); j < hi; j++)
        if (!is_peak[c][j]) { sum += cnt[c][j]; n++; }
      res[c][i] = n ? sum / n : 0;
    }
    cs[c].assign(N + 1, 0);
    for (int i = 0; i < N; i++) cs[c][i + 1] = cs[c][i] + res[c][i];
  }
  auto win = [&](int c, int i) { return cs[c][std::min(N, i + h + 1)] - cs[c][std::max(0, i - h)]; };
  int E = 0;  // 支配的な山（度数がその窓を超える）の index の最大
  for (int c = 0; c < 3; c++)
    for (int i = 0; i < N; i++)
      if (is_peak[c][i] && cnt[c][i] > win(c, i)) E = std::max(E, i);
  const int need = std::min(4, 2 * h + 1);
  int star[3] = {0, 0, 0};
  for (int c = 0; c < 3; c++) {
    PlateauDiag::Hump& r = hump[c];
    for (int i = E + 1 + d + h; i <= N - 1 - d - h; i++) {
      const int64_t S = win(c, i), U = win(c, i - d), L = win(c, i + d);
      const double lhs = (2.0 * HUMP_BETA) * double(S) - double(L + U);
      const double var = ((4.0 * HUMP_BETA) * HUMP_BETA) * double(S) + double(L + U);
      if (!(lhs >= HUMP_Z * std::sqrt(var))) continue;
      int pop = 0;
      for (int j = i - h; j <= i + h; j++) pop += res[c][j] > 0;
      if (pop < need || (r.fired && S <= r.S)) continue;   // S 最大、同数は値の高い方（index の小さい方）
      r.fired = true; r.S = S; r.L = L; r.U = U; r.value = top - i; r.z = lhs / std::sqrt(var);
      star[c] = i;
    }
  }
  int lo = N, hi = -1;
  for (int c = 0; c < 3; c++)
    if (hump[c].fired) { lo = std::min(lo, star[c]); hi = std::max(hi, star[c]); }
  if (hi < 0 || hi - lo > d) return;
  for (int c = 0; c < 3; c++) {
    PlateauDiag::Hump& r = hump[c];
    if (!r.fired) continue;
    int t = star[c];
    while (t + 1 <= star[c] + d && 2 * win(c, t + 1) >= r.S + r.L) t++;
    r.T = top - t;
    r.adopted = true;
  }
}
}  // namespace

// ---------------------------------------------------------------- ラベル
void build_label_pattern(const uint8_t* pattern, int period, int H, int W, int row0, int col0, uint8_t* label) {
#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; y++) {
    int py = ((y + row0) % period + period) % period;
    for (int x = 0; x < W; x++) {
      int px = ((x + col0) % period + period) % period;
      label[size_t(y) * W + x] = map_color(pattern[py * period + px]);
    }
  }
}
void build_label_bayer(unsigned filters, int H, int W, int row0, int col0, uint8_t* label) {
  uint8_t p[4];
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 2; c++) p[r * 2 + c] = uint8_t((filters >> ((((r << 1) & 14) | (c & 1)) << 1)) & 3);
  build_label_pattern(p, 2, H, W, row0, col0, label);
}
void build_label_xtrans(const char xtrans[6][6], int H, int W, int row0, int col0, uint8_t* label) {
  uint8_t p[36];
  for (int r = 0; r < 6; r++)
    for (int c = 0; c < 6; c++) p[r * 6 + c] = uint8_t(xtrans[r][c]);
  build_label_pattern(p, 6, H, W, row0, col0, label);
}

// ---------------------------------------------------------------- plateau
template <typename T>
void plateau_visible(const T* raw, const uint8_t* label, int H, int W, double black, double white,
                     uint8_t* clipped, PlateauDiag* diag) {
  const int th = (H + TILE - 1) / TILE, tw = (W + TILE - 1) / TILE;
  const int64_t top = int64_t(white);
  const int span = std::max(int(TOP_RANGE * (white - black)), 1);
  const int N = span + 1;
  std::fill(clipped, clipped + size_t(H) * W, uint8_t(0));
  if (diag) *diag = PlateauDiag();
  // 段 1：3 色の度数（index i ↔ 値 white−i、i=0 は white 以上）と山
  std::vector<int64_t> counts[3];
  std::vector<uint8_t> is_peaks[3];
  for (int c = 0; c < 3; c++) {
    std::vector<int64_t>& cnt = counts[c];
    cnt.assign(span + 6, 0);
    int64_t* cp = cnt.data();
    const size_t n = size_t(H) * W;
#pragma omp parallel for schedule(static) reduction(+ : cp[:span + 6])
    for (size_t i = 0; i < n; i++) {
      if (label[i] != c) continue;
      int64_t k = std::min<int64_t>(std::max<int64_t>(top - int64_t(raw[i]), 0), span + 5);
      cp[k]++;
    }
    find_peaks(cnt, span, is_peaks[c]);
  }
  // 段 2：山を足す
  add_ceiling_peaks(counts, N, top, is_peaks, diag);
  const int hd = std::max(int((white - black) / HUMP_DIV), HUMP_MIN_D);
  PlateauDiag::Hump hump[3];
  curvature_scan(counts, N, top, hd, is_peaks, hump);
  if (diag) { diag->hump_d = hd; for (int c = 0; c < 3; c++) diag->hump[c] = hump[c]; }
  // 段 3：色ごとの区画の処理と clipped
  for (int c = 0; c < 3; c++) {
    std::vector<int64_t> peaks;
    for (int i = 0; i < N; i++) if (is_peaks[c][i]) peaks.push_back(top - i);
    if (diag) diag->peaks[c] = peaks;
    const int64_t edge = hump[c].adopted ? hump[c].T : kInf;   // 区画によらず、T 以上は clipped
    if (peaks.empty() && edge == kInf) continue;
    // 山 index（top−値）→ 山の番号
    std::vector<int> pidx(span + 1, -1);
    for (size_t j = 0; j < peaks.size(); j++) pidx[top - peaks[j]] = int(j);
    const size_t np = peaks.size();
    std::vector<int64_t> tcnt(size_t(th) * tw * np, 0);
#pragma omp parallel for schedule(dynamic, 1)   // 区画の行ごと：tcnt の書き込みは重ならない
    for (int ty = 0; ty < th; ty++)
      for (int y = ty * TILE; y < std::min((ty + 1) * TILE, H); y++)
        for (int x = 0; x < W; x++) {
          size_t i = size_t(y) * W + x;
          if (label[i] != c) continue;
          int64_t k = top - int64_t(raw[i]);
          if (k < 0 || k > span || pidx[k] < 0) continue;
          tcnt[(size_t(ty) * tw + x / TILE) * np + pidx[k]]++;
        }
    std::vector<int64_t> lv(size_t(th) * tw, kInf);  // 区画の一番低い山
    for (size_t t = 0; t < lv.size(); t++)
      for (size_t j = 0; j < np; j++)
        if (tcnt[t * np + j] >= MIN_TILE) lv[t] = (lv[t] == kInf) ? peaks[j] : std::min(lv[t], peaks[j]);
    std::vector<int64_t> lv3(lv.size(), kInf);  // 3×3 の最小（外は「なし」）
    for (int ty = 0; ty < th; ty++)
      for (int tx = 0; tx < tw; tx++) {
        int64_t mn = kInf;
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++) {
            int yy = ty + dy, xx = tx + dx;
            if (yy < 0 || yy >= th || xx < 0 || xx >= tw) continue;
            mn = std::min(mn, lv[size_t(yy) * tw + xx]);
          }
        lv3[size_t(ty) * tw + tx] = mn;
      }
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        size_t i = size_t(y) * W + x;
        if (label[i] != c) continue;
        int64_t v = int64_t(raw[i]), full = lv3[size_t(y / TILE) * tw + x / TILE], k = top - v;
        bool exact = (k >= 0 && k <= span && pidx[k] >= 0);
        if ((full != kInf && v >= full) || exact || v >= edge) clipped[i] = 1;
      }
  }
}
template void plateau_visible<uint16_t>(const uint16_t*, const uint8_t*, int, int, double, double, uint8_t*, PlateauDiag*);
template void plateau_visible<int32_t>(const int32_t*, const uint8_t*, int, int, double, double, uint8_t*, PlateauDiag*);

// ---------------------------------------------------------------- s_k
SatLevels sat_levels(const float* m, const uint8_t* label, const uint8_t* clipped, size_t n) {
  SatLevels out;
  for (int k = 0; k < 3; k++) {
    // 区間ごとに集めて順に連結（直列の走査と同じ並び）
    constexpr int NPART = 64;
    std::vector<std::vector<float>> part(NPART);
#pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < NPART; p++)
      for (size_t i = n * p / NPART, e = n * (p + 1) / NPART; i < e; i++)
        if (label[i] == k && clipped[i]) part[p].push_back(m[i]);
    std::vector<float> v;
    for (const auto& q : part) v.insert(v.end(), q.begin(), q.end());
    if (v.empty()) continue;
    size_t h = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    float hi = v[h];
    if (v.size() % 2) out.s[k] = hi;
    else {
      float lo = *std::max_element(v.begin(), v.begin() + h);
      out.s[k] = (lo + hi) / 2.0f;  // f32 の和を f32 で 2 で割る（np.median の mean と同じ）
    }
    out.has[k] = true;
  }
  return out;
}

// ---------------------------------------------------------------- 山の見落とし
void missed_plateau_counts(const uint16_t* raw, const uint8_t* label, const uint8_t* clipped, int H, int W,
                           double black, double white, const SatLevels& lv, int64_t out[3]) {
  const double thr = white - 0.05 * (white - black);
  for (int k = 0; k < 3; k++) out[k] = 0;
  int64_t cnt[3] = {0, 0, 0};
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : cnt[:3])
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      const size_t i = size_t(y) * W + x;
      const int k = label[i];
      if (k > 2 || lv.has[k] || double(raw[i]) < thr) continue;
      bool near = false;
      for (int yy = std::max(y - 2, 0); yy <= std::min(y + 2, H - 1) && !near; yy++)
        for (int xx = std::max(x - 2, 0); xx <= std::min(x + 2, W - 1); xx++) {
          const size_t j = size_t(yy) * W + xx;
          if (clipped[j] && label[j] != k) { near = true; break; }
        }
      if (near) cnt[k]++;
    }
  for (int k = 0; k < 3; k++) out[k] = cnt[k];
}

// ---------------------------------------------------------------- site_sat
SiteSatResult site_sat(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, uint8_t* sat0) {
  const size_t n = size_t(H) * W;
  std::fill(sat0, sat0 + n, uint8_t(0));
  SiteSatResult r;
  const double top = 1.0 - TOP_EPS;
  const int nb = int(std::nearbyint((top - BASE0) / BIN));
  const int h0start = int(std::nearbyint((top - BASE1) / BIN));
  for (int k = 0; k < 3; k++) {
    if (!lv.has[k]) continue;
    const double s = double(lv.s[k]);
    std::vector<int64_t> h(nb, 0);
    bool any = false;
    int64_t* hp = h.data();
#pragma omp parallel for schedule(static) reduction(|| : any) reduction(+ : hp[:nb])
    for (size_t i = 0; i < n; i++) {
      if (label[i] != k) continue;
      double t = double(m[i]) / s;
      if (t >= top) any = true;
      int64_t j = int64_t(std::floor((top - t) / BIN));
      if (j >= 0 && j < nb) hp[j]++;
    }
    if (!any) continue;
    std::vector<int64_t> tail(h.begin() + h0start, h.end());
    std::sort(tail.begin(), tail.end());
    size_t L = tail.size();
    double h0 = (L % 2) ? double(tail[L / 2]) : double(tail[L / 2 - 1] + tail[L / 2]) / 2.0;
    int nn = 0;
    while (nn < nb && double(h[nn]) > std::max(HILL_MULT * h0, HILL_MIN)) nn++;
    r.tau[k] = top - nn * BIN;
    r.has_tau[k] = true;
    const float thr = float(r.tau[k] * s);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++)
      if (label[i] == k && m[i] >= thr) sat0[i] = 1;
  }
  return r;
}

// ---------------------------------------------------------------- near-clip
void near_clip(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat0,
               const SiteSatResult& ss, double k, uint8_t* sat, NearClipInfo info[3]) {
  const size_t n = size_t(H) * W;
  std::vector<uint8_t> n9(n, 0);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      bool any = false;
      for (int dy = -1; dy <= 1 && !any; dy++)
        for (int dx = -1; dx <= 1; dx++) {
          int yy = y + dy, xx = x + dx;
          if (yy >= 0 && yy < H && xx >= 0 && xx < W && sat0[size_t(yy) * W + xx]) { any = true; break; }
        }
      n9[size_t(y) * W + x] = any;
    }
  std::copy(sat0, sat0 + n, sat);
  double ed[NC_NBIN + 1], xc[NC_NBIN];
  for (int i = 0; i <= NC_NBIN; i++) ed[i] = 0.0 + i * NC_STEP;
  for (int i = 0; i < NC_NBIN; i++) xc[i] = 0.5 * (ed[i + 1] + ed[i]);
  const float range_f = float(NC_RANGE);
  for (int c = 0; c < 3; c++) {
    info[c] = NearClipInfo();
    if (!ss.has_tau[c] || !lv.has[c]) continue;
    info[c].present = true;
    const float sc = lv.s[c], tauf = float(ss.tau[c]);
    int64_t h[NC_NBIN] = {0};
#pragma omp parallel for schedule(static) reduction(+ : h[:NC_NBIN])
    for (size_t i = 0; i < n; i++) {
      if (label[i] != c || sat0[i] || !n9[i]) continue;
      float t = m[i] / sc, d = tauf - t;
      if (d > 0 && d < range_f) {
        int b = int(std::upper_bound(ed, ed + NC_NBIN + 1, double(d)) - ed) - 1;
        if (b >= 0 && b < NC_NBIN) h[b]++;
      }
    }
    // x_i >= NC_FIT0 の区間に直線（2×2 の正規方程式、倍精度、平均を引いた形）
    double sx = 0, sy = 0; int nf = 0;
    for (int i = 0; i < NC_NBIN; i++) if (xc[i] >= NC_FIT0) { sx += xc[i]; sy += double(h[i]); nf++; }
    double xm = sx / nf, ym = sy / nf, sxx = 0, sxy = 0;
    for (int i = 0; i < NC_NBIN; i++) if (xc[i] >= NC_FIT0) { double dx = xc[i] - xm; sxx += dx * dx; sxy += dx * (double(h[i]) - ym); }
    double slope = sxy / sxx, icpt = ym - slope * xm;
    double e[NC_NBIN]; bool sig[NC_NBIN];
    for (int i = 0; i < NC_NBIN; i++) {
      double base = std::max(slope * xc[i] + icpt, 0.0);
      e[i] = double(h[i]) - base;
      sig[i] = e[i] > NC_Z * std::sqrt(std::max(base, 1.0));
    }
    int last = -1, miss = 0;
    for (int i = 0; i < NC_NBIN; i++) {
      if (sig[i]) { last = i; miss = 0; }
      else { miss++; if (miss >= 3 || (last < 0 && i >= 2)) break; }
    }
    if (last < 0) { info[c].lam = 0.0; info[c].band = ss.tau[c]; info[c].n = 0; continue; }
    double ep[NC_NBIN], xe[NC_NBIN];
    for (int i = 0; i <= last; i++) { ep[i] = std::max(e[i], 0.0); xe[i] = xc[i] * ep[i]; }
    double lam = np_sum(xe, last + 1) / np_sum(ep, last + 1);
    double band = ss.tau[c] - k * lam;
    const float bandf = float(band);
    int64_t cnt = 0;
#pragma omp parallel for schedule(static) reduction(+ : cnt)
    for (size_t i = 0; i < n; i++) {
      if (label[i] != c || sat0[i] || !n9[i]) continue;
      if (m[i] / sc >= bandf) { sat[i] = 1; cnt++; }
    }
    info[c].lam = lam; info[c].band = band; info[c].n = cnt;
  }
}

}  // namespace v10l
}  // namespace libraw_enhanced
