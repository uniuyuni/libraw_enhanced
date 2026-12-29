// 太陽を明るくする処理。-ffp-contract=off・fast-math 無しが前提（inf の比較を使う）。
#pragma clang fp contract(off)
#ifdef __FAST_MATH__
#error "sun_glow.cpp must be compiled without fast-math"
#endif
#include "sun_glow.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

#include "highlight_v10l_ops.h"

namespace libraw_enhanced {
namespace sun_glow {
namespace {

// ---- 芯の選び方 ----
constexpr int64_t kMinCore = 200;             // 芯（3 色飽和）の画素数の下限
constexpr int64_t kMaxCoreWarm = 600000;      // これより大きい暖色の芯は触らない
constexpr int64_t kMaxCoreWhite = 1000000;    // 同じく白い芯
constexpr double kSizeGate[2] = {0.0025, 0.0045};  // 内接半径 ÷ 対角線：効き 0 → 1
constexpr int kPad = 64;                      // 成分の窓の余白
// ---- 芯の持ち上げ ----
constexpr double kEps = 1e-6;
constexpr double kRampGlare = 0.15;           // グレアの量を決める立ち上がり（芯の深さ τ）
constexpr double kRampVisible = 0.5;          // 見える芯の立ち上がり（柔らかい）
constexpr double kBetaGate[2] = {1.25, 0.2};  // 暖色の判定：復元で要る持ち上げの比
constexpr double kKnee = 1.08;
constexpr double kBright = 0.4;               // 局所色の標本の最低の明るさ（芯の縁の G に対する比）
constexpr double kNoiseFloor = 1e-3;
constexpr int64_t kKnownFallback = 200;
constexpr int kBlock = 8;                     // 局所色を解く粗い格子
constexpr double kHalf = 0.5;
constexpr double kColourOff[2] = {0.20, 0.30};  // 局所色との食い違い（log）：この間で元に戻す
constexpr double kDark[2] = {0.5, 0.25};        // 局所の明るさに対する比：同じく
constexpr double kFeather = 3.0;
constexpr double kFall[2] = {64.0, 32.0};       // 成分の外で復元前の画素へ寄せる幅
// ---- グレア ----
constexpr float kGlareAmount = 0.5f;
constexpr double kGlare[2][2] = {{0.6, 20.0}, {0.4, 80.0}};  // 重み、σ（画素）
constexpr double kGlarePad = 950;
constexpr double kGlareCut = 1e-3;     // 芯の明るさに対するこの比まで届かせる
constexpr double kGlareFade = 100.0;   // そこから 0 にするまでの幅
constexpr double kGlareRadius = 86.0;  // これより大きい芯はグレアの幅を広げる
constexpr float kTint = 0.5f;          // グレアの色：白と光源色の混合

double smoothstep(double t) {
  t = std::clamp(t, 0.0, 1.0);
  return t * t * (3 - 2 * t);
}

double median(std::vector<float>& v) {  // np.median と同じ（偶数個は中央 2 つの平均）
  if (v.empty()) return 0;
  const size_t k = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + k, v.end());
  if (v.size() % 2) return v[k];
  return 0.5 * (double(v[k]) + *std::max_element(v.begin(), v.begin() + k));
}

double percentile(std::vector<float> v, double p) {  // np.percentile（線形補間）
  const double at = p / 100 * double(v.size() - 1);
  const size_t k = size_t(at);
  std::nth_element(v.begin(), v.begin() + k, v.end());
  const double lo = v[k];
  if (k + 1 >= v.size()) return lo;
  return lo + (at - double(k)) * (*std::min_element(v.begin() + k + 1, v.end()) - lo);
}

// target が真の画素までの距離の 2 乗（どこにも無ければ inf）。
std::vector<float> distance2(int H, int W, const std::function<bool(size_t)>& target) {
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> out(size_t(H) * W);
  // 列：最も近い target までの縦の距離
#pragma omp parallel for schedule(static)
  for (int tx = 0; tx < (W + 63) / 64; tx++) {
    const int xs = tx * 64, xe = std::min(W, xs + 64);
    std::vector<float> run(xe - xs, inf);
    for (int y = 0; y < H; y++)
      for (int x = xs; x < xe; x++) {
        const size_t p = size_t(y) * W + x;
        out[p] = run[x - xs] = target(p) ? 0.f : run[x - xs] + 1.f;
      }
    std::fill(run.begin(), run.end(), inf);
    for (int y = H - 1; y >= 0; y--)
      for (int x = xs; x < xe; x++) {
        const size_t p = size_t(y) * W + x;
        run[x - xs] = out[p] == 0.f ? 0.f : run[x - xs] + 1.f;
        out[p] = std::min(out[p], run[x - xs]);
      }
  }
  // 行：放物線の下側の包絡（Felzenszwalb）
#pragma omp parallel
  {
    std::vector<int> v(W);
    std::vector<double> z(W + 1), f(W);
#pragma omp for schedule(static)
    for (int y = 0; y < H; y++) {
      float* row = &out[size_t(y) * W];
      int k = -1;
      for (int x = 0; x < W; x++) {
        f[x] = double(row[x]) * row[x];
        if (std::isinf(f[x])) continue;
        double s = -std::numeric_limits<double>::infinity();
        while (k >= 0) {
          const int q = v[k];
          s = ((f[x] + double(x) * x) - (f[q] + double(q) * q)) / (2.0 * (x - q));
          if (s > z[k]) break;
          k--;
        }
        if (k < 0) s = -std::numeric_limits<double>::infinity();
        v[++k] = x;
        z[k] = s;
      }
      if (k < 0) continue;  // この行から届く target が無い（全面に無い）
      for (int x = 0, j = 0; x < W; x++) {
        while (j < k && z[j + 1] < x) j++;
        row[x] = float(double(x - v[j]) * (x - v[j]) + f[v[j]]);
      }
    }
  }
  return out;
}

using Run = Component::Run;

// mask が真の画素の 4 連結のつながりを、行ごとの区間の集まりで返す。
std::vector<std::vector<Run>> connected(int H, int W, const std::function<bool(size_t)>& mask) {
  std::vector<std::vector<Run>> rows(H);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W;) {
      const size_t row = size_t(y) * W;
      while (x < W && !mask(row + x)) x++;
      const int x0 = x;
      while (x < W && mask(row + x)) x++;
      if (x > x0) rows[y].push_back({y, x0, x});
    }
  std::vector<size_t> first(H + 1, 0);
  for (int y = 0; y < H; y++) first[y + 1] = first[y] + rows[y].size();
  std::vector<size_t> parent(first[H]);
  std::iota(parent.begin(), parent.end(), size_t(0));
  auto root = [&](size_t i) {
    while (parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (int y = 1; y < H; y++) {
    const auto &up = rows[y - 1], &here = rows[y];
    for (size_t a = 0, b = 0; a < up.size() && b < here.size();) {
      if (up[a].x0 < here[b].x1 && here[b].x0 < up[a].x1) {
        const size_t ra = root(first[y - 1] + a), rb = root(first[y] + b);
        parent[std::max(ra, rb)] = std::min(ra, rb);
      }
      if (up[a].x1 < here[b].x1) a++; else b++;
    }
  }
  std::vector<std::vector<Run>> out;
  std::vector<size_t> id(parent.size());
  for (int y = 0; y < H; y++)
    for (size_t j = 0; j < rows[y].size(); j++) {
      const size_t i = first[y] + j, r = root(i);
      if (r == i) { id[i] = out.size(); out.emplace_back(); }
      out[id[r]].push_back(rows[y][j]);
    }
  return out;
}

// 重みつきの 5 点の格子。画素 p は、diagonal[p]·x[p] − Σ 結合·（隣の x）。
// 使わない画素は対角も結合も 0。前後に 1 行ずつ余白を持ち、端の判定無しで隣を読める。
struct Grid {
  int h, w;
  std::vector<double> diagonal, right, down, x, rhs, left_over;  // right・down：右・下の隣との結合
  Grid(int h, int w) : h(h), w(w) {
    for (auto* v : {&diagonal, &right, &down, &x, &rhs, &left_over}) v->assign(size_t(h + 2) * w + 2, 0.0);
  }
  size_t at(int y, int x) const { return size_t(y + 1) * w + 1 + x; }
  double multiply(const std::vector<double>& v, size_t p) const {
    return diagonal[p] * v[p] - right[p] * v[p + 1] - right[p - 1] * v[p - 1] - down[p] * v[p + w] - down[p - w] * v[p - w];
  }
  template <class F> void each_row(F f) const {
#pragma omp parallel for schedule(static) if (size_t(h) * w > 20000)
    for (int y = 0; y < h; y++) f(at(y, 0), at(y, 0) + w);
  }
  void residual() {
    each_row([&](size_t a, size_t b) { for (size_t p = a; p < b; p++) left_over[p] = rhs[p] - multiply(x, p); });
  }
  void smooth() {
    residual();
    each_row([&](size_t a, size_t b) { for (size_t p = a; p < b; p++) if (diagonal[p] > 0) x[p] += 0.8 * left_over[p] / diagonal[p]; });
  }
};

// 2×2 画素を 1 つにまとめた格子
Grid coarser(const Grid& g) {
  Grid c((g.h + 1) / 2, (g.w + 1) / 2);
  for (int y = 0; y < g.h; y++)
    for (int x = 0; x < g.w; x++) {
      const size_t p = g.at(y, x), q = c.at(y / 2, x / 2);
      c.diagonal[q] += g.diagonal[p];
      if (x % 2) c.right[q] += g.right[p]; else c.diagonal[q] -= 2 * g.right[p];
      if (y % 2) c.down[q] += g.down[p]; else c.diagonal[q] -= 2 * g.down[p];
    }
  return c;
}

// levels[i].rhs に対する近似解を levels[i].x に作る（対称な多重格子の 1 巡。共役勾配法の前処理）
void multigrid_cycle(std::vector<Grid>& levels, size_t i) {
  Grid& g = levels[i];
  std::fill(g.x.begin(), g.x.end(), 0.0);
  const int sweeps = i + 1 == levels.size() ? 8 : 2;
  for (int k = 0; k < sweeps; k++) g.smooth();
  if (i + 1 == levels.size()) return;
  Grid& c = levels[i + 1];
  g.residual();
  std::fill(c.rhs.begin(), c.rhs.end(), 0.0);
#pragma omp parallel for schedule(static) if (size_t(g.h) * g.w > 20000)
  for (int y = 0; y < c.h; y++)
    for (int fy = 2 * y; fy < std::min(2 * y + 2, g.h); fy++)
      for (int x = 0; x < g.w; x++) c.rhs[c.at(y, x / 2)] += g.left_over[g.at(fy, x)];
  multigrid_cycle(levels, i + 1);
#pragma omp parallel for schedule(static) if (size_t(g.h) * g.w > 20000)
  for (int y = 0; y < g.h; y++)
    for (int x = 0; x < g.w; x++)
      if (g.diagonal[g.at(y, x)] > 0) g.x[g.at(y, x)] += 1.8 * c.x[c.at(y / 2, x / 2)];  // まとめた格子の解は小さめに出る
  for (int k = 0; k < sweeps; k++) g.smooth();
}

// unknown の画素で 5 点の Laplace 方程式 degree·φ − Σ（隣の unknown の φ）＝ rhs を解く。
// degree・rhs・戻り値は unknown の画素だけ意味を持つ（面と同じ並び）。
std::vector<double> solve_laplace(int H, int W, const std::vector<uint8_t>& unknown, const std::vector<uint8_t>& degree,
                                  const std::vector<double>& rhs) {
  std::vector<double> out(size_t(H) * W, 0.0);
  std::vector<Grid> levels;
  levels.emplace_back(H, W);
  double target = 0;
  {
    Grid& g = levels[0];
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        const size_t p = size_t(y) * W + x, q = g.at(y, x);
        if (!unknown[p]) continue;
        g.diagonal[q] = degree[p];
        g.right[q] = x + 1 < W && unknown[p + 1];
        g.down[q] = y + 1 < H && unknown[p + W];
        g.rhs[q] = rhs[p];
        target = std::max(target, std::abs(rhs[p]));
      }
  }
  if (target == 0) return out;
  target *= 1e-6;
  while (std::max(levels.back().h, levels.back().w) > 2) levels.push_back(coarser(levels.back()));
  Grid& g = levels[0];   // 前処理では rhs に残差、x に補正が入る
  const size_t n = g.rhs.size();
  std::vector<double> x(n, 0.0), s(n, 0.0), q(n, 0.0);
  double rz = 0;
  for (int it = 0; it < 500; it++) {
    multigrid_cycle(levels, 0);
    double next = 0;
#pragma omp parallel for schedule(static) reduction(+ : next)
    for (size_t p = 0; p < n; p++) next += g.rhs[p] * g.x[p];
    if (!(next > 0)) break;
    const double b = it ? next / rz : 0.0;
    rz = next;
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < n; p++) s[p] = g.x[p] + b * s[p];
    double sq = 0, worst = 0;
#pragma omp parallel for schedule(static) reduction(+ : sq)
    for (int y = 0; y < H; y++)
      for (size_t p = g.at(y, 0); p < g.at(y, 0) + W; p++) { q[p] = g.multiply(s, p); sq += s[p] * q[p]; }
    const double a = rz / sq;
#pragma omp parallel for schedule(static) reduction(max : worst)
    for (size_t p = 0; p < n; p++) {
      x[p] += a * s[p];
      g.rhs[p] -= a * q[p];
      worst = std::max(worst, std::abs(g.rhs[p]));
    }
    if (worst <= target) break;
  }
  for (int y = 0; y < H; y++) std::copy_n(&x[g.at(y, 0)], W, &out[size_t(y) * W]);
  return out;
}

// 標本の画素から、間を滑らかに（調和関数で）埋めた面。粗い格子で解き、双一次で読む。
class SmoothField {
 public:
  SmoothField() = default;
  SmoothField(int H, int W, const std::vector<uint8_t>& known, const std::function<double(size_t)>& value)
      : W_(W), h_((H + kBlock - 1) / kBlock), w_((W + kBlock - 1) / kBlock), v_(size_t(h_) * w_, 0.0) {
    std::vector<uint8_t> unknown(v_.size(), 0);
#pragma omp parallel for schedule(static)
    for (int by = 0; by < h_; by++)
      for (int bx = 0; bx < w_; bx++) {
        double sum = 0;
        int n = 0;
        for (int y = by * kBlock; y < std::min(H, (by + 1) * kBlock); y++)
          for (int x = bx * kBlock; x < std::min(W, (bx + 1) * kBlock); x++) {
            const size_t p = size_t(y) * W + x;
            if (known[p]) { sum += value(p); n++; }
          }
        const size_t b = size_t(by) * w_ + bx;
        if (n) v_[b] = sum / n; else unknown[b] = 1;
      }
    const size_t n_unknown = size_t(std::count(unknown.begin(), unknown.end(), uint8_t(1)));
    if (n_unknown == 0 || n_unknown == v_.size()) return;
    std::vector<uint8_t> degree(v_.size(), 0);
    std::vector<double> rhs(v_.size(), 0.0);
    for (int y = 0; y < h_; y++)
      for (int x = 0; x < w_; x++) {
        const size_t p = size_t(y) * w_ + x;
        if (!unknown[p]) continue;
        auto side = [&](bool inside, size_t q) {
          if (!inside) return;
          degree[p]++;
          if (!unknown[q]) rhs[p] += v_[q];
        };
        side(y > 0, p - w_); side(x > 0, p - 1); side(x + 1 < w_, p + 1); side(y + 1 < h_, p + w_);
      }
    const std::vector<double> solved = solve_laplace(h_, w_, unknown, degree, rhs);
    for (size_t p = 0; p < v_.size(); p++) if (unknown[p]) v_[p] = solved[p];
  }
  // 1 行分の値（画素の解像度）
  void row(int y, std::vector<double>& out) const {
    out.resize(W_);
    const auto [y0, y1, ty] = place(y, h_);
    const double *a = &v_[size_t(y0) * w_], *b = &v_[size_t(y1) * w_];
    for (int x = 0; x < W_; x++) {
      const auto [x0, x1, tx] = place(x, w_);
      out[x] = (a[x0] * (1 - tx) + a[x1] * tx) * (1 - ty) + (b[x0] * (1 - tx) + b[x1] * tx) * ty;
    }
  }

 private:
  struct Place { int i0, i1; double t; };
  static Place place(int i, int n) {
    if (n <= 1) return {0, 0, 0.0};
    const double c = std::clamp((i - (kBlock - 1) / 2.0) / kBlock, 0.0, double(n - 1));
    const int i0 = std::min(int(c), n - 2);
    return {i0, i0 + 1, c - i0};
  }
  int W_ = 0, h_ = 0, w_ = 0;
  std::vector<double> v_;
};

// ---------------------------------------------------------------- 成分 1 つの持ち上げ
struct Lift {
  Lifted info;
  int h = 0, w = 0;
  std::vector<uint8_t> comp, touched;  // touched：書き換える画素
  std::vector<float> rgb;              // 窓の新しい画素（touched だけ）
  std::vector<float> glare_source;     // グレアの元の明るさ（増えた G）
  std::array<float, 3> tint{{1, 1, 1}};
};

// 芯の深さ τ（0〜1）。明るい画素に接する縁から −∇²φ＝1 を解き、小片ごとに最大で割る。
// only が 0 以上なら、その画素を含む小片だけ。
std::vector<float> core_depth(int h, int w, const std::vector<uint8_t>& core, const std::vector<uint8_t>& edge, int64_t only) {
  std::vector<uint8_t> unknown(core.size(), 0), degree(core.size(), 0);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const size_t p = size_t(y) * w + x;
      if (!core[p]) continue;
      degree[p] = (y > 0 && core[p - w]) + (x > 0 && core[p - 1]) + (x + 1 < w && core[p + 1]) + (y + 1 < h && core[p + w]);
      unknown[p] = !edge[p];
    }
  const auto pieces = connected(h, w, [&](size_t p) { return core[p] != 0; });
  std::vector<uint8_t> solved(pieces.size(), 0);
  for (size_t i = 0; i < pieces.size(); i++) {
    bool has_edge = false, chosen = only < 0;
    for (const Run& r : pieces[i])
      for (int x = r.x0; x < r.x1; x++) {
        const size_t p = size_t(r.y) * w + x;
        has_edge |= edge[p] != 0;
        chosen |= int64_t(p) == only;
      }
    solved[i] = has_edge && chosen;
    if (solved[i]) continue;
    for (const Run& r : pieces[i]) std::fill_n(&unknown[size_t(r.y) * w + r.x0], r.x1 - r.x0, uint8_t(0));
  }
  const std::vector<double> phi = solve_laplace(h, w, unknown, degree, std::vector<double>(core.size(), 1.0));
  std::vector<float> tau(core.size(), 0.f);
  for (size_t i = 0; i < pieces.size(); i++) {
    if (!solved[i]) continue;
    double top = 0;
    for (const Run& r : pieces[i])
      for (int x = r.x0; x < r.x1; x++) top = std::max(top, phi[size_t(r.y) * w + x]);
    if (top <= 0) continue;
    for (const Run& r : pieces[i])
      for (int x = r.x0; x < r.x1; x++) tau[size_t(r.y) * w + x] = float(phi[size_t(r.y) * w + x] / top);
  }
  return tau;
}

// 成分 1 つを持ち上げる。only（窓の中の画素番号）が 0 以上なら白い太陽：暖色の判定をせず、その画素を含む芯だけを持ち上げる。
// 条件に合わなければ false。image は読むだけ。
bool lift_component(const Component& c, const uint8_t* clip, const float* image, int W, double strength_ev, int64_t only,
                    Lift& out) {
  const int h = c.y1 - c.y0, w = c.x1 - c.x0;
  const size_t n = size_t(h) * w;
  const bool white = only >= 0;
  const std::vector<float>& b = c.before;
  std::vector<uint8_t> bits(n), comp(n, 0), core(n, 0);
  std::vector<float> e(n * 3), G(n);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < h; y++) {
    std::copy_n(clip + size_t(c.y0 + y) * W + c.x0, w, &bits[size_t(y) * w]);
    std::copy_n(image + (size_t(c.y0 + y) * W + c.x0) * 3, size_t(w) * 3, &e[size_t(y) * w * 3]);
  }
  int64_t clipped[3] = {0, 0, 0};
  for (const Run& r : c.runs)
    for (int x = r.x0; x < r.x1; x++) {
      const size_t p = size_t(r.y - c.y0) * w + x - c.x0;
      comp[p] = 1;
      core[p] = bits[p] == 7;
      for (int k = 0; k < 3; k++) clipped[k] += bits[p] >> k & 1;
    }
  // 飽和した G は、復元で持ち上がった値ではなく復元前の台の高さで見る
  auto plateau = [&](size_t p) { return std::max(b[p * 3 + 1], 0.5f * (b[p * 3] + b[p * 3 + 2])); };
  auto read_green = [&] {
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < n; p++) {
      const float g = comp[p] && (bits[p] & 2) ? std::min(e[p * 3 + 1], plateau(p)) : e[p * 3 + 1];
      G[p] = std::max(g, float(kEps));
    }
  };
  read_green();

  // 飽和がいちばん狭いチャンネル m の頭打ちの高さから、芯に要る持ち上げの比 β を測る
  const int m = int(std::min_element(clipped, clipped + 3) - clipped);
  std::vector<float> list;
  for (size_t p = 0; p < n; p++) if (core[p]) list.push_back(b[p * 3 + m]);
  const double level = median(list);
  std::vector<uint8_t> sample(n), known(n);
  auto log_ratio = [&](int k) {
    return [&, k](size_t p) { return std::log(std::max(double(e[p * 3 + k]), kEps) / G[p]); };
  };
  auto find_samples = [&] {
    const float floor = float(kNoiseFloor * level);
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < n; p++) sample[p] = !bits[p] && e[p * 3] > floor && e[p * 3 + 1] > floor && e[p * 3 + 2] > floor;
  };
  auto measure_beta = [&] {
    SmoothField f;
    if (m != 1) f = SmoothField(h, w, sample, log_ratio(m));
    list.clear();
    std::vector<double> row(w, 0.0);
    for (int y = 0; y < h; y++) {
      if (m != 1) f.row(y, row);
      for (int x = 0; x < w; x++) {
        const size_t p = size_t(y) * w + x;
        if (core[p]) list.push_back(float(level / std::exp(row[x]) / G[p]));
      }
    }
    return median(list);
  };
  double edge_green = 0;
  auto find_known = [&] {  // 局所色を測ってよい明るい画素。1 つも無ければ false
    list.clear();
    for (size_t p = 0; p < n; p++) if (comp[p] && (bits[p] & 2)) list.push_back(G[p]);
    edge_green = median(list);
    int64_t count = 0;
#pragma omp parallel for schedule(static) reduction(+ : count)
    for (size_t p = 0; p < n; p++) {
      known[p] = sample[p] && G[p] >= kBright * edge_green;
      count += known[p];
    }
    if (count > 0 && count < kKnownFallback) known = sample;
    return count > 0;
  };
  find_samples();
  double gate = c.size_gate;
  if (!white) gate *= smoothstep((measure_beta() - kBetaGate[0]) / kBetaGate[1]);
  if (gate <= 0 || !find_known()) return false;

  // 成分のすぐ外は、復元前の画素へ寄せる
  out.touched = comp;
  {
    const std::vector<float> here = distance2(h, w, [&](size_t p) { return comp[p] != 0; });
    const std::vector<float> any = distance2(h, w, [&](size_t p) { return bits[p] != 0; });
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < n; p++) {
      if (bits[p] || here[p] > any[p]) continue;  // 別の成分の方が近い
      const double t = std::clamp((kFall[0] - std::sqrt(double(here[p]))) / kFall[1], 0.0, 1.0) * gate;
      if (t <= 0) continue;
      out.touched[p] = 1;
      for (int k = 0; k < 3; k++) e[p * 3 + k] = float(e[p * 3 + k] + t * (double(b[p * 3 + k]) - e[p * 3 + k]));
    }
  }
  read_green();
  find_samples();
  const double knee = std::clamp(2 * kKnee / measure_beta() - 1, 0.2, 1.0);
  if (!find_known()) return false;
  const SmoothField lu(h, w, known, log_ratio(0)), lv(h, w, known, log_ratio(2));
  const SmoothField local_log(h, w, sample, [&](size_t p) { return std::log(double(G[p])); });

  // 芯の縁：明るい画素に接する芯の画素
  std::vector<uint8_t> edge(n, 0);
  auto bright = [&](size_t p) { return !core[p] && G[p] > kHalf * edge_green; };
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const size_t p = size_t(y) * w + x;
      edge[p] = core[p] && ((y > 0 && bright(p - w)) || (x > 0 && bright(p - 1)) || (x + 1 < w && bright(p + 1)) || (y + 1 < h && bright(p + w)));
    }
  const std::vector<float> tau = core_depth(h, w, core, edge, only);

  // 測れている色や明るさが局所と食い違う所（電線・小さな暗い物）は元のまま残す：keep
  std::vector<float> keep(n, 0.f);
  const std::vector<float> inside2 = distance2(h, w, [&](size_t p) { return !comp[p]; });
#pragma omp parallel
  {
    std::vector<double> u, v, l;
#pragma omp for schedule(static)
    for (int y = 0; y < h; y++) {
      lu.row(y, u); lv.row(y, v); local_log.row(y, l);
      for (int x = 0; x < w; x++) {
        const size_t p = size_t(y) * w + x;
        if (!comp[p]) continue;
        auto off = [&](int k, double local) {
          if (bits[p] & (2 | 1 << k)) return 0.0;
          return std::abs(std::log(std::max(double(b[p * 3 + k]), kEps) / std::max(double(b[p * 3 + 1]), kEps)) - local);
        };
        const double colour = smoothstep((std::max(off(0, u[x]), off(2, v[x])) - kColourOff[0]) / (kColourOff[1] - kColourOff[0]));
        const double dark = smoothstep((kDark[0] - std::exp(std::log(double(G[p])) - l[x])) / (kDark[0] - kDark[1]));
        keep[p] = float(std::max(colour, dark));
      }
    }
  }

  out.rgb = e;
  out.glare_source.assign(n, 0.f);
  const double lift = strength_ev * std::log(2.0);
#pragma omp parallel
  {
    std::vector<double> u, v;
#pragma omp for schedule(static)
    for (int y = 0; y < h; y++) {
      lu.row(y, u); lv.row(y, v);
      const float* old_row = image + (size_t(c.y0 + y) * W + c.x0) * 3;
      for (int x = 0; x < w; x++) {
        const size_t p = size_t(y) * w + x;
        if (!comp[p]) {
          if (out.touched[p]) out.glare_source[p] = std::max(e[p * 3 + 1] - old_row[x * 3 + 1], 0.f);
          continue;
        }
        double around = 0;
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++)
            around += keep[size_t(std::clamp(y + dy, 0, h - 1)) * w + std::clamp(x + dx, 0, w - 1)];
        const double weight = gate * (1 - std::min(1.0, std::max(double(keep[p]), around / 9)))
                              * std::min(1.0, std::sqrt(double(inside2[p])) / kFeather);
        double g = G[p];
        if (bits[p] & 2) {  // 飽和した G：頭打ちの高さを局所色で G に直し、上の端をなだらかにする
          const double t = std::min(double(b[p * 3 + m]), level) / level;
          const double s = knee < 1 ? std::clamp((t - knee) / (1 - knee), 0.0, 1.0) : 0.0;
          const double bent = t < knee || knee >= 1 ? std::clamp(t, 0.0, 1.0) : knee + (1 - knee) * (s - 0.5 * s * s);
          g = level / std::exp(m == 0 ? u[x] : m == 2 ? v[x] : 0.0) * bent;
        }
        float* res = &out.rgb[p * 3];
        const float before_g = bits[p] & 2 ? std::min(old_row[x * 3 + 1], plateau(p)) : old_row[x * 3 + 1];
        auto mix = [&](int k, double value) { return float(e[p * 3 + k] + weight * (value - e[p * 3 + k])); };
        float source = 0;
        if (core[p]) {
          // 縁から中心へ 0 → 1。明るさは最大 strength_ev、色は中心ほど白へ
          const double seen = smoothstep(std::min(1.0, tau[p] / kRampVisible));
          const double glare = white ? seen : smoothstep(std::min(1.0, tau[p] / kRampGlare));
          const double lifted = g * std::exp(lift * seen);
          res[0] = mix(0, lifted * std::exp((1 - seen) * u[x]));
          res[1] = mix(1, lifted);
          res[2] = mix(2, lifted * std::exp((1 - seen) * v[x]));
          source = mix(1, g * std::exp(lift * glare));
        } else {
          double r = g * std::exp(u[x]), bl = g * std::exp(v[x]);
          if (!(bits[p] & 2)) {  // G が測れていれば、飽和した R・B は復元の値を下回らない
            if (bits[p] & 1) r = std::max(r, double(e[p * 3]));
            if (bits[p] & 4) bl = std::max(bl, double(e[p * 3 + 2]));
          }
          res[0] = mix(0, r);
          res[1] = source = mix(1, g);
          res[2] = mix(2, bl);
        }
        out.glare_source[p] = std::max(source - before_g, 0.f);
      }
    }
  }

  // グレアの色：芯のすぐ外（3 画素以内）の局所色と白の間
  std::vector<uint8_t> ring = core;
  for (int pass = 0; pass < 3; pass++) {
    const std::vector<uint8_t> from = ring;
#pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        const size_t p = size_t(y) * w + x;
        ring[p] = from[p] || (y > 0 && from[p - w]) || (x > 0 && from[p - 1]) || (x + 1 < w && from[p + 1]) || (y + 1 < h && from[p + w]);
      }
  }
  std::vector<float> us, vs, uc, vc;
  std::vector<double> u, v;
  for (int y = 0; y < h; y++) {
    lu.row(y, u); lv.row(y, v);
    for (int x = 0; x < w; x++) {
      const size_t p = size_t(y) * w + x;
      if (core[p]) { uc.push_back(float(u[x])); vc.push_back(float(v[x])); }
      else if (ring[p] && comp[p]) { us.push_back(float(u[x])); vs.push_back(float(v[x])); }
    }
  }
  out.tint = {(1 - kTint) + kTint * float(std::exp(median(us.empty() ? uc : us))), 1.f,
              (1 - kTint) + kTint * float(std::exp(median(vs.empty() ? vc : vs)))};
  out.info = {white, c.y0, c.x0, c.y1, c.x1, c.r_in, gate};
  out.h = h; out.w = w;
  out.comp = std::move(comp);
  return true;
}

// ---------------------------------------------------------------- グレア
struct Glare {
  int y0 = 0, x0 = 0, h = 0, w = 0;
  std::vector<float> light;            // 足す明るさ（色を掛ける前）
  std::array<float, 3> tint{{1, 1, 1}};
};

// 外側 0 のガウスぼかし。σ が大きければ縮小して計算する。
void add_blur(const std::vector<float>& src, int h, int w, double sigma, float weight, std::vector<float>& sum) {
  int f = 1;
  if (sigma > 40) for (f = 4; sigma / f > 40 && std::min(h, w) / (f * 2) > 0;) f *= 2;
  f = std::min({f, h, w});
  const int sh = h / f, sw = w / f;
  const double s = sigma / f;
  const std::vector<float> kernel = v10l::gaussian_kernel_f32(int(std::nearbyint(s * 8 + 1)) | 1, s);
  std::vector<float> small(size_t(sh) * sw), blurred(small.size());
  if (f == 1) small = src;
  else v10l::resize_area(src.data(), h, w, small.data(), sh, sw);
  v10l::gaussian_blur(small.data(), sh, sw, kernel, true, blurred.data());
  if (f > 1) {
    small.resize(src.size());
    v10l::resize_linear(blurred.data(), sh, sw, small.data(), h, w);
    blurred.swap(small);
  }
#pragma omp parallel for schedule(static)
  for (size_t p = 0; p < sum.size(); p++) sum[p] += weight * blurred[p];
}

Glare make_glare(const Lift& l, int H, int W, double core_level) {
  Glare g;
  g.tint = l.tint;
  int y0 = H, x0 = W, y1 = 0, x1 = 0;
  for (int y = 0; y < l.h; y++)
    for (int x = 0; x < l.w; x++)
      if (l.glare_source[size_t(y) * l.w + x] > 1e-6f) {
        y0 = std::min(y0, l.info.y0 + y); y1 = std::max(y1, l.info.y0 + y + 1);
        x0 = std::min(x0, l.info.x0 + x); x1 = std::max(x1, l.info.x0 + x + 1);
      }
  if (y1 <= y0) return g;
  const double wide = std::max(1.0, l.info.r_in / kGlareRadius);
  const int pad = int(kGlarePad * wide);
  g.y0 = std::max(y0 - pad, 0); g.x0 = std::max(x0 - pad, 0);
  g.h = std::min(y1 + pad, H) - g.y0; g.w = std::min(x1 + pad, W) - g.x0;
  std::vector<float> source(size_t(g.h) * g.w, 0.f);
  for (int y = 0; y < l.h; y++)
    for (int x = 0; x < l.w; x++) {
      const int gy = l.info.y0 + y - g.y0, gx = l.info.x0 + x - g.x0;
      if (gy >= 0 && gy < g.h && gx >= 0 && gx < g.w) source[size_t(gy) * g.w + gx] = l.glare_source[size_t(y) * l.w + x];
    }
  g.light.assign(source.size(), 0.f);
  for (const auto& part : kGlare) add_blur(source, g.h, g.w, part[1] * wide, float(part[0]), g.light);

  // 光が芯の明るさの kGlareCut 倍を下回る距離から、kGlareFade 画素かけて 0 にする
  std::vector<float> d = distance2(g.h, g.w, [&](size_t p) { return source[p] > 1e-4f; });
  float far = 0;
#pragma omp parallel for schedule(static) reduction(max : far)
  for (size_t p = 0; p < d.size(); p++) {
    d[p] = std::isinf(d[p]) ? 0.f : std::sqrt(d[p]);
    g.light[p] *= kGlareAmount;
    far = std::max(far, d[p]);
  }
  std::vector<float> peak(size_t(far) + 2, 0.f);
  for (size_t p = 0; p < d.size(); p++) peak[size_t(d[p])] = std::max(peak[size_t(d[p])], g.light[p]);
  size_t reach = peak.size();
  while (reach > 0 && peak[reach - 1] < kGlareCut * core_level) reach--;
#pragma omp parallel for schedule(static)
  for (size_t p = 0; p < d.size(); p++) g.light[p] *= float(smoothstep((double(reach) + kGlareFade - d[p]) / kGlareFade));
  return g;
}

// ---------------------------------------------------------------- 白い太陽の位置（1/4 の画像で、明るさの勾配と光条の線を投票する）
constexpr int kQuarter = 4, kCell = 2, kDirections = 12, kMaxCandidates = 8;
constexpr int64_t kMinCandidate = 3000;   // 等倍の画素
constexpr double kSunDeg = 0.267, kDiagonal35 = 43.27;
constexpr double kGradSigma = 12.0;
constexpr float kSatMargin = 3;
constexpr size_t kMaxVotes = 200000;

struct Quarter {
  int h, w;
  const std::vector<float>& green;
  const std::vector<uint8_t>& any;
};

std::vector<float> scipy_kernel(double sigma) {
  const int r = int(4 * sigma + 0.5);
  std::vector<float> k(2 * r + 1);
  double sum = 0;
  for (int i = -r; i <= r; i++) sum += std::exp(-0.5 * i * i / (sigma * sigma));
  for (int i = -r; i <= r; i++) k[i + r] = float(std::exp(-0.5 * i * i / (sigma * sigma)) / sum);
  return k;
}

// 飽和していない画素だけのガウスぼかし。share は飽和していない割合。
std::vector<float> masked_blur(const Quarter& q, const std::vector<float>& a, double sigma, std::vector<float>* share) {
  std::vector<float> in(a.size()), free(a.size()), num(a.size()), den(a.size());
  for (size_t p = 0; p < a.size(); p++) { free[p] = q.any[p] ? 0.f : 1.f; in[p] = q.any[p] ? 0.f : a[p]; }
  const std::vector<float> k = scipy_kernel(sigma);
  v10l::gaussian_blur(in.data(), q.h, q.w, k, false, num.data());
  v10l::gaussian_blur(free.data(), q.h, q.w, k, false, den.data());
  for (size_t p = 0; p < a.size(); p++) num[p] /= std::max(den[p], 1e-4f);
  if (share) *share = std::move(den);
  return num;
}

void gradient(const std::vector<float>& a, int h, int w, std::vector<float>& gy, std::vector<float>& gx) {  // np.gradient
  gy.resize(a.size()); gx.resize(a.size());
#pragma omp parallel for schedule(static)
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const int ya = std::max(y - 1, 0), yb = std::min(y + 1, h - 1), xa = std::max(x - 1, 0), xb = std::min(x + 1, w - 1);
      const size_t p = size_t(y) * w + x;
      gy[p] = (a[size_t(yb) * w + x] - a[size_t(ya) * w + x]) / std::max(yb - ya, 1);
      gx[p] = (a[size_t(y) * w + xb] - a[size_t(y) * w + xa]) / std::max(xb - xa, 1);
    }
}

// 線らしさの強さと向き
void find_rays(const Quarter& q, double r_sun_q, std::vector<float>& strength, std::vector<float>& angle) {
  std::vector<float> l(q.green.size()), gy, gx, gyy, gyx, gxy, gxx;
  for (size_t p = 0; p < l.size(); p++) l[p] = std::log(q.green[p]);
  strength.assign(l.size(), 0.f);
  angle.assign(l.size(), 0.f);
  for (const double mul : {1.0, 2.0}) {
    const double sigma = std::max(2.0, mul * r_sun_q);
    gradient(masked_blur(q, l, sigma, nullptr), q.h, q.w, gy, gx);
    gradient(gy, q.h, q.w, gyy, gyx);
    gradient(gx, q.h, q.w, gxy, gxx);
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < l.size(); p++) {
      const float mean = (gxx[p] + gyy[p]) / 2, half = (gxx[p] - gyy[p]) / 2, spread = std::sqrt(half * half + gxy[p] * gxy[p]);
      const float lo = mean - spread, hi = mean + spread;
      if (!(lo < 0 && -lo > 2 * std::abs(hi))) continue;
      const float s = float(-lo * sigma * sigma);
      if (s <= strength[p]) continue;
      strength[p] = s;
      angle[p] = 0.5f * std::atan2(2 * gxy[p], gxx[p] - gyy[p]);
    }
  }
}

struct Peak {
  bool ok = false;
  std::string why;
  double y = 0, x = 0;     // 等倍の画素
  double cy = 0, cx = 0;   // まとめに使う位置（山が広ければ重心）
  double radius = 0;       // 半値の範囲の等価半径（等倍の画素）
};

// strength の大きい画素から angle の向きに線を引き、最も重なる点を芯の近くで探す
Peak vote(const Quarter& q, const std::vector<uint8_t>& use, const std::vector<float>& strength, const std::vector<float>& angle,
          bool strongest, const std::vector<uint8_t>& near, const std::vector<uint8_t>& core, const std::vector<float>& core_depth2,
          double r_sun) {
  Peak out;
  std::vector<int> at;
  std::vector<float> weight;
  for (size_t p = 0; p < use.size(); p++) if (use[p] && strength[p] > 0) { at.push_back(int(p)); weight.push_back(strength[p]); }
  if (at.empty()) { out.why = "no_sample"; return out; }
  const float cap = float(percentile(weight, 95));
  std::vector<size_t> pick(at.size());
  std::iota(pick.begin(), pick.end(), size_t(0));
  if (pick.size() > kMaxVotes) {
    if (strongest) {
      std::nth_element(pick.begin(), pick.begin() + kMaxVotes, pick.end(), [&](size_t a, size_t b) {
        return weight[a] != weight[b] ? weight[a] > weight[b] : a < b; });
      pick.resize(kMaxVotes);
    } else {  // まんべんなく間引く（番号を混ぜた値で選ぶ。毎回同じ結果）
      const double share = double(kMaxVotes) / double(pick.size()) * 4294967296.0;
      pick.erase(std::remove_if(pick.begin(), pick.end(), [&](size_t i) {
        uint32_t v = uint32_t(i) * 2654435761u; v ^= v >> 15; v *= 2246822519u; v ^= v >> 13;
        return double(v) >= share; }), pick.end());
    }
  }
  const int ah = q.h / kCell + 1, aw = q.w / kCell + 1, reach = int(0.35 * std::hypot(q.h, q.w));
  std::vector<std::vector<size_t>> by_direction(kDirections);
  for (size_t i : pick) {
    double turn = std::fmod(double(angle[at[i]]), M_PI);
    if (turn < 0) turn += M_PI;
    by_direction[int(turn / M_PI * kDirections) % kDirections].push_back(i);
  }
  const size_t cells = size_t(ah) * aw;
  std::vector<std::vector<float>> votes(kDirections, std::vector<float>(cells, 0.f));
#pragma omp parallel for schedule(dynamic, 1)
  for (int k = 0; k < kDirections; k++)
    for (size_t i : by_direction[k]) {
      const float py = float(at[i] / q.w), px = float(at[i] % q.w), a = angle[at[i]], v = std::min(weight[i], cap);
      const float dy = std::sin(a), dx = std::cos(a);
      auto line = [&](int from, int to) {
        for (int t = from; t < to; t += kCell) {
          const int y = int((py + dy * t) / kCell), x = int((px + dx * t) / kCell);
          if (y >= 0 && y < ah && x >= 0 && x < aw) votes[k][size_t(y) * aw + x] += v;
        }
      };
      line(-reach, -7);
      line(8, reach + 1);
    }
  const std::vector<float> kernel = scipy_kernel(2.0);
  std::vector<float> score(cells, 0.f), tmp(cells);
  for (auto& plane : votes) {
    v10l::gaussian_blur(plane.data(), ah, aw, kernel, false, tmp.data());
    plane.swap(tmp);
    for (size_t p = 0; p < cells; p++) score[p] += std::sqrt(std::max(plane[p], 0.f));
  }
  std::vector<float> positive;
  for (size_t p = 0; p < cells; p++) {
    score[p] = near[p] ? score[p] * score[p] / kDirections : 0.f;
    if (score[p] > 0) positive.push_back(score[p]);
  }
  const size_t top = size_t(std::max_element(score.begin(), score.end()) - score.begin());
  const double peak = score[top];
  if (peak <= 0) { out.why = "no_sample"; return out; }
  const int iy = int(top / aw), ix = int(top % aw);
  double second = 0;
  for (int y = 0; y < ah; y++)
    for (int x = 0; x < aw; x++)
      if (std::hypot(y - iy, x - ix) > 0.08 * std::hypot(ah, aw)) second = std::max(second, double(score[size_t(y) * aw + x]));
  float most = 0;
  for (const auto& plane : votes) most = std::max(most, plane[top]);
  int directions = 0;
  for (const auto& plane : votes) directions += plane[top] > 0.25f * most;

  // 半値の範囲（山の頂点を含むつながり）
  double count = 0, sum = 0, sy = 0, sx = 0;
  std::vector<uint8_t> half(cells, 0);
  for (const auto& region : connected(ah, aw, [&](size_t p) { return near[p] && score[p] >= 0.5 * peak; })) {
    if (std::none_of(region.begin(), region.end(), [&](const Run& r) { return r.y == iy && r.x0 <= ix && ix < r.x1; })) continue;
    for (const Run& r : region)
      for (int x = r.x0; x < r.x1; x++) {
        const size_t p = size_t(r.y) * aw + x;
        half[p] = 1;
        count++; sum += score[p]; sy += double(score[p]) * r.y; sx += double(score[p]) * x;
      }
  }
  const auto quarter_index = [&](int y, int x) {
    return size_t(std::min(y * kCell, q.h - 1)) * q.w + std::min(x * kCell, q.w - 1); };
  const size_t qp = quarter_index(iy, ix);
  out.y = out.cy = double(qp / q.w) * kQuarter;
  out.x = out.cx = double(qp % q.w) * kQuarter;
  out.radius = std::sqrt(count / M_PI) * kCell * kQuarter;
  if (out.radius > 4 * r_sun) {
    const int ty = int(std::nearbyint(sy / sum)), tx = int(std::nearbyint(sx / sum));
    if (half[size_t(ty) * aw + tx] && core[quarter_index(ty, tx)]) {
      out.cy = sy / sum * kCell * kQuarter;
      out.cx = sx / sum * kCell * kQuarter;
    }
  }
  auto fail = [&](bool bad, const char* name) { if (bad) out.why += (out.why.empty() ? "" : "+") + std::string(name); };
  fail(!core[qp], "not_in_core");
  fail(peak / std::max(median(positive), 1e-9) < 3.0, "weak_peak");
  fail(second / peak > 0.7, "second_peak");
  fail(directions < 3, "few_dirs");
  fail(std::sqrt(core_depth2[qp]) * kQuarter < r_sun, "no_room");
  out.ok = out.why.empty();
  return out;
}

// 太陽の位置（等倍の画素）。見つからなければ false と理由。
// 勾配の手がかりが通らなければ、光条が通っても採らない（光条だけの位置はあいまい）ので、光条は勾配が通った時だけ調べる。
bool locate_sun(const Quarter& q, const std::vector<uint8_t>& q_core, double r_sun, int& py, int& px, std::string& why) {
  const size_t n = q.green.size();
  const double rs = r_sun / kQuarter;
  struct Candidate { std::vector<Run> runs; int64_t n_core; };
  std::vector<Candidate> found;
  for (auto& runs : connected(q.h, q.w, [&](size_t p) { return q.any[p] != 0; })) {
    int64_t count = 0;
    for (const Run& r : runs) for (int x = r.x0; x < r.x1; x++) count += q_core[size_t(r.y) * q.w + x];
    if (count * kQuarter * kQuarter >= kMinCandidate) found.push_back({std::move(runs), count});
  }
  if (found.empty()) { why = "no_candidate"; return false; }
  std::stable_sort(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) { return a.n_core > b.n_core; });
  if (found.size() > size_t(kMaxCandidates)) found.resize(kMaxCandidates);

  // 標本は候補の近くの飽和していない画素
  std::vector<uint8_t> use(n, 0), core(n, 0);
  for (const Candidate& c : found) {
    std::vector<uint8_t> in(n, 0);
    for (const Run& r : c.runs)
      for (int x = r.x0; x < r.x1; x++) {
        const size_t p = size_t(r.y) * q.w + x;
        in[p] = 1;
        core[p] |= q_core[p];
      }
    const double reach = std::max(2 * std::sqrt(c.n_core / M_PI), 80.0);
    const std::vector<float> d = distance2(q.h, q.w, [&](size_t p) { return in[p] != 0; });
    for (size_t p = 0; p < n; p++) use[p] |= d[p] <= reach * reach;
  }
  const std::vector<float> to_sat = distance2(q.h, q.w, [&](size_t p) { return q.any[p] != 0; });
  for (size_t p = 0; p < n; p++) use[p] = use[p] && !q.any[p] && to_sat[p] > kSatMargin * kSatMargin;
  const std::vector<float> depth = distance2(q.h, q.w, [&](size_t p) { return !core[p]; });
  const std::vector<float> to_core = distance2(q.h, q.w, [&](size_t p) { return core[p] != 0; });
  const int ah = q.h / kCell + 1, aw = q.w / kCell + 1;
  std::vector<uint8_t> near(size_t(ah) * aw);
  for (int y = 0; y < ah; y++)
    for (int x = 0; x < aw; x++)
      near[size_t(y) * aw + x] = std::sqrt(to_core[size_t(std::min(y * kCell, q.h - 1)) * q.w + std::min(x * kCell, q.w - 1)]) <= 2 * rs;

  std::vector<float> strength(n), angle(n), share, gy, gx;
  const std::vector<float> smooth = masked_blur(q, q.green, kGradSigma, &share);
  gradient(smooth, q.h, q.w, gy, gx);
#pragma omp parallel for schedule(static)
  for (size_t p = 0; p < n; p++) {
    angle[p] = std::atan2(gy[p], gx[p]);
    strength[p] = share[p] > 0.5f ? std::hypot(gy[p], gx[p]) / std::max(smooth[p], 1e-6f) : 0.f;
  }
  Peak grad = vote(q, use, strength, angle, false, near, core, depth, r_sun);
  if (grad.ok && grad.radius > 4 * r_sun) { grad.ok = false; grad.why = "wide_peak"; }
  if (!grad.ok) { why = "grad:" + grad.why; return false; }
  find_rays(q, rs, strength, angle);
  const Peak ray = vote(q, use, strength, angle, true, near, core, depth, r_sun);
  double y = grad.cy, x = grad.cx;
  if (ray.ok) {
    const bool wide = ray.radius > 4 * r_sun;
    if (std::hypot(grad.cy - ray.cy, grad.cx - ray.cx) > std::max(3 * r_sun, wide ? ray.radius : 0.0)) { why = "disagree"; return false; }
    if (!wide) { y = (y + ray.cy) / 2; x = (x + ray.cx) / 2; }
  }
  py = int(std::nearbyint(y));
  px = int(std::nearbyint(x));
  return true;
}

}  // namespace

float sun_radius_px(float focal_35mm, int H, int W) {
  if (!(focal_35mm > 0)) return 0;
  return float(focal_35mm * std::tan(kSunDeg * M_PI / 180) * std::hypot(H, W) / kDiagonal35);
}

void SunGlow::find(const uint8_t* label, const uint8_t* sat0, int H, int W) {
  *this = SunGlow();
  H_ = H; W_ = W;
  // 飽和サイトから半径 1.5（Bayer）／2（X-Trans）画素以内を、その色の飽和の範囲とする
  const int reach2 = v10l::phase_period(label, H, W) == 2 ? 2 : 4;
  clip_.assign(size_t(H) * W, 0);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; y++)
    for (int dy = -2; dy <= 2; dy++) {
      if (y + dy < 0 || y + dy >= H) continue;
      const size_t from = size_t(y + dy) * W, to = size_t(y) * W;
      for (int x = 0; x < W; x++) {
        if (!sat0[from + x]) continue;
        const uint8_t bit = uint8_t(1 << label[from + x]);
        for (int dx = -2; dx <= 2; dx++)
          if (dy * dy + dx * dx <= reach2 && x + dx >= 0 && x + dx < W) clip_[to + x + dx] |= bit;
      }
    }
  const double diagonal = std::hypot(H, W), least = kSizeGate[0] * diagonal;
  for (auto& runs : connected(H, W, [&](size_t p) { return clip_[p] != 0; })) {
    Component c;
    c.y0 = H; c.x0 = W;
    for (const Run& r : runs) {
      for (int x = r.x0; x < r.x1; x++) {
        if (clip_[size_t(r.y) * W + x] != 7) continue;
        c.n_core++;
        c.core_touches_frame |= r.y == 0 || r.y == H - 1 || x == 0 || x == W - 1;
      }
      c.y0 = std::min(c.y0, r.y); c.y1 = std::max(c.y1, r.y + 1);
      c.x0 = std::min(c.x0, r.x0); c.x1 = std::max(c.x1, r.x1);
    }
    // 半径 least の円が入らない面積なら、距離を測るまでもなく小さすぎる
    if (c.n_core < std::max<double>(double(kMinCore), 3 * least * least)) continue;
    if (c.n_core > (c.core_touches_frame ? kMaxCoreWarm : kMaxCoreWhite)) continue;
    c.y0 = std::max(c.y0 - kPad, 0); c.y1 = std::min(c.y1 + kPad, H);
    c.x0 = std::max(c.x0 - kPad, 0); c.x1 = std::min(c.x1 + kPad, W);
    const int w = c.x1 - c.x0;
    std::vector<uint8_t> core(size_t(c.y1 - c.y0) * w, 0);
    for (const Run& r : runs)
      for (int x = r.x0; x < r.x1; x++) core[size_t(r.y - c.y0) * w + x - c.x0] = clip_[size_t(r.y) * W + x] == 7;
    for (const float d : distance2(c.y1 - c.y0, w, [&](size_t p) { return !core[p]; }))
      if (!std::isinf(d)) c.r_in = std::max(c.r_in, std::sqrt(double(d)));
    c.size_gate = smoothstep((c.r_in / diagonal - kSizeGate[0]) / (kSizeGate[1] - kSizeGate[0]));
    if (c.size_gate <= 0) continue;
    c.runs = std::move(runs);
    components_.push_back(std::move(c));
  }
  if (!active()) std::vector<uint8_t>().swap(clip_);
}

void SunGlow::capture(const float* before, const std::array<float, 3>& green, float r_sun_px) {
  if (!active()) return;
  r_sun_ = r_sun_px;
  bool may_be_white = false;
  for (Component& c : components_) {
    const int h = c.y1 - c.y0, w = c.x1 - c.x0;
    c.before.resize(size_t(h) * w * 3);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++)
      std::copy_n(before + (size_t(c.y0 + y) * W_ + c.x0) * 3, size_t(w) * 3, &c.before[size_t(y) * w * 3]);
    may_be_white |= !c.core_touches_frame;
  }
  if (!may_be_white || !(r_sun_ > 0)) return;
  qh_ = H_ / kQuarter; qw_ = W_ / kQuarter;
  const size_t n = size_t(qh_) * qw_;
  q_green_.resize(n); q_any_.resize(n); q_core_.resize(n);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < qh_; y++)
    for (int x = 0; x < qw_; x++) {
      double sum = 0;
      int core = 0;
      uint8_t any = 0;
      for (int dy = 0; dy < kQuarter; dy++)
        for (int dx = 0; dx < kQuarter; dx++) {
          const size_t p = size_t(y * kQuarter + dy) * W_ + x * kQuarter + dx;
          for (int k = 0; k < 3; k++) sum += double(before[p * 3 + k]) * green[k];
          any |= clip_[p];
          core += clip_[p] == 7;
        }
      const size_t q = size_t(y) * qw_ + x;
      q_green_[q] = std::max(float(sum / (kQuarter * kQuarter)), 1e-6f);
      q_any_[q] = any != 0;
      q_core_[q] = core * 2 > kQuarter * kQuarter;
    }
}

Report SunGlow::apply(float* image, float strength_ev, int margin, Before* undo) {
  Report report;
  if (undo) *undo = Before();
  if (!active()) { report.white_reason = "no_core"; return report; }
  std::vector<Lift> lifts;
  std::vector<const Component*> lifted_from;
  auto try_lift = [&](const Component& c, int64_t only) {
    Lift l;
    if (!lift_component(c, clip_.data(), image, W_, strength_ev, only, l)) return false;
    lifts.push_back(std::move(l));
    lifted_from.push_back(&c);
    return true;
  };
  for (const Component& c : components_) if (c.n_core <= kMaxCoreWarm) try_lift(c, -1);
  if (!lifts.empty()) {
    report.white_reason = "warm";
  } else if (q_green_.empty()) {
    report.white_reason = r_sun_ > 0 ? "core_touches_frame" : "no_focal_length";
  } else {  // 暖色の太陽が無い時だけ、白い太陽を探す
    int y = 0, x = 0;
    if (locate_sun({qh_, qw_, q_green_, q_any_}, q_core_, r_sun_, y, x, report.white_reason)) {
      report.white_reason = "not_in_core";
      for (const Component& c : components_) {
        if (c.core_touches_frame || y >= H_ || x >= W_ || clip_[size_t(y) * W_ + x] != 7) continue;
        if (std::none_of(c.runs.begin(), c.runs.end(), [&](const Run& r) { return r.y == y && r.x0 <= x && x < r.x1; })) continue;
        report.white_reason = try_lift(c, int64_t(y - c.y0) * (c.x1 - c.x0) + x - c.x0) ? "lifted" : "no_known_colour";
      }
    }
  }
  if (lifts.empty()) return report;

  // グレアの届く範囲は、芯の明るさ（全部の芯の G の中央値。光らせた芯は復元前の台の高さで見る）を基準に決める
  std::vector<float> level;
  for (size_t p = 0; p < clip_.size(); p++) {
    if (clip_[p] != 7) continue;
    float g = image[p * 3 + 1];
    const int y = int(p / W_), x = int(p % W_);
    for (size_t i = 0; i < lifts.size(); i++) {
      const Component& c = *lifted_from[i];
      if (y < c.y0 || y >= c.y1 || x < c.x0 || x >= c.x1) continue;
      const size_t q = size_t(y - c.y0) * (c.x1 - c.x0) + x - c.x0;
      if (lifts[i].comp[q]) g = std::min(g, std::max(c.before[q * 3 + 1], 0.5f * (c.before[q * 3] + c.before[q * 3 + 2])));
    }
    level.push_back(g);
  }
  const double core_level = median(level);
  std::vector<Glare> glares;
  for (const Lift& l : lifts) glares.push_back(make_glare(l, H_, W_, core_level));

  if (undo) {
    int y0 = H_, x0 = W_, y1 = 0, x1 = 0;
    auto include = [&](int ya, int xa, int yb, int xb) {
      y0 = std::min(y0, ya); x0 = std::min(x0, xa); y1 = std::max(y1, yb); x1 = std::max(x1, xb); };
    for (const Lift& l : lifts) include(l.info.y0, l.info.x0, l.info.y1, l.info.x1);
    for (const Glare& g : glares)
      for (int y = 0; y < g.h; y++) {
        const float *row = &g.light[size_t(y) * g.w], *end = row + g.w;
        const float* a = std::find_if(row, end, [](float v) { return v > 0; });
        if (a == end) continue;
        while (!(end[-1] > 0)) end--;
        include(g.y0 + y, g.x0 + int(a - row), g.y0 + y + 1, g.x0 + int(end - row));
      }
    undo->y0 = std::max(y0 - margin, 0); undo->x0 = std::max(x0 - margin, 0);
    undo->h = std::min(y1 + margin, H_) - undo->y0; undo->w = std::min(x1 + margin, W_) - undo->x0;
    undo->rgb.resize(size_t(undo->h) * undo->w * 3);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < undo->h; y++)
      std::copy_n(image + (size_t(undo->y0 + y) * W_ + undo->x0) * 3, size_t(undo->w) * 3, &undo->rgb[size_t(y) * undo->w * 3]);
  }
  for (const Lift& l : lifts) {
#pragma omp parallel for schedule(static)
    for (int y = 0; y < l.h; y++)
      for (int x = 0; x < l.w; x++) {
        const size_t p = size_t(y) * l.w + x;
        if (l.touched[p]) std::copy_n(&l.rgb[p * 3], 3, image + (size_t(l.info.y0 + y) * W_ + l.info.x0 + x) * 3);
      }
    report.lifted.push_back(l.info);
  }
  for (const Glare& g : glares) {
#pragma omp parallel for schedule(static)
    for (int y = 0; y < g.h; y++)
      for (int x = 0; x < g.w; x++) {
        float* to = image + (size_t(g.y0 + y) * W_ + g.x0 + x) * 3;
        for (int k = 0; k < 3; k++) to[k] += g.light[size_t(y) * g.w + x] * g.tint[k];
      }
  }
  return report;
}

}  // namespace sun_glow
}  // namespace libraw_enhanced
