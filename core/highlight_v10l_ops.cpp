// cv2 と同じ意味の基本演算。-ffp-contract=off・fast-math 無しが前提。
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#ifdef __FAST_MATH__
#error "highlight_v10l_ops.cpp must be compiled without fast-math"
#endif
#include "highlight_v10l_ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>
#ifdef __APPLE__
#include "highlight_v10l_metal.h"
#endif

namespace libraw_enhanced {
namespace v10l {

std::vector<float> gaussian_kernel_f32(int n, double sigma) {
  // cv2.getGaussianKernel(n, sigma, CV_64F) を f32 に丸めたもの（_GE と同じ作り方。CV_32F 直指定とは最下位ビットが違う）
  std::vector<double> cd(n);
  const double scale2X = -0.5 / (sigma * sigma);
  double sum = 0;
  for (int i = 0; i < n; i++) {
    double x = i - (n - 1) * 0.5;
    cd[i] = std::exp(scale2X * x * x);
    sum += cd[i];
  }
  sum = 1. / sum;
  std::vector<float> cf(n);
  for (int i = 0; i < n; i++) cf[i] = float(cd[i] * sum);
  return cf;
}

namespace {
// 境界：0＝外は 0、1＝BORDER_REFLECT（端の画素を繰り返す）、2＝BORDER_REFLECT_101（端を繰り返さない）
inline int reflect_idx(int p, int len, int mode) {
  if (len == 1) return 0;
  while (p < 0 || p >= len) p = (mode == 1) ? (p < 0 ? -p - 1 : 2 * len - 1 - p) : (p < 0 ? -p : 2 * len - 2 - p);
  return p;
}

// 分離可能な対称核（長さ 2r+1）。row→col、中間は f32。各画素の和の順序は cv2（NEON）と同じ（核の添字順の FMA の連鎖）。
// 列を TILE 幅のタイルに分け、タイルごとに「行方向→列方向」をまとめて行う（中間はタイルのスレッド内の小さな面）。
// BLK 画素ずつレジスタに累積して j を回す（画素ごとの演算の並びは変わらない）。タイルは OpenMP（入れ子の中では 1 スレッド）。
// cell 非 null（H×W）：cell が 1 の画素を含むタイルの、その行だけ出力する（出力に必要な行の ±ry の中間だけ作る）。それ以外の dst は触らない。
constexpr int TILE = 64;
template <int BLK>
void sep_sym_t(const float* src, int H, int W, float* dst, const std::vector<float>& kx, const std::vector<float>& ky, int mode,
               const uint8_t* cell) {
  const int r = int(kx.size()) / 2, ry = int(ky.size()) / 2;
  const int ntile = (W + TILE - 1) / TILE;
  const bool tiny = mode && H < 2 * ry + 2;   // 多重反射になる小さな画像は中間を全部作る
#pragma omp parallel
  {
    std::vector<float> pad(size_t(TILE) + 2 * r), tt(size_t(H) * TILE), zrow(TILE, 0.f);
    std::vector<uint8_t> rf(H), tneed(H);
    std::vector<int> diff(H + 2);
    std::vector<const float*> rp(2 * ry + 1);
#pragma omp for schedule(dynamic, 1)
    for (int tl = 0; tl < ntile; tl++) {
      const int xs = tl * TILE, xe = std::min(W, xs + TILE), bw = xe - xs;
      if (cell) {
        bool any = false;
        for (int y = 0; y < H; y++) {
          const uint8_t* q = cell + size_t(y) * W;
          uint8_t f = 0;
          for (int x = xs; x < xe; x++) f |= q[x];
          rf[y] = f; any |= f != 0;
        }
        if (!any) continue;
        if (tiny) std::fill(tneed.begin(), tneed.end(), 1);
        else {
          std::fill(diff.begin(), diff.end(), 0);
          auto mark = [&](int lo, int hi) { lo = std::max(lo, 0); hi = std::min(hi, H - 1); if (lo <= hi) { diff[lo]++; diff[hi + 1]--; } };
          for (int y = 0; y < H; y++) {
            if (!rf[y]) continue;
            mark(y - ry, y + ry);
            if (mode) {
              if (y - ry < 0) { if (mode == 2) mark(1, ry - y); else mark(0, ry - y - 1); }
              if (y + ry >= H) { if (mode == 2) mark(2 * H - 2 - y - ry, H - 2); else mark(2 * H - 1 - y - ry, H - 1); }
            }
          }
          int c = 0;
          for (int y = 0; y < H; y++) { c += diff[y]; tneed[y] = c > 0; }
        }
      } else {
        std::fill(rf.begin(), rf.end(), 1);
        std::fill(tneed.begin(), tneed.end(), 1);
      }
      // 行方向：pad[i] ↔ x = xs - r + i
      for (int y = 0; y < H; y++) {
        if (!tneed[y]) continue;
        const float* s = src + size_t(y) * W;
        for (int i = 0; i < bw + 2 * r; i++) {
          const int x = xs - r + i;
          pad[i] = (x >= 0 && x < W) ? s[x] : (mode ? s[reflect_idx(x, W, mode)] : 0.f);
        }
        float* t = tt.data() + size_t(y) * TILE;
        const float* p = pad.data();
        int x0 = 0;
        for (; x0 + BLK <= bw; x0 += BLK) {
          float acc[BLK];
          for (int i = 0; i < BLK; i++) acc[i] = kx[0] * p[x0 + i];
          for (int j = 1; j <= 2 * r; j++) {
            const float kj = kx[j], *pj = p + j + x0;
            for (int i = 0; i < BLK; i++) acc[i] = std::fmaf(kj, pj[i], acc[i]);
          }
          for (int i = 0; i < BLK; i++) t[x0 + i] = acc[i];
        }
        for (int x = x0; x < bw; x++) {
          float a = kx[0] * p[x];
          for (int j = 1; j <= 2 * r; j++) a = std::fmaf(kx[j], p[x + j], a);
          t[x] = a;
        }
      }
      // 列方向
      for (int y = 0; y < H; y++) {
        if (!rf[y]) continue;
        for (int j = -ry; j <= ry; j++) {
          int yy = y + j;
          if ((yy < 0 || yy >= H) && mode) yy = reflect_idx(yy, H, mode);
          rp[j + ry] = (yy < 0 || yy >= H) ? zrow.data() : tt.data() + size_t(yy) * TILE;
        }
        float* d = dst + size_t(y) * W + xs;
        int x0 = 0;
        for (; x0 + BLK <= bw; x0 += BLK) {
          float acc[BLK];
          const float* c = rp[ry] + x0;
          for (int i = 0; i < BLK; i++) acc[i] = ky[ry] * c[i];
          for (int j = 1; j <= ry; j++) {
            const float kj = ky[ry - j], *up = rp[ry + j] + x0, *dn = rp[ry - j] + x0;
            for (int i = 0; i < BLK; i++) acc[i] = std::fmaf(kj, up[i] + dn[i], acc[i]);
          }
          for (int i = 0; i < BLK; i++) d[x0 + i] = acc[i];
        }
        for (int x = x0; x < bw; x++) {
          float a = ky[ry] * rp[ry][x];
          for (int j = 1; j <= ry; j++) a = std::fmaf(ky[ry - j], rp[ry + j][x] + rp[ry - j][x], a);
          d[x] = a;
        }
      }
    }
  }
}
// 長い核（レジスタの依存の連鎖を増やす）は 64 画素ずつ、短い核は 16 画素ずつ
void sep_sym(const float* src, int H, int W, float* dst, const std::vector<float>& kx, const std::vector<float>& ky, int mode,
             const uint8_t* cell = nullptr) {
  if (kx.size() >= 65) sep_sym_t<64>(src, H, W, dst, kx, ky, mode, cell);
  else sep_sym_t<16>(src, H, W, dst, kx, ky, mode, cell);
}

// MetalScope が立てる（psync の Metal 版が見る）。スレッドごと：別スレッドで同時に現像しても互いのスコープに影響しない
thread_local bool g_metal = false;
}  // namespace

bool metal_enabled() { return g_metal; }
MetalScope::MetalScope(bool on) : prev_(g_metal), on_(on) { g_metal = on; }
MetalScope::~MetalScope() {
  g_metal = prev_;
#ifdef __APPLE__
  if (on_ && !prev_) metal_release_buffers();   // 一番外側の範囲を抜けたら GPU の面を手放す
#endif
}

const std::vector<float>& sep_e_kernel() {
  static const std::vector<float> ge = gaussian_kernel_f32(7, 1.0);
  return ge;
}
void sep_e(const float* src, int H, int W, float* dst) { sep_sym(src, H, W, dst, sep_e_kernel(), sep_e_kernel(), 0); }
void blur_s2(const float* src, int H, int W, float* dst) {
  static const std::vector<float> g = gaussian_kernel_f32(17, 2.0);
  // cv2.GaussianBlur は 1 行／1 列の画像ではその方向の核を長さ 1（恒等）にする（実測）
  static const std::vector<float> id(1, 1.0f);
  sep_sym(src, H, W, dst, W == 1 ? id : g, H == 1 ? id : g, 1);
}
void gaussian_blur_r101(const float* src, int H, int W, double sigma, float* dst, const uint8_t* cell) {
  // cv2.GaussianBlur(a, (0,0), sigma)：核長 round(sigma*8+1)|1（f32）、境界 REFLECT_101
  const int n = int(std::nearbyint(sigma * 8 + 1)) | 1;
  const std::vector<float> g = gaussian_kernel_f32(n, sigma);
  const std::vector<float> id(1, 1.0f);
  sep_sym(src, H, W, dst, W == 1 ? id : g, H == 1 ? id : g, 2, cell);
}

void gaussian_blur(const float* src, int H, int W, const std::vector<float>& kernel, bool zero_border, float* dst) {
  sep_sym(src, H, W, dst, kernel, kernel, zero_border ? 0 : 1);
}

// ---------------------------------------------------------------- 5.13d 位相に同期した成分
int phase_period(const uint8_t* label, int H, int W) {
  if (H < 6 || W < 6) return 6;
  for (int y = 0; y < 6; y++)
    for (int x = 0; x < 6; x++)
      if (label[size_t(y) * W + x] != label[size_t(y % 2) * W + (x % 2)]) return 6;
  return 2;
}

void psync_cells(const uint8_t* need, int W, int P, int hs, int ws, int ds, std::vector<uint8_t>& cm, std::vector<uint8_t>& rn) {
  cm.assign(size_t(hs) * ws, 0); rn.assign(hs, 0);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < hs; y++)
    for (int yy = y * P; yy < y * P + P; yy++) {
      const uint8_t* q = need + size_t(yy) * W;
      for (int x = 0; x < ws * P; x++) if (q[x]) { cm[size_t(y) * ws + x / P] = 1; rn[y] = 1; }
    }
  if (ds == 1) return;
  // 近似：解く格子は 1/ds。双一次が隣を読むので 1 画素広げる
  const int wl = (ws + ds - 1) / ds, hl = (hs + ds - 1) / ds;
  std::vector<uint8_t> lm(size_t(hl) * wl, 0), lr(hl, 0);
  for (int y = 0; y < hs; y++) {
    if (!rn[y]) continue;
    for (int x = 0; x < ws; x++) {
      if (!cm[size_t(y) * ws + x]) continue;
      for (int j = std::max(y / ds - 1, 0); j <= std::min(y / ds + 1, hl - 1); j++) {
        lr[j] = 1;
        for (int i = std::max(x / ds - 1, 0); i <= std::min(x / ds + 1, wl - 1); i++) lm[size_t(j) * wl + i] = 1;
      }
    }
  }
  cm.swap(lm); rn.swap(lr);
}

void psync(const float* h, const float* w0, const uint8_t* label, int H, int W, int P, bool bycol, float* out, const uint8_t* need, int ds) {
  const size_t N = size_t(H) * W;
  if (H < P || W < P) { std::fill(out, out + N, 0.f); return; }
  std::vector<float> w(N);
  {
    std::vector<float> h2(N), b(N);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(N); i++) h2[i] = h[i] * h[i];
    blur_s2(h2.data(), H, W, b.data());
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(N); i++) w[i] = w0[i] / std::max(b[i], 1e-12f);
  }
  const int Hc = H / P * P, Wc = W / P * P, hs = Hc / P, ws = Wc / P, nph = P * P;
  // ds＞1（近似）：位相の格子を ds×ds の箱の平均で縮めて σ/ds でぼかし、平均と引き算まで縮めた格子で行い、結果を双一次で戻す
  const int wl = (ws + ds - 1) / ds, hl = (hs + ds - 1) / ds;
  const size_t ns = size_t(hl) * wl;
  const double sg = 64.0 / P / ds;   // SIG_REF / P
  std::fill(out, out + N, 0.f);
  // need 非 null：out を読む画素（full 解像度）。位相の格子の画素 (y,x)（full の P×P の箱）に 1 つでもあれば、その周りだけ計算する
  std::vector<uint8_t> cm, rn;
  if (need) psync_cells(need, W, P, hs, ws, ds, cm, rn);
  const uint8_t* cmp_ = need ? cm.data() : nullptr;
  const uint8_t* rnp = need ? rn.data() : nullptr;
  std::vector<std::vector<float>> num(nph), den(nph), d0(nph);
  std::vector<float> a(ns), b(ns), c(ns);
  for (int ph = 0; ph < nph; ph++) {   // 位相は直列、ぼかしの中の行・タイルを並列
    const int py = ph / P, px = ph % P;
    if (ds == 1) {
#pragma omp parallel for schedule(static)
      for (int y = 0; y < hs; y++)
        for (int x = 0; x < ws; x++) {
          const size_t s = size_t(py + y * P) * W + (px + x * P), t = size_t(y) * ws + x;
          a[t] = h[s] * w[s]; b[t] = w[s]; c[t] = w0[s];
        }
    } else {
#pragma omp parallel for schedule(static)
    for (int y = 0; y < hl; y++)
      for (int x = 0; x < wl; x++) {
        float sa = 0.f, sb = 0.f, sc = 0.f;
        const int ye = std::min(hs, (y + 1) * ds), xe = std::min(ws, (x + 1) * ds);
        for (int yy = y * ds; yy < ye; yy++)
          for (int xx = x * ds; xx < xe; xx++) {
            const size_t s = size_t(py + yy * P) * W + (px + xx * P);
            const float hw = h[s] * w[s];
            sa += hw; sb += w[s]; sc += w0[s];
          }
        const float n = float((ye - y * ds) * (xe - x * ds));
        const size_t t = size_t(y) * wl + x;
        a[t] = sa / n; b[t] = sb / n; c[t] = sc / n;
      }
    }
    num[ph].resize(ns); den[ph].resize(ns); d0[ph].resize(ns);
    gaussian_blur_r101(a.data(), hl, wl, sg, num[ph].data(), cmp_);
    gaussian_blur_r101(b.data(), hl, wl, sg, den[ph].data(), cmp_);
    gaussian_blur_r101(c.data(), hl, wl, sg, d0[ph].data(), cmp_);
  }
  // 全位相の平均（None）と同じ色の位相だけの平均。位相の順（py→px）に f32 で足す（ref の sum と同じ）
  std::vector<float> mean[4];   // 0..2＝色、3＝全位相
  auto accum = [&](int sel, std::vector<float>& m_) {
    std::vector<float> tn(ns), td(ns);
    bool first = true;
    for (int ph = 0; ph < nph; ph++) {
      if (sel < 3 && label[size_t(ph / P) * W + (ph % P)] != sel) continue;
      if (first) { tn = num[ph]; td = den[ph]; first = false; continue; }
#pragma omp parallel for schedule(static)
      for (int y = 0; y < hl; y++) {
        if (rnp && !rnp[y]) continue;
        for (size_t i = size_t(y) * wl; i < size_t(y + 1) * wl; i++) { tn[i] = tn[i] + num[ph][i]; td[i] = td[i] + den[ph][i]; }
      }
    }
    m_.resize(ns);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < hl; y++) {
      if (rnp && !rnp[y]) continue;
      for (size_t i = size_t(y) * wl; i < size_t(y + 1) * wl; i++) m_[i] = first ? 0.f : tn[i] / std::max(td[i], 1e-20f);
    }
  };
  if (bycol) for (int c = 0; c < 3; c++) accum(c, mean[c]);
  else accum(3, mean[3]);
  std::vector<float> low(ds > 1 ? ns : 0);
  for (int ph = 0; ph < nph; ph++) {
    const int py = ph / P, px = ph % P;
    const std::vector<float>& mn = bycol ? mean[std::min<int>(label[size_t(py) * W + px], 2)] : mean[3];
    auto value = [&](size_t t) {
      const float cf = std::min(std::max(d0[ph][t] / 0.05f, 0.f), 1.f);
      const float v = (den[ph][t] > 1e-20f) ? num[ph][t] / std::max(den[ph][t], 1e-20f) - mn[t] : 0.f;
      return cf * v;
    };
    if (ds == 1) {
#pragma omp parallel for schedule(static)
      for (int y = 0; y < hs; y++) {
        if (rnp && !rnp[y]) continue;
        for (int x = 0; x < ws; x++) out[size_t(py + y * P) * W + (px + x * P)] = value(size_t(y) * ws + x);
      }
      continue;
    }
#pragma omp parallel for schedule(static)
    for (int64_t t = 0; t < int64_t(ns); t++) low[t] = value(size_t(t));
    const float inv = 1.f / float(ds), xmax = float(wl - 1), ymax = float(hl - 1);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < hs; y++) {
      const float v = std::min(std::max((float(y) + 0.5f) * inv - 0.5f, 0.f), ymax);
      const int y0 = int(v), y1 = std::min(y0 + 1, hl - 1);
      const float fy = v - float(y0);
      const float *r0 = low.data() + size_t(y0) * wl, *r1 = low.data() + size_t(y1) * wl;
      for (int x = 0; x < ws; x++) {
        const float u = std::min(std::max((float(x) + 0.5f) * inv - 0.5f, 0.f), xmax);
        const int x0 = int(u), x1 = std::min(x0 + 1, wl - 1);
        const float fx = u - float(x0);
        const float top = r0[x0] + (r0[x1] - r0[x0]) * fx, bot = r1[x0] + (r1[x1] - r1[x0]) * fx;
        out[size_t(py + y * P) * W + (px + x * P)] = top + (bot - top) * fy;
      }
    }
  }
}

// ---------------------------------------------------------------- resize
std::vector<Dec> area_tab(int ssize, int dsize, double scale) {
  std::vector<Dec> tab;
  for (int dx = 0; dx < dsize; dx++) {
    double fsx1 = dx * scale, fsx2 = (dx + 1) * scale, cellWidth = std::min(scale, ssize - fsx1);
    int sx1 = int(std::ceil(fsx1)), sx2 = int(std::floor(fsx2));
    sx2 = std::min(sx2, ssize - 1);
    sx1 = std::min(sx1, sx2);
    if (sx1 - fsx1 > 1e-3) tab.push_back({dx, sx1 - 1, float((sx1 - fsx1) / cellWidth)});
    for (int sx = sx1; sx < sx2; sx++) tab.push_back({dx, sx, float(1.0 / cellWidth)});
    if (fsx2 - sx2 > 1e-3) tab.push_back({dx, sx2, float(std::min(std::min(fsx2 - sx2, 1.), cellWidth) / cellWidth)});
  }
  return tab;
}

void resize_area(const float* src, int sh, int sw, float* dst, int dh, int dw) {
  const double scale_x = double(sw) / dw, scale_y = double(sh) / dh;
  const int isx = int(scale_x), isy = int(scale_y);
  if (std::abs(scale_x - isx) < 2.220446049250313e-16 && std::abs(scale_y - isy) < 2.220446049250313e-16) {
    const float sc = float(1.0 / (isx * isy));
#pragma omp parallel for schedule(static)
    for (int y = 0; y < dh; y++)
      for (int x = 0; x < dw; x++) {
        float sum = src[size_t(y * isy) * sw + x * isx];
        if (isx == 2 && isy == 2 && x < (dw & ~3)) {  // cv2 の 2×2 の高速経路：SIMD の範囲は (a0+a1)+(a2+a3)、余りの列は順に足す（実測）
          const float* a = src + size_t(y * 2) * sw + x * 2; sum = (a[0] + a[1]) + (a[sw] + a[sw + 1]);
        } else {
          for (int j = 0; j < isy; j++)
            for (int i = 0; i < isx; i++) if (j || i) sum += src[size_t(y * isy + j) * sw + x * isx + i];
        }
        dst[size_t(y) * dw + x] = sum * sc;
      }
    return;
  }
  const std::vector<Dec> xt = area_tab(sw, dw, scale_x), yt = area_tab(sh, dh, scale_y);
  std::vector<float> buf(dw), sum(dw);
  // 実測（cv2 5.0 arm64）：x の和は FMA、y の和は 4 の倍数までの SIMD は積→和、その余りの列は FMA。
  const int ysimd_end = (dw - 1) & ~3;
  int prev_dy = yt[0].di;
  std::fill(sum.begin(), sum.end(), 0.f);
  auto emit = [&](int dy) { std::copy(sum.begin(), sum.end(), dst + size_t(dy) * dw); };
  for (const Dec& yj : yt) {
    const float* S = src + size_t(yj.si) * sw;
    std::fill(buf.begin(), buf.end(), 0.f);
    for (const Dec& xk : xt) buf[xk.di] = std::fmaf(S[xk.si], xk.alpha, buf[xk.di]);
    if (yj.di != prev_dy) {
      emit(prev_dy);
      for (int dx = 0; dx < dw; dx++) sum[dx] = yj.alpha * buf[dx];
      prev_dy = yj.di;
    } else {
      for (int dx = 0; dx < dw; dx++) sum[dx] = (dx >= ysimd_end) ? std::fmaf(yj.alpha, buf[dx], sum[dx]) : sum[dx] + yj.alpha * buf[dx];
    }
  }
  emit(prev_dy);
}

// cv2.resize(INTER_LINEAR) の係数表。xmax＝sx+1 が右端を越える最初の出力（それ以降は端の複製）。
std::vector<Lin> linear_tab(int ssize, int dsize, int* xmax_out) {
  std::vector<Lin> t(dsize);
  const double inv = double(dsize) / ssize, scale = 1. / inv;
  int xmax = dsize;
  for (int d = 0; d < dsize; d++) {
    float fx = float((d + 0.5) * scale - 0.5);
    int sx = int(std::floor(fx));
    fx -= sx;
    if (sx < 0) { fx = 0; sx = 0; }
    if (sx + 1 >= ssize) {
      xmax = std::min(xmax, d);
      if (sx >= ssize) { fx = 0; sx = ssize - 1; }
    }
    t[d] = {sx, std::min(sx + 1, ssize - 1), 1.f - fx, fx};
  }
  if (xmax_out) *xmax_out = xmax;
  return t;
}

void resize_linear(const float* src, int sh, int sw, float* dst, int dh, int dw) {
  int xmax = 0;
  const std::vector<Lin> xt = linear_tab(sw, dw, &xmax), yt = linear_tab(sh, dh, nullptr);
  // 実測（cv2 5.0 arm64）：水平は xmax の手前の 4 の倍数まで SIMD（積→和、丸め 2 回）、残りの手前は FMA 融合
  // fma(S0,a0,S1*a1)、xmax 以降は端の複製。垂直は fma(a0,r0,a1*r1)。
  const int vec_end = (xmax / 4) * 4;
  auto hrow = [&](int sy, float* out) {
    const float* S = src + size_t(sy) * sw;
    for (int dx = 0; dx < dw; dx++) {
      const Lin& l = xt[dx];
      if (dx >= xmax) out[dx] = S[l.s0] * (l.a0 + l.a1);
      else if (dx >= vec_end) out[dx] = std::fmaf(S[l.s0], l.a0, S[l.s1] * l.a1);
      else out[dx] = S[l.s0] * l.a0 + S[l.s1] * l.a1;
    }
  };
#pragma omp parallel
  {
    std::vector<float> r0(dw), r1(dw);
#pragma omp for schedule(static)
    for (int dy = 0; dy < dh; dy++) {
      const Lin& l = yt[dy];
      hrow(l.s0, r0.data()); hrow(l.s1, r1.data());
      for (int dx = 0; dx < dw; dx++) dst[size_t(dy) * dw + dx] = std::fmaf(l.a0, r0[dx], l.a1 * r1[dx]);
    }
  }
  if (dw == 2 * sw && dh == 2 * sh && sw >= 2) {
    // 縦横とも丁度 2 倍：cv2 は内側で 4 点の重み付き和を FMA の連鎖で作る。順序は出力の偶奇ごと（実測、A=(y0,x0) B=(y0,x1) C=(y1,x0) D=(y1,x1)）。
    // 最後の行・最初の列・右端の SIMD の余り（dx ≥ 8*((sw-2)/4)+1）は別の経路で、上の一般経路が（ほぼ）一致する。
    static const int ord[4][4] = {{3, 1, 2, 0}, {2, 0, 3, 1}, {1, 0, 3, 2}, {0, 1, 2, 3}};  // [(dy&1)*2+(dx&1)]
    const int dx_end = std::min(dw, 8 * ((sw - 2) / 4) + 1);
#pragma omp parallel for schedule(static)
    for (int dy = 0; dy < dh - 1; dy++) {
      const Lin& ly = yt[dy];
      const float* rows[2] = {src + size_t(ly.s0) * sw, src + size_t(ly.s1) * sw};
      for (int dx = 1; dx < dx_end; dx++) {
        const Lin& lx = xt[dx];
        const float v[4] = {rows[0][lx.s0], rows[0][lx.s1], rows[1][lx.s0], rows[1][lx.s1]};
        const float w[4] = {ly.a0 * lx.a0, ly.a0 * lx.a1, ly.a1 * lx.a0, ly.a1 * lx.a1};
        const int* o = ord[(dy & 1) * 2 + (dx & 1)];
        float acc = v[o[0]] * w[o[0]];
        for (int j = 1; j < 4; j++) acc = std::fmaf(v[o[j]], w[o[j]], acc);
        dst[size_t(dy) * dw + dx] = acc;
      }
    }
  }
}

// ---------------------------------------------------------------- numpy 互換
namespace {
double pairwise(const double* a, int64_t n) {
  if (n < 8) {
    double res = 0.;
#pragma clang loop vectorize(disable) interleave(disable)  // -Ofast 系のフラグで束ねられて和の順序が変わるのを防ぐ（実測）
    for (int64_t i = 0; i < n; i++) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; j++) r[j] = a[j];
    int64_t i;
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
    for (i = 8; i < n - (n % 8); i += 8) {
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
      for (int j = 0; j < 8; j++) r[j] += a[i + j];
    }
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
#pragma clang loop vectorize(disable) interleave(disable)
    for (; i < n; i++) res += a[i];
    return res;
  }
  int64_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwise(a, n2) + pairwise(a + n2, n - n2);
}
}  // namespace
double np_sum(const double* a, int64_t n) { return pairwise(a, n); }

namespace {
// np.histogram の区間：first・last (最小・最大) から edges と空の hh を作る。戻り＝(first, last)
std::pair<float, float> hist_edges(float first, float last, int64_t n, int nbins, std::vector<double>& hh, std::vector<float>& edges) {
  if (first == last) { first = first - 0.5f; last = last + 0.5f; }
  // np.linspace(first, last, nbins+1, dtype=float32)：step＝delta/div（f32）、y＝i*step＋first、最後は last
  const float step = (last - first) / float(nbins);
  edges.assign(nbins + 1, 0.f);
  for (int i = 0; i <= nbins; i++) edges[i] = float(i) * step + first;
  edges[nbins] = last;
  if (n == 0)  // 空のとき numpy の範囲は python の整数 (0,1)：linspace は f64 で計算して f32 にする
    for (int i = 0; i <= nbins; i++) edges[i] = float(double(i) * (1.0 / double(nbins)));
  hh.assign(nbins, 0.0);
  return {first, last};
}
inline void hist_add(float v, double w, float first, float last, int nbins, const std::vector<float>& edges, double* part) {
  if (!(v >= first && v <= last)) return;
  float fi = ((v - first) / (last - first)) * float(nbins);
  int64_t idx = int64_t(fi);
  if (idx == nbins) idx -= 1;
  if (v < edges[idx]) idx -= 1;
  if (v >= edges[idx + 1] && idx != nbins - 1) idx += 1;
  part[idx] += w;
}
constexpr int64_t HIST_BLOCK = 65536;   // 部分和の単位 (要素数)。単位の中は元の順に足し、単位の順に足し込む
}  // namespace

void np_histogram_f32_positive(const float* x, const float* w, int64_t N, int nbins, std::vector<double>& hh, std::vector<float>& edges) {
  // 画素の塊ごとの w>0 の個数と最小・最大
  const int64_t BL = 1 << 16, nb = (N + BL - 1) / BL;
  std::vector<int64_t> off(nb + 1, 0);
  std::vector<float> lo(nb, std::numeric_limits<float>::infinity()), hi(nb, -std::numeric_limits<float>::infinity());
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < nb; b++) {
    int64_t c = 0;
    for (int64_t i = b * BL; i < std::min(N, (b + 1) * BL); i++)
      if (w[i] > 0.f) { c++; lo[b] = std::min(lo[b], x[i]); hi[b] = std::max(hi[b], x[i]); }
    off[b + 1] = c;
  }
  for (int64_t b = 0; b < nb; b++) off[b + 1] += off[b];
  const int64_t n = off[nb];
  float first = 0.f, last = 1.f;
  if (n > 0) { first = *std::min_element(lo.begin(), lo.end()); last = *std::max_element(hi.begin(), hi.end()); }
  std::tie(first, last) = hist_edges(first, last, n, nbins, hh, edges);
  const int64_t nblk = (n + HIST_BLOCK - 1) / HIST_BLOCK;
  std::vector<double> parts(size_t(nblk) * nbins, 0.0);
#pragma omp parallel for schedule(dynamic, 4)
  for (int64_t bi = 0; bi < nblk; bi++) {
    // 詰めた列の bi 番目の単位の始まりを、画素の塊の個数の前置和から引き当てる
    const int64_t start = bi * HIST_BLOCK, end = std::min(n, start + HIST_BLOCK);
    const int64_t b = std::upper_bound(off.begin(), off.end(), start) - off.begin() - 1;
    int64_t i = b * BL;
    for (int64_t skip = start - off[b]; ; i++)
      if (w[i] > 0.f) { if (!skip) break; skip--; }
    double* part = parts.data() + size_t(bi) * nbins;
    for (int64_t c = start; c < end; i++)
      if (w[i] > 0.f) { hist_add(x[i], double(w[i]), first, last, nbins, edges, part); c++; }
  }
  for (int64_t bi = 0; bi < nblk; bi++)
    for (int k = 0; k < nbins; k++) hh[k] += parts[size_t(bi) * nbins + k];
}

void np_histogram_f32(const float* x, const double* w, int64_t n, int nbins, std::vector<double>& hh, std::vector<float>& edges) {
  float first = 0.f, last = 1.f;
  if (n > 0) {
    first = last = x[0];
    // 最小・最大は順序によらない（NaN を含まない前提：log(max(var,1e-12)) なので）
#pragma omp parallel
    {
      float f = x[0], l = x[0];
#pragma omp for schedule(static) nowait
      for (int64_t i = 1; i < n; i++) { f = std::min(f, x[i]); l = std::max(l, x[i]); }
#pragma omp critical
      { first = std::min(first, f); last = std::max(last, l); }
    }
  }
  std::tie(first, last) = hist_edges(first, last, n, nbins, hh, edges);
  const int64_t BLOCK = HIST_BLOCK;
  // ブロックごとの部分和は独立（ブロック内の足し順は元のまま）。ブロック順の足し込みも元のまま
  const int64_t nblk = (n + BLOCK - 1) / BLOCK;
  std::vector<double> parts(size_t(nblk) * nbins, 0.0);
#pragma omp parallel for schedule(dynamic, 4)
  for (int64_t bi = 0; bi < nblk; bi++) {
    const int64_t b0 = bi * BLOCK;
    double* part = parts.data() + size_t(bi) * nbins;
    for (int64_t i = b0; i < std::min(n, b0 + BLOCK); i++) {
      hist_add(x[i], w[i], first, last, nbins, edges, part);
    }
  }
  for (int64_t bi = 0; bi < nblk; bi++)
    for (int k = 0; k < nbins; k++) hh[k] += parts[size_t(bi) * nbins + k];
}

}  // namespace v10l
}  // namespace libraw_enhanced
