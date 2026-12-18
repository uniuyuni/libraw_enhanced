// cv2 と同じ意味の基本演算。-ffp-contract=off・fast-math 無しが前提。
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#ifdef __FAST_MATH__
#error "highlight_v10l_ops.cpp must be compiled without fast-math"
#endif
#include "highlight_v10l_ops.h"

#include <algorithm>
#include <cmath>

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
inline int reflect(int p, int len) {  // BORDER_REFLECT（端の画素を繰り返す）
  if (len == 1) return 0;
  while (p < 0 || p >= len) p = p < 0 ? -p - 1 : 2 * len - 1 - p;
  return p;
}

// 分離可能な対称核（長さ 2r+1）。row→col、中間は f32。reflect=false なら外は 0。
void sep_sym(const float* src, int H, int W, float* dst, const std::vector<float>& kx, const std::vector<float>& ky, bool refl) {
  const int r = int(kx.size()) / 2, ry = int(ky.size()) / 2;
  std::vector<float> tmp(size_t(H) * W), pad(size_t(W) + 2 * r);
  for (int y = 0; y < H; y++) {
    const float* s = src + size_t(y) * W;
    for (int x = -r; x < W + r; x++) pad[x + r] = (x >= 0 && x < W) ? s[x] : (refl ? s[reflect(x, W)] : 0.f);
    float* t = tmp.data() + size_t(y) * W;
    for (int x = 0; x < W; x++) {
      const float* p = pad.data() + x;
      float a = kx[0] * p[0];
      for (int j = 1; j <= 2 * r; j++) a = std::fmaf(kx[j], p[j], a);  // cv2（NEON）は FMA の連鎖（実測でビット一致）
      t[x] = a;
    }
  }
  std::vector<const float*> rows(2 * ry + 1);
  std::vector<float> zrow(W, 0.f);
  for (int y = 0; y < H; y++) {
    // 対称：中心 r の重み k[r]、(r-j) と (r+j)
    for (int j = -ry; j <= ry; j++) {
      int yy = y + j;
      if (yy < 0 || yy >= H) { if (refl) yy = reflect(yy, H); }
      rows[j + ry] = (yy < 0 || yy >= H) ? zrow.data() : tmp.data() + size_t(yy) * W;
    }
    float* d = dst + size_t(y) * W;
    for (int x = 0; x < W; x++) {
      float a = ky[ry] * rows[ry][x];
      for (int j = 1; j <= ry; j++) a = std::fmaf(ky[ry - j], rows[ry + j][x] + rows[ry - j][x], a);
      d[x] = a;
    }
  }
}
}  // namespace

void sep_e(const float* src, int H, int W, float* dst) {
  static const std::vector<float> ge = gaussian_kernel_f32(7, 1.0);
  sep_sym(src, H, W, dst, ge, ge, false);
}
void blur_s2(const float* src, int H, int W, float* dst) {
  static const std::vector<float> g = gaussian_kernel_f32(17, 2.0);
  // cv2.GaussianBlur は 1 行／1 列の画像ではその方向の核を長さ 1（恒等）にする（実測）
  static const std::vector<float> id(1, 1.0f);
  sep_sym(src, H, W, dst, W == 1 ? id : g, H == 1 ? id : g, true);
}

// ---------------------------------------------------------------- resize
namespace {
struct Dec { int di, si; float alpha; };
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
}  // namespace

void resize_area(const float* src, int sh, int sw, float* dst, int dh, int dw) {
  const double scale_x = double(sw) / dw, scale_y = double(sh) / dh;
  const int isx = int(scale_x), isy = int(scale_y);
  if (std::abs(scale_x - isx) < 2.220446049250313e-16 && std::abs(scale_y - isy) < 2.220446049250313e-16) {
    const float sc = float(1.0 / (isx * isy));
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

namespace {
struct Lin { int s0, s1; float a0, a1; };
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
}  // namespace

void resize_linear(const float* src, int sh, int sw, float* dst, int dh, int dw) {
  int xmax = 0;
  const std::vector<Lin> xt = linear_tab(sw, dw, &xmax), yt = linear_tab(sh, dh, nullptr);
  // 実測（cv2 5.0 arm64）：水平は xmax の手前の 4 の倍数まで SIMD（積→和、丸め 2 回）、残りの手前は FMA 融合
  // fma(S0,a0,S1*a1)、xmax 以降は端の複製。垂直は fma(a0,r0,a1*r1)。
  const int vec_end = (xmax / 4) * 4;
  std::vector<float> r0(dw), r1(dw);
  auto hrow = [&](int sy, float* out) {
    const float* S = src + size_t(sy) * sw;
    for (int dx = 0; dx < dw; dx++) {
      const Lin& l = xt[dx];
      if (dx >= xmax) out[dx] = S[l.s0] * (l.a0 + l.a1);
      else if (dx >= vec_end) out[dx] = std::fmaf(S[l.s0], l.a0, S[l.s1] * l.a1);
      else out[dx] = S[l.s0] * l.a0 + S[l.s1] * l.a1;
    }
  };
  for (int dy = 0; dy < dh; dy++) {
    const Lin& l = yt[dy];
    hrow(l.s0, r0.data()); hrow(l.s1, r1.data());
    for (int dx = 0; dx < dw; dx++) dst[size_t(dy) * dw + dx] = std::fmaf(l.a0, r0[dx], l.a1 * r1[dx]);
  }
  if (dw == 2 * sw && dh == 2 * sh && sw >= 2) {
    // 縦横とも丁度 2 倍：cv2 は内側で 4 点の重み付き和を FMA の連鎖で作る。順序は出力の偶奇ごと（実測、A=(y0,x0) B=(y0,x1) C=(y1,x0) D=(y1,x1)）。
    // 最後の行・最初の列・右端の SIMD の余り（dx ≥ 8*((sw-2)/4)+1）は別の経路で、上の一般経路が（ほぼ）一致する。
    static const int ord[4][4] = {{3, 1, 2, 0}, {2, 0, 3, 1}, {1, 0, 3, 2}, {0, 1, 2, 3}};  // [(dy&1)*2+(dx&1)]
    const int dx_end = std::min(dw, 8 * ((sw - 2) / 4) + 1);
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

void np_histogram_f32(const float* x, const double* w, int64_t n, int nbins, std::vector<double>& hh, std::vector<float>& edges) {
  float first = 0.f, last = 1.f;
  if (n > 0) {
    first = last = x[0];
    for (int64_t i = 1; i < n; i++) { first = std::min(first, x[i]); last = std::max(last, x[i]); }
  }
  if (first == last) { first = first - 0.5f; last = last + 0.5f; }
  // np.linspace(first, last, nbins+1, dtype=float32)：step＝delta/div（f32）、y＝i*step＋first、最後は last
  const float step = (last - first) / float(nbins);
  edges.assign(nbins + 1, 0.f);
  for (int i = 0; i <= nbins; i++) edges[i] = float(i) * step + first;
  edges[nbins] = last;
  if (n == 0)  // 空のとき numpy の範囲は python の整数 (0,1)：linspace は f64 で計算して f32 にする
    for (int i = 0; i <= nbins; i++) edges[i] = float(double(i) * (1.0 / double(nbins)));
  hh.assign(nbins, 0.0);
  const float denom = last - first;
  const int64_t BLOCK = 65536;
  std::vector<double> part(nbins);
  for (int64_t b0 = 0; b0 < n; b0 += BLOCK) {
    std::fill(part.begin(), part.end(), 0.0);
    for (int64_t i = b0; i < std::min(n, b0 + BLOCK); i++) {
      float v = x[i];
      if (!(v >= first && v <= last)) continue;
      float fi = ((v - first) / denom) * float(nbins);
      int64_t idx = int64_t(fi);
      if (idx == nbins) idx -= 1;
      if (v < edges[idx]) idx -= 1;
      if (v >= edges[idx + 1] && idx != nbins - 1) idx += 1;
      part[idx] += w[i];
    }
    for (int k = 0; k < nbins; k++) hh[k] += part[k];
  }
}

}  // namespace v10l
}  // namespace libraw_enhanced
