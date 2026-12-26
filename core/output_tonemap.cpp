//
// output_tonemap.cpp
// CPU 版。非有限値の扱いと恒等の保証があるので fast-math を切ってコンパイルする
// （setup.py・CMakeLists.txt）。計算の順は core/metal/output_tonemap.metal と同じ。
//
#include "output_tonemap.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace libraw_enhanced {
namespace {

using C = OutputTonemapConstants;
using Plane = std::vector<std::array<float, 2>>; // 縮小面の 2 値（値と 2 乗、係数 a と b）

inline float sanitize(float v) {
  if (std::isnan(v)) return 0.f;
  if (std::isinf(v)) return v > 0.f ? 1e6f : 0.f;
  return v;
}

inline float norm_of(const float *p) {
  return std::max(std::max(std::max(sanitize(p[0]), sanitize(p[1])), sanitize(p[2])), 0.f);
}

inline float log_of(float n) { return std::log2(std::max(n, C::k / 8.f)); }

// x<=kappa は x、x>=w は 1、その間は 1-(1-kappa)*((w-x)/(w-kappa))^m
inline float shoulder(float x, float kappa, float w) {
  kappa = std::min(kappa, 1.f);
  if (x <= kappa) return x;
  if (x >= w) return 1.f;
  if (kappa >= 1.f - 1e-6f) return std::min(x, 1.f);
  const float d = std::max(1.f - kappa, 1e-6f);
  const float t = std::min(std::max((w - x) / (w - kappa), 0.f), 1.f);
  return 1.f - d * std::pow(t, (w - kappa) / d);
}

// 全体カーブ（上限 ceil）
inline float curve(float x) {
  if (x <= C::k) return x;
  return C::ceil * shoulder(x / C::ceil, C::k / C::ceil, C::white / C::ceil);
}

// 個数で正規化した箱平均（縦か横の 1 回）
void box(const Plane &src, Plane &dst, int w, int h, int r, bool vertical) {
  const int n = vertical ? h : w;
  const int step = vertical ? w : 1;
#pragma omp parallel for
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int i = vertical ? y : x;
      const int lo = std::max(i - r, 0), hi = std::min(i + r + 1, n);
      const size_t base = static_cast<size_t>(y) * w + x - static_cast<size_t>(i) * step;
      float s0 = 0.f, s1 = 0.f;
      for (int j = lo; j < hi; ++j) {
        const auto &v = src[base + static_cast<size_t>(j) * step];
        s0 += v[0];
        s1 += v[1];
      }
      dst[static_cast<size_t>(y) * w + x] = {s0 / (hi - lo), s1 / (hi - lo)};
    }
  }
}

// 箱 2 回
void tent(Plane &p, Plane &tmp, int w, int h, int r) {
  for (int pass = 0; pass < 2; ++pass) {
    box(p, tmp, w, h, r, true);
    box(tmp, p, w, h, r, false);
  }
}

// 画素中心をそろえた双線形の重み
struct Tap {
  int i0, i1;
  float f;
};

inline Tap tap(int i, int ns) {
  const float t = std::min(std::max((i + 0.5f) / C::down - 0.5f, 0.f), static_cast<float>(ns - 1));
  const int i0 = std::min(static_cast<int>(t), std::max(ns - 2, 0));
  return {i0, std::min(i0 + 1, ns - 1), t - i0};
}

} // namespace

void output_tonemap_cpu(ImageBufferFloat &rgb) {
  const int w = static_cast<int>(rgb.width), h = static_cast<int>(rgb.height);
  const int sw = (w + C::down - 1) / C::down, sh = (h + C::down - 1) / C::down;
  const int r = output_tonemap_radius(rgb.width, rgb.height);
  Plane p(static_cast<size_t>(sw) * sh), tmp(p.size());

  // L = log2(max(N, k/8)) のブロック平均とその 2 乗
#pragma omp parallel for
  for (int sy = 0; sy < sh; ++sy) {
    for (int sx = 0; sx < sw; ++sx) {
      const int y1 = std::min((sy + 1) * C::down, h), x1 = std::min((sx + 1) * C::down, w);
      float sum = 0.f;
      for (int y = sy * C::down; y < y1; ++y)
        for (int x = sx * C::down; x < x1; ++x)
          sum += log_of(norm_of(rgb.image[static_cast<size_t>(y) * w + x]));
      const float m = sum / ((y1 - sy * C::down) * (x1 - sx * C::down));
      p[static_cast<size_t>(sy) * sw + sx] = {m, m * m};
    }
  }

  // 自己ガイドのガイデッドフィルタの係数 a, b
  tent(p, tmp, sw, sh, r);
#pragma omp parallel for
  for (size_t i = 0; i < p.size(); ++i) {
    const float mean = p[i][0];
    const float var = std::max(p[i][1] - mean * mean, 0.f);
    const float a = var / (var + C::eps);
    p[i] = {a, (1.f - a) * mean};
  }
  tent(p, tmp, sw, sh, r);

#pragma omp parallel for
  for (int y = 0; y < h; ++y) {
    const Tap ty = tap(y, sh);
    for (int x = 0; x < w; ++x) {
      const Tap tx = tap(x, sw);
      auto up = [&](int c) {
        const size_t r0 = static_cast<size_t>(ty.i0) * sw, r1 = static_cast<size_t>(ty.i1) * sw;
        const float left = p[r0 + tx.i0][c] + (p[r1 + tx.i0][c] - p[r0 + tx.i0][c]) * ty.f;
        const float right = p[r0 + tx.i1][c] + (p[r1 + tx.i1][c] - p[r0 + tx.i1][c]) * ty.f;
        return left + (right - left) * tx.f;
      };
      float *px = rgb.image[static_cast<size_t>(y) * w + x];
      const float n = norm_of(px);
      const float l = log_of(n);
      const float base = l - C::alpha * (l - (up(0) * l + up(1)));
      const float bh = std::max(std::exp2(base), C::k);
      const float kappa = curve(bh);
      // kappa == bh と np == n は割らずに 1 にする（暗部をビット一致に保つ）
      const float n1 = kappa == bh ? n : n * (kappa / bh);
      const float np = shoulder(n1, kappa, C::white);
      const float gain = (n > 0.f && np != n) ? np / n : 1.f;
      for (int c = 0; c < 3; ++c) px[c] = std::min(sanitize(px[c]) * gain, 1.f);
    }
  }
}

} // namespace libraw_enhanced
