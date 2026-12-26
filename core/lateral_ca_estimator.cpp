//
// lateral_ca_estimator.cpp
// LibRaw Enhanced - lateral chromatic aberration estimator (LCA2)
//
// See lateral_ca_estimator.h for the method.  The Python reference
// (effect_backends/lateral_ca_reference.py in ShadeWave) is the spec; section
// comments below name the reference function each block corresponds to.
//
// Memory/speed layout: nothing image-sized is allocated except the
// pre-computed median of G.  Each 128 px cell builds the log-gradient planes
// it needs in small per-thread tiles (cell + a margin for the Lucas-Kanade
// warp) straight from the camera RGB, and cells whose G plane is flat or
// mostly clipped are dropped before R and B are even touched.
//

#include "lateral_ca_estimator.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__APPLE__) && !defined(LCA2_FORCE_GENERIC)
#include <Accelerate/Accelerate.h>
#define LCA2_HAVE_VDSP 1
#else
#define LCA2_HAVE_VDSP 0
#endif

namespace libraw_enhanced {
namespace {

constexpr int C = Lca2::CELL_SIZE;
static_assert((C & (C - 1)) == 0 && C >= 16, "CELL_SIZE must be a power of two");
constexpr int LOG2C = []() { int l = 0; while ((1 << l) < C) ++l; return l; }();
constexpr int HALO = 4;          // 3 (Gaussian radius) + 1 (Sobel radius)
constexpr int MARGIN = 9;        // ceil(PHASE_MAX_SHIFT) + 1: the LK warp reads this far outside the cell
constexpr int TILE = C + 2 * MARGIN;
constexpr int KR = 3;            // Gaussian kernel radius (7 taps, as cv2.GaussianBlur picks for sigma 0.8 on float)

//------------------------------------------------------------------
// Small helpers
//------------------------------------------------------------------

// cv2 BORDER_REFLECT_101 (gfedcb|abcdefgh|gfedcba)
inline int reflect101(int p, int n) {
  if (n == 1) return 0;
  while (p < 0 || p >= n) p = (p < 0) ? -p : 2 * (n - 1) - p;
  return p;
}
// cv2 BORDER_REFLECT (fedcba|abcdefgh|hgfedcb); used by cv2.remap in the reference
inline int reflect_edge(int p, int n) {
  while (p < 0 || p >= n) p = (p < 0) ? -p - 1 : 2 * n - 1 - p;
  return p;
}

struct Kernels {
  float gauss[2 * KR + 1];
  float hann[C];
  Kernels() {
    const double sigma = Lca2::GRAD_BLUR_SIGMA;
    double sum = 0, g[2 * KR + 1];
    for (int i = 0; i < 2 * KR + 1; ++i) {
      const double x = i - KR;
      g[i] = std::exp(-x * x / (2 * sigma * sigma));
      sum += g[i];
    }
    for (int i = 0; i < 2 * KR + 1; ++i) gauss[i] = static_cast<float>(g[i] / sum);
    // cv2.createHanningWindow
    const double a = 2.0 * M_PI / (C - 1);
    for (int i = 0; i < C; ++i) hann[i] = static_cast<float>(0.5 * (1.0 - std::cos(a * i)));
  }
};
const Kernels &kernels() {
  static const Kernels k;
  return k;
}

//------------------------------------------------------------------
// FFT (C x C complex, split arrays, row-major, unnormalised both ways)
//------------------------------------------------------------------

#if LCA2_HAVE_VDSP
FFTSetup fft_setup() {
  static FFTSetup s = vDSP_create_fftsetup(LOG2C, kFFTRadix2);
  return s;
}
void fft2d(float *re, float *im, bool inverse) {
  DSPSplitComplex z{re, im};
  vDSP_fft2d_zip(fft_setup(), &z, 1, C, LOG2C, LOG2C,
                 inverse ? kFFTDirection_Inverse : kFFTDirection_Forward);
}
#else
struct Twiddle {
  float c[C / 2], s[C / 2];
  uint16_t rev[C];
  Twiddle() {
    for (int k = 0; k < C / 2; ++k) {
      c[k] = static_cast<float>(std::cos(2.0 * M_PI * k / C));
      s[k] = static_cast<float>(std::sin(2.0 * M_PI * k / C));
    }
    for (int i = 0; i < C; ++i) {
      int r = 0;
      for (int b = 0; b < LOG2C; ++b) if (i & (1 << b)) r |= 1 << (LOG2C - 1 - b);
      rev[i] = static_cast<uint16_t>(r);
    }
  }
};
void fft1d(float *re, float *im, bool inverse) {
  static const Twiddle tw;
  for (int i = 0; i < C; ++i) {
    const int j = tw.rev[i];
    if (j > i) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
  }
  const float sign = inverse ? 1.f : -1.f;
  for (int len = 2; len <= C; len <<= 1) {
    const int half = len >> 1, step = C / len;
    for (int i = 0; i < C; i += len) {
      for (int k = 0; k < half; ++k) {
        const float wr = tw.c[k * step], wi = sign * tw.s[k * step];
        const int a = i + k, b = a + half;
        const float xr = re[b] * wr - im[b] * wi;
        const float xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr;        im[a] += xi;
      }
    }
  }
}
void fft2d(float *re, float *im, bool inverse) {
  for (int r = 0; r < C; ++r) fft1d(re + r * C, im + r * C, inverse);
  float cr[C], ci[C];
  for (int x = 0; x < C; ++x) {
    for (int y = 0; y < C; ++y) { cr[y] = re[y * C + x]; ci[y] = im[y * C + x]; }
    fft1d(cr, ci, inverse);
    for (int y = 0; y < C; ++y) { re[y * C + x] = cr[y]; im[y * C + x] = ci[y]; }
  }
}
#endif

//------------------------------------------------------------------
// Per-thread scratch
//------------------------------------------------------------------

struct Scratch {
  std::vector<float> lg, tmp, hb, bl;                 // plane building
  std::vector<float> gref, gx, gy, gtile[2], sorted; // cell data
  std::vector<float> z1r, z1i, z2r, z2i, wr, wi;      // FFT buffers
  std::vector<uint8_t> clip, hdil, inv;
  Scratch() {
    const size_t pad = TILE + 2 * HALO;
    lg.resize(pad * pad); tmp.resize(pad * pad);
    hb.resize((TILE + 2) * pad); bl.resize((TILE + 2) * (TILE + 2));
    gref.resize(C * C); gx.resize(C * C); gy.resize(C * C); sorted.resize(C * C);
    gtile[0].resize(TILE * TILE); gtile[1].resize(TILE * TILE);
    for (auto *v : {&z1r, &z1i, &z2r, &z2i, &wr, &wi}) v->resize(C * C);
    const size_t ext = TILE + 2 * Lca2::INVALID_DILATE;
    clip.resize(ext * ext); hdil.resize(ext * ext); inv.resize(TILE * TILE);
  }
};

//------------------------------------------------------------------
// Invalid pixel map (reference: make_valid_mask)
//------------------------------------------------------------------

// inv[(y - ry0) * rw + (x - rx0)] = 1 where the pixel must not be used, for the
// region (rx0, ry0, rw, rh) inside the image.
void build_invalid(const Lca2Source &s, int rx0, int ry0, int rw, int rh, Scratch &sc) {
  const int W = static_cast<int>(s.width), H = static_cast<int>(s.height);
  const int D = Lca2::INVALID_DILATE;
  const int ex0 = std::max(0, rx0 - D), ey0 = std::max(0, ry0 - D);
  const int ex1 = std::min(W, rx0 + rw + D), ey1 = std::min(H, ry0 + rh + D);
  const int ew = ex1 - ex0, eh = ey1 - ey0;
  uint8_t *clip = sc.clip.data();
  for (int y = 0; y < eh; ++y) {
    uint8_t *o = clip + static_cast<size_t>(y) * ew;
    const size_t base = static_cast<size_t>(ey0 + y) * W + ex0;
    if (s.highlight_mask) {
      const float *m = s.highlight_mask + base;
      for (int x = 0; x < ew; ++x) o[x] = m[x] > 0.5f;
    } else if (s.clip_level > 0.f) {
      const float(*p)[3] = s.rgb + base;
      const float lv = s.clip_level;
      for (int x = 0; x < ew; ++x) o[x] = (p[x][0] >= lv) | (p[x][1] >= lv) | (p[x][2] >= lv);
    } else {
      std::memset(o, 0, ew);
    }
  }
  // (2D + 1) x (2D + 1) dilation, separable; pixels outside the image do not grow anything
  uint8_t *hd = sc.hdil.data();
  for (int y = 0; y < eh; ++y) {
    const uint8_t *i = clip + static_cast<size_t>(y) * ew;
    uint8_t *o = hd + static_cast<size_t>(y) * ew;
    std::memcpy(o, i, ew);
    for (int d = 1; d <= D; ++d) {
      for (int x = d; x < ew; ++x) o[x] |= i[x - d];
      for (int x = 0; x + d < ew; ++x) o[x] |= i[x + d];
    }
  }
  for (int y = 0; y < rh; ++y) {
    uint8_t *o = sc.inv.data() + static_cast<size_t>(y) * rw;
    const int ey = ry0 + y - ey0;
    const uint8_t *c = hd + static_cast<size_t>(ey) * ew + (rx0 - ex0);
    std::memcpy(o, c, rw);
    for (int d = 1; d <= D; ++d) {
      if (ey - d >= 0) { const uint8_t *r = c - static_cast<size_t>(d) * ew; for (int x = 0; x < rw; ++x) o[x] |= r[x]; }
      if (ey + d < eh) { const uint8_t *r = c + static_cast<size_t>(d) * ew; for (int x = 0; x < rw; ++x) o[x] |= r[x]; }
    }
  }
}

//------------------------------------------------------------------
// Log-gradient magnitude plane (reference: _grad_log)
//------------------------------------------------------------------

// out[rw * rh] = |Sobel(GaussianBlur(log(max(c, 0) + eps)))| over the region
// (rx0, ry0, rw, rh) inside the image.  Out-of-image neighbours use
// BORDER_REFLECT_101 like cv2.
void grad_plane(const Lca2Source &s, int ch, float eps, int rx0, int ry0, int rw, int rh,
                Scratch &sc, float *out) {
  const int W = static_cast<int>(s.width), H = static_cast<int>(s.height);
  const int pw = rw + 2 * HALO, ph = rh + 2 * HALO;
  const float *gk = kernels().gauss;

  // gather max(c, 0) + eps, then one vectorised log over the whole plane
  float *in = sc.tmp.data();
  const int sx0 = rx0 - HALO;
  const bool inside_x = sx0 >= 0 && sx0 + pw <= W;
  for (int j = 0; j < ph; ++j) {
    const int sy = reflect101(ry0 - HALO + j, H);
    const float(*row)[3] = s.rgb + static_cast<size_t>(sy) * W;
    float *o = in + static_cast<size_t>(j) * pw;
    if (inside_x) {
      for (int i = 0; i < pw; ++i) { const float v = row[sx0 + i][ch]; o[i] = (v > 0.f ? v : 0.f) + eps; }
    } else {
      for (int i = 0; i < pw; ++i) { const float v = row[reflect101(sx0 + i, W)][ch]; o[i] = (v > 0.f ? v : 0.f) + eps; }
    }
  }
  float *lg = sc.lg.data();
  const int n = pw * ph;
#if LCA2_HAVE_VDSP
  vvlogf(lg, in, &n);
#else
  for (int i = 0; i < n; ++i) lg[i] = std::log(in[i]);
#endif

  // horizontal Gaussian: output (rw + 2) wide, centred on columns HALO-1 .. HALO+rw
  const int bw = rw + 2;
  float *hb = sc.hb.data();
  for (int j = 0; j < ph; ++j) {
    const float *p = lg + static_cast<size_t>(j) * pw;
    float *o = hb + static_cast<size_t>(j) * bw;
    for (int t = 0; t < bw; ++t)
      o[t] = gk[0] * p[t] + gk[1] * p[t + 1] + gk[2] * p[t + 2] + gk[3] * p[t + 3] +
             gk[4] * p[t + 4] + gk[5] * p[t + 5] + gk[6] * p[t + 6];
  }
  // vertical Gaussian: (rh + 2) rows
  float *bl = sc.bl.data();
  for (int t = 0; t < rh + 2; ++t) {
    const float *p0 = hb + static_cast<size_t>(t) * bw;
    float *o = bl + static_cast<size_t>(t) * bw;
    for (int x = 0; x < bw; ++x)
      o[x] = gk[0] * p0[x] + gk[1] * p0[x + bw] + gk[2] * p0[x + 2 * bw] + gk[3] * p0[x + 3 * bw] +
             gk[4] * p0[x + 4 * bw] + gk[5] * p0[x + 5 * bw] + gk[6] * p0[x + 6 * bw];
  }
  // Sobel magnitude
  for (int y = 0; y < rh; ++y) {
    const float *a = bl + static_cast<size_t>(y) * bw;
    const float *b = a + bw, *c = b + bw;
    float *o = out + static_cast<size_t>(y) * rw;
    for (int x = 0; x < rw; ++x) {
      const float gx = (a[x + 2] + 2.f * b[x + 2] + c[x + 2]) - (a[x] + 2.f * b[x] + c[x]);
      const float gy = (c[x] + 2.f * c[x + 1] + c[x + 2]) - (a[x] + 2.f * a[x + 1] + a[x + 2]);
      o[x] = std::sqrt(gx * gx + gy * gy);
    }
  }
}

//------------------------------------------------------------------
// Median of G (reference: np.percentile(G, 50)), exact, parallel, deterministic
//------------------------------------------------------------------

inline uint32_t float_key(float v) {
  if (!(v > 0.f)) return 0;       // negatives and NaN count as 0 (the log clamps them to 0 anyway)
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return b;
}

float median_g(const Lca2Source &s) {
  const size_t N = s.width * s.height;
  int nt = 1;
#ifdef _OPENMP
  nt = omp_get_max_threads();
#endif
  std::vector<std::vector<uint32_t>> hist(nt, std::vector<uint32_t>(65536, 0));
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    int t = 0;
#ifdef _OPENMP
    t = omp_get_thread_num();
#endif
    uint32_t *h = hist[t].data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (long long i = 0; i < static_cast<long long>(N); ++i) h[float_key(s.rgb[i][1]) >> 16]++;
  }
  std::vector<uint64_t> total(65536, 0);
  for (int t = 0; t < nt; ++t)
    for (int b = 0; b < 65536; ++b) total[b] += hist[t][b];

  auto select = [&](uint64_t rank) -> float {
    uint64_t acc = 0;
    uint32_t bucket = 0;
    for (; bucket < 65536; ++bucket) {
      if (acc + total[bucket] > rank) break;
      acc += total[bucket];
    }
    const uint64_t in_rank = rank - acc;
    std::vector<std::vector<uint32_t>> lo(nt, std::vector<uint32_t>(65536, 0));
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      int t = 0;
#ifdef _OPENMP
      t = omp_get_thread_num();
#endif
      uint32_t *h = lo[t].data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (long long i = 0; i < static_cast<long long>(N); ++i) {
        const uint32_t k = float_key(s.rgb[i][1]);
        if ((k >> 16) == bucket) h[k & 0xFFFF]++;
      }
    }
    uint64_t a2 = 0;
    uint32_t low = 0;
    for (; low < 65536; ++low) {
      uint64_t c = 0;
      for (int t = 0; t < nt; ++t) c += lo[t][low];
      if (a2 + c > in_rank) break;
      a2 += c;
    }
    const uint32_t key = (bucket << 16) | low;
    float v;
    std::memcpy(&v, &key, 4);
    return v;
  };
  const uint64_t k0 = (N - 1) / 2, k1 = N / 2;
  const float v0 = select(k0);
  const float v1 = (k1 == k0) ? v0 : select(k1);
  return 0.5f * (v0 + v1);
}

//------------------------------------------------------------------
// Per-cell measurement (reference: estimate_cells, _lk_refine)
//------------------------------------------------------------------

struct CellOut {
  bool used = false;
  double x = 0, y = 0;
  double dx[2] = {0, 0}, dy[2] = {0, 0}, w[2] = {0, 0};   // [0] = R, [1] = B
};

// np.percentile(g, 90) with linear interpolation
double percentile90(const float *g, int n, float *work) {
  std::memcpy(work, g, sizeof(float) * n);
  const double pos = 0.9 * (n - 1);
  const int k = static_cast<int>(std::floor(pos));
  std::nth_element(work, work + k, work + n);
  const double lo = work[k];
  if (k + 1 >= n) return lo;
  const double hi = *std::min_element(work + k + 1, work + n);
  return lo + (pos - k) * (hi - lo);
}

// cv2.phaseCorrelate on the Hanning-windowed cell crops.  Fills sx, sy, response for R and B.
struct Phase { double sx[2], sy[2], resp[2]; };

void peak_of(const float *c, double &sx, double &sy, double &resp) {
  float best = -FLT_MAX;
  int by = 0, bx = 0;
  for (int y = 0; y < C; ++y) {
    const float *row = c + static_cast<size_t>((y + C / 2) & (C - 1)) * C;
    for (int x = 0; x < C; ++x) {
      const float v = row[(x + C / 2) & (C - 1)];
      if (v > best) { best = v; by = y; bx = x; }
    }
  }
  const int y0 = std::max(0, by - 2), y1 = std::min(C - 1, by + 2);
  const int x0 = std::max(0, bx - 2), x1 = std::min(C - 1, bx + 2);
  double cx = 0, cy = 0, sum = 0;
  for (int y = y0; y <= y1; ++y) {
    const float *row = c + static_cast<size_t>((y + C / 2) & (C - 1)) * C;
    for (int x = x0; x <= x1; ++x) {
      const double v = row[(x + C / 2) & (C - 1)];
      cx += x * v; cy += y * v; sum += v;
    }
  }
  resp = sum / (static_cast<double>(C) * C);
  sum += DBL_EPSILON;
  sx = C / 2.0 - cx / sum;
  sy = C / 2.0 - cy / sum;
}

Phase phase_correlate(const float *ref, const float *tgt_r, const float *tgt_b, int tstride, Scratch &sc) {
  const float *hn = kernels().hann;
  // z1 = ref + i R, z2 = B (windowed): one complex FFT carries two real images
  for (int y = 0; y < C; ++y) {
    const float wy = hn[y];
    float *a = &sc.z1r[static_cast<size_t>(y) * C], *b = &sc.z1i[static_cast<size_t>(y) * C];
    float *c = &sc.z2r[static_cast<size_t>(y) * C];
    const float *r = ref + static_cast<size_t>(y) * C;
    const float *p = tgt_r + static_cast<size_t>(y) * tstride;
    const float *q = tgt_b + static_cast<size_t>(y) * tstride;
    for (int x = 0; x < C; ++x) {
      const float w = wy * hn[x];
      a[x] = r[x] * w; b[x] = p[x] * w; c[x] = q[x] * w;
    }
  }
  std::memset(sc.z2i.data(), 0, sizeof(float) * C * C);
  fft2d(sc.z1r.data(), sc.z1i.data(), false);
  fft2d(sc.z2r.data(), sc.z2i.data(), false);

  // P = F_ref * conj(F_tgt); C = P / |P| (cv2: P |P| / (|P|^2 + eps)); pack C_R + i C_B for one inverse FFT
  const float eps = FLT_EPSILON;
  for (int ky = 0; ky < C; ++ky) {
    const int nky = (C - ky) & (C - 1);
    for (int kx = 0; kx < C; ++kx) {
      const int nkx = (C - kx) & (C - 1);
      const size_t k = static_cast<size_t>(ky) * C + kx, kn = static_cast<size_t>(nky) * C + nkx;
      const float ar = sc.z1r[k], ai = sc.z1i[k], br = sc.z1r[kn], bi = sc.z1i[kn];
      const float fr = 0.5f * (ar + br), fi = 0.5f * (ai - bi);          // F_ref
      const float rr = 0.5f * (ai + bi), ri = -0.5f * (ar - br);          // F_R
      const float qr = sc.z2r[k], qi = sc.z2i[k];                         // F_B
      float pr = fr * rr + fi * ri, pi = fi * rr - fr * ri;               // F_ref * conj(F_R)
      float m = std::sqrt(pr * pr + pi * pi);
      float g = m / (m * m + eps);
      const float cr_r = pr * g, cr_i = pi * g;
      pr = fr * qr + fi * qi; pi = fi * qr - fr * qi;                     // F_ref * conj(F_B)
      m = std::sqrt(pr * pr + pi * pi);
      g = m / (m * m + eps);
      const float cb_r = pr * g, cb_i = pi * g;
      sc.wr[k] = cr_r - cb_i;                                             // C_R + i C_B
      sc.wi[k] = cr_i + cb_r;
    }
  }
  fft2d(sc.wr.data(), sc.wi.data(), true);
  Phase p;
  peak_of(sc.wr.data(), p.sx[0], p.sy[0], p.resp[0]);
  peak_of(sc.wi.data(), p.sx[1], p.sy[1], p.resp[1]);
  return p;
}

// Reference gradient (Sobel/8 inside the cell crop, BORDER_REFLECT_101) and its normal matrix.
struct RefGrad { double a00, a01, a11; bool ok; };

RefGrad ref_gradient(const float *g, float *gx, float *gy) {
  double a00 = 0, a01 = 0, a11 = 0;
  for (int y = 0; y < C; ++y) {
    const int ym = reflect101(y - 1, C), yp = reflect101(y + 1, C);
    const float *r0 = g + static_cast<size_t>(ym) * C, *r1 = g + static_cast<size_t>(y) * C,
                *r2 = g + static_cast<size_t>(yp) * C;
    for (int x = 0; x < C; ++x) {
      const int xm = reflect101(x - 1, C), xp = reflect101(x + 1, C);
      const float sx = (r0[xp] + 2.f * r1[xp] + r2[xp]) - (r0[xm] + 2.f * r1[xm] + r2[xm]);
      const float sy = (r2[xm] + 2.f * r2[x] + r2[xp]) - (r0[xm] + 2.f * r0[x] + r0[xp]);
      const float fx = sx * 0.125f, fy = sy * 0.125f;
      gx[y * C + x] = fx; gy[y * C + x] = fy;
      a00 += static_cast<double>(fx) * fx; a01 += static_cast<double>(fx) * fy; a11 += static_cast<double>(fy) * fy;
    }
  }
  const double det = a00 * a11 - a01 * a01, tr = a00 + a11;
  const double eig_min = 0.5 * (tr - std::sqrt((a00 - a11) * (a00 - a11) + 4 * a01 * a01));
  return {a00, a01, a11, !(det <= 1e-9 || eig_min < Lca2::LK_MIN_EIGEN_RATIO * tr)};
}

// Lucas-Kanade on the gradient-magnitude planes, starting from the phase-correlation result.
// `tile` covers image region [tx0, tx0 + tw) x [ty0, ty0 + th); the cell origin is (x0, y0).
bool lk_refine(const RefGrad &rg, const float *gref, const float *gx, const float *gy,
               const float *tile, int tw, int th, int tx0, int ty0, int x0, int y0,
               int W, int H, double &dx, double &dy) {
  if (!rg.ok) return false;
  int colmap[C + 1], rowmap[C + 1];
  for (int it = 0; it < Lca2::LK_ITERATIONS; ++it) {
    const int ix = static_cast<int>(std::floor(dx)), iy = static_cast<int>(std::floor(dy));
    const float fx = static_cast<float>(dx - ix), fy = static_cast<float>(dy - iy);
    for (int i = 0; i <= C; ++i) {
      colmap[i] = std::clamp(reflect_edge(x0 + i + ix, W) - tx0, 0, tw - 1);
      rowmap[i] = std::clamp(reflect_edge(y0 + i + iy, H) - ty0, 0, th - 1);
    }
    const float w00 = (1.f - fx) * (1.f - fy), w01 = fx * (1.f - fy), w10 = (1.f - fx) * fy, w11 = fx * fy;
    const bool contiguous = (colmap[C] - colmap[0] == C);
    double bx = 0, by = 0;
    for (int j = 0; j < C; ++j) {
      const float *t0 = tile + static_cast<size_t>(rowmap[j]) * tw;
      const float *t1 = tile + static_cast<size_t>(rowmap[j + 1]) * tw;
      const float *rf = gref + static_cast<size_t>(j) * C, *px = gx + static_cast<size_t>(j) * C,
                  *py = gy + static_cast<size_t>(j) * C;
      float lx[8] = {0}, ly[8] = {0};
      if (contiguous) {
        const float *p0 = t0 + colmap[0], *p1 = t1 + colmap[0];
        for (int i = 0; i < C; i += 8)
          for (int l = 0; l < 8; ++l) {
            const float w = w00 * p0[i + l] + w01 * p0[i + l + 1] + w10 * p1[i + l] + w11 * p1[i + l + 1];
            const float e = w - rf[i + l];
            lx[l] += px[i + l] * e; ly[l] += py[i + l] * e;
          }
      } else {
        for (int i = 0; i < C; i += 8)
          for (int l = 0; l < 8; ++l) {
            const int a = colmap[i + l], b = colmap[i + l + 1];
            const float w = w00 * t0[a] + w01 * t0[b] + w10 * t1[a] + w11 * t1[b];
            const float e = w - rf[i + l];
            lx[l] += px[i + l] * e; ly[l] += py[i + l] * e;
          }
      }
      for (int l = 0; l < 8; ++l) { bx += lx[l]; by += ly[l]; }
    }
    const double det = rg.a00 * rg.a11 - rg.a01 * rg.a01;
    const double s0 = (rg.a11 * -bx - rg.a01 * -by) / det;
    const double s1 = (-rg.a01 * -bx + rg.a00 * -by) / det;
    dx += s0; dy += s1;
    if (std::fabs(dx) > Lca2::PHASE_MAX_SHIFT || std::fabs(dy) > Lca2::PHASE_MAX_SHIFT) return false;
    if (std::fabs(s0) < Lca2::LK_STEP_STOP && std::fabs(s1) < Lca2::LK_STEP_STOP) break;
  }
  return true;
}

void measure_cell(const Lca2Source &s, float eps, int cx, int cy, Scratch &sc, CellOut &out) {
  const int W = static_cast<int>(s.width), H = static_cast<int>(s.height);
  const int x0 = cx * C, y0 = cy * C;
  const int tx0 = std::max(0, x0 - MARGIN), ty0 = std::max(0, y0 - MARGIN);
  const int tx1 = std::min(W, x0 + C + MARGIN), ty1 = std::min(H, y0 + C + MARGIN);
  const int tw = tx1 - tx0, th = ty1 - ty0;
  const int ox = x0 - tx0, oy = y0 - ty0;

  build_invalid(s, tx0, ty0, tw, th, sc);
  long long n_inv = 0;
  for (int y = 0; y < C; ++y) {
    const uint8_t *r = sc.inv.data() + static_cast<size_t>(oy + y) * tw + ox;
    for (int x = 0; x < C; ++x) n_inv += r[x];
  }
  const double valid_fraction = 1.0 - static_cast<double>(n_inv) / (static_cast<double>(C) * C);
  if (valid_fraction < Lca2::MIN_VALID_FRACTION) return;

  grad_plane(s, 1, eps, x0, y0, C, C, sc, sc.gref.data());
  for (int y = 0; y < C; ++y) {
    const uint8_t *r = sc.inv.data() + static_cast<size_t>(oy + y) * tw + ox;
    float *g = sc.gref.data() + static_cast<size_t>(y) * C;
    for (int x = 0; x < C; ++x) if (r[x]) g[x] = 0.f;
  }
  const double texture = percentile90(sc.gref.data(), C * C, sc.sorted.data());
  if (texture < Lca2::TEXTURE_MIN) return;

  for (int k = 0; k < 2; ++k) {
    float *t = sc.gtile[k].data();
    grad_plane(s, k == 0 ? 0 : 2, eps, tx0, ty0, tw, th, sc, t);
    const size_t n = static_cast<size_t>(tw) * th;
    for (size_t i = 0; i < n; ++i) if (sc.inv[i]) t[i] = 0.f;
  }

  const Phase ph = phase_correlate(sc.gref.data(), sc.gtile[0].data() + static_cast<size_t>(oy) * tw + ox,
                                   sc.gtile[1].data() + static_cast<size_t>(oy) * tw + ox, tw, sc);
  const RefGrad rg = ref_gradient(sc.gref.data(), sc.gx.data(), sc.gy.data());
  out.used = true;
  out.x = x0 + C / 2.0;
  out.y = y0 + C / 2.0;
  for (int k = 0; k < 2; ++k) {
    double sx = ph.sx[k], sy = ph.sy[k];
    bool ok = std::fabs(sx) < Lca2::PHASE_MAX_SHIFT && std::fabs(sy) < Lca2::PHASE_MAX_SHIFT;
    if (ok) ok = lk_refine(rg, sc.gref.data(), sc.gx.data(), sc.gy.data(), sc.gtile[k].data(), tw, th,
                           tx0, ty0, x0, y0, W, H, sx, sy);
    out.dx[k] = sx; out.dy[k] = sy;
    out.w[k] = ok ? ph.resp[k] * std::min(texture, 1.0) : 0.0;
  }
}

//------------------------------------------------------------------
// Model fit (reference: fit_model and helpers)
//------------------------------------------------------------------

struct ChannelData {
  std::vector<double> px, py, dx, dy, w;   // w: median-normalised weights (> 0 cells only)
};

double weighted_median(const std::vector<double> &v, const std::vector<double> &w) {
  const size_t n = v.size();
  if (n == 0) return LateralCaInfo::kNaN;
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
  std::vector<double> cw(n);
  double acc = 0;
  for (size_t i = 0; i < n; ++i) { acc += w[idx[i]]; cw[i] = acc; }
  const double half = cw[n - 1] / 2;
  size_t k = std::lower_bound(cw.begin(), cw.end(), half) - cw.begin();   // np.searchsorted(side="left")
  if (k > n - 1) k = n - 1;
  return v[idx[k]];
}

double plain_median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

ChannelData channel_data(const std::vector<CellOut> &cells, int k, int W, int H) {
  // usable = finite and w > 0, then drop w < MIN_WEIGHT_RATIO * median (CellShifts.channel)
  auto usable = [k](const CellOut &c) {
    return std::isfinite(c.dx[k]) && std::isfinite(c.dy[k]) && std::isfinite(c.w[k]) && c.w[k] > 0;
  };
  std::vector<double> pos;
  for (const auto &c : cells) if (usable(c)) pos.push_back(c.w[k]);
  const double floor_w = pos.empty() ? 0.0 : Lca2::MIN_WEIGHT_RATIO * plain_median(pos);
  ChannelData d;
  for (const auto &c : cells) {
    if (!usable(c) || c.w[k] < floor_w) continue;
    d.px.push_back(c.x - W / 2.0); d.py.push_back(c.y - H / 2.0);
    d.dx.push_back(c.dx[k]); d.dy.push_back(c.dy[k]); d.w.push_back(c.w[k]);
  }
  if (!d.w.empty()) {
    const double med = plain_median(d.w);
    for (auto &w : d.w) w /= med;
  }
  return d;
}

// Gaussian elimination with partial pivoting
void solve4(double m[4][4], double r[4], double out[4]) {
  for (int c = 0; c < 4; ++c) {
    int p = c;
    for (int i = c + 1; i < 4; ++i) if (std::fabs(m[i][c]) > std::fabs(m[p][c])) p = i;
    if (p != c) { for (int j = 0; j < 4; ++j) std::swap(m[c][j], m[p][j]); std::swap(r[c], r[p]); }
    for (int i = c + 1; i < 4; ++i) {
      const double f = m[i][c] / m[c][c];
      for (int j = c; j < 4; ++j) m[i][j] -= f * m[c][j];
      r[i] -= f * r[c];
    }
  }
  for (int i = 3; i >= 0; --i) {
    double a = r[i];
    for (int j = i + 1; j < 4; ++j) a -= m[i][j] * out[j];
    out[i] = a / m[i][i];
  }
}

constexpr double RAYLEIGH_MEDIAN = 1.1774;   // median / sigma of the length of a 2-component Gaussian vector

// (a1, a3, tx, ty) by Huber IRLS on the 2D shift vector.  Returns the robust scale in `scale`.
void fit_odd(const ChannelData &d, double hd, double param[4], double &scale) {
  const size_t n = d.w.size();
  std::vector<double> qx(n), qy(n), rn2(n), h(n, 1.0), mag(n);
  for (size_t i = 0; i < n; ++i) { qx[i] = d.px[i] / hd; qy[i] = d.py[i] / hd; rn2[i] = qx[i] * qx[i] + qy[i] * qy[i]; }
  for (int k = 0; k < 4; ++k) param[k] = 0;
  scale = Lca2::SCALE_FLOOR;
  for (int it = 0; it < Lca2::IRLS_ITERATIONS; ++it) {
    double m[4][4] = {{0}}, rhs[4] = {0};
    for (size_t i = 0; i < n; ++i) {
      const double wh = d.w[i] * h[i];
      const double bx[4] = {qx[i], rn2[i] * qx[i], 1.0, 0.0};
      const double by[4] = {qy[i], rn2[i] * qy[i], 0.0, 1.0};
      for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) m[a][b] += wh * (bx[a] * bx[b] + by[a] * by[b]);
        rhs[a] += wh * (bx[a] * d.dx[i] + by[a] * d.dy[i]);
      }
    }
    for (int a = 0; a < 4; ++a) m[a][a] += 1e-12;
    solve4(m, rhs, param);
    for (size_t i = 0; i < n; ++i) {
      const double ex = d.dx[i] - (param[0] * qx[i] + param[1] * rn2[i] * qx[i] + param[2]);
      const double ey = d.dy[i] - (param[0] * qy[i] + param[1] * rn2[i] * qy[i] + param[3]);
      mag[i] = std::hypot(ex, ey);
    }
    scale = std::max(1.4826 * weighted_median(mag, d.w) / RAYLEIGH_MEDIAN, Lca2::SCALE_FLOOR);
    for (size_t i = 0; i < n; ++i) h[i] = std::min(1.0, Lca2::HUBER_K * scale / std::max(mag[i], 1e-9));
  }
}

struct ModelFit {
  int width = 0, height = 0, gh = 0, gw = 0;
  double hd = 0;
  double coef[2][2] = {{0, 0}, {0, 0}};
  double shift[2][2] = {{0, 0}, {0, 0}};
  std::vector<float> grid[2];       // (gh, gw, 2)
};

void model_shift(const double coef[2], const double shift[2], double hd, int W, int H,
                 double x, double y, double &sx, double &sy) {
  const double qx = (x - W / 2.0) / hd, qy = (y - H / 2.0) / hd;
  const double k = coef[0] + coef[1] * (qx * qx + qy * qy);
  sx = k * qx + shift[0];
  sy = k * qy + shift[1];
}

void grid_shape(int W, int H, int &gh, int &gw) {
  if (W >= H) { gh = Lca2::LOCAL_GRID_SHORT; gw = Lca2::LOCAL_GRID_LONG; }
  else        { gh = Lca2::LOCAL_GRID_LONG;  gw = Lca2::LOCAL_GRID_SHORT; }
}

// bilinear interpolation of the residual grid, clamped at the outermost nodes (reference: _bilinear_grid)
void grid_shift(const std::vector<float> &grid, int gh, int gw, int W, int H, double x, double y,
                double &sx, double &sy) {
  const double fx = std::clamp(x * gw / W - 0.5, 0.0, gw - 1.0);
  const double fy = std::clamp(y * gh / H - 0.5, 0.0, gh - 1.0);
  const int x0 = std::min(static_cast<int>(fx), gw - 2), y0 = std::min(static_cast<int>(fy), gh - 2);
  const double tx = fx - x0, ty = fy - y0;
  auto at = [&](int yy, int xx, int c) { return static_cast<double>(grid[(static_cast<size_t>(yy) * gw + xx) * 2 + c]); };
  double v[2];
  for (int c = 0; c < 2; ++c) {
    const double top = at(y0, x0, c) * (1 - tx) + at(y0, x0 + 1, c) * tx;
    const double bot = at(y0 + 1, x0, c) * (1 - tx) + at(y0 + 1, x0 + 1, c) * tx;
    v[c] = top * (1 - ty) + bot * ty;
  }
  sx = v[0]; sy = v[1];
}

// total shift of channel k (0 = R, 1 = B) at (x, y): radial model + translation + local grid
void total_shift(const ModelFit &m, int k, double x, double y, double &sx, double &sy) {
  double rx, ry, gx, gy;
  model_shift(m.coef[k], m.shift[k], m.hd, m.width, m.height, x, y, rx, ry);
  grid_shift(m.grid[k], m.gh, m.gw, m.width, m.height, x, y, gx, gy);
  sx = rx + gx; sy = ry + gy;
}

std::vector<float> fit_local_grid(const ChannelData &d, const double coef[2], const double shift[2],
                                  double hd, double scale, int W, int H) {
  int gh, gw;
  grid_shape(W, H, gh, gw);
  const size_t n = d.w.size();
  std::vector<double> ax(n), ay(n), rx(n), ry(n);
  for (size_t i = 0; i < n; ++i) {
    ax[i] = d.px[i] + W / 2.0; ay[i] = d.py[i] + H / 2.0;
    double mx, my;
    model_shift(coef, shift, hd, W, H, ax[i], ay[i], mx, my);
    rx[i] = d.dx[i] - mx; ry[i] = d.dy[i] - my;
  }
  const double sig_x = Lca2::LOCAL_SIGMA_NODES * W / gw, sig_y = Lca2::LOCAL_SIGMA_NODES * H / gh;
  std::vector<float> out(static_cast<size_t>(gh) * gw * 2, 0.f);
  std::vector<double> base(n), h(n);
  for (int j = 0; j < gh; ++j) {
    for (int i = 0; i < gw; ++i) {
      const double nx = (i + 0.5) * W / gw, ny = (j + 0.5) * H / gh;
      double support = 0;
      for (size_t c = 0; c < n; ++c) {
        const double ux = (nx - ax[c]) / sig_x, uy = (ny - ay[c]) / sig_y;
        base[c] = std::exp(-0.5 * (ux * ux + uy * uy)) * d.w[c];
        support += base[c];
        h[c] = 1.0;
      }
      double vx = 0, vy = 0;
      for (int it = 0; it < Lca2::LOCAL_IRLS_ITERATIONS; ++it) {
        double tot = 0, sxr = 0, syr = 0;
        for (size_t c = 0; c < n; ++c) { const double w = base[c] * h[c]; tot += w; sxr += w * rx[c]; syr += w * ry[c]; }
        vx = sxr / std::max(tot, 1e-12);
        vy = syr / std::max(tot, 1e-12);
        for (size_t c = 0; c < n; ++c)
          h[c] = std::min(1.0, Lca2::HUBER_K * scale / std::max(std::hypot(rx[c] - vx, ry[c] - vy), 1e-9));
      }
      double tot = 0;
      for (size_t c = 0; c < n; ++c) tot += base[c] * h[c];
      const double shrink = tot / (tot + Lca2::LOCAL_SHRINK);
      vx *= shrink; vy *= shrink;
      if (support < Lca2::LOCAL_MIN_SUPPORT) { vx = 0; vy = 0; }
      const size_t o = (static_cast<size_t>(j) * gw + i) * 2;
      out[o] = static_cast<float>(std::clamp(vx, -Lca2::LOCAL_LIMIT, Lca2::LOCAL_LIMIT));
      out[o + 1] = static_cast<float>(std::clamp(vy, -Lca2::LOCAL_LIMIT, Lca2::LOCAL_LIMIT));
    }
  }
  return out;
}

//------------------------------------------------------------------
// Field construction
//------------------------------------------------------------------

void zero_field(size_t W, size_t H, LateralCaField &f) {
  f.width = W; f.height = H;
  f.map_w = f.map_h = 2;
  f.clamp_shift = static_cast<float>(Lca2::FIELD_CLAMP);
  f.dx_r.assign(4, 0.f); f.dy_r.assign(4, 0.f); f.dx_b.assign(4, 0.f); f.dy_b.assign(4, 0.f);
}

void fail(LateralCaField &f, size_t W, size_t H, const char *status, const std::string &reason) {
  zero_field(W, H, f);
  f.info.status = status;
  f.info.reason = reason;
}

std::string fmt(const char *format, double a = 0, double b = 0, double c = 0, double d = 0) {
  char buf[200];
  std::snprintf(buf, sizeof(buf), format, a, b, c, d);
  return buf;
}

// Why a fit whose residual is above the normal limit must not be applied at
// all.  Empty when the radial + translation fallback may be used.
std::string fallback_veto(const ChannelData data[2], double hd, double residual) {
  if (!(residual <= Lca2::FALLBACK_MAX_RESIDUAL))
    return fmt("residual above fallback limit %.2fpx", Lca2::FALLBACK_MAX_RESIDUAL);
  for (int k = 0; k < 2; ++k) {
    const size_t n = data[k].w.size();
    int inner = 0, outer = 0;
    for (size_t i = 0; i < n; ++i) {
      const double rn = std::hypot(data[k].px[i], data[k].py[i]) / hd;
      inner += rn < Lca2::FALLBACK_INNER_RN;
      outer += rn > Lca2::FALLBACK_OUTER_RN;
    }
    if (n < static_cast<size_t>(Lca2::FALLBACK_MIN_CELLS))
      return fmt("too few cells for fallback (%.0f, need %.0f)", static_cast<double>(n), Lca2::FALLBACK_MIN_CELLS);
    if (inner < Lca2::MIN_CELLS || outer < Lca2::MIN_CELLS)
      return fmt("radius range too narrow for fallback (inner %.0f, outer %.0f, need %.0f)", inner, outer, Lca2::MIN_CELLS);
  }
  return {};
}

} // namespace

//==================================================================
// Entry point
//==================================================================

bool lca2_estimate(const Lca2Source &src, LateralCaField &field) {
  field = LateralCaField{};
  if (!src.rgb || src.width == 0 || src.height == 0) return false;
  const size_t W = src.width, H = src.height;

  // log offset from the median of G (reference: estimate_cells)
  const double med = median_g(src);
  const float eps = static_cast<float>(std::max(med * Lca2::LOG_EPS_RATIO, Lca2::LOG_EPS_MIN));
  kernels();
#if LCA2_HAVE_VDSP
  fft_setup();
#endif

  const int ncx = static_cast<int>(W / C), ncy = static_cast<int>(H / C);
  std::vector<CellOut> all(static_cast<size_t>(std::max(0, ncx) * std::max(0, ncy)));
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    Scratch sc;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
    for (int i = 0; i < static_cast<int>(all.size()); ++i)
      measure_cell(src, eps, i % ncx, i / ncx, sc, all[i]);
  }

  std::vector<CellOut> cells;
  for (const auto &c : all) if (c.used) cells.push_back(c);

  LateralCaInfo &info = field.info;
  info.cell_x.reserve(cells.size());
  for (const auto &c : cells) {
    info.cell_x.push_back(static_cast<float>(c.x)); info.cell_y.push_back(static_cast<float>(c.y));
    info.cell_dx_r.push_back(static_cast<float>(c.dx[0])); info.cell_dy_r.push_back(static_cast<float>(c.dy[0]));
    info.cell_w_r.push_back(static_cast<float>(c.w[0]));
    info.cell_dx_b.push_back(static_cast<float>(c.dx[1])); info.cell_dy_b.push_back(static_cast<float>(c.dy[1]));
    info.cell_w_b.push_back(static_cast<float>(c.w[1]));
  }

  const int Wi = static_cast<int>(W), Hi = static_cast<int>(H);
  ChannelData data[2] = {channel_data(cells, 0, Wi, Hi), channel_data(cells, 1, Wi, Hi)};
  const int n_r = static_cast<int>(data[0].w.size()), n_b = static_cast<int>(data[1].w.size());
  info.n_cells = std::min(n_r, n_b);
  if (info.n_cells < Lca2::MIN_CELLS) {
    fail(field, W, H, "failed", fmt("too few usable cells (R %.0f, B %.0f, need %.0f)", n_r, n_b, Lca2::MIN_CELLS));
    return true;
  }

  ModelFit model;
  model.width = Wi; model.height = Hi;
  model.hd = std::hypot(W / 2.0, H / 2.0);
  grid_shape(Wi, Hi, model.gh, model.gw);
  double scale[2], tangential = 0;
  for (int k = 0; k < 2; ++k) {
    double p[4];
    fit_odd(data[k], model.hd, p, scale[k]);
    model.coef[k][0] = p[0]; model.coef[k][1] = p[1];
    model.shift[k][0] = p[2]; model.shift[k][1] = p[3];
    // tangential component around the image centre (diagnostic; a real lateral CA is radial)
    std::vector<double> t(data[k].w.size());
    for (size_t i = 0; i < t.size(); ++i) {
      const double r = std::max(std::hypot(data[k].px[i], data[k].py[i]), 1e-6);
      t[i] = std::fabs(-data[k].dx[i] * data[k].py[i] / r + data[k].dy[i] * data[k].px[i] / r);
    }
    tangential = std::max(tangential, 1.4826 * weighted_median(t, data[k].w));
  }
  info.coef_r = {model.coef[0][0], model.coef[0][1]};
  info.coef_b = {model.coef[1][0], model.coef[1][1]};
  info.shift_r = {model.shift[0][0], model.shift[0][1]};
  info.shift_b = {model.shift[1][0], model.shift[1][1]};
  info.scale = {scale[0], scale[1]};
  info.robust_residual = std::max(scale[0], scale[1]);
  info.tangential_residual = tangential;
  info.edge_shift = {model.coef[0][0] + model.coef[0][1], model.coef[1][0] + model.coef[1][1]};

  const bool fallback = info.robust_residual > Lca2::MAX_ROBUST_RESIDUAL;
  const std::string poor_fit = fallback
      ? fmt("fit residual too large (%.2fpx > %.2fpx)", info.robust_residual, Lca2::MAX_ROBUST_RESIDUAL)
      : std::string();
  if (fallback) {
    const std::string veto = fallback_veto(data, model.hd, info.robust_residual);
    if (!veto.empty()) {
      fail(field, W, H, "failed", poor_fit + "; " + veto);
      return true;
    }
  }
  // edge corners and edge midpoints
  double edge_max = 0;
  for (int k = 0; k < 2; ++k)
    for (double ex : {0.0, W / 2.0, static_cast<double>(W)})
      for (double ey : {0.0, H / 2.0, static_cast<double>(H)}) {
        if (ex == W / 2.0 && ey == H / 2.0) continue;
        double sx, sy;
        model_shift(model.coef[k], model.shift[k], model.hd, Wi, Hi, ex, ey, sx, sy);
        edge_max = std::max(edge_max, std::hypot(sx, sy));
      }
  info.edge_max = edge_max;
  if (edge_max > Lca2::MAX_EDGE_SHIFT) {
    fail(field, W, H, "failed", fmt("edge shift too large (%.1fpx > %.1fpx)", edge_max, Lca2::MAX_EDGE_SHIFT));
    return true;
  }

  for (int k = 0; k < 2; ++k)
    model.grid[k] = fallback   // the local grid is the least certain part
        ? std::vector<float>(static_cast<size_t>(model.gh) * model.gw * 2, 0.f)
        : fit_local_grid(data[k], model.coef[k], model.shift[k], model.hd, scale[k], Wi, Hi);

  // Effect of the correction on the outer cells: median misalignment before / after the model
  for (int k = 0; k < 2; ++k) {
    std::vector<double> mb, ma, ww;
    for (size_t i = 0; i < data[k].w.size(); ++i) {
      if (std::hypot(data[k].px[i], data[k].py[i]) / model.hd <= Lca2::OUTER_RN_MIN) continue;
      double sx, sy;
      total_shift(model, k, data[k].px[i] + W / 2.0, data[k].py[i] + H / 2.0, sx, sy);
      mb.push_back(std::hypot(data[k].dx[i], data[k].dy[i]));
      ma.push_back(std::hypot(data[k].dx[i] - sx, data[k].dy[i] - sy));
      ww.push_back(data[k].w[i]);
    }
    const double b = weighted_median(mb, ww), a = weighted_median(ma, ww);
    info.before[k] = b;
    info.after[k] = a;
    info.reduction[k] = std::isfinite(b - a) ? b - a : 0.0;
  }
  info.grid_h = model.gh; info.grid_w = model.gw;
  info.grid_r = model.grid[0]; info.grid_b = model.grid[1];
  if (fallback) {
    // only the channels that gain are corrected
    for (int k = 0; k < 2; ++k)
      if (info.reduction[k] < Lca2::MIN_USEFUL_REDUCTION)
        for (int a = 0; a < 2; ++a) model.coef[k][a] = model.shift[k][a] = 0;
    if (info.reduction[0] < Lca2::MIN_USEFUL_REDUCTION && info.reduction[1] < Lca2::MIN_USEFUL_REDUCTION) {
      zero_field(W, H, field);
      info.status = "failed";
      info.reason = poor_fit + "; fallback gains too little";
      return true;
    }
  }
  if (info.reduction[0] < Lca2::MIN_USEFUL_REDUCTION && info.reduction[1] < Lca2::MIN_USEFUL_REDUCTION) {
    zero_field(W, H, field);
    info.status = "skipped";
    info.reason = fmt("correction gains too little (R %.2f->%.2f, B %.2f->%.2f)",
                      info.before[0], info.after[0], info.before[1], info.after[1]);
    return true;
  }

  // Sample the model at the field nodes.  See FIELD_OVERSAMPLE for why this grid is exact enough.
  field.width = W; field.height = H;
  field.map_w = static_cast<size_t>(model.gw) * Lca2::FIELD_OVERSAMPLE;
  field.map_h = static_cast<size_t>(model.gh) * Lca2::FIELD_OVERSAMPLE;
  field.clamp_shift = static_cast<float>(Lca2::FIELD_CLAMP);
  const size_t nodes = field.map_w * field.map_h;
  field.dx_r.resize(nodes); field.dy_r.resize(nodes); field.dx_b.resize(nodes); field.dy_b.resize(nodes);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int j = 0; j < static_cast<int>(field.map_h); ++j) {
    const double y = (j + 0.5) * H / field.map_h;
    for (size_t i = 0; i < field.map_w; ++i) {
      const double x = (i + 0.5) * W / field.map_w;
      double sx, sy;
      const size_t o = static_cast<size_t>(j) * field.map_w + i;
      total_shift(model, 0, x, y, sx, sy);
      field.dx_r[o] = static_cast<float>(sx); field.dy_r[o] = static_cast<float>(sy);
      total_shift(model, 1, x, y, sx, sy);
      field.dx_b[o] = static_cast<float>(sx); field.dy_b[o] = static_cast<float>(sy);
    }
  }
  info.status = "ok";
  if (fallback) info.reason = poor_fit + "; applied radial + translation only";
  return true;
}

} // namespace libraw_enhanced
