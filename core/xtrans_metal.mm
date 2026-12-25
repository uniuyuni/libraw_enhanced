// X-Trans 3-pass demosaic on Metal, bit-identical to XTrans_Processor::run_3pass (cpu_accelerator.cpp).
//
// Same tile grid as the CPU, and each tile has its own scratch with the CPU's array layout (the eight RGB planes are
// contiguous, so the CPU's flat-offset neighbour reads that wrap over a row or plane edge read the same values).
// Each channel of the RGB planes is stored as its own array. The CPU's in-place loops (green and the colour filling)
// run as one thread per pixel: within one loop no pixel reads or writes what another pixel of that loop writes. Only
// the green min/max stays one thread per tile row (its value depends on where the row loop starts). The scratch is
// not zeroed: every element is written before it is read.
// Compiled without fast-math and FMA contraction (setup.py / CMakeLists.txt). Metal flushes subnormals to zero and
// the CPU does not: inputs that could produce them are refused.
//
// Do not turn fast-math on. The CPU's choices are exact float comparisons on nearly-equal values (mostly the
// homogeneity threshold `p <= 8 * min` in k_homo; likely worst where the smallest derivative is exactly 0), so a one-ulp change
// moves whole pixels to other directions (differences up to 0.8): FMA contraction in k_green, k_recalc, k_block or
// k_drv, reassociation in k_green, or x * (1 / maximum) instead of x / maximum in k_init, k_minmax or k_green.
// XTRANS_RELAX=1 allows contraction/reassociation only in the kernels where the output stayed bit-identical
// (XT_BOTH, XT_REASSOC). It was not measurably faster.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#include "xtrans_metal.h"

namespace libraw_enhanced {
namespace {

constexpr int TS = 114;
constexpr int STEP = TS - 16;
// Experiment: tiles in flight from XTRANS_BATCH (default 64; 64 * 1.96 MB = 125 MB of scratch)
static int batch_from_env() { const char* e = std::getenv("XTRANS_BATCH"); const int b = e ? std::atoi(e) : 64; return b > 0 ? b : 64; }
constexpr int FSTRIDE = 8 * TS * TS * 3 + 8 * (TS - 10) * (TS - 10) + TS * (TS / 2) * 2;  // floats per tile
static_assert(FSTRIDE % 4 == 0 && (TS * TS) % 4 == 0, "k_copy moves float4");
constexpr int BSTRIDE = 3 * 8 * TS * TS;                                                  // bytes per tile

// mrow/mcol: the CPU's tile end (image coordinates); mr/mc: the tile-relative end it uses after the homogeneity maps
struct Tile { int top, left, mrow, mcol, mr, mc; };
struct Glob { int W; float maximum; int sgrow, sgcol; int right_shift[3]; int xtrans[36]; int hex0[3][3][8], hex1[3][3][8]; };

const char* kSource = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#ifdef XT_RELAX
#define XT_REASSOC _Pragma("clang fp reassociate(on)")
#define XT_BOTH _Pragma("clang fp contract(fast)") XT_REASSOC
#else
#define XT_REASSOC
#define XT_BOTH
#endif

constant int TS = 114, GW = 57, DW = 104;
// offsets (floats) into one tile's float scratch; the eight RGB planes come first
constant int F_DRV = 8*TS*TS*3, F_GMM = F_DRV + 8*DW*DW, FSTRIDE = F_GMM + TS*GW*2;
constant int CH = 8*TS*TS;  // channel c of RGB element n is at n + c * CH
// offsets (bytes) into one tile's byte scratch
constant int B_HOMO = 0, B_VSUM = 8*TS*TS, B_SUM = 16*TS*TS, BSTRIDE = 24*TS*TS;

struct Tile { int top, left, mrow, mcol, mr, mc; };
struct Glob { int W; float maximum; int sgrow, sgcol; int right_shift[3]; int xtrans[36]; int hex0[3][3][8], hex1[3][3][8]; };

inline float SQR(float x) { return x * x; }
inline float LIM(float v, float lo, float hi) { const float m = (hi < v) ? hi : v; return (lo < m) ? m : lo; }  // std::max/min
inline int fcol(constant Glob& g, int r, int c) { return g.xtrans[((r + 6) % 6) * 6 + (c + 6) % 6]; }
inline bool isgreen(constant Glob& g, int r, int c) { return g.xtrans[(r % 3) * 6 + c % 3] & 1; }
inline float raw_hex(constant Glob& g, const device float* raw, int row, int col, int hex) {
  const int pos = row * g.W + col + hex;
  return raw[pos * 3 + fcol(g, pos / g.W, pos % g.W)] / g.maximum;
}
inline int leftstart_of(constant Glob& g, int row, int start, int end) {
  int c = start;
  for (; c < end; c++)
    if (!isgreen(g, row, c)) break;
  return c;
}

#define ARGS constant Tile* tiles [[buffer(0)]], constant Glob& g [[buffer(1)]], device float* F [[buffer(2)]], \
             device uchar* U [[buffer(3)]], device atomic_int* flags [[buffer(4)]], const device float* raw [[buffer(5)]], \
             uint3 pos [[thread_position_in_grid]]
#define TILE(n) const Tile t = tiles[n]; device float* S = F + (n) * FSTRIDE; (void)S;
// RGB of one tile: element n of the CPU's `float (*)[3]` flat over the planes, channel c at p[n + c * CH]
#define PIX(plane, row, col) (S + ((plane) * TS + ((row) - t.top)) * TS + ((col) - t.left))

// one pixel of a (TS, TS, tiles) grid, `margin` pixels inside the CPU tile's [top, mrow) x [left, mcol)
#define INSIDE(margin) const int cc = pos.x, rr = pos.y, row = t.top + rr, col = t.left + cc; \
  if (rr < (margin) || row >= t.mrow - (margin) || cc < (margin) || col >= t.mcol - (margin)) return;

// grid (TS+6, TS+6, tiles): the tile and the 3 pixels around it that the green interpolation reads
kernel void k_init(ARGS) {
  XT_BOTH
  TILE(pos.z)
  const int cc = int(pos.x) - 3, rr = int(pos.y) - 3;
  const int row = t.top + rr, col = t.left + cc;
  if (row >= t.mrow + 3 || col >= t.mcol + 3) return;
  const int f = fcol(g, row, col), src = (row * g.W + col) * 3 + f;
  const float val = raw[src] / g.maximum;
  // bits, not values: a value that flushes to zero must still be seen
  const uint in_bits = ((const device uint*)raw)[src] & 0x7fffffffu;
  if (in_bits >= 0x7f800000u || (in_bits != 0 && !(fabs(val) >= 1e-8f && fabs(val) <= 1e15f)))
    atomic_fetch_or_explicit(&flags[pos.z], 1, memory_order_relaxed);
  if (rr < 0 || cc < 0 || rr >= TS || cc >= TS) return;
  // planes 0..3: the raw value in its CFA channel, zero elsewhere and outside the tile
  const bool inside = row < t.mrow && col < t.mcol;
  for (int p = 0; p < 4; p++)
    for (int c = 0; c < 3; c++) S[(p * TS + rr) * TS + cc + c * CH] = inside && c == f ? val : 0.f;
}

// green min/max of the hexagon around one pixel, stored for column x of the row (gm = that row's {min, max} pairs)
inline void minmax_at(constant Glob& g, const device float* raw, int row, int col, constant int* hex, int left,
                      device float* gm, int x1, int x2) {
  float minval = FLT_MAX, maxval = 0.f;
  for (int c = 0; c < 6; c++) {
    const float val = raw_hex(g, raw, row, col, hex[c]);
    minval = minval < val ? minval : val;
    maxval = maxval > val ? maxval : val;
  }
  for (int x = x1; x <= x2; x++) {
    gm[((x - left) >> 1) * 2] = minval;
    gm[((x - left) >> 1) * 2 + 1] = maxval;
  }
}

// grid (TS rows, tiles)
kernel void k_minmax(ARGS) {
  XT_BOTH
  TILE(pos.y)
  const int row = t.top + int(pos.x), left = t.left, mcol = t.mcol;
  if (row >= t.mrow) return;
  device float* gm = S + F_GMM + (row - t.top) * GW * 2;
  const int leftstart = leftstart_of(g, row, left, mcol);
  int coloffset = (g.right_shift[row % 3] == 1 ? 3 : 1 + (fcol(g, row, leftstart + 1) & 1));
  int col = leftstart;
  constant int* hex = g.hex0[row % 3][col % 3];
  if (coloffset == 3) {
    for (; col < mcol; col += 3) minmax_at(g, raw, row, col, hex, left, gm, col, col);
  } else {
    if (coloffset == 2) {
      minmax_at(g, raw, row, col, hex, left, gm, col, col);
      col += 2;
    }
    hex = g.hex0[row % 3][col % 3];
    for (; col < mcol - 1; col += 3) minmax_at(g, raw, row, col, hex, left, gm, col, col + 1);
    if (col < mcol) minmax_at(g, raw, row, col, hex, left, gm, col, col);
  }
}

// green horizontally, vertically and along both diagonals. grid (TS, TS, tiles)
kernel void k_green(ARGS) {
  TILE(pos.z)
  INSIDE(0)
  if (isgreen(g, row, col)) return;
  constant int* hex = g.hex0[row % 3][col % 3];
  const bool single = g.right_shift[row % 3] == 1;  // one non-green per three columns
  const device float* gm = S + F_GMM + (rr * GW + (cc >> 1)) * 2;
  float color[4];
  color[0] = 0.6796875f * (raw_hex(g, raw, row, col, hex[1]) + raw_hex(g, raw, row, col, hex[0])) -
             0.1796875f * (raw_hex(g, raw, row, col, 2 * hex[1]) + raw_hex(g, raw, row, col, 2 * hex[0]));
  color[1] = 0.87109375f * raw_hex(g, raw, row, col, hex[3]) + raw_hex(g, raw, row, col, hex[2]) * 0.12890625f +
             0.359375f * (raw_hex(g, raw, row, col, 0) - raw_hex(g, raw, row, col, -hex[2]));
  for (int c = 0; c < 2; c++)
    color[2 + c] = 0.640625f * raw_hex(g, raw, row, col, hex[4 + c]) + 0.359375f * raw_hex(g, raw, row, col, -2 * hex[4 + c]) +
                   0.12890625f * (2.f * raw_hex(g, raw, row, col, 0) - raw_hex(g, raw, row, col, 3 * hex[4 + c]) -
                                  raw_hex(g, raw, row, col, -3 * hex[4 + c]));
  for (int c = 0; c < 4; c++) PIX(single ? c : c ^ 1, row, col)[CH] = LIM(color[c], gm[0], gm[1]);
}

// planes 4..7 = planes 0..3, four floats at a time. grid (TS*TS, 3 channels, tiles)
kernel void k_copy(ARGS) {
  TILE(pos.z)
  device float4* q = (device float4*)S + pos.y * (CH / 4) + pos.x;
  q[TS * TS] = q[0];  // 4 planes = TS*TS float4
}

// passes 2 and 3: recalculate green from interpolated values of closer pixels (planes 4..7). grid (TS, TS, tiles)
kernel void k_recalc(ARGS) {
  XT_REASSOC
  TILE(pos.z)
  INSIDE(2)
  if (isgreen(g, row, col)) return;
  constant int* hex = g.hex1[row % 3][col % 3];
  const bool single = g.right_shift[row % 3] == 1;
  const int f = fcol(g, row, col);
  const device float* gm = S + F_GMM + (rr * GW + (cc >> 1)) * 2;
  for (int d = 3; d < 6; d++) {
    device float* rix = PIX(4 + (single ? d - 2 : (d - 2) ^ 1), row, col);
    const int h = hex[d];
    const float val = 0.33333333f * (rix[-2 * h + CH] + 2 * (rix[h + CH] - rix[h + f * CH]) - rix[-2 * h + f * CH]) + rix[f * CH];
    rix[CH] = LIM(val, gm[0], gm[1]);
  }
}

// red and blue for solitary green pixels. grid (TS/3, TS/3, tiles)
kernel void k_solitary(ARGS, constant int& base [[buffer(6)]]) {
  XT_BOTH
  TILE(pos.z)
  const int row = (t.top - g.sgrow + 4) / 3 * 3 + g.sgrow + 3 * int(pos.y);
  const int col = (t.left - g.sgcol + 4) / 3 * 3 + g.sgcol + 3 * int(pos.x);
  if (row >= t.mrow - 2 || col >= t.mcol - 2) return;
  int h = fcol(g, row, col + 1);
  float color[3][6];
  device float* rix = PIX(base, row, col);
  float diff[6] = {0.f};
  for (int i = 1, d = 0; d < 6; d++, i ^= TS ^ 1, h ^= 2) {
    for (int c = 0; c < 2; c++, h ^= 2) {
      const int a = i << c, b = -(i << c);
      const float gg = rix[CH] + rix[CH] - rix[a + CH] - rix[b + CH];
      color[h][d] = gg + rix[a + h * CH] + rix[b + h * CH];
      if (d > 1)
        diff[d] += SQR(rix[a + CH] - rix[b + CH] - rix[a + h * CH] + rix[b + h * CH]) + SQR(gg);
    }
    if (d > 2 && (d & 1))  // 3, 5
      if (diff[d - 1] < diff[d])
        for (int c = 0; c < 2; c++) color[c * 2][d] = color[c * 2][d - 1];
    if ((d & 1) || d < 2) {  // d: 0, 1, 3, 5
      for (int c = 0; c < 2; c++) rix[c * 2 * CH] = 0.5f * color[c * 2][d];
      rix += TS * TS;
    }
  }
}

// red for blue pixels and vice versa. grid (TS, TS, tiles)
kernel void k_redblue(ARGS, constant int& base [[buffer(6)]]) {
  XT_BOTH
  TILE(pos.z)
  INSIDE(3)
  if (isgreen(g, row, col)) return;
  const int c = ((row - g.sgrow) % 3) ? TS : 1;
  const int h = 3 * (c ^ TS ^ 1);
  const int f = 2 - fcol(g, row, col);
  device float* rix = PIX(base, row, col);
  for (int d = 0; d < 4; d++, rix += TS * TS) {
    const int i = d > 1 || ((d ^ c) & 1) ||
                  ((fabs(rix[CH] - rix[c + CH]) + fabs(rix[CH] - rix[-c + CH])) <
                   2.f * (fabs(rix[CH] - rix[h + CH]) + fabs(rix[CH] - rix[-h + CH]))) ? c : h;
    rix[f * CH] = rix[CH] + 0.5f * (rix[i + f * CH] + rix[-i + f * CH] - rix[i + CH] - rix[-i + CH]);
  }
}

// red and blue for the 2x2 blocks of green. grid (TS, TS, tiles)
kernel void k_block(ARGS, constant int& base [[buffer(6)]]) {
  XT_REASSOC
  TILE(pos.z)
  INSIDE(2)
  if (!((row - g.sgrow) % 3) || !((col - g.sgcol) % 3)) return;
  device float* rix = PIX(base, row, col);
  constant int* hex = g.hex1[row % 3][col % 3];
  for (int d = 0; d < 8; d += 2, rix += TS * TS) {
    const int a = hex[d], b = hex[d + 1];
    if (hex[d] + hex[d + 1]) {
      const float gg = 3 * rix[CH] - 2 * rix[a + CH] - rix[b + CH];
      for (int c = 0; c < 4; c += 2) rix[c * CH] = (gg + 2 * rix[a + c * CH] + rix[b + c * CH]) * 0.33333333f;
    } else {
      const float gg = 2 * rix[CH] - rix[a + CH] - rix[b + CH];
      for (int c = 0; c < 4; c += 2) rix[c * CH] = (gg + rix[a + c * CH] + rix[b + c * CH]) * 0.5f;
    }
  }
}

// YPbPr derivatives. grid (TS, TS, 8 * tiles): z = tile * 8 + direction
kernel void k_drv(ARGS) {
  XT_REASSOC
  const int n = pos.z / 8, d = pos.z % 8;
  TILE(n)
  const int cc = pos.x, rr = pos.y;
  if (rr < 5 || rr >= t.mrow - t.top - 5 || cc < 5 || cc >= t.mcol - t.left - 5) return;
  const int step[4] = {1, TS, TS + 1, TS - 1};
  const int f = step[d & 3];
  const device float* p = S + (d * TS + rr) * TS + cc;
  float yuv[3][3];  // {0, +f, -f} x {y, u, v}
  for (int k = 0; k < 3; k++) {
    const device float* q = p + (k == 0 ? 0 : (k == 1 ? f : -f));
    const float y = 0.2627f * q[0] + 0.6780f * q[CH] + 0.0593f * q[2 * CH];
    yuv[k][0] = y;
    yuv[k][1] = (q[2 * CH] - y) * 0.56433f;
    yuv[k][2] = (q[0] - y) * 0.67815f;
  }
  float sq[3];
  for (int c = 0; c < 3; c++) {
    const float a = 2 * yuv[0][c] - yuv[1][c] - yuv[2][c];
    if (a != 0.f && fabs(a) < 2e-19f) atomic_fetch_or_explicit(&flags[n], 1, memory_order_relaxed);  // square would be subnormal
    sq[c] = SQR(a);
  }
  S[F_DRV + (d * DW + rr - 5) * DW + cc - 5] = sq[0] + sq[1] + sq[2];
}

// homogeneity maps. grid (TS, TS, tiles)
kernel void k_homo(ARGS) {
  XT_BOTH
  TILE(pos.z)
  const int cc = pos.x, rr = pos.y;
  if (rr < 6 || rr >= t.mrow - t.top - 6 || cc < 6 || cc >= t.mcol - t.left - 6) return;
  const device float* drv = S + F_DRV + (rr - 5) * DW + cc - 5;
  float tr = drv[0] < drv[DW * DW] ? drv[0] : drv[DW * DW];
  for (int d = 2; d < 8; d++) tr = drv[d * DW * DW] < tr ? drv[d * DW * DW] : tr;
  tr *= 8;
  device uchar* homo = U + pos.z * BSTRIDE + B_HOMO + rr * TS + cc;
  for (int d = 0; d < 8; d++) {
    const device float* p = drv + d * DW * DW;
    uchar count = 0;
    for (int v = -1; v <= 1; v++)
      for (int h = -1; h <= 1; h++) count += p[v * DW + h] <= tr ? 1 : 0;
    homo[d * TS * TS] = count;
  }
}

// replicate the computed range of the maps to what the 5x5 sums reach. grid (TS, TS, 8 * tiles)
kernel void k_replicate(ARGS) {
  const int n = pos.z / 8, d = pos.z % 8;
  TILE(n)
  const int col = pos.x, row = pos.y;
  if (row < min(t.top, 8) - 2 || row >= t.mr - 6 || col < min(t.left, 8) - 2 || col >= t.mc - 6) return;
  const int r = max(6, min(row, t.mrow - t.top - 7));
  const int c = max(6, min(col, t.mcol - t.left - 7));
  if (r == row && c == col) return;
  device uchar* homo = U + n * BSTRIDE + B_HOMO + d * TS * TS;
  homo[row * TS + col] = homo[r * TS + c];
}

// 5x5 sums, vertically then horizontally. grid (TS, TS, 8 * tiles)
kernel void k_vsum(ARGS) {
  const int n = pos.z / 8, d = pos.z % 8;
  TILE(n)
  const int cc = pos.x, rr = pos.y;
  if (rr < min(t.top, 8) || rr >= t.mr - 8 || cc < min(t.left, 8) - 2 || cc >= t.mc - 6) return;
  const device uchar* p = U + n * BSTRIDE + B_HOMO + d * TS * TS + rr * TS + cc;
  U[n * BSTRIDE + B_VSUM + d * TS * TS + rr * TS + cc] = p[-2 * TS] + p[-TS] + p[0] + p[TS] + p[2 * TS];
}

kernel void k_hsum(ARGS) {
  const int n = pos.z / 8, d = pos.z % 8;
  TILE(n)
  const int cc = pos.x, rr = pos.y;
  if (rr < min(t.top, 8) || rr >= t.mr - 8 || cc < min(t.left, 8) || cc >= t.mc - 8) return;
  const device uchar* p = U + n * BSTRIDE + B_VSUM + d * TS * TS + rr * TS + cc;
  U[n * BSTRIDE + B_SUM + d * TS * TS + rr * TS + cc] = p[-2] + p[-1] + p[0] + p[1] + p[2];
}

// average the most homogeneous directions. grid (TS, TS, tiles)
kernel void k_out(ARGS, device float* out [[buffer(6)]]) {
  XT_BOTH
  TILE(pos.z)
  const int cc = pos.x, rr = pos.y;
  if (rr < min(t.top, 8) || rr >= t.mr - 8 || cc < min(t.left, 8) || cc >= t.mc - 8) return;
  const device uchar* sum = U + pos.z * BSTRIDE + B_SUM + rr * TS + cc;
  uchar hm[8];
  uchar maxval = 0;
  for (int d = 0; d < 8; d++) {
    hm[d] = sum[d * TS * TS];
    maxval = maxval < hm[d] ? hm[d] : maxval;
  }
  maxval -= maxval >> 3;
  for (int d = 4; d < 8; d++) {
    if (hm[d - 4] < hm[d]) hm[d - 4] = 0;
    else if (hm[d - 4] > hm[d]) hm[d] = 0;
  }
  float avg[4] = {0.f, 0.f, 0.f, 0.f};
  for (int d = 0; d < 8; d++)
    if (hm[d] >= maxval) {
      const device float* p = S + (d * TS + rr) * TS + cc;
      for (int c = 0; c < 3; c++) avg[c] += p[c * CH];
      avg[3] += 1.f;
    }
  const int o = 3 * ((rr + t.top) * g.W + cc + t.left);
  for (int c = 0; c < 3; c++) {
    const float v = avg[c] / avg[3];
    out[o + c] = (0.f < v) ? v : 0.f;  // std::max(0.f, v)
  }
}
)MSL";

enum { K_INIT, K_MINMAX, K_GREEN, K_COPY, K_RECALC, K_SOLITARY, K_REDBLUE, K_BLOCK, K_DRV, K_HOMO, K_REPLICATE, K_VSUM,
       K_HSUM, K_OUT, K_COUNT };
const char* const kNames[K_COUNT] = {"k_init",    "k_minmax", "k_green", "k_copy", "k_recalc",    "k_solitary", "k_redblue",
                                     "k_block",   "k_drv",    "k_homo",  "k_replicate", "k_vsum", "k_hsum",     "k_out"};

struct Ctx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLComputePipelineState> pso[K_COUNT] = {};
  std::string err;  // non-empty when initialisation failed
};

Ctx make_ctx(bool relax) {
  Ctx c;
  @autoreleasepool {
    c.dev = MTLCreateSystemDefaultDevice();
    if (!c.dev) { c.err = "no Metal device"; return c; }
    c.q = [c.dev newCommandQueue];
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.fastMathEnabled = NO;
    if (relax) o.preprocessorMacros = @{@"XT_RELAX" : @"1"};
    NSError* e = nil;
    id<MTLLibrary> lib = [c.dev newLibraryWithSource:[NSString stringWithUTF8String:kSource] options:o error:&e];
    if (!lib) { c.err = std::string("shader compile failed: ") + e.localizedDescription.UTF8String; return c; }
    for (int k = 0; k < K_COUNT; k++) {
      id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:kNames[k]]];
      c.pso[k] = f ? [c.dev newComputePipelineStateWithFunction:f error:&e] : nil;
      if (!c.pso[k]) { c.err = std::string("pipeline failed: ") + kNames[k]; return c; }
    }
  }
  return c;
}

// XTRANS_RELAX=1: see the head of this file
Ctx& ctx() {
  const char* relax = std::getenv("XTRANS_RELAX");
  if (relax && std::strcmp(relax, "1") == 0) {
    static Ctx r = make_ctx(true);
    return r;
  }
  static Ctx c = make_ctx(false);  // once each; a failure is remembered
  return c;
}

// The pattern tables, computed as at the start of run_3pass.
Glob make_glob(const char (&xtrans)[6][6], int width, float maximum_value) {
  static constexpr short orth[12] = {1, 0, 0, 1, -1, 0, 0, -1, 1, 0, 0, 1};
  static constexpr short patt[2][16] = {{0, 1, 0, -1, 2, 0, -1, 0, 1, 1, 1, -1, 0, 0, 0, 0},
                                        {0, 1, 0, -2, 1, 0, -2, 0, 1, 1, -2, -2, 1, -1, -1, 1}};
  Glob g{};
  g.W = width;
  g.maximum = maximum_value;
  for (int r = 0; r < 6; r++)
    for (int c = 0; c < 6; c++) g.xtrans[r * 6 + c] = xtrans[r][c];
  auto isgreen = [&](int r, int c) { return xtrans[r % 3][c % 3] & 1; };
  for (int row = 0; row < 3; row++) {
    for (int col = 0; col < 3; col++) {
      const int gint = isgreen(row, col);
      for (int ng = 0, d = 0; d < 10; d += 2) {
        if (isgreen(row + orth[d] + 6, col + orth[d + 2] + 6)) ng = 0;
        else ng++;
        if (ng == 4) { g.sgrow = row; g.sgcol = col; }  // solitary green pixel
        if (ng == gint + 1) {
          for (int c = 0; c < 8; c++) {
            const int v = orth[d] * patt[gint][c * 2] + orth[d + 1] * patt[gint][c * 2 + 1];
            const int h = orth[d + 2] * patt[gint][c * 2] + orth[d + 3] * patt[gint][c * 2 + 1];
            g.hex0[row][col][c ^ (gint * 2 & d)] = short(h + v * width);  // short as on the CPU
            g.hex1[row][col][c ^ (gint * 2 & d)] = short(h + v * TS);
          }
        }
      }
    }
  }
  for (int row = 0; row < 3; row++)
    g.right_shift[row] = (isgreen(row, 0) + isgreen(row, 1) + isgreen(row, 2)) == 2;
  return g;
}

}  // namespace

bool xtrans_metal_demosaic(const ImageBufferFloat& raw, ImageBufferFloat& rgb, const char (&xtrans)[6][6],
                           float maximum_value, std::string& err) {
  if (!raw.is_valid() || !rgb.is_valid() || raw.width != rgb.width || raw.height != rgb.height) { err = "invalid buffers"; return false; }
  Ctx& c = ctx();
  if (!c.err.empty()) { err = c.err; return false; }

  const int W = int(raw.width), H = int(raw.height);
  std::vector<Tile> tiles;
  for (int top = 3; top < H - 19; top += STEP)
    for (int left = 3; left < W - 19; left += STEP) {
      const int mrow = std::min(top + TS, H - 3), mcol = std::min(left + TS, W - 3);
      tiles.push_back({top, left, mrow, mcol, H - top < TS + 4 ? H - top + 2 : mrow - top,
                       W - left < TS + 4 ? W - left + 2 : mcol - left});
    }
  const int nt = int(tiles.size());
  if (nt == 0) return true;
  const int BATCH = batch_from_env();  // too small for a tile: only the border interpolation
  const Glob g = make_glob(xtrans, W, maximum_value);
  const char* prof_env = std::getenv("XTRANS_PROF");
  const int prof = prof_env ? std::atoi(prof_env) : 0;
  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();
  auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };

  @autoreleasepool {
    const size_t bytes = size_t(W) * H * 3 * sizeof(float), page = size_t(getpagesize());
    // Page-aligned images (AlignedFloatVec) are used in place; others are copied. Pixels no tile covers keep
    // their contents, so the output copy starts from the current one.
    auto wrap = [&](const void* p) -> id<MTLBuffer> {
      if (uintptr_t(p) % page) return nil;
      return [c.dev newBufferWithBytesNoCopy:const_cast<void*>(p) length:(bytes + page - 1) / page * page
                                     options:MTLResourceStorageModeShared deallocator:nil];
    };
    id<MTLBuffer> in = wrap(raw.image);
    if (!in) in = [c.dev newBufferWithBytes:raw.image length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = wrap(rgb.image);
    const bool out_in_place = out != nil;
    if (!out) out = [c.dev newBufferWithBytes:rgb.image length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> tileBuf = [c.dev newBufferWithBytes:tiles.data() length:nt * sizeof(Tile) options:MTLResourceStorageModeShared];
    id<MTLBuffer> flags = [c.dev newBufferWithLength:nt * sizeof(int) options:MTLResourceStorageModeShared];
    const size_t batch = std::min(BATCH, nt);
    id<MTLBuffer> work = [c.dev newBufferWithLength:batch * FSTRIDE * sizeof(float) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> maps = [c.dev newBufferWithLength:batch * BSTRIDE options:MTLResourceStorageModePrivate];
    if (!in || !out || !tileBuf || !flags || !work || !maps) { err = "buffer allocation failed"; return false; }
    std::memset(flags.contents, 0, nt * sizeof(int));

    std::vector<id<MTLCommandBuffer>> submitted;
    std::vector<int> kernel_of;  // XTRANS_PROF=2: the kernel of each command buffer
    const double ms_setup = since(t_start);
    for (int lo = 0; lo < nt; lo += BATCH) {
      const NSUInteger n = std::min(BATCH, nt - lo);
      id<MTLCommandBuffer> cb = nil;
      id<MTLComputeCommandEncoder> e = nil;  // serial: each dispatch sees the previous ones
      int base = 0;
      auto open = [&] {
        cb = [c.q commandBuffer];
        e = [cb computeCommandEncoder];
        [e setBuffer:tileBuf offset:lo * sizeof(Tile) atIndex:0];
        [e setBytes:&g length:sizeof(g) atIndex:1];
        [e setBuffer:work offset:0 atIndex:2];
        [e setBuffer:maps offset:0 atIndex:3];
        [e setBuffer:flags offset:lo * sizeof(int) atIndex:4];
        [e setBuffer:in offset:0 atIndex:5];
      };
      auto close = [&] {
        [e endEncoding];
        [cb commit];
        submitted.push_back(cb);
      };
      open();
      auto run = [&](int k, MTLSize grid) {
        if (prof > 1) {
          close();
          open();
          if (k == K_OUT) [e setBuffer:out offset:0 atIndex:6];
          else [e setBytes:&base length:sizeof(base) atIndex:6];
          kernel_of.push_back(k);
        }
        id<MTLComputePipelineState> p = c.pso[k];
        [e setComputePipelineState:p];
        const NSUInteger w = std::min<NSUInteger>(p.threadExecutionWidth, grid.width);
        const NSUInteger h = std::min<NSUInteger>(p.maxTotalThreadsPerThreadgroup / w, grid.height);
        [e dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
      };
      const MTLSize rows = MTLSizeMake(TS, n, 1), full = MTLSizeMake(TS, TS, n), dirs = MTLSizeMake(TS, TS, 8 * n);
      run(K_INIT, MTLSizeMake(TS + 6, TS + 6, n));
      run(K_MINMAX, rows);
      run(K_GREEN, full);
      for (int pass = 0; pass < 3; pass++) {
        base = pass ? 4 : 0;  // the plane the CPU's `rgb` points at
        if (pass == 1) run(K_COPY, MTLSizeMake(TS * TS, 3, n));
        if (pass) run(K_RECALC, full);
        [e setBytes:&base length:sizeof(base) atIndex:6];
        run(K_SOLITARY, MTLSizeMake(TS / 3, TS / 3, n));
        run(K_REDBLUE, full);
        run(K_BLOCK, full);
      }
      run(K_DRV, dirs);
      run(K_HOMO, full);
      run(K_REPLICATE, dirs);
      run(K_VSUM, dirs);
      run(K_HSUM, dirs);
      [e setBuffer:out offset:0 atIndex:6];
      run(K_OUT, full);
      close();
    }
    const double ms_encode = since(t_start) - ms_setup;
    for (id<MTLCommandBuffer> cb : submitted) {
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted && err.empty())
        err = cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed";
    }
    if (prof) {
      const double ms_wait = since(t_start) - ms_setup - ms_encode;
      double gpu = 0, first = 0, last = 0, by_kernel[K_COUNT] = {};
      size_t j = 0;  // prof 2: every batch starts with one empty command buffer, then one per kernel
      for (size_t i = 0; i < submitted.size(); i++) {
        id<MTLCommandBuffer> cb = submitted[i];
        const double d = (cb.GPUEndTime - cb.GPUStartTime) * 1000;
        gpu += d;
        if (i == 0) first = cb.GPUStartTime;
        last = std::max(last, double(cb.GPUEndTime));
        if (prof > 1 && i % (kernel_of.size() / ((nt + BATCH - 1) / BATCH) + 1)) by_kernel[kernel_of[j++]] += d;
      }
      std::fprintf(stderr, "XTPROF batch %d tiles %d setup %.1f encode %.1f wait %.1f gpu_sum %.1f gpu_span %.1f in_copied %d out_copied %d scratch_MB %.0f\n",
                   BATCH, nt, ms_setup, ms_encode, ms_wait, gpu, (last - first) * 1000, int(uintptr_t(raw.image) % page != 0),
                   int(!out_in_place), batch * (FSTRIDE * sizeof(float) + BSTRIDE) / 1e6);
      if (prof > 1)
        for (int k = 0; k < K_COUNT; k++) std::fprintf(stderr, "XTKERNEL %s %.1f\n", kNames[k], by_kernel[k]);
    }
    if (!err.empty()) return false;
    const int* f = static_cast<const int*>(flags.contents);
    for (int i = 0; i < nt; i++)
      if (f[i]) { err = "tiny or non-finite input values (the GPU could differ from the CPU)"; return false; }
    if (!out_in_place) std::memcpy(rgb.image, out.contents, bytes);
  }
  return true;
}

}  // namespace libraw_enhanced
