// AMaZE demosaic on Metal, bit-identical to AMaZE_Processor_RT (cpu_accelerator.cpp).
//
// Each tile gets a scratch block with the same layout as the CPU's processing_buffer (including the arrays that
// alias each other) and every kernel writes exactly the elements the CPU loop writes, so stale values are
// reproduced too. Loops that update in place keep the CPU's order: rows (stage 3 hcd) or columns (stage 3 vcd)
// are chains run by one thread, and the diagonal in-place filters (hvwt, pmwt) run row by row with one
// threadgroup per tile. Compiled without fast-math and FMA contraction (setup.py / CMakeLists.txt).
// Metal flushes subnormals to zero and the CPU does not: inputs that could produce them are refused.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <unistd.h>
#include <vector>

#include "amaze_metal.h"
#include "metal/constants.h"
#include "metal/shader_common.h"

namespace libraw_enhanced {
namespace {

constexpr int TS = 160;
constexpr int STEP = TS - 32;
constexpr int BATCH = 64;            // tiles in flight: 64 * 1.45 MB = 93 MB of scratch
constexpr int STRIDE = 361600;       // floats per tile, see the offsets in the shader
enum { FLAG_NYQUIST = 1, FLAG_TINY = 2 };

struct Tile { int top, left, rr1, cc1, rrmin, rrmax, ccmin, ccmax; };
struct Glob { int W, H; int cfa[4]; float scale, clip_pt, clip_pt8; };

const char* kSource = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

constant int TS = 160, TSH = 80;
constant int v1 = TS, v2 = 2*TS, v3 = 3*TS, p1 = -TS+1, p2 = -2*TS+2, p3 = -3*TS+3, m1 = TS+1, m2 = 2*TS+2, m3 = 3*TS+3;
constant float eps = 1e-5f, epssq = 1e-10f, arthresh = 0.75f, nyqthresh = 0.5f;
constant float gaussodd[4] = {0.14659727707323927f, 0.103592713382435f, 0.0732036125103057f, 0.0365543548389495f};
constant float gaussgrad[6] = {
  nyqthresh * 0.07384411893421103f, nyqthresh * 0.06207511968171489f, nyqthresh * 0.0521818194747806f,
  nyqthresh * 0.03687419286733595f, nyqthresh * 0.03099732204057846f, nyqthresh * 0.018413194161458882f};
constant float gausseven[2] = {0.13719494435797422f, 0.05640252782101291f};
constant float gquinc[4] = {0.169917f, 0.108947f, 0.069855f, 0.0287182f};

// Offsets (floats) into one tile's scratch block: the CPU's processing_buffer layout.
constant int N = TS*TS, H = TS*TSH;
constant int A_G = 0, A_DSQ = N, A_DW0 = 2*N, A_DW1 = 3*N, A_VCD = 4*N, A_HCD = 5*N, A_VA = 6*N, A_HA = 7*N, A_CDD = 8*N,
             A_HVWT = 9*N, A_DGV = 9*N+H, A_DGH = 10*N+H, A_SQM = 11*N+H, A_SQP = 11*N+2*H, A_CFA = 11*N+3*H,
             A_NYQ = 12*N+3*H, A_NYQT = 12*N+3*H+H/4, STRIDE = 12*N+3*H+H/4+H;
constant int FLAG_NYQUIST = 1, FLAG_TINY = 2;

struct Tile { int top, left, rr1, cc1, rrmin, rrmax, ccmin, ccmax; };
struct Glob { int W, H; int cfa[4]; float scale, clip_pt, clip_pt8; };

inline float SQR(float x) { return x * x; }
inline float smin(float a, float b) { return (b < a) ? b : a; }        // std::min
inline float smax0(float r) { return (0.f < r) ? r : 0.f; }            // std::max(0.f, r)
inline float med3(float a, float b, float c) {                         // median() of shader_common.h
  if (a > b) { float t = a; a = b; b = t; }
  if (b > c) { float t = b; b = c; c = t; }
  if (a > b) { float t = a; a = b; b = t; }
  return b;
}
inline int fc(constant Glob& g, int r, int c) { return g.cfa[((r & 1) << 1) | (c & 1)]; }
// cc is visited by `for (cc = first + (fc(rr,2)&1); cc < end; cc += 2)`
inline bool site(constant Glob& g, int rr, int cc, int first, int end) {
  const int c0 = first + (fc(g, rr, 2) & 1);
  return cc >= c0 && cc < end && ((cc - c0) & 1) == 0;
}

#define ARGS constant Tile* tiles [[buffer(0)]], constant Glob& g [[buffer(1)]], device float* B [[buffer(2)]], \
             device atomic_int* flags [[buffer(3)]], uint3 pos [[thread_position_in_grid]]
// loop `for rr in [mr, rr1-mr) for cc in [mc, cc1-mc)` over one tile
#define RECT(mr, mc) const Tile t = tiles[pos.z]; const int cc = pos.x, rr = pos.y; \
  if (rr < (mr) || rr >= t.rr1 - (mr) || cc < (mc) || cc >= t.cc1 - (mc)) return; \
  device float* d = B + pos.z * STRIDE; const int idx = rr * TS + cc; (void)d; (void)idx;
// loop `for rr in [mr, rr1-mr) for (cc = mr + (fc(rr,2)&1); cc < cc1-mr; cc += 2)`
#define SITES(m) const Tile t = tiles[pos.z]; const int cc = pos.x, rr = pos.y; \
  if (rr < (m) || rr >= t.rr1 - (m) || !site(g, rr, cc, (m), t.cc1 - (m))) return; \
  device float* d = B + pos.z * STRIDE; const int idx = rr * TS + cc; (void)d; (void)idx;

kernel void k_fill(ARGS, const device float* raw [[buffer(4)]]) {
  const Tile t = tiles[pos.z];
  const int cc = pos.x, rr = pos.y;
  if (rr >= t.rr1 || cc >= t.cc1) return;
  // borders (and corners) are mirrored; inner pixels are in range
  int row = rr < t.rrmin ? 32 - rr + t.top : (rr >= t.rrmax ? g.H - (rr - t.rrmax) - 2 : rr + t.top);
  int col = cc < t.ccmin ? 32 - cc + t.left : (cc >= t.ccmax ? g.W - (cc - t.ccmax) - 2 : cc + t.left);
  row = max(0, min(g.H - 1, row));
  col = max(0, min(g.W - 1, col));
  const int src = 3 * (row * g.W + col) + fc(g, row, col);
  const float val = raw[src] * g.scale;
  // bits, not values: a value that flushes to zero must still be seen
  if ((((const device uint*)raw)[src] & 0x7fffffffu) != 0 && (as_type<uint>(val) & 0x7fffffffu) < as_type<uint>(1e-8f))
    atomic_fetch_or_explicit(&flags[pos.z], FLAG_TINY, memory_order_relaxed);
  device float* d = B + pos.z * STRIDE;
  d[A_CFA + rr * TS + cc] = val;
  d[A_G + rr * TS + cc] = val;
}

// STAGE 1
kernel void k_s1(ARGS) {
  RECT(2, 2)
  const device float* cfa = d + A_CFA;
  const float delh = fabs(cfa[idx+1]-cfa[idx-1]);
  const float delv = fabs(cfa[idx+v1]-cfa[idx-v1]);
  d[A_DW0+idx] = eps+fabs(cfa[idx+v2]-cfa[idx])+fabs(cfa[idx]-cfa[idx-v2])+delv;
  d[A_DW1+idx] = eps+fabs(cfa[idx+2]-cfa[idx])+fabs(cfa[idx]-cfa[idx-2])+delh;
  d[A_DSQ+idx] = SQR(delh)+SQR(delv);
}

// STAGE 2
kernel void k_s2(ARGS) {
  RECT(4, 4)
  const device float* cfa = d + A_CFA;
  const device float* dirwts0 = d + A_DW0;
  const device float* dirwts1 = d + A_DW1;
  const float sgn = (fc(g, rr, cc) & 1) ? -1.0f : 1.0f;
  const float cru = cfa[idx-v1]*(dirwts0[idx-v2]+dirwts0[idx]) / (dirwts0[idx-v2]*(eps+cfa[idx])+dirwts0[idx]*(eps+cfa[idx-v2]));
  const float crd = cfa[idx+v1]*(dirwts0[idx+v2]+dirwts0[idx]) / (dirwts0[idx+v2]*(eps+cfa[idx])+dirwts0[idx]*(eps+cfa[idx+v2]));
  const float crl = cfa[idx-1]*(dirwts1[idx-2]+dirwts1[idx]) / (dirwts1[idx-2]*(eps+cfa[idx])+dirwts1[idx]*(eps+cfa[idx-2]));
  const float crr = cfa[idx+1]*(dirwts1[idx+2]+dirwts1[idx]) / (dirwts1[idx+2]*(eps+cfa[idx])+dirwts1[idx]*(eps+cfa[idx+2]));
  const float guha=cfa[idx-v1]+(cfa[idx]-cfa[idx-v2])*0.5f;
  const float gdha=cfa[idx+v1]+(cfa[idx]-cfa[idx+v2])*0.5f;
  const float glha=cfa[idx-1]+(cfa[idx]-cfa[idx-2])*0.5f;
  const float grha=cfa[idx+1]+(cfa[idx]-cfa[idx+2])*0.5f;
  float guar = fabs(1.f-cru)<arthresh ? cfa[idx]*cru : guha;
  float gdar = fabs(1.f-crd)<arthresh ? cfa[idx]*crd : gdha;
  float glar = fabs(1.f-crl)<arthresh ? cfa[idx]*crl : glha;
  float grar = fabs(1.f-crr)<arthresh ? cfa[idx]*crr : grha;
  const float hwt=dirwts1[idx-1]/(dirwts1[idx-1]+dirwts1[idx+1]);
  const float vwt=dirwts0[idx-v1]/(dirwts0[idx+v1]+dirwts0[idx-v1]);
  const float Gintvha = vwt*gdha+(1.f-vwt)*guha;
  const float Ginthha = hwt*grha+(1.f-hwt)*glha;
  const float va = sgn*(Gintvha-cfa[idx]), ha = sgn*(Ginthha-cfa[idx]);
  d[A_VA+idx] = va;
  d[A_HA+idx] = ha;
  if (cfa[idx]>g.clip_pt8 || Gintvha>g.clip_pt8 || Ginthha>g.clip_pt8) {
    d[A_VCD+idx] = va; d[A_HCD+idx] = ha;
    guar=guha; gdar=gdha; glar=glha; grar=grha;
  } else {
    d[A_VCD+idx] = sgn*(vwt*gdar+(1.f-vwt)*guar-cfa[idx]);
    d[A_HCD+idx] = sgn*(hwt*grar+(1.f-hwt)*glar-cfa[idx]);
  }
  d[A_DGV+idx] = smin(SQR(guha-gdha), SQR(guar-gdar));
  d[A_DGH+idx] = smin(SQR(glha-grha), SQR(glar-grar));
}

// extend(): replicate the nearest computed value of the same CFA phase (targets and sources do not overlap)
inline void extend1(device float* p, int rr, int cc, int rr1, int cc1) {
  if (rr >= 4 && rr < rr1 - 4) {
    if (cc == 2 || cc == 3) p[rr*TS+cc] = p[rr*TS+cc+2];
    else if (cc == cc1 - 4 || cc == cc1 - 3) p[rr*TS+cc] = p[rr*TS+cc-2];
  }
  if (cc >= 4 && cc < cc1 - 4) {
    if (rr == 2 || rr == 3) p[rr*TS+cc] = p[(rr+2)*TS+cc];
    else if (rr == rr1 - 4 || rr == rr1 - 3) p[rr*TS+cc] = p[(rr-2)*TS+cc];
  }
}
kernel void k_extend4(ARGS) {
  const Tile t = tiles[pos.z];
  device float* d = B + pos.z * STRIDE;
  extend1(d + A_VCD, pos.y, pos.x, t.rr1, t.cc1);
  extend1(d + A_HCD, pos.y, pos.x, t.rr1, t.cc1);
  extend1(d + A_VA, pos.y, pos.x, t.rr1, t.cc1);
  extend1(d + A_HA, pos.y, pos.x, t.rr1, t.cc1);
}
kernel void k_extend2(ARGS) {
  const Tile t = tiles[pos.z];
  device float* d = B + pos.z * STRIDE;
  extend1(d + A_VCD, pos.y, pos.x, t.rr1, t.cc1);
  extend1(d + A_HCD, pos.y, pos.x, t.rr1, t.cc1);
}

// STAGE 3, horizontal chain. grid = (2 phases, TS rows, tiles)
kernel void k_s3h(ARGS) {
  const Tile t = tiles[pos.z];
  const int rr = pos.y;
  if (rr < 4 || rr >= t.rr1 - 4) return;
  device float* d = B + pos.z * STRIDE;
  const device float* cfa = d + A_CFA;
  device float* hcd = d + A_HCD;
  const device float* hcdalt = d + A_HA;
  for (int cc = 4 + (int)pos.x; cc < t.cc1 - 4; cc += 2) {
    const int idx = rr*TS+cc;
    const float cm = hcd[idx-2], c0 = hcd[idx], cp = hcd[idx+2];
    const float hcdvar = 3.f*(SQR(cm)+SQR(c0)+SQR(cp))-SQR(cm+c0+cp);
    const float hcdaltvar = 3.f*(SQR(hcdalt[idx-2])+SQR(hcdalt[idx])+SQR(hcdalt[idx+2]))-SQR(hcdalt[idx-2]+hcdalt[idx]+hcdalt[idx+2]);
    float h = c0;
    if (hcdaltvar < hcdvar) h = hcdalt[idx];
    float Ginth;
    const bool green = (fc(g, rr, cc) & 1) != 0;
    if (green) {
      Ginth = -h+cfa[idx];
      if (h>0) { if (3.f*h>(Ginth+cfa[idx])) h=-med3(Ginth,cfa[idx-1],cfa[idx+1])+cfa[idx];
                 else { const float w=1.f-3.f*h/(eps+Ginth+cfa[idx]); h=w*h+(1.f-w)*(-med3(Ginth,cfa[idx-1],cfa[idx+1])+cfa[idx]); } }
    } else {
      Ginth = h+cfa[idx];
      if (h<0) { if (3.f*h<-(Ginth+cfa[idx])) h=med3(Ginth,cfa[idx-1],cfa[idx+1])-cfa[idx];
                 else { const float w=1.f+3.f*h/(eps+Ginth+cfa[idx]); h=w*h+(1.f-w)*(med3(Ginth,cfa[idx-1],cfa[idx+1])-cfa[idx]); } }
    }
    if (Ginth > g.clip_pt) h = (green ? -1.0f : 1.0f) * (med3(Ginth,cfa[idx-1],cfa[idx+1])-cfa[idx]);
    hcd[idx] = h;
  }
}

// STAGE 3, vertical chain. grid = (TS columns, 2 phases, tiles)
kernel void k_s3v(ARGS) {
  const Tile t = tiles[pos.z];
  const int cc = pos.x;
  if (cc < 4 || cc >= t.cc1 - 4) return;
  device float* d = B + pos.z * STRIDE;
  const device float* cfa = d + A_CFA;
  device float* vcd = d + A_VCD;
  const device float* vcdalt = d + A_VA;
  for (int rr = 4 + (int)pos.y; rr < t.rr1 - 4; rr += 2) {
    const int idx = rr*TS+cc;
    const float cm = vcd[idx-v2], c0 = vcd[idx], cp = vcd[idx+v2];
    const float vcdvar = 3.f*(SQR(cm)+SQR(c0)+SQR(cp))-SQR(cm+c0+cp);
    const float vcdaltvar = 3.f*(SQR(vcdalt[idx-v2])+SQR(vcdalt[idx])+SQR(vcdalt[idx+v2]))-SQR(vcdalt[idx-v2]+vcdalt[idx]+vcdalt[idx+v2]);
    float v = c0;
    if (vcdaltvar < vcdvar) v = vcdalt[idx];
    float Gintv;
    const bool green = (fc(g, rr, cc) & 1) != 0;
    if (green) {
      Gintv = -v+cfa[idx];
      if (v>0) { if (3.f*v>(Gintv+cfa[idx])) v=-med3(Gintv,cfa[idx-v1],cfa[idx+v1])+cfa[idx];
                 else { const float w=1.f-3.f*v/(eps+Gintv+cfa[idx]); v=w*v+(1.f-w)*(-med3(Gintv,cfa[idx-v1],cfa[idx+v1])+cfa[idx]); } }
    } else {
      Gintv = v+cfa[idx];
      if (v<0) { if (3.f*v<-(Gintv+cfa[idx])) v=med3(Gintv,cfa[idx-v1],cfa[idx+v1])-cfa[idx];
                 else { const float w=1.f+3.f*v/(eps+Gintv+cfa[idx]); v=w*v+(1.f-w)*(med3(Gintv,cfa[idx-v1],cfa[idx+v1])-cfa[idx]); } }
    }
    if (Gintv > g.clip_pt) v = (green ? -1.0f : 1.0f) * (med3(Gintv,cfa[idx-v1],cfa[idx+v1])-cfa[idx]);
    vcd[idx] = v;
  }
}

kernel void k_cdd(ARGS) {
  RECT(4, 4)
  d[A_CDD+idx] = SQR(d[A_VCD+idx]-d[A_HCD+idx]);
}

// STAGE 4: directional variance
kernel void k_var(ARGS) {
  SITES(6)
  const device float* vcd = d + A_VCD;
  const device float* hcd = d + A_HCD;
  const device float* dirwts0 = d + A_DW0;
  const device float* dirwts1 = d + A_DW1;
  const device float* dgintv = d + A_DGV;
  const device float* dginth = d + A_DGH;
  const float uave = vcd[idx]+vcd[idx-v1]+vcd[idx-v2]+vcd[idx-v3];
  const float dave = vcd[idx]+vcd[idx+v1]+vcd[idx+v2]+vcd[idx+v3];
  const float lave = hcd[idx]+hcd[idx-1]+hcd[idx-2]+hcd[idx-3];
  const float rave = hcd[idx]+hcd[idx+1]+hcd[idx+2]+hcd[idx+3];
  const float Dgrbvvaru = SQR(vcd[idx]-uave)+SQR(vcd[idx-v1]-uave)+SQR(vcd[idx-v2]-uave)+SQR(vcd[idx-v3]-uave);
  const float Dgrbvvard = SQR(vcd[idx]-dave)+SQR(vcd[idx+v1]-dave)+SQR(vcd[idx+v2]-dave)+SQR(vcd[idx+v3]-dave);
  const float Dgrbhvarl = SQR(hcd[idx]-lave)+SQR(hcd[idx-1]-lave)+SQR(hcd[idx-2]-lave)+SQR(hcd[idx-3]-lave);
  const float Dgrbhvarr = SQR(hcd[idx]-rave)+SQR(hcd[idx+1]-rave)+SQR(hcd[idx+2]-rave)+SQR(hcd[idx+3]-rave);
  const float hwt = dirwts1[idx-1]/(dirwts1[idx-1]+dirwts1[idx+1]);
  const float vwt = dirwts0[idx-v1]/(dirwts0[idx+v1]+dirwts0[idx-v1]);
  const float vcdvar = epssq+vwt*Dgrbvvard+(1.f-vwt)*Dgrbvvaru;
  const float hcdvar = epssq+hwt*Dgrbhvarr+(1.f-hwt)*Dgrbhvarl;
  const float Dgrbvvaru2 = dgintv[idx]+dgintv[idx-v1]+dgintv[idx-v2];
  const float Dgrbvvard2 = dgintv[idx]+dgintv[idx+v1]+dgintv[idx+v2];
  const float Dgrbhvarl2 = dginth[idx]+dginth[idx-1]+dginth[idx-2];
  const float Dgrbhvarr2 = dginth[idx]+dginth[idx+1]+dginth[idx+2];
  const float vcdvar1 = epssq+vwt*Dgrbvvard2+(1.f-vwt)*Dgrbvvaru2;
  const float hcdvar1 = epssq+hwt*Dgrbhvarr2+(1.f-hwt)*Dgrbhvarl2;
  const float varwt = hcdvar/(vcdvar+hcdvar);
  const float diffwt = hcdvar1/(vcdvar1+hcdvar1);
  d[A_HVWT+(idx>>1)] = ((0.5f-varwt)*(0.5f-diffwt)>0.f && fabs(0.5f-diffwt)<fabs(0.5f-varwt)) ? varwt : diffwt;
}

// STAGE 5: Nyquist test
kernel void k_nyqtest(ARGS) {
  SITES(6)
  const device float* cddiffsq = d + A_CDD;
  const device float* delhvsqsum = d + A_DSQ;
  d[A_NYQT+(idx>>1)]=(gaussodd[0]*cddiffsq[idx]+gaussodd[1]*(cddiffsq[idx-m1]+cddiffsq[idx+p1]+cddiffsq[idx-p1]+cddiffsq[idx+m1])+gaussodd[2]*(cddiffsq[idx-v2]+cddiffsq[idx-2]+cddiffsq[idx+2]+cddiffsq[idx+v2])+gaussodd[3]*(cddiffsq[idx-m2]+cddiffsq[idx+p2]+cddiffsq[idx-p2]+cddiffsq[idx+m2]))-(gaussgrad[0]*delhvsqsum[idx]+gaussgrad[1]*(delhvsqsum[idx-v1]+delhvsqsum[idx+1]+delhvsqsum[idx-1]+delhvsqsum[idx+v1])+gaussgrad[2]*(delhvsqsum[idx-m1]+delhvsqsum[idx+p1]+delhvsqsum[idx-p1]+delhvsqsum[idx+m1])+gaussgrad[3]*(delhvsqsum[idx-v2]+delhvsqsum[idx-2]+delhvsqsum[idx+2]+delhvsqsum[idx+v2])+gaussgrad[4]*(delhvsqsum[idx-v2-1]+delhvsqsum[idx-v2+1]+delhvsqsum[idx-TS-2]+delhvsqsum[idx-TS+2]+delhvsqsum[idx+TS-2]+delhvsqsum[idx+TS+2]+delhvsqsum[idx+v2-1]+delhvsqsum[idx+v2+1])+gaussgrad[5]*(delhvsqsum[idx-m2]+delhvsqsum[idx+p2]+delhvsqsum[idx-p2]+delhvsqsum[idx+m2]));
}

kernel void k_nyqmark(ARGS) {
  SITES(6)
  if (d[A_NYQT+(idx>>1)] > 0.f) {
    ((device uchar*)(d + A_NYQ))[idx>>1] = 1;
    atomic_fetch_or_explicit(&flags[pos.z], FLAG_NYQUIST, memory_order_relaxed);
  }
}

// STAGE 6 (only tiles with Nyquist sites). nyquist2 aliases the bytes of cddiffsq, as on the CPU.
kernel void k_nyq2clear(ARGS) {   // grid = (TS*TSH bytes, tiles)
  if (!(atomic_load_explicit(&flags[pos.y], memory_order_relaxed) & FLAG_NYQUIST)) return;
  ((device uchar*)(B + pos.y * STRIDE + A_CDD))[pos.x] = 0;
}
kernel void k_nyq2(ARGS) {
  SITES(8)
  if (!(atomic_load_explicit(&flags[pos.z], memory_order_relaxed) & FLAG_NYQUIST)) return;
  const device uchar* nyquist = (const device uchar*)(d + A_NYQ);
  const int nqsum=(nyquist[(idx-v2)>>1]+nyquist[(idx-m1)>>1]+nyquist[(idx+p1)>>1]+nyquist[(idx-2)>>1]+nyquist[(idx+2)>>1]+nyquist[(idx-p1)>>1]+nyquist[(idx+m1)>>1]+nyquist[(idx+v2)>>1]);
  ((device uchar*)(d + A_CDD))[idx>>1] = nqsum>4 ? 1 : (nqsum<4 ? 0 : nyquist[idx>>1]);
}
kernel void k_nyqarea(ARGS) {
  SITES(8)
  if (!(atomic_load_explicit(&flags[pos.z], memory_order_relaxed) & FLAG_NYQUIST)) return;
  const device uchar* nyquist2 = (const device uchar*)(d + A_CDD);
  if (!nyquist2[idx>>1]) return;
  const device float* cfa = d + A_CFA;
  float sumcfa=0,sumh=0,sumv=0,sumsqh=0,sumsqv=0,areawt=0;
  for (int i=-6;i<7;i+=2) for (int j=-6;j<7;j+=2) {
    const int idx1=idx+i*TS+j;
    if ((idx1 >= 0) && (idx1 < TS*TS) && nyquist2[idx1>>1]) {
      const float c=cfa[idx1]; sumcfa+=c; sumh+=(cfa[idx1-1]+cfa[idx1+1]); sumv+=(cfa[idx1-v1]+cfa[idx1+v1]);
      sumsqh+=SQR(c-cfa[idx1-1])+SQR(c-cfa[idx1+1]); sumsqv+=SQR(c-cfa[idx1-v1])+SQR(c-cfa[idx1+v1]); areawt+=1;
    }
  }
  sumh=sumcfa-sumh*0.5f; sumv=sumcfa-sumv*0.5f; areawt=areawt*0.5f;
  const float hcdvar2=epssq+fabs(areawt*sumsqh-sumh*sumh), vcdvar2=epssq+fabs(areawt*sumsqv-sumv*sumv);
  d[A_HVWT+(idx>>1)]=hcdvar2/(vcdvar2+hcdvar2);
}

// Green. hvwt is updated in place from its diagonal neighbours: rows in order, one threadgroup (TSH threads) per tile.
kernel void k_green(constant Tile* tiles [[buffer(0)]], constant Glob& g [[buffer(1)]], device float* B [[buffer(2)]],
                    uint x [[thread_position_in_threadgroup]], uint z [[threadgroup_position_in_grid]]) {
  const Tile t = tiles[z];
  device float* d = B + z * STRIDE;
  const device float* cfa = d + A_CFA;
  const device float* vcd = d + A_VCD;
  const device float* hcd = d + A_HCD;
  const device uchar* nyquist2 = (const device uchar*)(d + A_CDD);
  device float* rgbgreen = d + A_G;
  device float* hvwt = d + A_HVWT;
  device float* Dgrb0 = d + A_VA;
  device float2* Dgrb2 = (device float2*)(d + A_SQM);
  for (int rr = 8; rr < t.rr1 - 8; rr++) {
    const int cc = 8 + (fc(g, rr, 2) & 1) + 2 * (int)x;
    if (cc < t.cc1 - 8) {
      const int idx = rr*TS+cc;
      const float hvwtalt=0.25f*(hvwt[(idx-m1)>>1]+hvwt[(idx+p1)>>1]+hvwt[(idx-p1)>>1]+hvwt[(idx+m1)>>1]);
      const float h0 = hvwt[idx>>1];
      const float w = fabs(0.5f-h0)<fabs(0.5f-hvwtalt) ? hvwtalt : h0;
      hvwt[idx>>1] = w;
      const float dg = w*vcd[idx] + (1.f-w)*hcd[idx];
      Dgrb0[idx>>1] = dg;
      const float gv = cfa[idx] + dg;
      rgbgreen[idx] = gv;
      float2 s;
      s.x = nyquist2[idx>>1] ? SQR(gv-(rgbgreen[idx-1]+rgbgreen[idx+1])*0.5f) : 0.f;
      s.y = nyquist2[idx>>1] ? SQR(gv-(rgbgreen[idx-v1]+rgbgreen[idx+v1])*0.5f) : 0.f;
      Dgrb2[idx>>1] = s;
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}
kernel void k_greennyq(ARGS) {
  SITES(8)
  if (!(atomic_load_explicit(&flags[pos.z], memory_order_relaxed) & FLAG_NYQUIST)) return;
  if (!((const device uchar*)(d + A_CDD))[idx>>1]) return;
  const device float2* D2 = (const device float2*)(d + A_SQM);
  const float2 s1 = D2[(idx-m1)>>1], s2 = D2[(idx+p1)>>1], s3 = D2[(idx-p1)>>1], s4 = D2[(idx+m1)>>1];
  const float2 a1 = D2[(idx-v2)>>1], a2 = D2[(idx-2)>>1], a3 = D2[(idx+2)>>1], a4 = D2[(idx+v2)>>1];
  const float2 b1 = D2[(idx-m2)>>1], b2 = D2[(idx+p2)>>1], b3 = D2[(idx-p2)>>1], b4 = D2[(idx+m2)>>1];
  const float2 c = D2[idx>>1];
  const float gvarh=epssq+(gquinc[0]*c.x+gquinc[1]*(s1.x+s2.x+s3.x+s4.x)+gquinc[2]*(a1.x+a2.x+a3.x+a4.x)+gquinc[3]*(b1.x+b2.x+b3.x+b4.x));
  const float gvarv=epssq+(gquinc[0]*c.y+gquinc[1]*(s1.y+s2.y+s3.y+s4.y)+gquinc[2]*(a1.y+a2.y+a3.y+a4.y)+gquinc[3]*(b1.y+b2.y+b3.y+b4.y));
  const float dg=(d[A_HCD+idx]*gvarv+d[A_VCD+idx]*gvarh)/(gvarv+gvarh);
  d[A_VA+(idx>>1)]=dg;
  d[A_G+idx]=d[A_CFA+idx]+dg;
}

// STAGE 7. delp/delm live in cddiffsq. Rows whose column 2 is not green use (idx+1) for del*, the others for Dgrbsq1*.
kernel void k_s7(ARGS) {
  const Tile t = tiles[pos.z];
  const int cc = pos.x, rr = pos.y;
  if (rr < 6 || rr >= t.rr1 - 6 || cc < 6 || cc >= t.cc1 - 6 || (cc & 1)) return;
  device float* d = B + pos.z * STRIDE;
  const device float* cfa = d + A_CFA;
  const int idx = rr*TS+cc, h = idx>>1;
  const int odd = fc(g, rr, 2) & 1;
  const int a = idx + odd, b = idx + 1 - odd;
  d[A_CDD+h] = fabs(cfa[a + p1] - cfa[a - p1]);
  d[A_CDD+TS*TSH+h] = fabs(cfa[a + m1] - cfa[a - m1]);
  d[A_SQP+h] = SQR(cfa[b] - cfa[b - p1]) + SQR(cfa[b] - cfa[b + p1]);
  d[A_SQM+h] = SQR(cfa[b] - cfa[b - m1]) + SQR(cfa[b] - cfa[b + m1]);
}

// STAGE 8
kernel void k_s8(ARGS) {
  SITES(8)
  const device float* cfa = d + A_CFA;
  const device float* delp = d + A_CDD;
  const device float* delm = d + A_CDD + TS*TSH;
  const device float* sqm = d + A_SQM;
  const device float* sqp = d + A_SQP;
  const int idx1 = idx >> 1;
  const float crse = (cfa[idx + m1]+cfa[idx + m1]) / (eps + cfa[idx] + cfa[idx + m2]);
  const float crnw = (cfa[idx - m1]+cfa[idx - m1]) / (eps + cfa[idx] + cfa[idx - m2]);
  const float crne = (cfa[idx + p1]+cfa[idx + p1]) / (eps + cfa[idx] + cfa[idx + p2]);
  const float crsw = (cfa[idx - p1]+cfa[idx - p1]) / (eps + cfa[idx] + cfa[idx - p2]);
  const float rbse = fabs(1.f - crse) < arthresh ? cfa[idx] * crse : (cfa[idx + m1]) + (cfa[idx] - cfa[idx + m2])*0.5f;
  const float rbnw = fabs(1.f - crnw) < arthresh ? cfa[idx] * crnw : (cfa[idx - m1]) + (cfa[idx] - cfa[idx - m2])*0.5f;
  const float rbne = fabs(1.f - crne) < arthresh ? cfa[idx] * crne : (cfa[idx + p1]) + (cfa[idx] - cfa[idx + p2])*0.5f;
  const float rbsw = fabs(1.f - crsw) < arthresh ? cfa[idx] * crsw : (cfa[idx - p1]) + (cfa[idx] - cfa[idx - p2])*0.5f;
  const float wtse = eps + delm[idx1] + delm[(idx + m1) >> 1] + delm[(idx + m2) >> 1];
  const float wtnw = eps + delm[idx1] + delm[(idx - m1) >> 1] + delm[(idx - m2) >> 1];
  const float wtne = eps + delp[idx1] + delp[(idx + p1) >> 1] + delp[(idx + p2) >> 1];
  const float wtsw = eps + delp[idx1] + delp[(idx - p1) >> 1] + delp[(idx - p2) >> 1];
  float rbm = (wtse * rbnw + wtnw * rbse) / (wtse + wtnw);
  float rbp = (wtne * rbsw + wtsw * rbne) / (wtne + wtsw);
  if (rbp < cfa[idx]) { if (rbp+rbp < cfa[idx]) rbp = med3(rbp, cfa[idx - p1], cfa[idx + p1]); else { const float pwt = (cfa[idx] - rbp + (cfa[idx] - rbp)) / (eps + rbp + cfa[idx]); rbp = pwt * rbp + (1.f - pwt) * med3(rbp, cfa[idx - p1], cfa[idx + p1]); } }
  if (rbm < cfa[idx]) { if (rbm+rbm < cfa[idx]) rbm = med3(rbm, cfa[idx - m1], cfa[idx + m1]); else { const float mwt = (cfa[idx] - rbm + (cfa[idx] - rbm)) / (eps + rbm + cfa[idx]); rbm = mwt * rbm + (1.f - mwt) * med3(rbm, cfa[idx - m1], cfa[idx + m1]); } }
  if (rbp > g.clip_pt) rbp = med3(rbp, cfa[idx - p1], cfa[idx + p1]);
  if (rbm > g.clip_pt) rbm = med3(rbm, cfa[idx - m1], cfa[idx + m1]);
  d[A_VCD+idx1] = rbm;
  d[A_HA+idx1] = rbp;
  const float rbvarm = epssq + (gausseven[0] * (sqm[(idx - v1) >> 1] + sqm[(idx - 1) >> 1] + sqm[(idx + 1) >> 1] + sqm[(idx + v1) >> 1]) + gausseven[1] * (sqm[(idx - v2 - 1) >> 1] + sqm[(idx - v2 + 1) >> 1] + sqm[(idx - 2 - v1) >> 1] + sqm[(idx + 2 - v1) >> 1] + sqm[(idx - 2 + v1) >> 1] + sqm[(idx + 2 + v1) >> 1] + sqm[(idx + v2 - 1) >> 1] + sqm[(idx + v2 + 1) >> 1]));
  const float rbvarp = epssq + (gausseven[0] * (sqp[(idx - v1) >> 1] + sqp[(idx - 1) >> 1] + sqp[(idx + 1) >> 1] + sqp[(idx + v1) >> 1]) + gausseven[1] * (sqp[(idx - v2 - 1) >> 1] + sqp[(idx - v2 + 1) >> 1] + sqp[(idx - 2 - v1) >> 1] + sqp[(idx + 2 - v1) >> 1] + sqp[(idx - 2 + v1) >> 1] + sqp[(idx + 2 + v1) >> 1] + sqp[(idx + v2 - 1) >> 1] + sqp[(idx + v2 + 1) >> 1]));
  d[A_DW1+idx1] = rbvarm / (rbvarp + rbvarm);
}

// STAGE 9a: pmwt (aliases the first half of dirwts1) is updated in place from its diagonal neighbours: rows in order.
kernel void k_pmwt(constant Tile* tiles [[buffer(0)]], constant Glob& g [[buffer(1)]], device float* B [[buffer(2)]],
                   uint x [[thread_position_in_threadgroup]], uint z [[threadgroup_position_in_grid]]) {
  const Tile t = tiles[z];
  device float* d = B + z * STRIDE;
  const device float* cfa = d + A_CFA;
  const device float* rbm = d + A_VCD;
  const device float* rbp = d + A_HA;
  device float* pmwt = d + A_DW1;
  device float* rbint = d + A_DSQ;
  for (int rr = 10; rr < t.rr1 - 10; rr++) {
    const int cc = 10 + (fc(g, rr, 2) & 1) + 2 * (int)x;
    if (cc < t.cc1 - 10) {
      const int idx = rr*TS+cc, idx1 = idx>>1;
      const float pmwtalt = 0.25f * (pmwt[(idx - m1) >> 1] + pmwt[(idx + p1) >> 1] + pmwt[(idx - p1) >> 1] + pmwt[(idx + m1) >> 1]);
      float w = pmwt[idx1];
      if (fabs(0.5f - w) < fabs(0.5f - pmwtalt)) { w = pmwtalt; pmwt[idx1] = w; }
      rbint[idx1] = (cfa[idx] + rbm[idx1] * (1.f - w) + rbp[idx1] * w) * 0.5f;
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}

// STAGE 9b: green from the chrominance-corrected estimate
kernel void k_s9(ARGS) {
  SITES(12)
  const device float* cfa = d + A_CFA;
  const device float* rbint = d + A_DSQ;
  const device float* dirwts0 = d + A_DW0;
  const device float* dirwts1 = d + A_DW1;
  const int idx1 = idx >> 1;
  const float hv = d[A_HVWT+idx1];
  if (fabs(0.5f - d[A_DW1+idx1]) >= fabs(0.5f - hv)) return;
  const float cru = (cfa[idx-v1]+cfa[idx-v1])/(eps+rbint[idx1]+rbint[idx1-v1]);
  const float crd = (cfa[idx+v1]+cfa[idx+v1])/(eps+rbint[idx1]+rbint[idx1+v1]);
  const float crl = (cfa[idx-1]+cfa[idx-1])/(eps+rbint[idx1]+rbint[idx1-1]);
  const float crr = (cfa[idx+1]+cfa[idx+1])/(eps+rbint[idx1]+rbint[idx1+1]);
  const float gu = fabs(1.f - cru) < arthresh ? rbint[idx1] * cru : cfa[idx-v1] + (rbint[idx1] - rbint[idx1-v1])*0.5f;
  const float gd = fabs(1.f - crd) < arthresh ? rbint[idx1] * crd : cfa[idx+v1] + (rbint[idx1] - rbint[idx1+v1])*0.5f;
  const float gl = fabs(1.f - crl) < arthresh ? rbint[idx1] * crl : cfa[idx-1] + (rbint[idx1] - rbint[idx1-1])*0.5f;
  const float gr = fabs(1.f - crr) < arthresh ? rbint[idx1] * crr : cfa[idx+1] + (rbint[idx1] - rbint[idx1+1])*0.5f;
  float Gintv = (dirwts0[idx - v1] * gd + dirwts0[idx + v1] * gu) / (dirwts0[idx + v1] + dirwts0[idx - v1]);
  float Ginth = (dirwts1[idx - 1] * gr + dirwts1[idx + 1] * gl) / (dirwts1[idx - 1] + dirwts1[idx + 1]);
  if (Gintv < rbint[idx1]) { if (Gintv+Gintv < rbint[idx1]) Gintv = med3(Gintv, cfa[idx - v1], cfa[idx + v1]); else { const float vwt2 = (rbint[idx1] - Gintv + (rbint[idx1] - Gintv)) / (eps + Gintv + rbint[idx1]); Gintv = vwt2 * Gintv + (1.f - vwt2) * med3(Gintv, cfa[idx - v1], cfa[idx + v1]); } }
  if (Ginth < rbint[idx1]) { if (Ginth+Ginth < rbint[idx1]) Ginth = med3(Ginth, cfa[idx - 1], cfa[idx + 1]); else { const float hwt2 = (rbint[idx1] - Ginth + (rbint[idx1] - Ginth)) / (eps + Ginth + rbint[idx1]); Ginth = hwt2 * Ginth + (1.f - hwt2) * med3(Ginth, cfa[idx - 1], cfa[idx + 1]); } }
  if (Ginth > g.clip_pt) Ginth = med3(Ginth, cfa[idx - 1], cfa[idx + 1]);
  if (Gintv > g.clip_pt) Gintv = med3(Gintv, cfa[idx - v1], cfa[idx + v1]);
  const float gv = Ginth * (1.f - hv) + Gintv * hv;
  d[A_G+idx] = gv;
  d[A_VA+idx1] = gv - cfa[idx];
}

// Move G-B to its own buffer (Dgrb1 = hcd). grid = (TSH half columns, TS rows, tiles)
kernel void k_split(ARGS, constant int2& e [[buffer(4)]]) {   // e = (ey, ex)
  const Tile t = tiles[pos.z];
  const int h = pos.x, rr = pos.y;
  const int first = 13 - e.x;
  if (rr < first || rr >= t.rr1 - 12 || ((rr - first) & 1)) return;
  if (h < ((13 - e.y) >> 1) || h >= ((t.cc1 - 12) >> 1)) return;
  device float* d = B + pos.z * STRIDE;
  const int i = rr * TSH + h;
  d[A_HCD+i] = d[A_VA+i];
  d[A_VA+i] = 0.f;
}

// Chrominance at R/B sites: reads the other row phase only
kernel void k_chroma(ARGS) {
  SITES(14)
  const int c = 1 - fc(g, rr, cc) / 2;
  device float* D = d + (c ? A_HCD : A_VA);
  const float wtnw = 1.f / (eps + fabs(D[(idx - m1) >> 1] - D[(idx + m1) >> 1]) + fabs(D[(idx - m1) >> 1] - D[(idx - m3) >> 1]) + fabs(D[(idx + m1) >> 1] - D[(idx - m3) >> 1]));
  const float wtne = 1.f / (eps + fabs(D[(idx + p1) >> 1] - D[(idx - p1) >> 1]) + fabs(D[(idx + p1) >> 1] - D[(idx + p3) >> 1]) + fabs(D[(idx - p1) >> 1] - D[(idx + p3) >> 1]));
  const float wtsw = 1.f / (eps + fabs(D[(idx - p1) >> 1] - D[(idx + p1) >> 1]) + fabs(D[(idx - p1) >> 1] - D[(idx + m3) >> 1]) + fabs(D[(idx + p1) >> 1] - D[(idx - p3) >> 1]));
  const float wtse = 1.f / (eps + fabs(D[(idx + m1) >> 1] - D[(idx - m1) >> 1]) + fabs(D[(idx + m1) >> 1] - D[(idx - p3) >> 1]) + fabs(D[(idx - m1) >> 1] - D[(idx + m3) >> 1]));
  D[idx >> 1] = (wtnw * (1.325f * D[(idx - m1) >> 1] - 0.175f * D[(idx - m3) >> 1] - 0.075f * (D[(idx - m1 - 2) >> 1] + D[(idx - m1 - v2) >> 1])) +
                 wtne * (1.325f * D[(idx + p1) >> 1] - 0.175f * D[(idx + p3) >> 1] - 0.075f * (D[(idx + p1 + 2) >> 1] + D[(idx + p1 + v2) >> 1])) +
                 wtsw * (1.325f * D[(idx - p1) >> 1] - 0.175f * D[(idx - p3) >> 1] - 0.075f * (D[(idx - p1 - 2) >> 1] + D[(idx - p1 - v2) >> 1])) +
                 wtse * (1.325f * D[(idx + m1) >> 1] - 0.175f * D[(idx + m3) >> 1] - 0.075f * (D[(idx + m1 + 2) >> 1] + D[(idx + m1 + v2) >> 1]))) / (wtnw + wtne + wtsw + wtse);
}

// STAGE 10: output
kernel void k_out(ARGS, device float* out [[buffer(4)]]) {
  RECT(16, 16)
  const int row = rr + t.top, col = cc + t.left;
  if (row < 0 || row >= g.H || col < 0 || col >= g.W) return;
  const device float* hvwt = d + A_HVWT;
  const device float* Dgrb0 = d + A_VA;
  const device float* Dgrb1 = d + A_HCD;
  float r, gg, b;
  if (fc(g, row, col) == 1) {
    gg = d[A_CFA+idx];
    const float wsum_inv = 1.0f / (hvwt[(idx - v1) >> 1] + 2.f - hvwt[(idx + 1) >> 1] - hvwt[(idx - 1) >> 1] + hvwt[(idx + v1) >> 1]);
    const float r_diff = (hvwt[(idx-v1)>>1]*Dgrb0[(idx-v1)>>1] + (1.f-hvwt[(idx+1)>>1])*Dgrb0[(idx+1)>>1] + (1.f-hvwt[(idx-1)>>1])*Dgrb0[(idx-1)>>1] + hvwt[(idx+v1)>>1]*Dgrb0[(idx+v1)>>1]) * wsum_inv;
    const float b_diff = (hvwt[(idx-v1)>>1]*Dgrb1[(idx-v1)>>1] + (1.f-hvwt[(idx+1)>>1])*Dgrb1[(idx+1)>>1] + (1.f-hvwt[(idx-1)>>1])*Dgrb1[(idx-1)>>1] + hvwt[(idx+v1)>>1]*Dgrb1[(idx+v1)>>1]) * wsum_inv;
    r = gg - r_diff;
    b = gg - b_diff;
  } else {
    gg = d[A_G+idx];
    r = gg - Dgrb0[idx >> 1];
    b = gg - Dgrb1[idx >> 1];
  }
  const int o = 3 * (row * g.W + col);
  out[o] = smax0(r);
  out[o+1] = smax0(gg);
  out[o+2] = smax0(b);
}
)MSL";

enum { K_FILL, K_S1, K_S2, K_EXT4, K_S3H, K_S3V, K_CDD, K_EXT2, K_VAR, K_NYQTEST, K_NYQMARK, K_NYQ2CLEAR, K_NYQ2,
       K_NYQAREA, K_GREEN, K_GREENNYQ, K_S7, K_S8, K_PMWT, K_S9, K_SPLIT, K_CHROMA, K_OUT, K_COUNT };
const char* const kNames[K_COUNT] = {
    "k_fill", "k_s1", "k_s2", "k_extend4", "k_s3h", "k_s3v", "k_cdd", "k_extend2", "k_var", "k_nyqtest", "k_nyqmark",
    "k_nyq2clear", "k_nyq2", "k_nyqarea", "k_green", "k_greennyq", "k_s7", "k_s8", "k_pmwt", "k_s9", "k_split", "k_chroma",
    "k_out"};

struct Ctx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLComputePipelineState> pso[K_COUNT] = {};
  std::string err;  // non-empty when initialisation failed
};

Ctx make_ctx() {
  Ctx c;
  @autoreleasepool {
    c.dev = MTLCreateSystemDefaultDevice();
    if (!c.dev) { c.err = "no Metal device"; return c; }
    c.q = [c.dev newCommandQueue];
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.fastMathEnabled = NO;
    NSError* e = nil;
    id<MTLLibrary> lib = [c.dev newLibraryWithSource:[NSString stringWithUTF8String:kSource] options:o error:&e];
    if (!lib) { c.err = std::string("shader compile failed: ") + e.localizedDescription.UTF8String; return c; }
    for (int k = 0; k < K_COUNT; k++) {
      id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:kNames[k]]];
      c.pso[k] = f ? [c.dev newComputePipelineStateWithFunction:f error:&e] : nil;
      if (!c.pso[k] || c.pso[k].maxTotalThreadsPerThreadgroup < TS / 2) { c.err = std::string("pipeline failed: ") + kNames[k]; return c; }
    }
  }
  return c;
}

Ctx& ctx() {
  static Ctx c = make_ctx();  // once; a failure is remembered
  return c;
}

}  // namespace

bool amaze_metal_demosaic(const ImageBufferFloat& raw, ImageBufferFloat& rgb, uint32_t filters,
                          const float (&cam_mul)[4], float maximum_value, std::string& err,
                          const uint8_t* only, int ny, int nx) {
  if (!raw.is_valid() || !rgb.is_valid() || raw.width != rgb.width || raw.height != rgb.height) { err = "invalid buffers"; return false; }
  Ctx& c = ctx();
  if (!c.err.empty()) { err = c.err; return false; }

  const int W = int(raw.width), H = int(raw.height);
  Glob g{};
  g.W = W; g.H = H;
  for (int i = 0; i < 4; i++) g.cfa[i] = int(fcol_bayer(i >> 1, i & 1, filters));
  // same expressions as the AMaZE_Processor_RT constructor
  const float max_mul = std::max({cam_mul[0], cam_mul[2]}), min_mul = std::min({cam_mul[0], cam_mul[2]});
  const float initialGain = (min_mul > 1e-6f) ? (max_mul / min_mul) : 1.0f;
  g.scale = 1.0f / maximum_value;
  g.clip_pt = 1.0f / initialGain;
  g.clip_pt8 = 0.8f / initialGain;
  int e_yx[2];  // position of R in the 2x2 pattern (ey, ex)
  if (g.cfa[0] == 1) { e_yx[0] = g.cfa[1] == 0 ? 0 : 1; e_yx[1] = g.cfa[1] == 0 ? 1 : 0; }
  else { e_yx[0] = e_yx[1] = g.cfa[0] == 0 ? 0 : 1; }

  std::vector<Tile> tiles;
  for (int top = -16; top < H; top += STEP)
    for (int left = -16; left < W; left += STEP) {
      // tile (j, i) writes [j*STEP, (j+1)*STEP); a tile past the last flag writes nothing inside the image
      const int j = (top + 16) / STEP, i = (left + 16) / STEP;
      if (only && (j >= ny || i >= nx || !only[size_t(j) * nx + i])) continue;
      const int bottom = std::min(top + TS, H + 16), right = std::min(left + TS, W + 16);
      const int rr1 = bottom - top, cc1 = right - left;
      tiles.push_back({top, left, rr1, cc1, top < 0 ? 16 : 0, bottom > H ? H - top : rr1, left < 0 ? 16 : 0, right > W ? W - left : cc1});
    }
  const int nt = int(tiles.size());
  if (!nt) return true;

  @autoreleasepool {
    const size_t bytes = size_t(W) * H * 3 * sizeof(float), page = size_t(getpagesize());
    // Page-aligned images (AlignedFloatVec) are used in place; others are copied.
    auto wrap = [&](const void* p) -> id<MTLBuffer> {
      if (uintptr_t(p) % page) return nil;
      return [c.dev newBufferWithBytesNoCopy:const_cast<void*>(p) length:(bytes + page - 1) / page * page
                                     options:MTLResourceStorageModeShared deallocator:nil];
    };
    id<MTLBuffer> in = wrap(raw.image);
    if (!in) in = [c.dev newBufferWithBytes:raw.image length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = wrap(rgb.image);
    const bool out_in_place = out != nil;
    // the copy of rgb is written back whole, so with `only` it must start with rgb's contents
    if (!out) out = only ? [c.dev newBufferWithBytes:rgb.image length:bytes options:MTLResourceStorageModeShared]
                         : [c.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> tileBuf = [c.dev newBufferWithBytes:tiles.data() length:nt * sizeof(Tile) options:MTLResourceStorageModeShared];
    id<MTLBuffer> flags = [c.dev newBufferWithLength:nt * sizeof(int) options:MTLResourceStorageModeShared];
    id<MTLBuffer> work = [c.dev newBufferWithLength:size_t(std::min(BATCH, nt)) * STRIDE * sizeof(float)
                                            options:MTLResourceStorageModePrivate];
    if (!in || !out || !tileBuf || !flags || !work) { err = "buffer allocation failed"; return false; }
    std::memset(flags.contents, 0, nt * sizeof(int));

    id<MTLCommandBuffer> cb = [c.q commandBuffer];
    for (int lo = 0; lo < nt; lo += BATCH) {
      const NSUInteger n = std::min(BATCH, nt - lo);
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit fillBuffer:work range:NSMakeRange(0, n * STRIDE * sizeof(float)) value:0];  // same start state for every tile
      [blit endEncoding];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];  // serial: each dispatch sees the previous ones
      [e setBuffer:tileBuf offset:lo * sizeof(Tile) atIndex:0];
      [e setBytes:&g length:sizeof(g) atIndex:1];
      [e setBuffer:work offset:0 atIndex:2];
      [e setBuffer:flags offset:lo * sizeof(int) atIndex:3];
      auto run = [&](int k, MTLSize grid) {
        id<MTLComputePipelineState> p = c.pso[k];
        [e setComputePipelineState:p];
        const NSUInteger w = std::min<NSUInteger>(p.threadExecutionWidth, grid.width);
        const NSUInteger h = std::min<NSUInteger>(p.maxTotalThreadsPerThreadgroup / w, grid.height);
        [e dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
      };
      auto rows_in_order = [&](int k) {
        [e setComputePipelineState:c.pso[k]];
        [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(TS / 2, 1, 1)];
      };
      const MTLSize full = MTLSizeMake(TS, TS, n);
      [e setBuffer:in offset:0 atIndex:4];
      run(K_FILL, full);
      run(K_S1, full);
      run(K_S2, full);
      run(K_EXT4, full);
      run(K_S3H, MTLSizeMake(2, TS, n));
      run(K_S3V, MTLSizeMake(TS, 2, n));
      run(K_CDD, full);
      run(K_EXT2, full);
      run(K_VAR, full);
      run(K_NYQTEST, full);
      run(K_NYQMARK, full);
      run(K_NYQ2CLEAR, MTLSizeMake(TS * TS / 2, n, 1));
      run(K_NYQ2, full);
      run(K_NYQAREA, full);
      rows_in_order(K_GREEN);
      run(K_GREENNYQ, full);
      run(K_S7, full);
      run(K_S8, full);
      rows_in_order(K_PMWT);
      run(K_S9, full);
      [e setBytes:e_yx length:sizeof(e_yx) atIndex:4];
      run(K_SPLIT, MTLSizeMake(TS / 2, TS, n));
      run(K_CHROMA, full);
      [e setBuffer:out offset:0 atIndex:4];
      run(K_OUT, full);
      [e endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      err = cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed";
      return false;
    }
    const int* f = static_cast<const int*>(flags.contents);
    for (int i = 0; i < nt; i++)
      if (f[i] & FLAG_TINY) { err = "tiny non-zero input values (subnormal results possible)"; return false; }
    if (!out_in_place) std::memcpy(rgb.image, out.contents, bytes);
  }
  return true;
}

}  // namespace libraw_enhanced
