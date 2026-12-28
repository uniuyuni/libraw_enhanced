// V10L 段 1 ピラミッドの Metal 版（highlight_v10l_metal.h）。CPU 版（highlight_v10l_ops.cpp の blur_s2・resize_area・resize_linear と
// stage1.cpp の pyramid）の演算順を FMA まで合わせる。このファイルは -ffp-contract=off・fast-math 無しで作る（setup.py・CMakeLists.txt）。
// シェーダーは本ファイルに埋め込む（実行時の探索が要らない）。既存の gpu_accelerator とは別のライブラリ（fastMathEnabled=NO）。
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "highlight_v10l_metal.h"
#include "highlight_v10l_metal_cr.h"
#include "highlight_v10l_ops.h"

#pragma clang fp contract(off)
#ifdef __FAST_MATH__
#error "highlight_v10l_metal.mm must be compiled without fast-math"
#endif

namespace libraw_enhanced {
namespace v10l {
namespace {

constexpr int N_LEVELS = 9;

const char* const kSource = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

struct P8 { int a, b, c, d, e, f, g, h; };
struct Lin { int s0, s1; float a0, a1; };

inline int refl1(int p, int len) {  // BORDER_REFLECT（端を繰り返す）
  while (p < 0 || p >= len) p = (p < 0) ? (-p - 1) : (2 * len - 1 - p);
  return p;
}

// a=w b=h c=np。pl[0]=a、pl[1..np-1] *= a
kernel void premul(device float* pl [[buffer(0)]], constant P8& d [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= d.a || int(g.y) >= d.b) return;
  const size_t n = size_t(d.a) * d.b, p = size_t(g.y) * d.a + g.x;
  const float av = pl[p];
  for (int i = 1; i < d.c; i++) pl[i * n + p] = av * pl[i * n + p];
}

kernel void blur_row(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant P8& d [[buffer(2)]],
                     constant float* k [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
  const int w = d.a, h = d.b, x = int(g.x), y = int(g.y);
  if (x >= w || y >= h) return;
  const size_t base = size_t(g.z) * w * h + size_t(y) * w;
  if (w == 1) { dst[base + x] = src[base + x]; return; }  // 1 列の画像ではその方向の核は長さ 1（恒等、CPU の blur_s2 と同じ）
  float acc = k[0] * src[base + refl1(x - 8, w)];
  for (int j = 1; j <= 16; j++) acc = fma(k[j], src[base + refl1(x - 8 + j, w)], acc);
  dst[base + x] = acc;
}
kernel void blur_col(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant P8& d [[buffer(2)]],
                     constant float* k [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
  const int w = d.a, h = d.b, x = int(g.x), y = int(g.y);
  if (x >= w || y >= h) return;
  const size_t pb = size_t(g.z) * w * h;
  if (h == 1) { dst[pb + x] = src[pb + x]; return; }  // 1 行の画像（同上）
  float acc = k[8] * src[pb + size_t(y) * w + x];
  for (int j = 1; j <= 8; j++) {
    const float up = src[pb + size_t(refl1(y + j, h)) * w + x], dn = src[pb + size_t(refl1(y - j, h)) * w + x];
    acc = fma(k[8 - j], up + dn, acc);
  }
  dst[pb + size_t(y) * w + x] = acc;
}

// INTER_AREA の整数倍の経路。a=sw b=sh c=dw d=dh e=isx f=isy
kernel void area_int(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant P8& d [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
  const int sw = d.a, sh = d.b, dw = d.c, dh = d.d, isx = d.e, isy = d.f, x = int(g.x), y = int(g.y);
  if (x >= dw || y >= dh) return;
  device const float* s = src + size_t(g.z) * sw * sh + size_t(y * isy) * sw + x * isx;
  float sum;
  if (isx == 2 && isy == 2 && x < (dw & ~3)) sum = (s[0] + s[1]) + (s[sw] + s[sw + 1]);  // cv2 の 2x2 の SIMD 経路
  else {
    sum = s[0];
    for (int j = 0; j < isy; j++)
      for (int i = 0; i < isx; i++) if (j || i) sum += s[size_t(j) * sw + i];
  }
  dst[size_t(g.z) * dw * dh + size_t(y) * dw + x] = sum * (1.0f / float(isx * isy));
}
// INTER_AREA 一般（cv2 の分解表、CSR）。a=sw b=sh c=dw d=dh e=ysimd_end
kernel void area_gen(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant P8& d [[buffer(2)]],
                     device const int* xoff [[buffer(3)]], device const int* xsi [[buffer(4)]], device const float* xal [[buffer(5)]],
                     device const int* yoff [[buffer(6)]], device const int* ysi [[buffer(7)]], device const float* yal [[buffer(8)]],
                     uint3 g [[thread_position_in_grid]]) {
  const int sw = d.a, sh = d.b, dw = d.c, dh = d.d, x = int(g.x), y = int(g.y);
  if (x >= dw || y >= dh) return;
  device const float* s = src + size_t(g.z) * sw * sh;
  float sum = 0.f;
  const int y0 = yoff[y], y1 = yoff[y + 1], x0 = xoff[x], x1 = xoff[x + 1];
  for (int e = y0; e < y1; e++) {
    device const float* row = s + size_t(ysi[e]) * sw;
    float buf = 0.f;
    for (int k = x0; k < x1; k++) buf = fma(row[xsi[k]], xal[k], buf);
    if (e == y0) sum = yal[e] * buf;
    else sum = (x >= d.e) ? fma(yal[e], buf, sum) : (sum + yal[e] * buf);
  }
  dst[size_t(g.z) * dw * dh + size_t(y) * dw + x] = sum;
}

// INTER_LINEAR の (dx, dy) の値。s は拡大元の 1 面。a=sw b=sh c=dw d=dh e=xmax f=vec_end g=special(0/1) h=dx_end
inline float lin_at(device const float* s, int dx, int dy, constant P8& d, device const Lin* xt, device const Lin* yt) {
  const int sw = d.a, dh = d.d;
  const Lin lx = xt[dx], ly = yt[dy];
  float r[2];
  for (int t = 0; t < 2; t++) {
    device const float* S = s + size_t(t ? ly.s1 : ly.s0) * sw;
    if (dx >= d.e) r[t] = S[lx.s0] * (lx.a0 + lx.a1);
    else if (dx >= d.f) r[t] = fma(S[lx.s0], lx.a0, S[lx.s1] * lx.a1);
    else r[t] = S[lx.s0] * lx.a0 + S[lx.s1] * lx.a1;
  }
  float o = fma(ly.a0, r[0], ly.a1 * r[1]);
  if (d.g && dy < dh - 1 && dx >= 1 && dx < d.h) {  // cv2 の 2 倍拡大の SIMD 経路（4 点の積和の順が位相で変わる）
    device const float* r0 = s + size_t(ly.s0) * sw; device const float* r1 = s + size_t(ly.s1) * sw;
    const float v[4] = {r0[lx.s0], r0[lx.s1], r1[lx.s0], r1[lx.s1]};
    const float w[4] = {ly.a0 * lx.a0, ly.a0 * lx.a1, ly.a1 * lx.a0, ly.a1 * lx.a1};
    const int ord[4][4] = {{3, 1, 2, 0}, {2, 0, 3, 1}, {1, 0, 3, 2}, {0, 1, 2, 3}};
    const int q = (dy & 1) * 2 + (dx & 1);
    float acc = v[ord[q][0]] * w[ord[q][0]];
    for (int j = 1; j < 4; j++) acc = fma(v[ord[q][j]], w[ord[q][j]], acc);
    o = acc;
  }
  return o;
}
kernel void lin_up(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant P8& d [[buffer(2)]],
                   device const Lin* xt [[buffer(3)]], device const Lin* yt [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
  const int dw = d.c, dh = d.d, dx = int(g.x), dy = int(g.y);
  if (dx >= dw || dy >= dh) return;
  dst[size_t(g.z) * dw * dh + size_t(dy) * dw + dx] = lin_at(src + size_t(g.z) * d.a * d.b, dx, dy, d, xt, yt);
}

// 混合の i 番目の面。S＝ぼかした np 面 (0 が A、面の間隔 n) の画素 p、up＝粗い段の結果 (top なら使わない)
inline float comb_at(device const float* S, size_t n, size_t p, int np, int i, float up, bool top) {
  const float Al = S[p];
  const float c = 1.0f * min(max(Al / 0.05f, 0.f), 1.f);
  const float den = max(Al, 1e-12f);
  const float nw = (i < np - 1) ? S[(i + 1) * n + p] / den : 1.0f;
  const float t = c * nw;
  return top ? t : (t + (1.f - c) * up);
}
// 混合。a=w b=h c=np d=top(1 なら up 無し)。S：np 面（0 が A）、up：np 面、out：np 面
kernel void combine(device const float* S [[buffer(0)]], device const float* up [[buffer(1)]], device float* out [[buffer(2)]],
                    constant P8& d [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= d.a || int(g.y) >= d.b) return;
  const size_t n = size_t(d.a) * d.b, p = size_t(g.y) * d.a + g.x;
  for (int i = 0; i < d.c; i++) out[i * n + p] = comb_at(S, n, p, d.c, i, d.d ? 0.f : up[i * n + p], d.d);
}
// 段 0 の拡大と混合を idx の点だけ：Q1＝段 1 の結果 (np 面)、S＝段 0 のぼかし (np 面)。out[i*n2+r]。d は段 0 の lin_up と同じ。c＝[n2, np]
kernel void q0_at(device const float* Q1 [[buffer(0)]], device const float* S [[buffer(1)]], device const uint* idx [[buffer(2)]], device float* out [[buffer(3)]],
                  constant P8& d [[buffer(4)]], device const Lin* xt [[buffer(5)]], device const Lin* yt [[buffer(6)]], constant int* c [[buffer(7)]],
                  uint r [[thread_position_in_grid]]) {
  const int n2 = c[0], np = c[1], W = d.c;
  if (int(r) >= n2) return;
  const size_t n = size_t(W) * d.d, p = idx[r];
  const int dx = int(p % uint(W)), dy = int(p / uint(W));
  for (int i = 0; i < np; i++)
    out[size_t(i) * n2 + r] = comb_at(S, n, p, np, i, lin_at(Q1 + size_t(i) * d.a * d.b, dx, dy, d, xt, yt), false);
}
// ---- 汎用の分離型ガウスぼかし（highlight_v10l_ops.cpp の sep_sym と同じ演算順）。a=W b=H c=mode d=核長 e=cell フラグ有り(1)/無し(0) f=タイル数
inline int refl_m(int p, int len, int mode) {  // ops.cpp の reflect_idx
  if (len == 1) return 0;
  while (p < 0 || p >= len) p = (mode == 1) ? (p < 0 ? -p - 1 : 2 * len - 1 - p) : (p < 0 ? -p : 2 * len - 2 - p);
  return p;
}
// 1 スレッドが横に連続する 4 画素を作る（内側は packed_float4 の読み出し。画素ごとの演算の並びはスカラー版と同じ）
inline float ss_ld(device const float* s, int p, int W, int mode) {
  return (p >= 0 && p < W) ? s[p] : (mode ? s[refl_m(p, W, mode)] : 0.f);
}
kernel void ss_row(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant P8& d [[buffer(2)]],
                   constant float* k [[buffer(3)]], device const uchar* flag [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
  const int W = d.a, H = d.b, mode = d.c, n = d.d, r = n / 2, x0 = int(g.x) * 4, y = int(g.y);
  if (x0 >= W || y >= H) return;
  device const float* s = src + size_t(g.z) * d.g + size_t(y) * W;
  device float* o = dst + size_t(g.z) * d.g + size_t(y) * W;
  if (d.e) {  // この行の中間が要らないタイルは作らない（4 画素は同じタイルに入る：64 が 4 の倍数）
    if (!(flag[size_t(y) * d.f + (x0 >> 6)] & 2)) return;
  }
  if (x0 + 3 < W && x0 - r >= 0 && x0 + 3 - r + (n - 1) < W) {
    float4 acc = k[0] * float4(((device const packed_float4*)(s + (x0 - r)))[0]);
    for (int j = 1; j < n; j++) acc = fma(float4(k[j]), float4(((device const packed_float4*)(s + (x0 - r + j)))[0]), acc);
    ((device packed_float4*)(o + x0))[0] = packed_float4(acc);
    return;
  }
  for (int i = 0; i < 4 && x0 + i < W; i++) {
    const int x = x0 + i;
    float acc = k[0] * ss_ld(s, x - r, W, mode);
    for (int j = 1; j < n; j++) acc = fma(k[j], ss_ld(s, x - r + j, W, mode), acc);
    o[x] = acc;
  }
}
kernel void ss_col(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant P8& d [[buffer(2)]],
                   constant float* k [[buffer(3)]], device const uchar* flag [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
  const int W = d.a, H = d.b, mode = d.c, n = d.d, ry = n / 2, x0 = int(g.x) * 4, y = int(g.y);
  if (x0 >= W || y >= H) return;
  src += size_t(g.z) * d.g; dst += size_t(g.z) * d.g;
  if (d.e && !(flag[size_t(y) * d.f + (x0 >> 6)] & 1)) return;  // cell のタイルに入っていない行は dst を触らない（TILE=64）
  const bool vec = x0 + 3 < W;
  const int nx = vec ? 4 : W - x0;
  float4 acc = 0.f;
  {
    float4 c = 0.f;
    for (int i = 0; i < nx; i++) c[i] = src[size_t(y) * W + x0 + i];
    acc = k[ry] * c;
  }
  for (int j = 1; j <= ry; j++) {
    int yu = y + j, yd = y - j;
    if ((yu < 0 || yu >= H) && mode) yu = refl_m(yu, H, mode);
    if ((yd < 0 || yd >= H) && mode) yd = refl_m(yd, H, mode);
    const bool ou = (yu < 0 || yu >= H), od = (yd < 0 || yd >= H);
    float4 up = 0.f, dn = 0.f;
    if (vec) {
      if (!ou) up = float4(((device const packed_float4*)(src + size_t(yu) * W + x0))[0]);
      if (!od) dn = float4(((device const packed_float4*)(src + size_t(yd) * W + x0))[0]);
    } else {
      for (int i = 0; i < nx; i++) {
        if (!ou) up[i] = src[size_t(yu) * W + x0 + i];
        if (!od) dn[i] = src[size_t(yd) * W + x0 + i];
      }
    }
    acc = fma(float4(k[ry - j]), up + dn, acc);
  }
  if (vec) ((device packed_float4*)(dst + size_t(y) * W + x0))[0] = packed_float4(acc);
  else for (int i = 0; i < nx; i++) dst[size_t(y) * W + x0 + i] = acc[i];
}
// ---- psync（ops.cpp の psync と stage1.cpp の nblur）の要素ごとの演算。std::max/std::min と同じ引数の順（NaN の扱いも同じ）
inline float smax(float a, float b) { return a < b ? b : a; }       // std::max(a, b)
inline float smin(float a, float b) { return b < a ? b : a; }       // std::min(a, b)
struct PP { int a, b, c, d, e, f, g, h; };
kernel void p_zero(device float* p [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) { if (i < n) p[i] = 0.f; }
// 目印 bit0 のタイルの行 (64 画素) だけを 0 にする。g＝(タイル, 行)
kernel void p_zero_tiles(device float* p [[buffer(0)]], device const uchar* flag [[buffer(1)]], constant int& W [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const int ntile = (W + 63) / 64;
  if (!(flag[size_t(g.y) * ntile + g.x] & 1)) return;
  device float* r = p + size_t(g.y) * W;
  for (int x = int(g.x) * 64; x < min(W, int(g.x) * 64 + 64); x++) r[x] = 0.f;
}
kernel void p_scatter(device float* pl [[buffer(0)]], device const uint* idx [[buffer(1)]], device const float* val [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < n) pl[idx[i]] = val[i];
}
kernel void p_scatter1(device float* pl [[buffer(0)]], device const uint* idx [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < n) pl[idx[i]] = 1.f;
}
kernel void p_b2f(device const uchar* b [[buffer(0)]], device float* o [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) { if (i < n) o[i] = float(b[i]); }
kernel void p_mul(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* o [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < n) o[i] = a[i] * b[i];
}
// hh = (Af − nb)·invf、nb = (blur(Af·invf)) / max(binv, 1e-8)（nblur と呼び出し側の hh）
kernel void p_hh(device const float* Af [[buffer(0)]], device const float* nbr [[buffer(1)]], device const float* binv [[buffer(2)]], device const float* invf [[buffer(3)]],
                 device float* o [[buffer(4)]], constant uint& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i < n) { const float nb = nbr[i] / smax(binv[i], 1e-8f); o[i] = (Af[i] - nb) * invf[i]; }
}
kernel void p_sq(device const float* a [[buffer(0)]], device float* o [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) { if (i < n) o[i] = a[i] * a[i]; }
kernel void p_wdiv(device const float* w0 [[buffer(0)]], device const float* b [[buffer(1)]], device float* o [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < n) o[i] = w0[i] / smax(b[i], 1e-12f);
}
// 位相 (py,px) の抜き出し。a=W b=ws c=hs d=P e=py f=px g=ns
kernel void p_gather(device const float* h [[buffer(0)]], device const float* w [[buffer(1)]], device const float* w0 [[buffer(2)]], device float* o [[buffer(3)]],
                     constant PP& d [[buffer(4)]], device const int* rows [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  const int x = int(g.x), y = rows[g.y];
  if (x >= d.b || y >= d.c) return;
  const size_t s = size_t(d.e + y * d.d) * d.a + (d.f + x * d.d), t = size_t(y) * d.b + x;
  o[t] = h[s] * w[s]; o[size_t(d.g) + t] = w[s]; o[2 * size_t(d.g) + t] = w0[s];
}
// 近似（ds＞1）：p_gather の位相の格子を ds×ds の箱の平均で縮める。a=W b=wl c=hl d=P e=py f=px g=nl。s＝[ws, hs, ds]
kernel void p_gather_ds(device const float* h [[buffer(0)]], device const float* w [[buffer(1)]], device const float* w0 [[buffer(2)]], device float* o [[buffer(3)]],
                        constant PP& d [[buffer(4)]], constant int* s [[buffer(5)]], device const int* rows [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  const int x = int(g.x), y = rows[g.y], ws = s[0], hs = s[1], ds = s[2];
  if (x >= d.b || y >= d.c) return;
  float sa = 0.f, sb = 0.f, sc = 0.f;
  const int ye = min(hs, (y + 1) * ds), xe = min(ws, (x + 1) * ds);
  for (int yy = y * ds; yy < ye; yy++)
    for (int xx = x * ds; xx < xe; xx++) {
      const size_t i = size_t(d.e + yy * d.d) * d.a + (d.f + xx * d.d);
      const float hw = h[i] * w[i];
      sa += hw; sb += w[i]; sc += w0[i];
    }
  const float n = float((ye - y * ds) * (xe - x * ds));
  const size_t t = size_t(y) * d.b + x;
  o[t] = sa / n; o[size_t(d.g) + t] = sb / n; o[2 * size_t(d.g) + t] = sc / n;
}
inline float p_up_val(float a00, float a01, float a10, float a11, float fx, float fy) {
  const float top = a00 + (a01 - a00) * fx, bot = a10 + (a11 - a10) * fx;
  return top + (bot - top) * fy;
}
// 縮めた格子の結果を双一次で位相の格子へ戻して出力面に置く。a=W b=ws c=hs d=P e=py f=px。s＝[wl, hl, ds]
kernel void p_up(device const float* low [[buffer(0)]], device float* out [[buffer(1)]], constant PP& d [[buffer(2)]], constant int* s [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const int x = int(g.x), y = int(g.y), wl = s[0], hl = s[1];
  if (x >= d.b || y >= d.c) return;
  const float inv = 1.f / float(s[2]);
  const float u = smin(smax((float(x) + 0.5f) * inv - 0.5f, 0.f), float(wl - 1)), v = smin(smax((float(y) + 0.5f) * inv - 0.5f, 0.f), float(hl - 1));
  const int x0 = int(u), y0 = int(v), x1 = min(x0 + 1, wl - 1), y1 = min(y0 + 1, hl - 1);
  const float fx = u - float(x0), fy = v - float(y0);
  device const float* r0 = low + size_t(y0) * wl;
  device const float* r1 = low + size_t(y1) * wl;
  out[size_t(d.e + y * d.d) * d.a + (d.f + x * d.d)] = p_up_val(r0[x0], r0[x1], r1[x0], r1[x1], fx, fy);
}
// 同じ色の位相（phl の cnt 個、位相の順）の num・den の和（f32、順に足す）→ 平均。rn が 1 の行だけ。a=ws b=hs c=cnt d=ns e=rn 有り
kernel void p_mean(device const float* num3 [[buffer(0)]], device const int* phl [[buffer(1)]], device float* m [[buffer(2)]], device const uchar* rn [[buffer(3)]],
                   constant PP& d [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const int x = int(g.x), y = int(g.y);
  if (x >= d.a || y >= d.b) return;
  if (d.e && !rn[y]) return;
  const size_t t = size_t(y) * d.a + x;
  if (d.c == 0) { m[t] = 0.f; return; }
  float tn = num3[size_t(phl[0]) * 3 * d.d + t], td = num3[(size_t(phl[0]) * 3 + 1) * d.d + t];
  for (int i = 1; i < d.c; i++) {
    tn = tn + num3[size_t(phl[i]) * 3 * d.d + t];
    td = td + num3[(size_t(phl[i]) * 3 + 1) * d.d + t];
  }
  m[t] = tn / smax(td, 1e-20f);
}
inline float p_out_val(device const float* num3, device const float* mn, size_t t, size_t ns) {
  const float num = num3[t], den = num3[ns + t], d0 = num3[2 * ns + t];
  const float cf = smin(smax(d0 / 0.05f, 0.f), 1.f);
  const float v = (den > 1e-20f) ? num / smax(den, 1e-20f) - mn[t] : 0.f;
  return cf * v;
}
// 出力。a=W b=ws c=hs d=P e=py f=px g=ns h=rn 有り
kernel void p_out(device const float* num3 [[buffer(0)]], device const float* mn [[buffer(1)]], device float* out [[buffer(2)]], device const uchar* rn [[buffer(3)]],
                  constant PP& d [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const int x = int(g.x), y = int(g.y);
  if (x >= d.b || y >= d.c) return;
  if (d.h && !rn[y]) return;
  out[size_t(d.e + y * d.d) * d.a + (d.f + x * d.d)] = p_out_val(num3, mn, size_t(y) * d.b + x, size_t(d.g));
}
kernel void p_sites(device const float* out [[buffer(0)]], device const uint* idx [[buffer(1)]], device float* res [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < n) res[i] = out[idx[i]];
}
// ---- 疎な経路：idx2 の点 r だけ (面 Z・WP・W0 は idx2 の外が 0 のまま)
// hh＝VA − blur(VA)/max(BINV,1e-8)、Z＝hh²。Y＝blur(Z)
kernel void p_hh_pt(device const uint* idx [[buffer(0)]], device const float* Y [[buffer(1)]], device const float* binv [[buffer(2)]], device const float* va [[buffer(3)]],
                    device float* HH [[buffer(4)]], device float* Z [[buffer(5)]], constant uint& n [[buffer(6)]], uint r [[thread_position_in_grid]]) {
  if (r >= n) return;
  const uint p = idx[r];
  const float nb = Y[p] / smax(binv[r], 1e-8f);
  const float hh = (va[r] - nb) * 1.f;
  HH[r] = hh;
  Z[p] = hh * hh;
}
// w＝w0/max(Y,1e-12)、WP＝w、W0＝w0、Z＝hh。Y＝blur(hh²)
kernel void p_w_pt(device const uint* idx [[buffer(0)]], device const float* Y [[buffer(1)]], device const float* vw [[buffer(2)]], device const float* HH [[buffer(3)]],
                   device float* WP [[buffer(4)]], device float* W0 [[buffer(5)]], device float* Z [[buffer(6)]], constant uint& n [[buffer(7)]], uint r [[thread_position_in_grid]]) {
  if (r >= n) return;
  const uint p = idx[r];
  WP[p] = vw[r] / smax(Y[p], 1e-12f);
  W0[p] = vw[r];
  Z[p] = HH[r];
}
// 出力面を作らず sites の点で p_out (ds＞1 は 4 点の p_out → p_up) の値を出す。a=W b=ws c=hs d=P e=ds f=ns g=rn 有り h=wl
kernel void p_point_out(device const uint* sites [[buffer(0)]], device const float* NUM [[buffer(1)]], device const float* M [[buffer(2)]], device const uchar* rn [[buffer(3)]],
                        device const int* msel [[buffer(4)]], device float* res [[buffer(5)]], constant PP& d [[buffer(6)]], constant int& hl [[buffer(7)]],
                        constant uint& n [[buffer(8)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  const int W = d.a, ws = d.b, hs = d.c, P = d.d, ds = d.e, wl = d.h;
  const size_t ns = size_t(d.f);
  const int x = int(sites[i] % uint(W)), y = int(sites[i] / uint(W));
  res[i] = 0.f;
  if (x >= ws * P || y >= hs * P) return;
  const int ph = (y % P) * P + (x % P), gx = x / P, gy = y / P;
  device const float* num3 = NUM + size_t(ph) * 3 * ns;
  device const float* mn = M + size_t(msel[ph]) * ns;
  if (ds == 1) {
    if (d.g && !rn[gy]) return;
    res[i] = p_out_val(num3, mn, size_t(gy) * ws + gx, ns);
    return;
  }
  const float inv = 1.f / float(ds);
  const float u = smin(smax((float(gx) + 0.5f) * inv - 0.5f, 0.f), float(wl - 1)), v = smin(smax((float(gy) + 0.5f) * inv - 0.5f, 0.f), float(hl - 1));
  const int x0 = int(u), y0 = int(v), x1 = min(x0 + 1, wl - 1), y1 = min(y0 + 1, hl - 1);
  res[i] = p_up_val(p_out_val(num3, mn, size_t(y0) * wl + x0, ns), p_out_val(num3, mn, size_t(y0) * wl + x1, ns),
                    p_out_val(num3, mn, size_t(y1) * wl + x0, ns), p_out_val(num3, mn, size_t(y1) * wl + x1, ns), u - float(x0), v - float(y0));
}
// ---- 段 1・post の要素ごとの演算（share の入力・φ、分散の入力、post の sepE）。CPU 版（stage1.cpp）と同じ式・同じ順
struct F8 { int a, b, c, d; float e, f, g, h; };
// share の入力 3 面（Ssat のマスク、Slab のマスク、自色の非 sat の m）。a=n b=k
kernel void f_share_in(device const float* m [[buffer(0)]], device const uchar* label [[buffer(1)]], device const uchar* sat [[buffer(2)]],
                       device float* X [[buffer(3)]], constant F8& d [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.a)) return;
  const bool al = int(label[i]) == d.b, st = sat[i] != 0;
  const size_t n = size_t(d.a);
  X[i] = (al && st) ? 1.f : 0.f;
  X[n + i] = al ? 1.f : 0.f;
  X[2 * n + i] = smax(m[i], 0.f) * ((al && !st) ? 1.f : 0.f);
}
// f_share_in の目印つき版：ぼかしの中間が読む行 (bit1) のタイルと、その左右 1 タイル (横の核が読む) だけ作る (ほかは何も書かない)
kernel void f_share_in_tiles(device const float* m [[buffer(0)]], device const uchar* label [[buffer(1)]], device const uchar* sat [[buffer(2)]],
                             device float* X [[buffer(3)]], constant F8& d [[buffer(4)]], device const uchar* flag [[buffer(5)]], uint2 g [[thread_position_in_grid]]) {
  const int W = d.c, ntile = (W + 63) / 64, t = int(g.x) / 64;
  const size_t fr = size_t(g.y) * ntile, n = size_t(d.a), i = size_t(g.y) * W + g.x;
  const uchar f = flag[fr + t] | (t ? flag[fr + t - 1] : uchar(0)) | (t + 1 < ntile ? flag[fr + t + 1] : uchar(0));
  if (!(f & 2)) return;
  const bool al = int(label[i]) == d.b, st = sat[i] != 0;
  X[i] = (al && st) ? 1.f : 0.f;
  X[n + i] = al ? 1.f : 0.f;
  X[2 * n + i] = smax(m[i], 0.f) * ((al && !st) ? 1.f : 0.f);
}
// φ。X＝[Ssat, Slab, Sm] → 3 面目を P に置き換える。a=n b=has e=s_k
kernel void f_share_out(device float* X [[buffer(0)]], constant F8& d [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.a)) return;
  const size_t n = size_t(d.a);
  const float Sm = X[2 * n + i];
  const float ss = d.b ? X[i] * d.e : 0.f;
  const float tot = Sm + ss;
  X[2 * n + i] = (tot > 1e-30f) ? Sm / smax(tot, 1e-30f) : 1.f;
}
// 分散の重みの入力：T＝[a, u, v] → X＝[a, a·u, a·v, a·(u²+v²)]。a=n
kernel void f_var_prod(device const float* T [[buffer(0)]], device float* X [[buffer(1)]], constant F8& d [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.a)) return;
  const size_t n = size_t(d.a);
  const float a = T[i], u = T[n + i], v = T[2 * n + i];
  X[i] = a; X[n + i] = a * u; X[2 * n + i] = a * v; X[3 * n + i] = a * ((u * u) + (v * v));
}
// ---- 段 1 を GPU に置いたまま流す版（FrontGpu）。log/exp/pow は metal_cr.h の関数（float-float）。結果が丸めの境目に近い要素（bad）は
// リストに積み、CPU が libm で計算し直す（CPU 版とビット一致する）。リスト L：L[0]＝個数（容量を超えて数える）、L[1..]＝要素。
inline void push_bad(device atomic_uint* L, uint cap, uint v) {
  const uint p = atomic_fetch_add_explicit(L, 1u, memory_order_relaxed);
  if (p < cap) atomic_store_explicit(L + 1 + p, v, memory_order_relaxed);
}
inline void push_bad2(device atomic_uint* L, uint cap, uint v, uint w) {
  const uint p = atomic_fetch_add_explicit(L, 1u, memory_order_relaxed);
  if (p < cap) { atomic_store_explicit(L + 1 + 2 * p, v, memory_order_relaxed); atomic_store_explicit(L + 2 + 2 * p, w, memory_order_relaxed); }
}
struct SP { int n, h0, h1, h2; float s0, s1, s2, lnfl; float ratio; uint cap; };
// vq＝pow(max(m,0),4)。bad は L に積む（CPU が powf で上書き）。a=n c=cap
kernel void g_pow4(device const float* m [[buffer(0)]], device float* VQ [[buffer(1)]], device atomic_uint* L [[buffer(2)]], constant F8& d [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.a)) return;
  bool bad = false;
  VQ[i] = cr_pow4(smax(m[i], 0.f), bad);
  if (bad) push_bad(L, uint(d.c), i);
}
// own_place の入力：X＝[vq·me, me]。a=n b=k
kernel void g_own_in(device const float* VQ [[buffer(0)]], device const uchar* label [[buffer(1)]], device const uchar* sat [[buffer(2)]],
                     device float* X [[buffer(3)]], constant F8& d [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.a)) return;
  const bool me = int(label[i]) == d.b && !sat[i];
  const float f = me ? 1.f : 0.f;
  X[i] = VQ[i] * f; X[size_t(d.a) + i] = f;
}
// M = log(max(Sm / max(Nm, 1e-8), lo)) / 4。X＝[Sm, Nm]。a=n b=k c=cap e=lo f=log(lo)/4（CPU の値）。bad は (k*n+i, q) を L に積む
kernel void g_own_m(device const float* X [[buffer(0)]], device float* M [[buffer(1)]], constant F8& d [[buffer(2)]], device atomic_uint* L [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.a)) return;
  const float q = smax(X[i] / smax(X[size_t(d.a) + i], 1e-8f), d.e);
  if (q == d.e) { M[i] = d.f; return; }   // 下限に張り付いた画素（Sm＝0 など）は多いので、CPU の値を直接使う
  bool bad = false;
  M[i] = cr_logf(q, bad) / 4.0f;
  if (bad) push_bad2(L, uint(d.c), uint(d.b) * uint(d.a) + i, as_type<uint>(q));
}
// 5×5 の箱に sat が有るか（行→列）。a=W b=H
kernel void g_dil_row(device const uchar* sat [[buffer(0)]], device uchar* hd [[buffer(1)]], constant F8& d [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const int x = int(g.x), y = int(g.y);
  if (x >= d.a || y >= d.b) return;
  uchar any = 0;
  for (int dx = -2; dx <= 2; dx++) { const int xx = x + dx; if (xx >= 0 && xx < d.a && sat[size_t(y) * d.a + xx]) { any = 1; break; } }
  hd[size_t(y) * d.a + x] = any;
}
kernel void g_dil_col(device const uchar* hd [[buffer(0)]], device uchar* dil [[buffer(1)]], constant F8& d [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const int x = int(g.x), y = int(g.y);
  if (x >= d.a || y >= d.b) return;
  uchar any = 0;
  for (int dy = -2; dy <= 2; dy++) { const int yy = y + dy; if (yy >= 0 && yy < d.b && hd[size_t(yy) * d.a + x]) { any = 1; break; } }
  dil[size_t(y) * d.a + x] = any;
}
// 源 a と u・v（stage1.cpp の source）。MT＝M の 3 面（入力）→ [a, u, v]（同じ画素の読みを先に済ませるので in-place で良い）
// a は ok の画素だけ exp・pow を要る（ok でなければ 0）。exp か pow が bad の画素は MT を書き換えずに L に積む（CPU が M から a・u・v を作り直す）
kernel void g_source(device float* MT [[buffer(0)]], device const uchar* dil [[buffer(1)]], constant SP& d [[buffer(2)]], device atomic_uint* L [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.n)) return;
  const size_t n = size_t(d.n);
  const float Mk[3] = {MT[i], MT[n + i], MT[2 * n + i]};
  const float sk[3] = {d.s0, d.s1, d.s2};
  const int hk[3] = {d.h0, d.h1, d.h2};
  const bool ok = !dil[i] && Mk[0] > d.lnfl && Mk[1] > d.lnfl && Mk[2] > d.lnfl;
  float a = 0.f; bool bad = false;
  if (ok) {
    float t5 = INFINITY, t4 = 0.f;
    for (int k = 0; k < 3; k++)
      if (hk[k]) { const float r = cr_expf(Mk[k], bad) / sk[k]; t5 = smin(t5, r); t4 = smax(t4, r); }
    t5 *= d.ratio;
    const float tmv = smin(t4, t5);
    a = cr_pow3(smin(smax(tmv, 0.f), 1.f), bad);
  }
  if (bad) { push_bad(L, d.cap, i); return; }
  MT[i] = a;
  MT[n + i] = Mk[0] - Mk[1];
  MT[2 * n + i] = Mk[2] - Mk[1];
}
// var を X の 1 面目に、log(var)（a>0 の画素だけ）を 2 面目に（同じ画素の読みを先に済ませるので in-place で良い）。T の 1 面目が a
// log(var) が bad の画素は X を書き換えずに L に積む（CPU が b0..b3 から作り直す）。c=cap
kernel void g_var_out(device float* X [[buffer(0)]], device const float* T [[buffer(1)]], constant F8& d [[buffer(2)]], device atomic_uint* L [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.a)) return;
  const size_t n = size_t(d.a);
  const float b0 = X[i], b1 = X[n + i], b2 = X[2 * n + i], b3 = X[3 * n + i];
  const float den = smax(b0, 1e-12f);
  const float q1 = b1 / den, q2 = b2 / den;
  const float var = smax(((b3 / den) - (q1 * q1)) - (q2 * q2), 1e-12f);
  bool bad = false;
  const float lv = T[i] > 0.f ? cr_logf(var, bad) : 0.f;
  if (bad) { push_bad(L, uint(d.c), i); return; }
  X[i] = var;
  X[n + i] = lv;
}
// a *= min(1, v0 / var)。e=v0。var は X の 1 面目
kernel void g_scale(device float* T [[buffer(0)]], device const float* X [[buffer(1)]], constant F8& d [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(d.a)) return;
  T[i] = T[i] * smin(1.0f, d.e / X[i]);
}
// 実行ごとの自己点検：x（4 関数×a 個）に log・exp・pow4・pow3 を GPU で作り、結果（bad は 0xffffffff）を out に。CPU が libm と比べる。a=1 関数あたりの個数
kernel void g_crcheck(device const float* x [[buffer(0)]], device uint* out [[buffer(1)]], constant F8& d [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const uint S = uint(d.a);
  if (i >= 4u * S) return;
  const uint fn = i / S;
  bool bad = false; float y = 0.f;
  if (fn == 0u) y = cr_logf(x[i], bad); else if (fn == 1u) y = cr_expf(x[i], bad); else if (fn == 2u) y = cr_pow4(x[i], bad); else y = cr_pow3(x[i], bad);
  out[i] = bad ? 0xffffffffu : as_type<uint>(y);
}
// Q の np 面から idx2 の位置だけ out[p*n2 + r] に集める。a=N b=n2
kernel void g_gather(device const float* Q [[buffer(0)]], device const uint* idx [[buffer(1)]], device float* out [[buffer(2)]], constant F8& d [[buffer(3)]],
                     uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= d.b) return;
  out[size_t(g.y) * d.b + g.x] = Q[size_t(g.y) * size_t(d.a) + idx[g.x]];
}
// ---- X-Trans の 2 回目のデモザイクの 1-pass 近似（libraw_wrapper.cpp の demosaic2_xtrans_fast）。fc[36]＝6x6 の色。
struct D2 { int W, H; float maximum; };
kernel void d2_fast(device const float* in1 [[buffer(0)]], device const float* out1 [[buffer(1)]], device const uchar* changed [[buffer(2)]],
                    device const float* own [[buffer(3)]], device float* out [[buffer(4)]], constant uchar* fc [[buffer(5)]], constant D2& d [[buffer(6)]],
                    uint2 g [[thread_position_in_grid]]) {
  const int W = d.W, H = d.H, x = int(g.x), y = int(g.y);
  if (x >= W || y >= H) return;
  const size_t p = size_t(y) * W + x;
  const int y0 = max(y - 1, 0), y1 = min(y + 2, H), x0 = max(x - 1, 0), x1 = min(x + 2, W);
  bool near = false;
  for (int v = y0; v < y1 && !near; ++v)
    for (int h = x0; h < x1; ++h) near = near || changed[size_t(v) * W + h] != 0;
  if (!near) {  // ビットのままコピー
    ((device packed_uint3*)out)[p] = ((device const packed_uint3*)out1)[p];
    return;
  }
  float sum[3] = {0.f, 0.f, 0.f}, weight[3] = {0.f, 0.f, 0.f};
  for (int v = y0; v < y1; ++v)
    for (int h = x0; h < x1; ++h) {
      if (v == y && h == x) continue;
      const int c = fc[(v % 6) * 6 + h % 6];
      const float k = (v == y || h == x) ? 0.5f : 0.25f;
      const size_t q = size_t(v) * W + h;
      const float diff = changed[q] ? own[q] - in1[q * 3 + c] : 0.f;
      sum[c] += k * diff;
      weight[c] += k;
    }
  const int oc = fc[(y % 6) * 6 + x % 6];
  for (int c = 0; c < 3; ++c) {
    const float dd = c == oc ? (changed[p] ? own[p] - in1[p * 3 + c] : 0.f) : (weight[c] > 0.f ? sum[c] / weight[c] : 0.f);
    const float v = out1[p * 3 + c] + dd / d.maximum;
    out[p * 3 + c] = v > 0.f ? v : 0.f;
  }
}
// ---- post の点の計算（stage1.cpp の post・post_case_a・apply_lattice・blend_luma と同じ式・順序）。CPU が double の所は float-float（約 2^-44）、float の所は float。
// 配列は idx2 の順の [n2*3]（r*3+k）。sepE の入出力だけ面ごとの並び [k*n2+r]。
struct PC { float2 eps, w0, w1, w2, e9, e12; float lattice_conf, beta; int n2, pd; };
inline FF ffc(float a) { return FF{a, 0.f}; }
inline FF ffv(float2 a) { return FF{a.x, a.y}; }
inline FF ff_neg(FF a) { return FF{-a.h, -a.l}; }
inline FF ff_sub(FF a, FF b) { return ff_add(a, ff_neg(b)); }
inline bool ff_lt(FF a, FF b) { return a.h < b.h || (a.h == b.h && a.l < b.l); }
inline FF ff_max(FF a, FF b) { return ff_lt(a, b) ? b : a; }   // std::max
inline FF ff_min(FF a, FF b) { return ff_lt(b, a) ? b : a; }   // std::min
inline FF ff_log(FF x) { return ff_addf(ff_logf(x.h), x.l / x.h); }
inline FF ff_exp(FF x) { return fabs(x.h) <= 80.f ? ff_expff(x) : ffc(precise::exp(x.h)); }
inline FF ff_ld(device const float2* p, size_t i) { return ffv(p[i]); }
inline void ff_st(device float2* p, size_t i, FF v) { p[i] = float2(v.h, v.l); }
inline float rk_of(float num, float den) { return den > 1e-8f ? num / smax(den, 1e-8f) : 0.f; }
inline float conf_of(float den, float dk, float lc) { return smin(smax(den / smax(dk, 1e-8f) / lc, 0.f), 1.f); }

kernel void q_model(device const float* V6 [[buffer(0)]], device const uchar* label [[buffer(1)]], device const uchar* sat [[buffer(2)]],
                    device const float* pi [[buffer(3)]], device const float* l [[buffer(4)]], device const float* syn [[buffer(5)]],
                    device const float* den [[buffer(6)]], device const float* num [[buffer(7)]], device float2* ov [[buffer(8)]],
                    device float* prv [[buffer(9)]], constant PC& C [[buffer(10)]], uint r [[thread_position_in_grid]]) {
  const uint n2 = uint(C.n2);
  if (r >= n2) return;
  const int c = label[r] < 3 ? label[r] : -1;
  const bool st = sat[r];
  float pr[3], db[3]; FF ln[3];
  for (int k = 0; k < 3; k++) {
    pr[k] = (k == c) ? (st ? 0.f : 1.f) : pi[r * 3 + k];
    ln[k] = ff_log(ff_max(ffc(V6[r * 3 + k]), ffv(C.eps)));
    const float d = den[r * 3 + k];
    db[k] = d > 1e-8f ? num[k * n2 + r] / smax(d, 1e-8f) : 0.f;
  }
  FF prod = ffc(1.f);
  for (int k = 0; k < 3; k++) prod = ff_mul(prod, ff_two_sum(1.f, -pr[k]));
  const FF psi = ff_sub(ffc(1.f), prod);
  FF aa[3];
  for (int k = 0; k < 3; k++) {
    aa[k] = ff_addf(ln[k], -l[r * 3 + k]);
    if (C.pd) aa[k] = ff_addf(aa[k], -syn[r * 3 + k]);
  }
  const FF ln_ = ff_add(ff_add(ff_mulf(aa[0], pr[0]), ff_mulf(aa[1], pr[1])), ff_mulf(aa[2], pr[2]));
  const FF ld_ = ff_addf(ff_two_sum(pr[0], pr[1]), pr[2]);
  const FF lam = ff_div(ln_, ff_max(ld_, ffv(C.e12)));
  for (int k = 0; k < 3; k++) {
    const FF t = ff_add(ff_mul(psi, ff_addf(ff_addf(lam, l[r * 3 + k]), db[k])), ff_mul(ff_sub(ffc(1.f), psi), ln[k]));
    const FF e = ff_add(ff_mulf(ln[k], pr[k]), ff_mul(ff_two_sum(1.f, -pr[k]), t));
    ff_st(ov, r * 3 + k, ff_exp(e));
    prv[r * 3 + k] = pr[k];
  }
}
// 自色 sat のサイトの ln max(m,x)−ln x（x は float-float または float）
inline FF shortfall(float m, FF x, FF eps) {
  return ff_max(ff_sub(ff_log(ff_max(ff_max(ffc(m), x), eps)), ff_log(ff_max(x, eps))), ffc(0.f));
}
#define OWNSAT(r, k) (label[r] == (k) && sat[r])
kernel void q_short(device const float2* x [[buffer(0)]], device const float* m [[buffer(1)]], device const uchar* label [[buffer(2)]],
                    device const uchar* sat [[buffer(3)]], device float2* out [[buffer(4)]], constant PC& C [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(C.n2) * 3) return;
  const uint r = i / 3;
  ff_st(out, i, OWNSAT(r, int(i % 3)) ? shortfall(m[r], ff_ld(x, i), ffv(C.eps)) : ffc(0.f));
}
kernel void q_short_f(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]], device const uchar* label [[buffer(2)]],
                      device const uchar* sat [[buffer(3)]], device float2* out [[buffer(4)]], constant PC& C [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(C.n2) * 3) return;
  const uint r = i / 3;
  ff_st(out, i, OWNSAT(r, int(i % 3)) ? shortfall(m[r], ffc(x[i]), ffv(C.eps)) : ffc(0.f));
}
// sepE の入力（面ごとの並び）：自色 sat のサイトの float(値)
kernel void q_rs(device const float2* x [[buffer(0)]], device const uchar* label [[buffer(1)]], device const uchar* sat [[buffer(2)]],
                 device float* rs [[buffer(3)]], constant PC& C [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  const uint n2 = uint(C.n2);
  if (i >= n2 * 3) return;
  const uint r = i / 3, k = i % 3;
  rs[k * n2 + r] = OWNSAT(r, int(k)) ? x[i].x : 0.f;
}
// lattice の sepE の入力
kernel void q_lat_in(device const float2* ov [[buffer(0)]], device const float* m [[buffer(1)]], device const uchar* label [[buffer(2)]],
                     device const uchar* sat [[buffer(3)]], device float* rs [[buffer(4)]], constant PC& C [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  const uint n2 = uint(C.n2);
  if (i >= n2 * 3) return;
  const uint r = i / 3, k = i % 3;
  float v = 0.f;
  if (OWNSAT(r, int(k))) v = shortfall(m[r], ff_ld(ov, i), ffv(C.eps)).h;
  rs[k * n2 + r] = v;
}
// 明るさ合わせ前の P0（lattice＋下限）。ov は書き換えない
kernel void q_p0(device const float2* ov [[buffer(0)]], device const float* prv [[buffer(1)]], device const float* num [[buffer(2)]],
                 device const float* den [[buffer(3)]], device const float* dk [[buffer(4)]], device const float* m [[buffer(5)]],
                 device const uchar* label [[buffer(6)]], device const uchar* sat [[buffer(7)]], device const float* V6 [[buffer(8)]],
                 device float* P0 [[buffer(9)]], constant PC& C [[buffer(10)]], uint i [[thread_position_in_grid]]) {
  const uint n2 = uint(C.n2);
  if (i >= n2 * 3) return;
  const uint r = i / 3, k = i % 3;
  FF o = ff_ld(ov, i);
  if (prv[i] < 1.f) {
    const float c = conf_of(den[i], dk[i], C.lattice_conf);
    const float R = den[i] > 1e-8f ? num[k * n2 + r] / den[i] : 0.f;
    o = ff_mul(o, ff_exp(ff_mulf(ff_two_sum(1.f, -prv[i]), c * R)));
  }
  if (OWNSAT(r, int(k))) o = ff_max(o, ffc(m[r]));
  if (prv[i] >= 1.f) o = ffc(V6[i]);
  P0[i] = o.h;
}
kernel void q_init(device float2* ov [[buffer(0)]], device const float* prv [[buffer(1)]], device const float* V6 [[buffer(2)]],
                   device float2* qv [[buffer(3)]], device float* P [[buffer(4)]], constant PC& C [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(C.n2) * 3) return;
  if (prv[i] >= 1.f) ff_st(ov, i, ffc(V6[i]));
  ff_st(qv, i, ff_two_sum(1.f, -smin(smax(prv[i], 0.f), 1.f)));
  P[i] = ov[i].x;
}
// x を P として L1（own_floor なし）→ v
kernel void q_l1(device const float2* x [[buffer(0)]], device const float2* qv [[buffer(1)]], device const float* V6 [[buffer(2)]],
                 device float* v [[buffer(3)]], constant PC& C [[buffer(4)]], uint r [[thread_position_in_grid]]) {
  if (r >= uint(C.n2)) return;
  float b[3], pf[3];
  for (int k = 0; k < 3; k++) { b[k] = V6[r * 3 + k]; pf[k] = x[r * 3 + k].x; }
  if (b[0] == pf[0] && b[1] == pf[1] && b[2] == pf[2]) { for (int k = 0; k < 3; k++) v[r * 3 + k] = b[k]; return; }
  const FF W[3] = {ffv(C.w0), ffv(C.w1), ffv(C.w2)};
  const FF Yb = ff_add(ff_add(ff_mulf(W[0], b[0]), ff_mulf(W[1], b[1])), ff_mulf(W[2], b[2]));
  const FF Yp = ff_add(ff_add(ff_mulf(W[0], pf[0]), ff_mulf(W[1], pf[1])), ff_mulf(W[2], pf[2]));
  FF q[3];
  for (int k = 0; k < 3; k++) q[k] = ff_ld(qv, r * 3 + k);
  const FF D = ff_max(ff_add(ff_add(ff_mul(ff_mulf(q[0], pf[0]), W[0]), ff_mul(ff_mulf(q[1], pf[1]), W[1])), ff_mul(ff_mulf(q[2], pf[2]), W[2])), ffv(C.e9));
  const FF u = ff_max(ff_div(ff_sub(Yb, Yp), D), ffc(-1.f));
  for (int k = 0; k < 3; k++) v[r * 3 + k] = ff_mulf(ff_addf(ff_mul(q[k], u), 1.f), pf[k]).h;
}
// R_k = c·(num/den)（float、面ごとの num から [n2*3] へ）
kernel void q_R(device const float* num [[buffer(0)]], device const float* den [[buffer(1)]], device const float* dk [[buffer(2)]],
                device float* R [[buffer(3)]], constant PC& C [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  const uint n2 = uint(C.n2);
  if (i >= n2 * 3) return;
  const uint r = i / 3, k = i % 3;
  const float d = den[i];
  R[i] = conf_of(d, dk[i], C.lattice_conf) * (d > 1e-8f ? num[k * n2 + r] / d : 0.f);
}
kernel void q_pre(device const float2* ov [[buffer(0)]], device const float* prv [[buffer(1)]], device const float* V6 [[buffer(2)]],
                  device const float* R [[buffer(3)]], device float2* pre [[buffer(4)]], constant PC& C [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(C.n2) * 3) return;
  ff_st(pre, i, prv[i] >= 1.f ? ffc(V6[i]) : ff_mul(ff_ld(ov, i), ff_exp(ff_mulf(ff_two_sum(1.f, -prv[i]), R[i]))));
}
kernel void q_L(device const float2* r0 [[buffer(0)]], device const float2* r1 [[buffer(1)]], device const float2* rM [[buffer(2)]],
                device float2* L [[buffer(3)]], constant PC& C [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(C.n2) * 3) return;
  const FF a = ff_ld(r0, i), b = ff_ld(r1, i), M = ff_ld(rM, i);
  FF out = ffc(0.f);
  if (ff_lt(ffc(0.f), a)) out = ff_min(ff_lt(b, a) ? ff_div(ff_mul(a, a), ff_max(ff_sub(a, b), ffv(C.e12))) : M, M);
  ff_st(L, i, out);
}
// 持ち上げ・下限（自色 sat の max(V,m)）・明るさ合わせ（P0 と β）・案 H の下限
kernel void q_final(device const float* v [[buffer(0)]], device const float* R [[buffer(1)]], device const float* prv [[buffer(2)]],
                    device const float* m [[buffer(3)]], device const uchar* label [[buffer(4)]], device const uchar* sat [[buffer(5)]],
                    device const float* P0 [[buffer(6)]], device const float* V6 [[buffer(7)]], device const float* pi [[buffer(8)]],
                    device const uchar* Fv [[buffer(9)]], device float* V1 [[buffer(10)]], constant PC& C [[buffer(11)]],
                    constant int& blend [[buffer(12)]], uint i [[thread_position_in_grid]]) {
  if (i >= uint(C.n2) * 3) return;
  const uint r = i / 3, k = i % 3;
  const bool own = OWNSAT(r, int(k));
  FF o2 = ff_mulf(ff_exp(ff_mulf(prv[i] < 1.f ? ff_two_sum(1.f, -prv[i]) : ffc(0.f), R[i])), v[i]);
  if (own) o2 = ff_max(o2, ffc(m[r]));
  if (prv[i] >= 1.f) o2 = ffc(v[i]);
  float o = o2.h;
  if (blend) {
    const float onem = 1.f - C.beta;
    float bl = C.beta;
    if (C.pd) {
      const float c = smin(smax(((pi[r * 3] + pi[r * 3 + 1]) + pi[r * 3 + 2]) - 1.f, 0.f), 1.f);
      bl = 1.f - onem * c;
    }
    const float a = P0[i], d = o - a, t = bl * d;
    o = a + t;
  }
  if (C.pd) {
    if (Fv[i]) o = smax(o, V6[i]);
    if (own) o = smax(o, m[r]);
  }
  V1[i] = o;
}
#undef OWNSAT
)MSL";

struct PC { float eps[2], w0[2], w1[2], w2[2], e9[2], e12[2]; float lattice_conf, beta; int n2, pd; };
struct P8 { int a, b, c, d, e, f, g, h; };
struct PP { int a, b, c, d, e, f, g, h; };
struct F8 { int a, b, c, d; float e, f, g, h; };
struct SP { int n, h0, h1, h2; float s0, s1, s2, lnfl; float ratio; uint32_t cap; };

enum { K_PREMUL, K_BLUR_ROW, K_BLUR_COL, K_AREA_INT, K_AREA_GEN, K_LIN_UP, K_COMBINE, K_SS_ROW, K_SS_COL,
       K_P_ZERO, K_P_SCATTER, K_P_SCATTER1, K_P_B2F, K_P_MUL, K_P_HH, K_P_SQ, K_P_WDIV, K_P_GATHER, K_P_MEAN, K_P_OUT, K_P_SITES, K_P_GATHER_DS, K_P_UP,
       K_Q0_AT, K_F_SHARE_IN_TILES, K_P_ZERO_TILES, K_P_HH_PT, K_P_W_PT, K_P_POINT_OUT, K_F_SHARE_IN, K_F_SHARE_OUT, K_F_VAR_PROD,
       K_G_POW4, K_G_OWN_IN, K_G_OWN_M, K_G_DIL_ROW, K_G_DIL_COL, K_G_SOURCE, K_G_VAR_OUT, K_G_SCALE, K_G_CRCHECK, K_G_GATHER, K_D2_FAST,
       K_Q_MODEL, K_Q_SHORT, K_Q_SHORT_F, K_Q_RS, K_Q_LAT_IN, K_Q_P0, K_Q_INIT, K_Q_L1, K_Q_R, K_Q_PRE, K_Q_L, K_Q_FINAL, K_COUNT };
const char* const kNames[K_COUNT] = {"premul", "blur_row", "blur_col", "area_int", "area_gen", "lin_up", "combine", "ss_row", "ss_col",
       "p_zero", "p_scatter", "p_scatter1", "p_b2f", "p_mul", "p_hh", "p_sq", "p_wdiv", "p_gather", "p_mean", "p_out", "p_sites", "p_gather_ds", "p_up",
       "q0_at", "f_share_in_tiles", "p_zero_tiles", "p_hh_pt", "p_w_pt", "p_point_out", "f_share_in", "f_share_out", "f_var_prod",
       "g_pow4", "g_own_in", "g_own_m", "g_dil_row", "g_dil_col", "g_source", "g_var_out", "g_scale", "g_crcheck", "g_gather", "d2_fast",
       "q_model", "q_short", "q_short_f", "q_rs", "q_lat_in", "q_p0", "q_init", "q_l1", "q_R", "q_pre", "q_L", "q_final"};

struct Ctx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLComputePipelineState> pso[K_COUNT] = {};
  std::string err;  // 空でなければ初期化に失敗している
};

// NSError の説明の 1 行目（ログを 1 行に収める）
std::string first_line(NSError* e) {
  std::string m = e ? e.localizedDescription.UTF8String : "?";
  return m.substr(0, m.find('\n'));
}

Ctx make_ctx() {
  Ctx c;
  @autoreleasepool {
    c.dev = MTLCreateSystemDefaultDevice();
    if (!c.dev) { c.err = "no Metal device"; return c; }
    c.q = [c.dev newCommandQueue];
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.fastMathEnabled = NO;
    NSError* e = nil;
    // float-float の log/exp/pow（metal_cr.h）を先頭に置く
    const std::string src = std::string(kCrSource) + kSource;
    id<MTLLibrary> lib = [c.dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
    if (!lib) { c.err = std::string("shader compile failed: ") + first_line(e); return c; }
    for (int k = 0; k < K_COUNT; k++) {
      id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:kNames[k]]];
      c.pso[k] = f ? [c.dev newComputePipelineStateWithFunction:f error:&e] : nil;
      if (!c.pso[k]) { c.err = std::string("pipeline failed: ") + kNames[k]; return c; }
    }
  }
  return c;
}

Ctx& ctx() {
  static Ctx c = make_ctx();  // 1 回だけ（失敗も覚える）
  return c;
}

// CSR：分解表を出力ごとの範囲に並べ直す
void csr(const std::vector<Dec>& t, int nd, std::vector<int>& off, std::vector<int>& si, std::vector<float>& al) {
  off.assign(nd + 1, 0);
  for (auto& e : t) off[e.di + 1]++;
  for (int i = 0; i < nd; i++) off[i + 1] += off[i];
  for (auto& e : t) { si.push_back(e.si); al.push_back(e.alpha); }
}

// psync の面のバッファ（1 回の V10L の処理の間は使い回し、MetalScope を抜けるとき metal_release_buffers() で手放す）
std::mutex g_mu;
id<MTLBuffer> g_pool[32];               // psync_sync_metal

// 大きな面のコピー（並列）
void pcopy(void* dst, const void* src, size_t bytes) {
  const size_t chunk = size_t(1) << 22;
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < int64_t((bytes + chunk - 1) / chunk); i++) {
    const size_t o = size_t(i) * chunk;
    std::memcpy(static_cast<char*>(dst) + o, static_cast<const char*>(src) + o, std::min(chunk, bytes - o));
  }
}

// ops.cpp の sep_sym_t と同じ判定。f[y*ntile+t]：bit0＝出力する行（64 列のタイルの中に cell がある行）、bit1＝その行の中間が要る（出力行の ±ry と、反射で写る行）
// flag_finish は bit0 が入った f に bit1 を足す
void flag_finish(uint8_t* f, int H, int W, int mode, int ny) {
  const int ntile = (W + 63) / 64, ry = ny / 2;
  const bool tiny = mode && H < 2 * ry + 2;
#pragma omp parallel
  {
    std::vector<int> diff(H + 2);
#pragma omp for schedule(dynamic, 1)
    for (int t = 0; t < ntile; t++) {
      bool any = false;
      for (int y = 0; y < H; y++) any |= (f[size_t(y) * ntile + t] & 1) != 0;
      if (!any) continue;
      std::fill(diff.begin(), diff.end(), 0);
      auto mark = [&](int lo, int hi) { lo = std::max(lo, 0); hi = std::min(hi, H - 1); if (lo <= hi) { diff[lo]++; diff[hi + 1]--; } };
      if (!tiny)
        for (int y = 0; y < H; y++) {
          if (!(f[size_t(y) * ntile + t] & 1)) continue;
          mark(y - ry, y + ry);
          if (mode) {
            if (y - ry < 0) { if (mode == 2) mark(1, ry - y); else mark(0, ry - y - 1); }
            if (y + ry >= H) { if (mode == 2) mark(2 * H - 2 - y - ry, H - 2); else mark(2 * H - 1 - y - ry, H - 1); }
          }
        }
      int c = 0;
      for (int y = 0; y < H; y++) { c += diff[y]; if (tiny || c > 0) f[size_t(y) * ntile + t] |= 2; }
    }
  }
}
// 面の非 0 の画素があるタイルの行に bit0 を足す
void flag_dense(const uint8_t* cell, int H, int W, uint8_t* f) {
  const int ntile = (W + 63) / 64;
#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; y++) {
    const uint8_t* q = cell + size_t(y) * W;
    for (int t = 0; t < ntile; t++) {
      uint8_t a = 0;
      for (int x = t * 64; x < std::min(W, t * 64 + 64); x++) a |= q[x];
      if (a) f[size_t(y) * ntile + t] |= 1;
    }
  }
}
// 画素の一覧のタイルの行に bit0 を足す
template <class I>
void flag_points(const I* pos, size_t n, int W, uint8_t* f) {
  const size_t ntile = (size_t(W) + 63) / 64;
  for (size_t i = 0; i < n; i++) f[size_t(pos[i]) / W * ntile + size_t(pos[i]) % W / 64] |= 1;
}
// X の 2 面目以降を目印 bit0 のタイルだけ 0 に戻せるか：値を置く位置が全部 bit0 の中で、bit0 が半分以下 (LOCAL=1 は広くても)
bool zero_tiles_ok(const uint8_t* f, int H, int W, const SparseSites* in, int n) {
  if (local_mode() == 0) return false;
  const size_t ntile = (size_t(W) + 63) / 64;
  if (local_mode() < 0) {
    size_t c = 0;
    for (size_t i = 0; i < ntile * H; i++) c += f[i] & 1;
    if (c * 2 > ntile * H) return false;
  }
  for (int k = 0; k < n; k++)
    for (const int64_t p : in[k].pos)
      if (!(f[size_t(p) / W * ntile + size_t(p) % W / 64] & 1)) return false;
  return true;
}
void tile_flags(const uint8_t* cell, int H, int W, int mode, int ny, uint8_t* f) {
  std::memset(f, 0, size_t((W + 63) / 64) * H);
  flag_dense(cell, H, W, f);
  flag_finish(f, H, W, mode, ny);
}

}  // namespace

namespace {
void run_n(id<MTLComputeCommandEncoder> e, size_t n);
// ピラミッドの係数表と面の配置（H,W と np で決まる。同じ大きさで何度も回すときは 1 回だけ作る）
struct PyrLv { bool is_int = false; P8 pa{}; id<MTLBuffer> xoff, xsi, xal, yoff, ysi, yal, lx, ly; P8 pl{}; };
struct PyrTab {
  std::vector<int> hs, ws;
  std::vector<size_t> soff;   // S（各レベルのぼかし結果）の 1 面ぶんの先頭（要素数）。np 面なら np 倍
  std::vector<PyrLv> tb;
};

PyrTab make_pyr_tab(Ctx& g, int H, int W) {
  PyrTab t;
  t.hs.resize(N_LEVELS); t.ws.resize(N_LEVELS); t.soff.resize(N_LEVELS + 1); t.tb.resize(N_LEVELS);
  {
    int h = H, w = W; size_t tot = 0;
    for (int l = 0; l < N_LEVELS; l++) { t.hs[l] = h; t.ws[l] = w; t.soff[l] = tot; tot += size_t(h) * w; h = (h + 1) / 2; w = (w + 1) / 2; }
    t.soff[N_LEVELS] = tot;
  }
  // 係数表（ops.cpp と同じ関数）。l は縮小 l→l+1 と拡大 l+1→l の両方に使う
  auto mkbuf = [&](const void* d, size_t n) { return [g.dev newBufferWithBytes:d length:std::max<size_t>(n, 4) options:MTLResourceStorageModeShared]; };
  for (int l = 0; l + 1 < N_LEVELS; l++) {
    PyrLv& v = t.tb[l];
    const int h = t.hs[l], w = t.ws[l], dh = t.hs[l + 1], dw = t.ws[l + 1];
    const double sx = double(w) / dw, sy = double(h) / dh;
    const int isx = int(sx), isy = int(sy);
    v.is_int = std::abs(sx - isx) < 2.220446049250313e-16 && std::abs(sy - isy) < 2.220446049250313e-16;
    if (v.is_int) v.pa = {w, h, dw, dh, isx, isy, 0, 0};
    else {
      v.pa = {w, h, dw, dh, (dw - 1) & ~3, 0, 0, 0};
      std::vector<int> xo, xs, yo, ys; std::vector<float> xa, ya;
      csr(area_tab(w, dw, sx), dw, xo, xs, xa); csr(area_tab(h, dh, sy), dh, yo, ys, ya);
      v.xoff = mkbuf(xo.data(), xo.size() * 4); v.xsi = mkbuf(xs.data(), xs.size() * 4); v.xal = mkbuf(xa.data(), xa.size() * 4);
      v.yoff = mkbuf(yo.data(), yo.size() * 4); v.ysi = mkbuf(ys.data(), ys.size() * 4); v.yal = mkbuf(ya.data(), ya.size() * 4);
    }
    const int sh2 = dh, sw2 = dw;  // 拡大元（l+1）
    int xmax = 0; auto xt = linear_tab(sw2, w, &xmax); auto yt = linear_tab(sh2, h, nullptr);
    v.lx = mkbuf(xt.data(), xt.size() * sizeof(Lin)); v.ly = mkbuf(yt.data(), yt.size() * sizeof(Lin));
    const bool special = w == 2 * sw2 && h == 2 * sh2 && sw2 >= 2;
    v.pl = {sw2, sh2, w, h, xmax, (xmax / 4) * 4, special ? 1 : 0, std::min(w, 8 * ((sw2 - 2) / 4) + 1)};
  }
  return t;
}

// 画素の一覧の位置だけを読むぼかし（境界 mode、核長 ny）の、タイルの行の目印。失敗したら nil
template <class I>
id<MTLBuffer> point_flags(Ctx& g, const I* pos, size_t n, int H, int W, int mode, int ny) {
  const size_t bytes = size_t((W + 63) / 64) * H;
  id<MTLBuffer> b = [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
  if (!b) return nil;
  uint8_t* f = static_cast<uint8_t*>(b.contents);
  std::memset(f, 0, bytes);
  flag_points(pos, n, W, f);
  flag_finish(f, H, W, mode, ny);
  return b;
}

// 分離型ぼかし（sep_sym と同じ核）。src→tmp→dst、planes 面（面の間隔 stride）。flags 非 nil なら目印の無いタイルは書かない
void enc_blur(id<MTLComputeCommandEncoder> e, Ctx& g, id<MTLBuffer> src, id<MTLBuffer> tmp, id<MTLBuffer> dst, int w, int h, int mode,
              const std::vector<float>& bx, const std::vector<float>& by, int planes, size_t stride, id<MTLBuffer> dummy,
              id<MTLBuffer> flags = nil, size_t dst_off = 0) {
  const int uf = flags ? 1 : 0, nt = flags ? (w + 63) / 64 : 0;
  if (flags) dummy = flags;
  P8 a{w, h, mode, int(bx.size()), uf, nt, int(stride), 0}, b{w, h, mode, int(by.size()), uf, nt, int(stride), 0};
  [e setComputePipelineState:g.pso[K_SS_ROW]]; [e setBuffer:src offset:0 atIndex:0]; [e setBuffer:tmp offset:0 atIndex:1];
  [e setBytes:&a length:sizeof a atIndex:2]; [e setBytes:bx.data() length:bx.size() * 4 atIndex:3]; [e setBuffer:dummy offset:0 atIndex:4];
  [e dispatchThreads:MTLSizeMake((w + 3) / 4, h, planes) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  [e setComputePipelineState:g.pso[K_SS_COL]]; [e setBuffer:tmp offset:0 atIndex:0]; [e setBuffer:dst offset:dst_off atIndex:1];
  [e setBytes:&b length:sizeof b atIndex:2]; [e setBytes:by.data() length:by.size() * 4 atIndex:3]; [e setBuffer:dummy offset:0 atIndex:4];
  [e dispatchThreads:MTLSizeMake((w + 3) / 4, h, planes) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}
// 疎な入力（idx の画素のほかは 0）のピラミッドで、段 l のぼかしが 0 でない値を持ちうるタイルの行の目印（段 0..kSparseLv-1）。
// 段 l の入力は段 l−1 のぼかし結果の面積平均なので、前の段の目印を縮めて核の半径だけ広げる（大きめに取る。外のぼかし結果は +0）
constexpr int kSparseLv = 3;
std::vector<id<MTLBuffer>> pyr_flags(Ctx& g, const PyrTab& t, const std::vector<int64_t>& idx) {
  constexpr int R = 8;   // 17 タップ
  std::vector<id<MTLBuffer>> out;
  const uint8_t* prev = nullptr;
  for (int l = 0; l < kSparseLv; l++) {
    const int h = t.hs[l], w = t.ws[l], nt = (w + 63) / 64;
    if (h < 2 * R + 2 || w < 2 * R + 2) break;
    const size_t bytes = size_t(nt) * h;
    id<MTLBuffer> b = [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (!b) break;
    uint8_t* f = static_cast<uint8_t*>(b.contents);
    std::memset(f, 0, bytes);
    auto mark = [&](int y0, int y1, int x0, int x1) {   // 画素の範囲（両端を含む）に bit0
      y0 = std::max(y0, 0); y1 = std::min(y1, h - 1); x0 = std::max(x0, 0); x1 = std::min(x1, w - 1);
      for (int y = y0; y <= y1; y++)
        for (int k = x0 / 64; k <= x1 / 64; k++) f[size_t(y) * nt + k] |= 1;
    };
    if (l == 0)   // まず点の行だけに列の範囲を立て、行の広がり (±R) は後でまとめて
      for (const int64_t p : idx) { const int y = int(p / w), x = int(p % w); mark(y, y, x - R, x + R); }
    else {
      const int ph = t.hs[l - 1], pw = t.ws[l - 1], pnt = (pw + 63) / 64;
      const double sy = double(ph) / h, sx = double(pw) / w;
      for (int y = 0; y < ph; y++)
        for (int k = 0; k < pnt; k++)
          if (prev[size_t(y) * pnt + k] & 1)
            mark(int(y / sy) - 1, int((y + 1) / sy) + 1, int(k * 64 / sx) - 1 - R, int((k * 64 + 63 + 1) / sx) + 1 + R);
    }
    for (int k = 0; k < nt; k++) {   // bit0 を ±R 行に広げる（後ろ向きと前向きの 2 回）
      int last = -R - 1;
      for (int y = 0; y < h; y++) { uint8_t& v = f[size_t(y) * nt + k]; if (v & 1) last = y; if (y - last <= R) v |= 2; }
      last = h + R + 1;
      for (int y = h - 1; y >= 0; y--) { uint8_t& v = f[size_t(y) * nt + k]; if (v & 1) last = y; if (last - y <= R) v |= 2; }
      for (int y = 0; y < h; y++) { uint8_t& v = f[size_t(y) * nt + k]; v = uint8_t(v >> 1); }
    }
    prev = f;
    out.push_back(b);
  }
  for (size_t l = 0; l < out.size(); l++) flag_finish(static_cast<uint8_t*>(out[l].contents), t.hs[l], t.ws[l], 1, 2 * R + 1);
  return out;
}

// ピラミッドを e に積む。A＝入力 np 面（壊れる）、B・T＝np 面ぶんの作業面、S＝t.soff[N_LEVELS] 要素。戻り＝Q の np 面が入っているバッファ（A か B）
// flags（pyr_flags）非 nil なら、入力が疎。その段のぼかしは目印のタイルだけで、ほかは +0（全面をぼかした値と同じ）
// premul=false：A の 2 面目以降は呼び出し側が 1 面目を掛けてある。at0 非 null：Q の段 0 は全面を作らず at0 の点だけを out[面*n2+r] に書く (戻り値は nil)
struct PyrAt { id<MTLBuffer> idx, out; int n2; };
id<MTLBuffer> enc_pyramid(id<MTLComputeCommandEncoder> e, Ctx& g, const PyrTab& t, int H, int W, int np, id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> T, id<MTLBuffer> S,
                          const std::vector<id<MTLBuffer>>* flags = nullptr, bool premul = true, const PyrAt* at0 = nullptr) {
  auto disp = [&](int x, int y, int z) { [e dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)]; };
  static const std::vector<float> ker = gaussian_kernel_f32(17, 2.0);
  if (premul) { P8 d{W, H, np, 0, 0, 0, 0, 0}; [e setComputePipelineState:g.pso[K_PREMUL]]; [e setBuffer:A offset:0 atIndex:0]; [e setBytes:&d length:sizeof d atIndex:1]; disp(W, H, 1); }
  id<MTLBuffer> cur = A, oth = B;
  for (int l = 0; l < N_LEVELS; l++) {
    const int h = t.hs[l], w = t.ws[l]; const size_t so = t.soff[l] * size_t(np) * 4;
    P8 d{w, h, np, 0, 0, 0, 0, 0};
    if (flags && size_t(l) < flags->size()) {
      const uint32_t nz = uint32_t(size_t(w) * h * np);
      [e setComputePipelineState:g.pso[K_P_ZERO]]; [e setBuffer:S offset:so atIndex:0]; [e setBytes:&nz length:4 atIndex:1]; run_n(e, nz);
      enc_blur(e, g, cur, T, S, w, h, 1, ker, ker, np, size_t(w) * h, nil, (*flags)[l], so);
    } else {
      [e setComputePipelineState:g.pso[K_BLUR_ROW]]; [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:T offset:0 atIndex:1];
      [e setBytes:&d length:sizeof d atIndex:2]; [e setBytes:ker.data() length:17 * 4 atIndex:3]; disp(w, h, np);
      [e setComputePipelineState:g.pso[K_BLUR_COL]]; [e setBuffer:T offset:0 atIndex:0]; [e setBuffer:S offset:so atIndex:1];
      [e setBytes:&d length:sizeof d atIndex:2]; [e setBytes:ker.data() length:17 * 4 atIndex:3]; disp(w, h, np);
    }
    if (l + 1 < N_LEVELS) {
      const PyrLv& v = t.tb[l];
      if (v.is_int) {
        [e setComputePipelineState:g.pso[K_AREA_INT]]; [e setBuffer:S offset:so atIndex:0]; [e setBuffer:oth offset:0 atIndex:1];
        [e setBytes:&v.pa length:sizeof(P8) atIndex:2];
      } else {
        [e setComputePipelineState:g.pso[K_AREA_GEN]]; [e setBuffer:S offset:so atIndex:0]; [e setBuffer:oth offset:0 atIndex:1];
        [e setBytes:&v.pa length:sizeof(P8) atIndex:2];
        [e setBuffer:v.xoff offset:0 atIndex:3]; [e setBuffer:v.xsi offset:0 atIndex:4]; [e setBuffer:v.xal offset:0 atIndex:5];
        [e setBuffer:v.yoff offset:0 atIndex:6]; [e setBuffer:v.ysi offset:0 atIndex:7]; [e setBuffer:v.yal offset:0 atIndex:8];
      }
      disp(v.pa.c, v.pa.d, np);
      std::swap(cur, oth);
    }
  }
  id<MTLBuffer> Qc = cur, Qo = (cur == A) ? B : A;
  for (int l = N_LEVELS - 1; l >= 0; l--) {
    const int h = t.hs[l], w = t.ws[l]; const size_t so = t.soff[l] * size_t(np) * 4;
    if (l == 0 && at0) {
      const PyrLv& v = t.tb[0];
      const int c[2] = {at0->n2, np};
      [e setComputePipelineState:g.pso[K_Q0_AT]]; [e setBuffer:Qc offset:0 atIndex:0]; [e setBuffer:S offset:so atIndex:1]; [e setBuffer:at0->idx offset:0 atIndex:2];
      [e setBuffer:at0->out offset:0 atIndex:3]; [e setBytes:&v.pl length:sizeof(P8) atIndex:4]; [e setBuffer:v.lx offset:0 atIndex:5]; [e setBuffer:v.ly offset:0 atIndex:6];
      [e setBytes:c length:sizeof c atIndex:7]; run_n(e, at0->n2);
      return nil;
    }
    if (l != N_LEVELS - 1) {
      const PyrLv& v = t.tb[l];
      [e setComputePipelineState:g.pso[K_LIN_UP]]; [e setBuffer:Qc offset:0 atIndex:0]; [e setBuffer:T offset:0 atIndex:1];
      [e setBytes:&v.pl length:sizeof(P8) atIndex:2]; [e setBuffer:v.lx offset:0 atIndex:3]; [e setBuffer:v.ly offset:0 atIndex:4];
      disp(w, h, np);
    }
    P8 d{w, h, np, l == N_LEVELS - 1 ? 1 : 0, 0, 0, 0, 0};
    id<MTLBuffer> dst = (l == N_LEVELS - 1) ? Qc : Qo;
    [e setComputePipelineState:g.pso[K_COMBINE]]; [e setBuffer:S offset:so atIndex:0]; [e setBuffer:T offset:0 atIndex:1];
    [e setBuffer:dst offset:0 atIndex:2]; [e setBytes:&d length:sizeof d atIndex:3]; disp(w, h, 1);
    if (l != N_LEVELS - 1) std::swap(Qc, Qo);
  }
  return Qc;
}
}  // namespace

bool pyramid_metal(const std::vector<const float*>& in, int H, int W, const std::vector<int64_t>& idx,
                   std::vector<std::vector<double>>& q, std::string& why) {
  Ctx& g = ctx();
  if (!g.err.empty()) { why = g.err; return false; }
  const int np = int(in.size());
  @autoreleasepool {
    const PyrTab tab = make_pyr_tab(g, H, W);
    const size_t n0 = size_t(H) * W;
    const size_t plane_bytes = size_t(np) * n0 * 4;
    id<MTLBuffer> A = [g.dev newBufferWithLength:plane_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> B = [g.dev newBufferWithLength:plane_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> T = [g.dev newBufferWithLength:plane_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> S = [g.dev newBufferWithLength:tab.soff[N_LEVELS] * size_t(np) * 4 options:MTLResourceStorageModeShared];
    if (!A || !B || !T || !S) { why = "Metal buffer allocation failed"; return false; }
    for (int i = 0; i < np; i++) std::memcpy(static_cast<float*>(A.contents) + size_t(i) * n0, in[i], n0 * 4);
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    id<MTLBuffer> Qc = enc_pyramid(e, g, tab, H, W, np, A, B, T, S);
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
      why = std::string("Metal command failed: ") + first_line(cb.error);
      return false;
    }
    const float* Q = static_cast<const float*>(Qc.contents);
    q.assign(np, std::vector<double>(idx.size()));
    for (int i = 0; i < np; i++) {
      const float* P = Q + size_t(i) * n0;
      double* o = q[i].data();
#pragma omp parallel for schedule(static)
      for (int64_t k = 0; k < int64_t(idx.size()); k++) o[k] = double(P[idx[k]]);
    }
  }
  return true;
}

// ---- 段 1 の GPU 常駐版と post の sepE が使う共通部（ぼかしの積み方、同期、統計）。CPU は共有メモリを直接読み書きする。
namespace {
double g_front_gpu[5] = {}, g_front_wall[5] = {}; int g_front_calls[5] = {};
size_t g_front_bad[4] = {};   // bad として CPU の libm で作り直した要素数（pow4・own_m・源・分散）の累計
size_t g_front_listed = 0;    // 直近の share の一覧の長さ（0＝全面）

void run_n(id<MTLComputeCommandEncoder> e, size_t n) { [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }
bool finish_cb(id<MTLCommandBuffer> cb, std::string& why, int which) {
  [cb commit]; [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted || cb.error) { why = std::string("Metal command failed: ") + first_line(cb.error); return false; }
  g_front_gpu[which] += cb.GPUEndTime - cb.GPUStartTime;
  return true;
}
// 共通の前置き。N が 2^31 以上なら使わない
bool front_prep(Ctx& g, int H, int W, std::string& why) {
  if (!g.err.empty()) { why = g.err; return false; }
  if (H < 1 || W < 1 || size_t(H) * W >= (size_t(1) << 31) / 4) { why = "unsupported size"; return false; }
  return true;
}
void front_done(int which, std::chrono::steady_clock::time_point t0) {
  g_front_wall[which] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  g_front_calls[which]++;
}
}  // namespace

void front_metal_bad(size_t out[4], bool reset) {
  for (int i = 0; i < 4; i++) out[i] = g_front_bad[i];
  if (reset) for (int i = 0; i < 4; i++) g_front_bad[i] = 0;
}

void front_metal_stats(double gpu_sec[5], double wall_sec[5], int calls[5], size_t* listed, bool reset) {
  *listed = g_front_listed;
  if (reset) g_front_listed = 0;
  for (int i = 0; i < 5; i++) { gpu_sec[i] = g_front_gpu[i]; wall_sec[i] = g_front_wall[i]; calls[i] = g_front_calls[i]; }
  if (reset) for (int i = 0; i < 5; i++) { g_front_gpu[i] = g_front_wall[i] = 0; g_front_calls[i] = 0; }
}

// ---- 段 1 を GPU に置いたまま流す（own_place → share → 源 → 分散 → ピラミッド F・M → ピラミッド K）。CPU が値を要る所（Pf の idx2、lvar の中央値 v0、
// ピラミッドの結果）だけ待つ。log・exp・pow は GPU の float-float 関数で、丸めの境目に近い要素だけ CPU の libm で直す（CPU 版とビット一致）。待ちは pow4・share・源・分散・ピラミッド F/M・ピラミッド K の 6 回。
struct FrontGpu {
  int H = 0, W = 0; size_t N = 0;
  id<MTLBuffer> MB, LB, SB, DIL, HD, X, T, T3, DM, S, IDX, IDX2, VM, LST;   // LST＝bad の要素のリスト（段ごとに使い回す）
  size_t stride = 0;          // R の 1 面の要素数（u の個数、全面なら N）
  bool listed = false;        // R が u の順の一覧か（false＝全面）
  id<MTLBuffer> UIDX;         // 共有の面を作る画素の一覧 u
  id<MTLBuffer> R0, R1, R2;   // share の 3 色ぶん（Ssat・Slab・Pf を stride 要素ずつ）。配列・vector で持つと nil の代入で手放されず漏れた（実測）ので個別のメンバーにする
  __strong id<MTLBuffer>& R(int k) { return k == 0 ? R0 : (k == 1 ? R1 : R2); }
  id<MTLCommandBuffer> cb1a, cbs, cb1b;
  PyrTab tab;
  std::vector<id<MTLBuffer>> sparse;   // M・K のぼかしの目印 (pyr_flags)
  size_t n = 0, n2 = 0;
  float s[3] = {}, lnfl = 0, ratio = 0;   // 源の定数（bad の画素を CPU で作り直すのに使う）
  bool has[3] = {};
  uint32_t cap = 0;   // LST の容量（要素数。容量は N/3 要素（1 語の段も 2 語の段も））
};
void FrontGpuDeleter::operator()(FrontGpu* p) const {
  @autoreleasepool {
    // 走っている GPU の処理（cb1a・cbs・cb1b）が握るバッファを手放す前に終わらせる
    if (p->cb1a) [p->cb1a waitUntilCompleted];
    if (p->cbs) [p->cbs waitUntilCompleted];
    if (p->cb1b) [p->cb1b waitUntilCompleted];
    // GPU の面を明示的に手放す
    p->MB = p->LB = p->SB = p->DIL = p->HD = p->X = p->T = p->T3 = p->DM = p->S = p->IDX = p->IDX2 = p->VM = p->LST = p->UIDX = nil;
    for (id<MTLBuffer> b : {p->R0, p->R1, p->R2}) [b setPurgeableState:MTLPurgeableStateEmpty];   // 途中で失敗した時の残り。中身を先に返す
    p->R0 = p->R1 = p->R2 = nil;
    p->cb1a = p->cbs = p->cb1b = nil;
    p->tab = PyrTab();
    delete p;
  }
}

namespace {
bool wait_cb(id<MTLCommandBuffer> cb, std::string& why, int which) {
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted || cb.error) { why = std::string("Metal command failed: ") + first_line(cb.error); return false; }
  g_front_gpu[which] += cb.GPUEndTime - cb.GPUStartTime;
  return true;
}
// 疎な値（idx の位置に vals[j][r]）を A の np 面（面の間隔 N）に書く（ほかは 0）
void enc_sparse_planes(id<MTLComputeCommandEncoder> e, Ctx& g, id<MTLBuffer> A, size_t N, int np, id<MTLBuffer> IDX, id<MTLBuffer> VM, size_t n) {
  uint32_t nz = uint32_t(N * np), nn = uint32_t(n);
  [e setComputePipelineState:g.pso[K_P_ZERO]]; [e setBuffer:A offset:0 atIndex:0]; [e setBytes:&nz length:4 atIndex:1]; run_n(e, N * np);
  for (int j = 0; j < np; j++) {
    [e setComputePipelineState:g.pso[K_P_SCATTER]]; [e setBuffer:A offset:size_t(j) * N * 4 atIndex:0]; [e setBuffer:IDX offset:0 atIndex:1];
    [e setBuffer:VM offset:size_t(j) * n * 4 atIndex:2]; [e setBytes:&nn length:4 atIndex:3]; run_n(e, n);
  }
}
void enc_gather(id<MTLComputeCommandEncoder> e, Ctx& g, id<MTLBuffer> Q, id<MTLBuffer> IDX2, id<MTLBuffer> out, size_t N, size_t n2, int np,
                size_t out_off = 0) {
  F8 d{int(N), int(n2), 0, 0, 0, 0, 0, 0};
  [e setComputePipelineState:g.pso[K_G_GATHER]]; [e setBuffer:Q offset:0 atIndex:0]; [e setBuffer:IDX2 offset:0 atIndex:1]; [e setBuffer:out offset:out_off atIndex:2];
  [e setBytes:&d length:sizeof d atIndex:3];
  [e dispatchThreads:MTLSizeMake(n2, np, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
// 疎な sepE：面ごとに、作業面 X（全面 0）の pos に vals（面ごとに count[k] 個、続けて並ぶ）を置いてぼかし、GI の位置を out[k*n2+r] に集める。面は独立なので X・T は 1 面で足りる。
// FL＝GI の位置の point_flags（ぼかしはそのタイルだけ）。tiles＝2 面目以降は FL の bit0 だけを 0 に戻す (zero_tiles_ok の時だけ true)。
// bit0 の外は 1 面目の全面の 0 埋めの後、何も書かれない
void enc_sepe_sparse(id<MTLComputeCommandEncoder> e, Ctx& g, id<MTLBuffer> X, id<MTLBuffer> T, id<MTLBuffer> pos, id<MTLBuffer> vals,
                     const size_t* count, int nplanes, bool shared_pos, id<MTLBuffer> GI, size_t n2, id<MTLBuffer> out, int W, int H, id<MTLBuffer> DM,
                     id<MTLBuffer> FL, bool tiles) {
  const std::vector<float>& ge = sep_e_kernel();
  const size_t N = size_t(H) * W;
  const uint32_t nz = uint32_t(N);
  size_t off = 0;
  for (int k = 0; k < nplanes; k++) {
    const uint32_t nn = uint32_t(count[k]);
    if (tiles && k) {
      [e setComputePipelineState:g.pso[K_P_ZERO_TILES]]; [e setBuffer:X offset:0 atIndex:0]; [e setBuffer:FL offset:0 atIndex:1]; [e setBytes:&W length:4 atIndex:2];
      [e dispatchThreads:MTLSizeMake((W + 63) / 64, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    } else {
      [e setComputePipelineState:g.pso[K_P_ZERO]]; [e setBuffer:X offset:0 atIndex:0]; [e setBytes:&nz length:4 atIndex:1]; run_n(e, N);
    }
    if (nn) {
      [e setComputePipelineState:g.pso[K_P_SCATTER]]; [e setBuffer:X offset:0 atIndex:0]; [e setBuffer:pos offset:shared_pos ? 0 : off * 4 atIndex:1];
      [e setBuffer:vals offset:off * 4 atIndex:2]; [e setBytes:&nn length:4 atIndex:3]; run_n(e, nn);
    }
    off += nn;
    enc_blur(e, g, X, T, X, W, H, 0, ge, ge, 1, N, DM, FL);   // 読むのは GI の位置だけ
    if (n2) enc_gather(e, g, X, GI, out, N, n2, 1, size_t(k) * n2 * 4);
  }
}
// vals＝面ごとに n 個の np 面。2 面目以降に 1 面目を掛ける (premul と同じ)
void premul_vals(float* v, size_t n, int np) {
  for (int i = 1; i < np; i++) {
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n); r++) v[i * n + r] = v[r] * v[i * n + r];
  }
}
void read_gathered(const float* G, size_t n2, int np, std::vector<std::vector<double>>& q) {
  q.assign(np, std::vector<double>(n2));
  for (int i = 0; i < np; i++) {
    const float* P = G + size_t(i) * n2; double* o = q[i].data();
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++) o[r] = double(P[r]);
  }
}
void to_u32(id<MTLBuffer> b, const std::vector<int64_t>& v) {
  uint32_t* o = static_cast<uint32_t*>(b.contents);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < int64_t(v.size()); r++) o[r] = uint32_t(v[r]);
}
}  // namespace

namespace {
constexpr float Q_E_F = float(V10L_Q_E), P_BRIGHT_F = V10L_P_BRIGHT_F;   // pow の指数（stage1.cpp の値と static_assert で一致を固定）

// GPU の log・exp・pow4・pow3 が、この Mac の libm と矛盾しないことを実行のたびに確かめる（OS 更新・別の Mac で libm が変わっても、丸めの境目の幅 DELTA が足りなくなれば検出する）。
// 固定の疑似乱数で各関数 S 点（実際に出る範囲と、保護範囲の全体）。bad でないのに libm と違う点が 1 つでもあれば失敗（CPU の libm 計算に戻す）。
bool cr_selfcheck_body(Ctx& g, std::string& why, size_t* n_bad) {
  const uint32_t S = 1u << 18;
  id<MTLBuffer> bx = [g.dev newBufferWithLength:size_t(4) * S * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> bo = [g.dev newBufferWithLength:size_t(4) * S * 4 options:MTLResourceStorageModeShared];
  if (!bx || !bo) { why = "Metal buffer allocation failed"; return false; }
  auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
  uint64_t st = 0x9e3779b97f4a7c15ull;
  auto rnd = [&](uint32_t lo, uint32_t hi) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return lo + uint32_t((st >> 11) % (uint64_t(hi) - lo + 1)); };
  uint32_t* xb = static_cast<uint32_t*>(bx.contents);
  for (uint32_t i = 0; i < S; i++) {
    xb[i] = (i & 1) ? rnd(bits(1e-24f), bits(1e4f)) : rnd(0x00800000u, 0x7f7fffffu);                  // log：実際の範囲と全体
    xb[S + i] = rnd((127u - 20u) << 23, (i & 1) ? bits(80.f) : bits(8.f)) | (uint32_t(rnd(0, 1)) << 31);   // exp：負も
    xb[2 * S + i] = rnd(108u << 23, (i & 1) ? 157u << 23 : bits(64.f));                                 // pow4
    xb[3 * S + i] = rnd(103u << 23, bits(1.f));                                                         // pow3
  }
  F8 d{int(S), 0, 0, 0, 0, 0, 0, 0};
  id<MTLCommandBuffer> cb = [g.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:g.pso[K_G_CRCHECK]]; [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bo offset:0 atIndex:1]; [e setBytes:&d length:sizeof d atIndex:2];
  [e dispatchThreads:MTLSizeMake(size_t(4) * S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [e endEncoding]; [cb commit];
  if (!wait_cb(cb, why, 0)) return false;
  const float* xf = static_cast<const float*>(bx.contents); const uint32_t* go = static_cast<const uint32_t*>(bo.contents);
  int64_t mis = 0, bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : mis, bad)
  for (int64_t i = 0; i < int64_t(4) * S; i++) {
    if (go[i] == 0xffffffffu) { bad++; continue; }
    const int fn = int(i / S); const float x = xf[i];
    const float L = fn == 0 ? std::log(x) : fn == 1 ? std::exp(x) : fn == 2 ? std::pow(x, Q_E_F) : std::pow(x, P_BRIGHT_F);
    uint32_t lb; std::memcpy(&lb, &L, 4);
    if (lb != go[i]) mis++;
  }
  if (n_bad) *n_bad = size_t(bad);
  if (mis) { why = "libm disagrees with the GPU log/exp/pow outside the guard band (" + std::to_string(mis) + " of " + std::to_string(4 * S) + " samples)"; return false; }
  return true;
}
bool cr_selfcheck(Ctx& g, std::string& why, size_t* n_bad = nullptr) {
  @autoreleasepool { return cr_selfcheck_body(g, why, n_bad); }
}

// bad のリスト（LST）の個数を読む。容量を超えていたら失敗（呼び出し側が CPU 版で流し直す）
bool list_take(const FrontGpu& f, size_t& cnt, std::string& why) {
  cnt = static_cast<const uint32_t*>(f.LST.contents)[0];
  if (cnt > f.cap) { why = "bad-element list overflow"; return false; }
  return true;
}
void list_reset(FrontGpu& f) { static_cast<uint32_t*>(f.LST.contents)[0] = 0; }
}  // namespace

bool front_metal_selfcheck(std::string& why, size_t* n_bad) {
  Ctx& g = ctx();
  if (!g.err.empty()) { why = g.err; return false; }
  return cr_selfcheck(g, why, n_bad);
}


FrontGpuPtr front_gpu_start(const float* m, const uint8_t* label, const uint8_t* sat, int H, int W, const float* s3, const bool* has3,
                            float lnfl, float ratio, float lo, std::string& why) {
  Ctx& g = ctx();
  if (!front_prep(g, H, W, why)) return nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  if (!cr_selfcheck(g, why)) return nullptr;
  FrontGpuPtr up(new FrontGpu);
  FrontGpu& f = *up;
  f.H = H; f.W = W; f.N = size_t(H) * W;
  const size_t N = f.N;
  for (int k = 0; k < 3; k++) { f.s[k] = s3[k]; f.has[k] = has3[k]; }
  f.lnfl = lnfl; f.ratio = ratio;
  f.cap = uint32_t(N / 3 + 1024);
  @autoreleasepool {
    auto mk = [&](size_t bytes) { return [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; };
    f.MB = mk(N * 4); f.LB = mk(N); f.SB = mk(N); f.DIL = mk(N); f.HD = mk(N); f.X = mk(4 * N * 4); f.T = mk(4 * N * 4); f.T3 = mk(3 * N * 4); f.DM = mk(16);
    f.LST = mk((1 + 2 * size_t(f.cap)) * 4);
    if (!f.MB || !f.LB || !f.SB || !f.DIL || !f.HD || !f.X || !f.T || !f.T3 || !f.DM || !f.LST) { why = "Metal buffer allocation failed"; return nullptr; }
    pcopy(f.MB.contents, m, N * 4); pcopy(f.LB.contents, label, N); pcopy(f.SB.contents, sat, N);
    const std::vector<float>& ge = sep_e_kernel();
    // cb0：vq＝pow(max(m,0),4) を 1 面だけ（X の 4 面目に置く。own_place は X の 1・2 面目しか使わない）。bad は CPU の powf で上書き
    list_reset(f);
    {
      id<MTLCommandBuffer> cb0 = [g.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb0 computeCommandEncoder];
      F8 d{int(N), 0, int(f.cap), 0, 0, 0, 0, 0};
      [e setComputePipelineState:g.pso[K_G_POW4]]; [e setBuffer:f.MB offset:0 atIndex:0]; [e setBuffer:f.X offset:3 * N * 4 atIndex:1]; [e setBuffer:f.LST offset:0 atIndex:2];
      [e setBytes:&d length:sizeof d atIndex:3]; run_n(e, N);
      [e endEncoding]; [cb0 commit];
      if (!wait_cb(cb0, why, 0)) return nullptr;
    }
    {
      size_t c; if (!list_take(f, c, why)) return nullptr;
      const uint32_t* L = static_cast<const uint32_t*>(f.LST.contents) + 1;
      const float* mm = static_cast<const float*>(f.MB.contents); float* VQ = static_cast<float*>(f.X.contents) + 3 * N;
#pragma omp parallel for schedule(static)
      for (int64_t j = 0; j < int64_t(c); j++) VQ[L[j]] = std::pow(std::max(mm[L[j]], 0.f), Q_E_F);   // stage1.cpp の own_place と同じ式
      g_front_bad[0] += c;
    }
    list_reset(f);
    // cb1a：own_place（M＝log(Q)/4）
    const float Mlo = std::log(lo) / Q_E_F;
    f.cb1a = [g.q commandBuffer];
    {
      id<MTLComputeCommandEncoder> e = [f.cb1a computeCommandEncoder];
      for (int k = 0; k < 3; k++) {
        F8 d{int(N), k, int(f.cap), 0, lo, Mlo, 0, 0};
        [e setComputePipelineState:g.pso[K_G_OWN_IN]]; [e setBuffer:f.X offset:3 * N * 4 atIndex:0]; [e setBuffer:f.LB offset:0 atIndex:1]; [e setBuffer:f.SB offset:0 atIndex:2];
        [e setBuffer:f.X offset:0 atIndex:3]; [e setBytes:&d length:sizeof d atIndex:4]; run_n(e, N);
        enc_blur(e, g, f.X, f.T, f.X, W, H, 0, ge, ge, 2, N, f.DM);
        [e setComputePipelineState:g.pso[K_G_OWN_M]]; [e setBuffer:f.X offset:0 atIndex:0]; [e setBuffer:f.T3 offset:size_t(k) * N * 4 atIndex:1];
        [e setBytes:&d length:sizeof d atIndex:2]; [e setBuffer:f.LST offset:0 atIndex:3]; run_n(e, N);
      }
      [e endEncoding];
    }
    [f.cb1a commit];
    f.tab = make_pyr_tab(g, H, W);   // GPU が走っている間に係数表を作る
  }
  front_done(0, t0);
  return up;
}

bool front_gpu_share(FrontGpu& f, const std::vector<uint32_t>& u, std::string& why) {
  Ctx& g = ctx();
  const size_t N = f.N;
  f.listed = !u.empty();
  f.stride = f.listed ? u.size() : N;
  g_front_listed = u.size();
  @autoreleasepool {
    auto mk = [&](size_t bytes) { return [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; };
    for (int k = 0; k < 3; k++) f.R(k) = mk(3 * f.stride * 4);
    if (!u.empty()) f.UIDX = mk(u.size() * 4);
    if (!f.R0 || !f.R1 || !f.R2 || (!u.empty() && !f.UIDX)) { why = "Metal buffer allocation failed"; return false; }
    if (!u.empty()) pcopy(f.UIDX.contents, u.data(), u.size() * 4);
    const std::vector<float>& ge = sep_e_kernel();
    // 一覧の時は u の位置しか読まないので、そのタイルだけをぼかす
    id<MTLBuffer> FL = nil;
    if (!u.empty() && !(FL = point_flags(g, u.data(), u.size(), f.H, f.W, 0, int(ge.size())))) { why = "Metal buffer allocation failed"; return false; }
    // 目印の行が半分以下なら (LOCAL=1 は広くても)、入力作りを目印のタイルとその左右だけにする
    bool in_tiles = !u.empty() && local_mode() != 0;
    if (in_tiles && local_mode() < 0) {
      const uint8_t* fl = static_cast<const uint8_t*>(FL.contents);
      const size_t nt = size_t((f.W + 63) / 64) * f.H;
      size_t c = 0;
      for (size_t i = 0; i < nt; i++) c += fl[i] & 1;
      in_tiles = c * 2 <= nt;
    }
    f.cbs = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [f.cbs computeCommandEncoder];
    for (int k = 0; k < 3; k++) {
      // 全面なら R(k) に直接ぼかす。一覧なら X の上で作って u の位置だけ R(k) に集める（X は次の色で使い回す）
      id<MTLBuffer> out = u.empty() ? f.R(k) : f.X;
      F8 d{int(N), k, f.W, 0, 0, 0, 0, 0};
      [e setComputePipelineState:g.pso[in_tiles ? K_F_SHARE_IN_TILES : K_F_SHARE_IN]]; [e setBuffer:f.MB offset:0 atIndex:0]; [e setBuffer:f.LB offset:0 atIndex:1]; [e setBuffer:f.SB offset:0 atIndex:2];
      [e setBuffer:f.X offset:0 atIndex:3]; [e setBytes:&d length:sizeof d atIndex:4];
      if (in_tiles) {
        [e setBuffer:FL offset:0 atIndex:5];
        [e dispatchThreads:MTLSizeMake(f.W, f.H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      } else run_n(e, N);
      enc_blur(e, g, f.X, f.T, out, f.W, f.H, 0, ge, ge, 3, N, f.DM, FL);
      // φ は、一覧の時は u の位置だけ (R(k) の面の間隔は |u|)
      if (!u.empty()) enc_gather(e, g, f.X, f.UIDX, f.R(k), N, u.size(), 3);
      F8 d2{int(f.stride), f.has[k] ? 1 : 0, 0, 0, f.s[k], 0, 0, 0};
      [e setComputePipelineState:g.pso[K_F_SHARE_OUT]]; [e setBuffer:f.R(k) offset:0 atIndex:0]; [e setBytes:&d2 length:sizeof d2 atIndex:1]; run_n(e, f.stride);
    }
    [e endEncoding]; [f.cbs commit];
  }
  return true;
}

bool front_gpu_wait_share(FrontGpu& f, const float* Pf[3], std::string& why) {
  Ctx& g = ctx();
  if (!wait_cb(f.cb1a, why, 0)) return false;
  f.cb1a = nil;   // コマンドバッファが握っているバッファを手放させる
  const size_t N = f.N;
  // own_place の bad：M＝log(q)/4 を CPU の logf で上書き（L の組は (k*N+i, q のビット)）
  {
    size_t c; if (!list_take(f, c, why)) return false;
    const uint32_t* L = static_cast<const uint32_t*>(f.LST.contents) + 1;
    float* M = static_cast<float*>(f.T3.contents);
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < int64_t(c); j++) { float q; std::memcpy(&q, &L[2 * j + 1], 4); M[L[2 * j]] = std::log(q) / Q_E_F; }
    g_front_bad[1] += c;
  }
  list_reset(f);
  // cb1b：5×5 の膨張、源 a・u・v。分散は源の bad を直してから
  @autoreleasepool {
    f.cb1b = [ctx().q commandBuffer];
    id<MTLComputeCommandEncoder> e = [f.cb1b computeCommandEncoder];
    F8 dd{f.W, f.H, 0, 0, 0, 0, 0, 0};
    [e setComputePipelineState:g.pso[K_G_DIL_ROW]]; [e setBuffer:f.SB offset:0 atIndex:0]; [e setBuffer:f.HD offset:0 atIndex:1]; [e setBytes:&dd length:sizeof dd atIndex:2];
    [e dispatchThreads:MTLSizeMake(f.W, f.H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [e setComputePipelineState:g.pso[K_G_DIL_COL]]; [e setBuffer:f.HD offset:0 atIndex:0]; [e setBuffer:f.DIL offset:0 atIndex:1]; [e setBytes:&dd length:sizeof dd atIndex:2];
    [e dispatchThreads:MTLSizeMake(f.W, f.H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    SP sp{int(N), f.has[0] ? 1 : 0, f.has[1] ? 1 : 0, f.has[2] ? 1 : 0, f.s[0], f.s[1], f.s[2], f.lnfl, f.ratio, f.cap};
    [e setComputePipelineState:g.pso[K_G_SOURCE]]; [e setBuffer:f.T3 offset:0 atIndex:0]; [e setBuffer:f.DIL offset:0 atIndex:1];
    [e setBytes:&sp length:sizeof sp atIndex:2]; [e setBuffer:f.LST offset:0 atIndex:3]; run_n(e, N);
    [e endEncoding]; [f.cb1b commit];
  }
  if (!wait_cb(f.cbs, why, 0)) return false;
  f.cbs = nil; f.UIDX = nil;
  // contents は内部ポインタを返すので ARC が retain＋autorelease を入れる。Python のスレッドにはプールが無く、プールで囲まないと面が残る
  @autoreleasepool {
    for (int k = 0; k < 3; k++) Pf[k] = static_cast<const float*>(f.R(k).contents) + 2 * f.stride;
  }
  return true;
}

void front_gpu_take_shared(FrontGpu& f, const std::vector<int64_t>& idx2, const std::vector<int64_t>& at, std::vector<float> ssat[3],
                           std::vector<float> slab[3], std::vector<float> pf[3]) {
  // 呼ぶ順の誤り。GpuFail（CPU 版で流し直し）にせず、呼び出し元まで届ける
  if (!f.R0) throw std::logic_error("front_gpu_take_shared: called twice or before front_gpu_share (no shared planes)");
  const std::vector<int64_t>& where = f.listed ? at : idx2;
  const int64_t n2 = int64_t(where.size());
  for (int k = 0; k < 3; k++) {   // 1 色ずつ「写す→返す」
    // contents は内部ポインタを返すので、プールで囲まないとバッファが残る
    @autoreleasepool {
      const float* b = static_cast<const float*>(f.R(k).contents);   // Ssat、Slab、Pf の順の 3 面
      std::vector<float>* const out[3] = {&ssat[k], &slab[k], &pf[k]};
      for (int j = 0; j < 3; j++) {
        out[j]->resize(n2);
        const float* src = b + size_t(j) * f.stride; float* dst = out[j]->data();
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n2; r++) dst[r] = src[where[r]];
      }
      [f.R(k) setPurgeableState:MTLPurgeableStateEmpty];
      f.R(k) = nil;
    }
  }
}

bool front_gpu_wait_var(FrontGpu& f, const float** a, const float** lvar, std::string& why) {
  Ctx& g = ctx();
  const auto t0 = std::chrono::steady_clock::now();
  const size_t N = f.N;
  if (!wait_cb(f.cb1b, why, 2)) return false;
  f.cb1b = nil;
  // 源の bad：stage1.cpp の源（CPU 版）と同じ式で a・u・v を作り直す（M の 3 面はそのまま残してある）
  {
    size_t c; if (!list_take(f, c, why)) return false;
    const uint32_t* L = static_cast<const uint32_t*>(f.LST.contents) + 1;
    float* MT = static_cast<float*>(f.T3.contents); const uint8_t* dil = static_cast<const uint8_t*>(f.DIL.contents);
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < int64_t(c); j++) {
      const size_t i = L[j];
      const float Mk[3] = {MT[i], MT[N + i], MT[2 * N + i]};
      float t5 = std::numeric_limits<float>::infinity(), t4 = 0.f;
      for (int k = 0; k < 3; k++)
        if (f.has[k]) { const float r = std::exp(Mk[k]) / f.s[k]; t5 = std::min(t5, r); t4 = std::max(t4, r); }
      t5 *= f.ratio;
      const float tmv = std::min(t4, t5);
      const bool ok = !dil[i] && Mk[0] > f.lnfl && Mk[1] > f.lnfl && Mk[2] > f.lnfl;
      MT[i] = ok ? std::pow(std::min(std::max(tmv, 0.f), 1.f), P_BRIGHT_F) : 0.f;
      MT[N + i] = Mk[0] - Mk[1];
      MT[2 * N + i] = Mk[2] - Mk[1];
    }
    g_front_bad[2] += c;
  }
  list_reset(f);
  // 分散の重み：a・u・v → var と log var
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    F8 d{int(N), 0, int(f.cap), 0, 0, 0, 0, 0};
    static const std::vector<float> g17 = gaussian_kernel_f32(17, 2.0), idk(1, 1.0f);
    [e setComputePipelineState:g.pso[K_F_VAR_PROD]]; [e setBuffer:f.T3 offset:0 atIndex:0]; [e setBuffer:f.X offset:0 atIndex:1]; [e setBytes:&d length:sizeof d atIndex:2]; run_n(e, N);
    enc_blur(e, g, f.X, f.T, f.X, f.W, f.H, 1, f.W == 1 ? idk : g17, f.H == 1 ? idk : g17, 4, N, f.DM);
    [e setComputePipelineState:g.pso[K_G_VAR_OUT]]; [e setBuffer:f.X offset:0 atIndex:0]; [e setBuffer:f.T3 offset:0 atIndex:1]; [e setBytes:&d length:sizeof d atIndex:2];
    [e setBuffer:f.LST offset:0 atIndex:3]; run_n(e, N);
    [e endEncoding]; [cb commit];
    if (!wait_cb(cb, why, 2)) return false;
  }
  // 分散の bad：var と log var（a>0 の画素）を CPU の式（stage1.cpp の CPU 版と同じ）で作り直す。b0..b3 は X の 4 面に残してある
  {
    size_t c; if (!list_take(f, c, why)) return false;
    const uint32_t* L = static_cast<const uint32_t*>(f.LST.contents) + 1;
    float* X = static_cast<float*>(f.X.contents); const float* T = static_cast<const float*>(f.T3.contents);
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < int64_t(c); j++) {
      const size_t i = L[j];
      const float b0 = X[i], b1 = X[N + i], b2 = X[2 * N + i], b3 = X[3 * N + i];
      const float den = std::max(b0, 1e-12f);
      const float q1 = b1 / den, q2 = b2 / den;
      const float var = std::max(b3 / den - q1 * q1 - q2 * q2, 1e-12f);
      X[i] = var;
      X[N + i] = T[i] > 0.f ? std::log(var) : 0.f;
    }
    g_front_bad[3] += c;
  }
  *a = static_cast<const float*>(f.T3.contents);
  *lvar = static_cast<const float*>(f.X.contents) + f.N;
  f.DIL = nil; f.HD = nil; f.MB = nil; f.LB = nil; f.SB = nil; f.LST = nil;
  front_done(2, t0);
  return true;
}

bool front_gpu_pyr_fm(FrontGpu& f, float v0, const std::vector<int64_t>& idx, const std::vector<int64_t>& idx2, const float* mvals,
                      std::vector<std::vector<double>>& qF, std::vector<std::vector<double>>& qM, std::string& why) {
  Ctx& g = ctx();
  const auto t0 = std::chrono::steady_clock::now();
  const size_t N = f.N;
  f.n = idx.size(); f.n2 = idx2.size();
  @autoreleasepool {
    auto mk = [&](size_t bytes) { return [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; };
    f.IDX = mk(f.n * 4); f.IDX2 = mk(f.n2 * 4); f.VM = mk(3 * f.n * 4);
    f.S = mk(f.tab.soff[N_LEVELS] * 3 * 4);
    id<MTLBuffer> GF = mk(3 * f.n2 * 4), GM = mk(3 * f.n2 * 4);
    if (!f.IDX || !f.IDX2 || !f.VM || !f.S || !GF || !GM) { why = "Metal buffer allocation failed"; return false; }
    to_u32(f.IDX, idx); to_u32(f.IDX2, idx2);
    std::memcpy(f.VM.contents, mvals, 3 * f.n * 4);
    // 疎な M は、重みを CPU で掛けて置く (float の積 1 回で GPU の premul と同じ)。F・M の段 0 は idx2 が半分以下なら (LOCAL=1 は広くても) 点だけ
    const bool sparse = local_mode() != 0, q0 = sparse && (local_mode() == 1 || f.n2 <= N / 2);
    if (sparse) premul_vals(static_cast<float*>(f.VM.contents), f.n, 3);
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    F8 d{int(N), 0, 0, 0, v0, 0, 0, 0};
    [e setComputePipelineState:g.pso[K_G_SCALE]]; [e setBuffer:f.T3 offset:0 atIndex:0]; [e setBuffer:f.X offset:0 atIndex:1]; [e setBytes:&d length:sizeof d atIndex:2]; run_n(e, N);
    // F（in＝a・u・v＝T3）。B＝T、作業面＝X（var は scale で使い終わっている）
    const PyrAt atF{f.IDX2, GF, int(f.n2)}, atM{f.IDX2, GM, int(f.n2)};
    id<MTLBuffer> Qf = enc_pyramid(e, g, f.tab, f.H, f.W, 3, f.T3, f.T, f.X, f.S, nullptr, true, q0 ? &atF : nullptr);
    if (!q0) enc_gather(e, g, Qf, f.IDX2, GF, N, f.n2, 3);
    // M（in＝mvals の疎な 3 面）。F の入力だった T3 を入力面に使い回す（F の結果は gather 済み）
    enc_sparse_planes(e, g, f.T3, N, 3, f.IDX, f.VM, f.n);
    f.sparse = pyr_flags(g, f.tab, idx);
    id<MTLBuffer> Qm = enc_pyramid(e, g, f.tab, f.H, f.W, 3, f.T3, f.T, f.X, f.S, &f.sparse, !sparse, q0 ? &atM : nullptr);
    if (!q0) enc_gather(e, g, Qm, f.IDX2, GM, N, f.n2, 3);
    [e endEncoding]; [cb commit];
    if (!wait_cb(cb, why, 3)) return false;
    read_gathered(static_cast<const float*>(GF.contents), f.n2, 3, qF);
    read_gathered(static_cast<const float*>(GM.contents), f.n2, 3, qM);
    f.T3 = nil;
  }
  front_done(3, t0);
  return true;
}

bool front_gpu_pyr_k(FrontGpu& f, const float* kvals, std::vector<std::vector<double>>& qK, std::string& why) {
  Ctx& g = ctx();
  const auto t0 = std::chrono::steady_clock::now();
  const size_t N = f.N;
  @autoreleasepool {
    auto mk = [&](size_t bytes) { return [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> AK = mk(2 * N * 4), GK = mk(2 * f.n2 * 4);
    if (!AK || !GK) { why = "Metal buffer allocation failed"; return false; }
    std::memcpy(f.VM.contents, kvals, 2 * f.n * 4);
    const bool sparse = local_mode() != 0, q0 = sparse && (local_mode() == 1 || f.n2 <= N / 2);
    if (sparse) premul_vals(static_cast<float*>(f.VM.contents), f.n, 2);
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    enc_sparse_planes(e, g, AK, N, 2, f.IDX, f.VM, f.n);
    const PyrAt atK{f.IDX2, GK, int(f.n2)};
    id<MTLBuffer> Qk = enc_pyramid(e, g, f.tab, f.H, f.W, 2, AK, f.T, f.X, f.S, &f.sparse, !sparse, q0 ? &atK : nullptr);
    if (!q0) enc_gather(e, g, Qk, f.IDX2, GK, N, f.n2, 2);
    [e endEncoding]; [cb commit];
    if (!wait_cb(cb, why, 4)) return false;
    read_gathered(static_cast<const float*>(GK.contents), f.n2, 2, qK);
  }
  front_done(4, t0);
  return true;
}

// post の sepE の疎な版。入力は面ごとの（位置, 値）の並び（ほかは 0）、出力は gather の位置（idx2）だけ。X の 0 埋め・書き込み・ぼかし・取り出しをすべて GPU で行い、
// CPU は O(点数) だけ。面のバッファは使い回す（metal_release_buffers で手放す）。ぼかしは sepe_planes_metal と同じ核なので CPU の sep_e とビット一致。
bool sepe_sparse_metal(int nplanes, int H, int W, const std::vector<int64_t>& gather, const std::vector<SparseSites>& in, float* out, std::string& why) {
  Ctx& g = ctx();
  if (!front_prep(g, H, W, why)) return false;
  if (nplanes < 1 || size_t(in.size()) != size_t(nplanes) || size_t(nplanes) * size_t(H) * W >= (size_t(1) << 32)) { why = "unsupported size"; return false; }
  const auto t0 = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lk(g_mu);
  const size_t N = size_t(H) * W, n2 = gather.size();
  size_t ns = 0;
  for (auto& s : in) ns += s.pos.size();
  @autoreleasepool {
    auto buf = [&](int slot, size_t bytes) -> id<MTLBuffer> {
      bytes = std::max<size_t>(bytes, 16);
      if (!g_pool[slot] || g_pool[slot].length < bytes) g_pool[slot] = [g.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      return g_pool[slot];
    };
    id<MTLBuffer> X = buf(20, N * 4), T = buf(21, N * 4), GI = buf(22, n2 * 4), SI = buf(23, ns * 4), SV = buf(24, ns * 4),
                  OUT = buf(25, size_t(nplanes) * n2 * 4), DM = buf(26, 16);
    id<MTLBuffer> FL = point_flags(g, gather.data(), n2, H, W, 0, int(sep_e_kernel().size()));
    if (!X || !T || !GI || !SI || !SV || !OUT || !DM || !FL) { why = "Metal buffer allocation failed"; return false; }
    to_u32(GI, gather);
    {
      uint32_t* ip = static_cast<uint32_t*>(SI.contents); float* vp = static_cast<float*>(SV.contents);
      for (auto& s : in) {
        const int64_t n = int64_t(s.pos.size());
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < n; j++) { ip[j] = uint32_t(s.pos[j]); vp[j] = s.val[j]; }
        ip += n; vp += n;
      }
    }
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    std::vector<size_t> count(nplanes);
    for (int k = 0; k < nplanes; k++) count[k] = in[k].pos.size();
    const bool tiles = zero_tiles_ok(static_cast<const uint8_t*>(FL.contents), H, W, in.data(), nplanes);
    enc_sepe_sparse(e, g, X, T, SI, SV, count.data(), nplanes, false, GI, n2, OUT, W, H, DM, FL, tiles);
    [e endEncoding];
    if (!finish_cb(cb, why, 1)) return false;
    pcopy(out, OUT.contents, size_t(nplanes) * n2 * 4);
  }
  front_done(1, t0);
  return true;
}

bool post_f32_metal(const PostF32In& in, float* P, float* V1, std::string& why) {
  Ctx& g = ctx();
  if (!front_prep(g, in.H, in.W, why)) return false;
  const size_t N = size_t(in.H) * in.W, n2 = in.idx2->size(), n3 = n2 * 3;
  if (3 * N >= (size_t(1) << 32)) { why = "unsupported size"; return false; }
  const auto t0 = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lk(g_mu);
  size_t ns = 0;
  for (int k = 0; k < 3; k++) ns += in.delta[k].pos.size();
  @autoreleasepool {
    // 面（20・21）と dummy（26）は sepe_sparse_metal と同じ g_pool の枠に置く（直下で全部手放すので確保し直す）。idx2 の配列は呼び出しごとに確保して終われば手放す。
    // psync と pd_fill が残した面はここから先で使わないので、先に手放す（現像の中で post が最後の Metal の利用者）
    for (auto& b : g_pool) b = nil;
    auto pooled = [&](int slot, size_t bytes) -> id<MTLBuffer> {
      bytes = std::max<size_t>(bytes, 16);
      if (!g_pool[slot] || g_pool[slot].length < bytes) g_pool[slot] = [g.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      return g_pool[slot];
    };
    bool alloc_ok = true;
    auto make = [&](size_t bytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
      alloc_ok = alloc_ok && b;
      return b;
    };
    auto up = [&](const void* src, size_t bytes) { id<MTLBuffer> b = make(bytes); if (b && src) pcopy(b.contents, src, bytes); else if (b) std::memset(b.contents, 0, b.length); return b; };
    id<MTLBuffer> X = pooled(20, N * 4), T = pooled(21, N * 4), DM = pooled(26, 16);
    id<MTLBuffer> IDX = make(n2 * 4), SI = make(ns * 4), SV = make(ns * 4), V6 = up(in.v6s, n3 * 4), M = up(in.m, n2 * 4), LB = up(in.label, n2),
                  ST = up(in.sat, n2), PI = up(in.pi, n3 * 4), L_ = up(in.l, n3 * 4), SYN = up(in.syn, n3 * 4), DEN = up(in.den, n3 * 4),
                  DK = up(in.dk, n3 * 4), FV = up(in.Fv, n3), NUM = make(n3 * 4), RS = make(n3 * 4), OV = make(n3 * 8), PRE = make(n3 * 8),
                  QV = make(n3 * 8), RM = make(n3 * 8), R0 = make(n3 * 8), R1 = make(n3 * 8), LL = make(n3 * 8), PRV = make(n3 * 4),
                  VV = make(n3 * 4), RR = make(n3 * 4), P0 = make(n3 * 4), PO = make(n3 * 4), VO = make(n3 * 4);
    id<MTLBuffer> FL = point_flags(g, in.idx2->data(), n2, in.H, in.W, 0, int(sep_e_kernel().size()));
    if (!X || !T || !DM || !FL || !alloc_ok) { why = "Metal buffer allocation failed"; return false; }
    to_u32(IDX, *in.idx2);
    {
      uint32_t* ip = static_cast<uint32_t*>(SI.contents); float* vp = static_cast<float*>(SV.contents);
      for (int k = 0; k < 3; k++) {
        const SparseSites& s = in.delta[k];
        const int64_t n = int64_t(s.pos.size());
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < n; j++) { ip[j] = uint32_t(s.pos[j]); vp[j] = s.val[j]; }
        ip += n; vp += n;
      }
    }
    PC C{};
    auto split = [](double v, float* o) { o[0] = float(v); o[1] = float(v - double(o[0])); };
    split(in.eps, C.eps); split(0.2126, C.w0); split(0.7152, C.w1); split(0.0722, C.w2); split(1e-9, C.e9); split(1e-12, C.e12);
    C.lattice_conf = in.lattice_conf; C.beta = in.beta; C.n2 = int(n2); C.pd = in.pd;
    const int blend = in.blend;
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];   // 直列（積んだ順に実行される）
    // カーネル 1 本：bufs を 0 番から順に置き、次の番号に C（extra があればその次）
    auto run = [&](int k, std::initializer_list<id<MTLBuffer>> bufs, size_t n, const void* extra = nullptr) {
      [e setComputePipelineState:g.pso[k]];
      int i = 0;
      for (id<MTLBuffer> b : bufs) [e setBuffer:b offset:0 atIndex:i++];
      [e setBytes:&C length:sizeof C atIndex:i++];
      if (extra) [e setBytes:extra length:4 atIndex:i];
      run_n(e, n);
    };
    const size_t dcount[3] = {in.delta[0].pos.size(), in.delta[1].pos.size(), in.delta[2].pos.size()}, all[3] = {n2, n2, n2};
    const uint8_t* flc = static_cast<const uint8_t*>(FL.contents);
    const bool tiles = zero_tiles_ok(flc, in.H, in.W, in.delta, 3), tiles_idx = zero_tiles_ok(flc, in.H, in.W, nullptr, 0);   // IDX は FL を作った位置
    auto spread = [&](id<MTLBuffer> x) {   // x（自色 sat の値）を sepE で広げて c をかけ RR に
      run(K_Q_RS, {x, LB, ST, RS}, n3);
      enc_sepe_sparse(e, g, X, T, IDX, RS, all, 3, true, IDX, n2, NUM, in.W, in.H, DM, FL, tiles_idx);
      run(K_Q_R, {NUM, DEN, DK, RR}, n3);
    };
    if (n2) {
      enc_sepe_sparse(e, g, X, T, SI, SV, dcount, 3, false, IDX, n2, NUM, in.W, in.H, DM, FL, tiles);   // delta_bar
      run(K_Q_MODEL, {V6, LB, ST, PI, L_, SYN, DEN, NUM, OV, PRV}, n2);
      if (blend) {
        run(K_Q_LAT_IN, {OV, M, LB, ST, RS}, n3);
        enc_sepe_sparse(e, g, X, T, IDX, RS, all, 3, true, IDX, n2, NUM, in.W, in.H, DM, FL, tiles_idx);
        run(K_Q_P0, {OV, PRV, NUM, DEN, DK, M, LB, ST, V6, P0}, n3);
      }
      run(K_Q_INIT, {OV, PRV, V6, QV, PO}, n3);
      run(K_Q_SHORT, {OV, M, LB, ST, RM}, n3);
      run(K_Q_L1, {OV, QV, V6, VV}, n2);
      run(K_Q_SHORT_F, {VV, M, LB, ST, R0}, n3);
      spread(R0);
      run(K_Q_PRE, {OV, PRV, V6, RR, PRE}, n3);
      run(K_Q_L1, {PRE, QV, V6, VV}, n2);
      run(K_Q_SHORT_F, {VV, M, LB, ST, R1}, n3);
      run(K_Q_L, {R0, R1, RM, LL}, n3);
      spread(LL);
      run(K_Q_PRE, {OV, PRV, V6, RR, PRE}, n3);
      run(K_Q_L1, {PRE, QV, V6, VV}, n2);
      run(K_Q_SHORT_F, {VV, M, LB, ST, R0}, n3);
      spread(R0);
      run(K_Q_FINAL, {VV, RR, PRV, M, LB, ST, P0, V6, PI, FV, VO}, n3, &blend);
    }
    [e endEncoding];
    if (!finish_cb(cb, why, 1)) return false;
    pcopy(P, PO.contents, n3 * 4);
    pcopy(V1, VO.contents, n3 * 4);
  }
  front_done(1, t0);
  return true;
}


bool demosaic2_xtrans_fast_metal(const float* in1, const float* out1, const uint8_t* changed, const float* own, float* out,
                                 int H, int W, const char xtrans[6][6], float maximum, std::string& why) {
  Ctx& g = ctx();
  if (!front_prep(g, H, W, why)) return false;
  @autoreleasepool {
    const size_t N = size_t(H) * W, page = size_t(getpagesize());
    // ページ境界の面はそのまま使い、そうでない入力だけコピーする（amaze_metal.mm と同じ）
    auto wrap = [&](const void* p, size_t bytes) -> id<MTLBuffer> {
      if (uintptr_t(p) % page == 0)
        return [g.dev newBufferWithBytesNoCopy:const_cast<void*>(p) length:(bytes + page - 1) / page * page
                                       options:MTLResourceStorageModeShared deallocator:nil];
      return nil;
    };
    auto input = [&](const void* p, size_t bytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = wrap(p, bytes);
      return b ? b : [g.dev newBufferWithBytes:p length:bytes options:MTLResourceStorageModeShared];
    };
    id<MTLBuffer> IN = input(in1, N * 12), O1 = input(out1, N * 12), CH = input(changed, N), OW = input(own, N * 4), OUT = wrap(out, N * 12);
    if (!IN || !O1 || !CH || !OW || !OUT) { why = "Metal buffer allocation failed"; return false; }
    uint8_t fc[36];
    for (int i = 0; i < 36; i++) fc[i] = uint8_t(xtrans[i / 6][i % 6]);
    const struct { int W, H; float maximum; } d = {W, H, maximum};
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g.pso[K_D2_FAST]];
    [e setBuffer:IN offset:0 atIndex:0]; [e setBuffer:O1 offset:0 atIndex:1]; [e setBuffer:CH offset:0 atIndex:2];
    [e setBuffer:OW offset:0 atIndex:3]; [e setBuffer:OUT offset:0 atIndex:4];
    [e setBytes:fc length:sizeof(fc) atIndex:5]; [e setBytes:&d length:sizeof(d) atIndex:6];
    [e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) { why = std::string("Metal command failed: ") + first_line(cb.error); return false; }
  }
  return true;
}

void metal_release_buffers() {
  std::lock_guard<std::mutex> lk(g_mu);
  for (auto& b : g_pool) b = nil;
}

namespace {
double g_psync_gpu = 0, g_psync_wall = 0; int g_psync_calls = 0;
}
void psync_metal_stats(double& gpu_sec, double& wall_sec, int& calls, bool reset) {
  gpu_sec = g_psync_gpu; wall_sec = g_psync_wall; calls = g_psync_calls;
  if (reset) { g_psync_gpu = g_psync_wall = 0; g_psync_calls = 0; }
}

bool psync_sync_metal(int H, int W, int P, bool bycol, const uint8_t* label, const uint8_t* need, const std::vector<int64_t>& idx2,
                      const std::vector<int64_t>& sites, std::vector<PsyncMetalJob>& jobs, std::string& why, int ds, bool sparse_ok) {
  Ctx& g = ctx();
  if (!g.err.empty()) { why = g.err; return false; }
  if (H < P || W < P || P < 1 || size_t(H) * W >= (size_t(1) << 31)) { why = "unsupported size"; return false; }
  const auto tw0 = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lk(g_mu);
  const size_t N = size_t(H) * W, n2 = idx2.size(), nsites = sites.size();
  const int Hc = H / P * P, Wc = W / P * P, hs = Hc / P, ws = Wc / P, nph = P * P;
  // ds＞1 は近似（ops.cpp の psync と同じ）：位相の格子を 1/ds に縮めて解く。wl・hl・nl＝解く格子
  const int wl = (ws + ds - 1) / ds, hl = (hs + ds - 1) / ds;
  const size_t nl = size_t(hl) * wl;
  const double sg = 64.0 / P / ds;
  const int ng = int(std::nearbyint(sg * 8 + 1)) | 1;
  const std::vector<float> gk = gaussian_kernel_f32(ng, sg), g17 = gaussian_kernel_f32(17, 2.0), idk(1, 1.0f);
  const std::vector<float>& kx = wl == 1 ? idk : gk;
  const std::vector<float>& ky = hl == 1 ? idk : gk;
  const int njobs = int(jobs.size());
  if (ng * 4 > 4096) { why = "kernel too long"; return false; }

  // ---- ホスト側の準備（CPU 版 psync と同じ cell・行の目印）
  std::vector<uint8_t> cm, rn;
  const bool cell = need != nullptr;
  // 疎な経路：等倍の面の点ごとの計算を idx2 の点だけにする。点が画面の半分を超える時は全面の方が速い
  const bool sparse = sparse_ok && local_mode() != 0 && (local_mode() == 1 || n2 <= N / 2);
  if (cell && sparse) {   // need＝sites の目印なので、面を作らず sites から同じ目印を作る (ds の 1 画素の広げは psync_cells と同じ式)
    cm.assign(nl, 0); rn.assign(hl, 0);
    for (const int64_t s : sites) {
      const int x = int(s % W), y = int(s / W);
      if (x >= ws * P || y >= hs * P) continue;
      const int cx = x / P, cy = y / P;
      if (ds == 1) { cm[size_t(cy) * wl + cx] = 1; rn[cy] = 1; continue; }
      for (int j = std::max(cy / ds - 1, 0); j <= std::min(cy / ds + 1, hl - 1); j++) {
        rn[j] = 1;
        for (int i = std::max(cx / ds - 1, 0); i <= std::min(cx / ds + 1, wl - 1); i++) cm[size_t(j) * wl + i] = 1;
      }
    }
  } else if (cell) psync_cells(need, W, P, hs, ws, ds, cm, rn);
  std::vector<int> phcol(nph);
  for (int ph = 0; ph < nph; ph++) phcol[ph] = label[size_t(ph / P) * W + (ph % P)];
  std::vector<std::vector<int>> lists(4);
  std::vector<int> msel(nph);
  for (int ph = 0; ph < nph; ph++) {
    if (bycol) { if (phcol[ph] >= 0 && phcol[ph] < 3) lists[phcol[ph]].push_back(ph); msel[ph] = std::min(phcol[ph], 2); }
    else { lists[3].push_back(ph); msel[ph] = 3; }
  }
  const int ntile = (wl + 63) / 64;

  @autoreleasepool {
    __strong id<MTLBuffer>(&pool)[32] = g_pool;
    auto buf = [&](int slot, size_t bytes) -> id<MTLBuffer> {
      bytes = std::max<size_t>(bytes, 16);
      if (!pool[slot] || pool[slot].length < bytes) pool[slot] = [g.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      return pool[slot];
    };
    enum { S_INVF, S_BINV, S_AF, S_W0, S_T, S_X1, S_X3, S_NUM, S_M, S_FL, S_RN, S_IDX, S_SITES, S_VA, S_VW, S_WB, S_RES, S_PHL, S_FLF, S_ROWS,
           S_PBINV = 27, S_PHH, S_MSEL };   // 20..26 は sepE が使う
    const size_t PB = N * 4;
    // 疎な経路の 5 面：Z (invf の位置)・WP (binv)・W0・Y (Af)・T。X1・X3・WB は作らない
    id<MTLBuffer> invf = buf(S_INVF, PB), binv = buf(S_BINV, PB), Af = buf(S_AF, PB), W0_ = buf(S_W0, PB), T = buf(S_T, PB);
    id<MTLBuffer> X1 = sparse ? nil : buf(S_X1, PB), X3 = sparse ? nil : buf(S_X3, PB);
    id<MTLBuffer> Z = invf, WP = binv, Y = Af;
    id<MTLBuffer> BINVP = buf(S_PBINV, n2 * 4), HHP = buf(S_PHH, n2 * 4), MSEL = buf(S_MSEL, nph * 4), ROWS = buf(S_ROWS, hl * 4);
    id<MTLBuffer> NUM = buf(S_NUM, size_t(nph) * 3 * nl * 4), M = buf(S_M, 4 * nl * 4);
    id<MTLBuffer> FL = buf(S_FL, size_t(ntile) * hl), RN = buf(S_RN, hs);
    id<MTLBuffer> IDX = buf(S_IDX, n2 * 4), SITES = buf(S_SITES, nsites * 4), VA = buf(S_VA, n2 * 4 * njobs), VW = buf(S_VW, n2 * 4 * njobs);
    size_t nbyte_jobs = 0; for (auto& j : jobs) if (!j.w_vals) nbyte_jobs++;
    id<MTLBuffer> WB = sparse ? nil : buf(S_WB, N * std::max<size_t>(nbyte_jobs, 1)), RES = buf(S_RES, nsites * 4 * njobs);
    size_t phl_n = 0; for (auto& l : lists) phl_n += l.size();
    id<MTLBuffer> PHL = buf(S_PHL, phl_n * 4);
    // 等倍のぼかしを読むのは invf＝1 か w0≠0 の画素だけ（ほかでは hh・w が 0）。そのタイルの行だけをぼかす
    const int ntf = (W + 63) / 64;
    id<MTLBuffer> FLF = buf(S_FLF, size_t(ntf) * H);
    if (!invf || !binv || !Af || !W0_ || !T || (!sparse && (!X1 || !X3 || !WB)) || !NUM || !M || !FL || !RN || !IDX || !SITES || !VA || !VW || !RES || !PHL || !FLF || !BINVP || !HHP || !MSEL || !ROWS) { why = "Metal buffer allocation failed"; return false; }
    {
      to_u32(IDX, idx2);
      to_u32(SITES, sites);
      size_t wbi = 0;
      for (int k = 0; k < njobs; k++) {
        pcopy(static_cast<float*>(VA.contents) + size_t(k) * n2, jobs[k].a_vals, n2 * 4);
        float* vw = static_cast<float*>(VW.contents) + size_t(k) * n2;
        if (jobs[k].w_vals) pcopy(vw, jobs[k].w_vals, n2 * 4);
        else if (sparse) {
          const uint8_t* wb = jobs[k].w_bytes;
#pragma omp parallel for schedule(static)
          for (int64_t r = 0; r < int64_t(n2); r++) vw[r] = float(wb[idx2[r]]);
        } else { pcopy(static_cast<uint8_t*>(WB.contents) + wbi * N, jobs[k].w_bytes, N); wbi++; }
      }
      uint8_t* ff = static_cast<uint8_t*>(FLF.contents);
      std::memset(ff, 0, size_t(ntf) * H);
      flag_points(idx2.data(), n2, W, ff);
      if (!sparse) for (auto& j : jobs) if (!j.w_vals) flag_dense(j.w_bytes, H, W, ff);
      flag_finish(ff, H, W, 1, int(g17.size()));
      int* pl = static_cast<int*>(PHL.contents); size_t o = 0;
      for (auto& l : lists) for (int v : l) pl[o++] = v;
      if (cell) {
        std::memcpy(RN.contents, rn.data(), rn.size());
        tile_flags(cm.data(), hl, wl, 2, int(ky.size()), static_cast<uint8_t*>(FL.contents));
      }
      std::copy(msel.begin(), msel.end(), static_cast<int*>(MSEL.contents));
    }
    // gather する位相の格子の行。疎な経路は、ぼかしが読む行 (FL の bit1) だけ
    int nrows = 0;
    {
      int* rows = static_cast<int*>(ROWS.contents);
      const uint8_t* fl = static_cast<const uint8_t*>(FL.contents);
      for (int y = 0; y < hl; y++) {
        bool use = !(sparse && cell);
        for (int t = 0; t < ntile && !use; t++) use = (fl[size_t(y) * ntile + t] & 2) != 0;
        if (use) rows[nrows++] = y;
      }
    }

    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    auto d1 = [&](int k, size_t n) { [e setComputePipelineState:g.pso[k]]; (void)n; };
    auto run1 = [&](size_t n) { if (n) [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; };
    auto zero = [&](id<MTLBuffer> b, size_t n) {
      uint32_t nn = uint32_t(n); d1(K_P_ZERO, n); [e setBuffer:b offset:0 atIndex:0]; [e setBytes:&nn length:4 atIndex:1]; run1(n);
    };
    // 分離型ぼかし（sep_sym と同じ核）。planes 面（面の間隔 stride）。uf なら fl の目印のタイルだけ
    auto blur = [&](id<MTLBuffer> src, id<MTLBuffer> tmp, id<MTLBuffer> dst, int w, int h, int mode, const std::vector<float>& bx, const std::vector<float>& by,
                    int planes, size_t stride, bool uf, int nt, id<MTLBuffer> fl) {
      P8 a{w, h, mode, int(bx.size()), uf ? 1 : 0, nt, int(stride), 0}, b{w, h, mode, int(by.size()), uf ? 1 : 0, nt, int(stride), 0};
      [e setComputePipelineState:g.pso[K_SS_ROW]]; [e setBuffer:src offset:0 atIndex:0]; [e setBuffer:tmp offset:0 atIndex:1];
      [e setBytes:&a length:sizeof a atIndex:2]; [e setBytes:bx.data() length:bx.size() * 4 atIndex:3]; [e setBuffer:fl offset:0 atIndex:4];
      [e dispatchThreads:MTLSizeMake((w + 3) / 4, h, planes) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      [e setComputePipelineState:g.pso[K_SS_COL]]; [e setBuffer:tmp offset:0 atIndex:0]; [e setBuffer:dst offset:0 atIndex:1];
      [e setBytes:&b length:sizeof b atIndex:2]; [e setBytes:by.data() length:by.size() * 4 atIndex:3]; [e setBuffer:fl offset:0 atIndex:4];
      [e dispatchThreads:MTLSizeMake((w + 3) / 4, h, planes) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    };
    // 等倍のぼかし：flag の無いタイルは書かれないので、先に 0 にする
    auto blur_full = [&](id<MTLBuffer> src, id<MTLBuffer> dst) { zero(dst, N); blur(src, T, dst, W, H, 1, g17, g17, 1, 0, true, ntf, FLF); };
    const uint32_t un = uint32_t(N), u2 = uint32_t(n2), us = uint32_t(nsites);
    // 位相の格子の抜き出し (sh・sw・sw0 の 3 面 → dst)。続けて 3 面を cell 付きでぼかし (gaussian_blur_r101、REFLECT_101) NUM の位相の 3 面に置く。中間は T (3·nl ≤ N)
    auto phases = [&](id<MTLBuffer> sh, id<MTLBuffer> sw, id<MTLBuffer> sw0, id<MTLBuffer> dst) {
      for (int ph = 0; ph < nph; ph++) {
        PP d{W, wl, hl, P, ph / P, ph % P, int(nl), 0};
        const int sz[3] = {ws, hs, ds};
        [e setComputePipelineState:g.pso[ds == 1 ? K_P_GATHER : K_P_GATHER_DS]]; [e setBuffer:sh offset:0 atIndex:0]; [e setBuffer:sw offset:0 atIndex:1]; [e setBuffer:sw0 offset:0 atIndex:2];
        [e setBuffer:dst offset:0 atIndex:3]; [e setBytes:&d length:sizeof d atIndex:4];
        if (ds > 1) [e setBytes:sz length:sizeof sz atIndex:5];
        [e setBuffer:ROWS offset:0 atIndex:6];
        if (nrows) [e dispatchThreads:MTLSizeMake(wl, nrows, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        // blur は src→tmp→dst。dst は NUM の位相 ph の 3 面（連続）。stride=nl
        P8 a{wl, hl, 2, int(kx.size()), cell ? 1 : 0, ntile, int(nl), 0}, b{wl, hl, 2, int(ky.size()), cell ? 1 : 0, ntile, int(nl), 0};
        [e setComputePipelineState:g.pso[K_SS_ROW]]; [e setBuffer:dst offset:0 atIndex:0]; [e setBuffer:T offset:0 atIndex:1];
        [e setBytes:&a length:sizeof a atIndex:2]; [e setBytes:kx.data() length:kx.size() * 4 atIndex:3]; [e setBuffer:FL offset:0 atIndex:4];
        [e dispatchThreads:MTLSizeMake((wl + 3) / 4, hl, 3) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [e setComputePipelineState:g.pso[K_SS_COL]]; [e setBuffer:T offset:0 atIndex:0]; [e setBuffer:NUM offset:size_t(ph) * 3 * nl * 4 atIndex:1];
        [e setBytes:&b length:sizeof b atIndex:2]; [e setBytes:ky.data() length:ky.size() * 4 atIndex:3]; [e setBuffer:FL offset:0 atIndex:4];
        [e dispatchThreads:MTLSizeMake((wl + 3) / 4, hl, 3) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      }
    };
    // 位相の平均
    auto means = [&] {
      zero(M, 4 * nl);
      size_t po = 0;
      for (int sel = 0; sel < 4; sel++) {
        const int cnt = int(lists[sel].size());
        if (cnt || sel < 3) {
          PP d{wl, hl, cnt, int(nl), cell ? 1 : 0, 0, 0, 0};
          [e setComputePipelineState:g.pso[K_P_MEAN]]; [e setBuffer:NUM offset:0 atIndex:0]; [e setBuffer:PHL offset:po * 4 atIndex:1]; [e setBuffer:M offset:size_t(sel) * nl * 4 atIndex:2];
          [e setBuffer:RN offset:0 atIndex:3]; [e setBytes:&d length:sizeof d atIndex:4];
          if ((bycol && sel < 3) || (!bycol && sel == 3)) [e dispatchThreads:MTLSizeMake(wl, hl, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        po += cnt;
      }
    };
    if (sparse) {
      // Z・WP・W0 は idx2 の外が常に 0 (最初に 1 回だけ全面を 0 にし、以降は idx2 の位置だけ上書きする)。Y のぼかし結果は idx2 の点だけを読む
      auto blurZ = [&] { blur(Z, T, Y, W, H, 1, g17, g17, 1, 0, true, ntf, FLF); };
      auto points = [&](int k_, std::initializer_list<std::pair<id<MTLBuffer>, size_t>> bufs) {
        [e setComputePipelineState:g.pso[k_]];
        int i = 0;
        for (const auto& b : bufs) [e setBuffer:b.first offset:b.second atIndex:i++];
        [e setBytes:&u2 length:4 atIndex:i];
        run1(n2);
      };
      zero(Z, N); zero(WP, N); zero(W0_, N);
      points(K_P_SCATTER1, {{Z, 0}, {IDX, 0}});
      blurZ();
      points(K_P_SITES, {{Y, 0}, {IDX, 0}, {BINVP, 0}});   // BINV[r]＝blur(invf)[idx2[r]]
      for (int k = 0; k < njobs; k++) {
        const size_t oj = size_t(k) * n2 * 4;
        points(K_P_SCATTER, {{Z, 0}, {IDX, 0}, {VA, oj}});
        blurZ();
        points(K_P_HH_PT, {{IDX, 0}, {Y, 0}, {BINVP, 0}, {VA, oj}, {HHP, 0}, {Z, 0}});
        blurZ();
        points(K_P_W_PT, {{IDX, 0}, {Y, 0}, {VW, oj}, {HHP, 0}, {WP, 0}, {W0_, 0}, {Z, 0}});
        // NUM は目印のタイルにしか書かれず、ジョブごとに同じ目印なので 0 埋めは 1 回
        if (k == 0) zero(NUM, size_t(nph) * 3 * nl);
        phases(Z, WP, W0_, Y);
        means();
        PP d{W, ws, hs, P, ds, int(nl), cell ? 1 : 0, wl};
        [e setComputePipelineState:g.pso[K_P_POINT_OUT]]; [e setBuffer:SITES offset:0 atIndex:0]; [e setBuffer:NUM offset:0 atIndex:1]; [e setBuffer:M offset:0 atIndex:2];
        [e setBuffer:RN offset:0 atIndex:3]; [e setBuffer:MSEL offset:0 atIndex:4]; [e setBuffer:RES offset:size_t(k) * nsites * 4 atIndex:5];
        [e setBytes:&d length:sizeof d atIndex:6]; [e setBytes:&hl length:4 atIndex:7]; [e setBytes:&us length:4 atIndex:8]; run1(nsites);
      }
    } else {
      // invf（idx2 の指示面）と binv＝blur_s2(invf)（全画素、cell なし、境界 REFLECT）
      zero(invf, N);
      d1(K_P_SCATTER1, 0); [e setBuffer:invf offset:0 atIndex:0]; [e setBuffer:IDX offset:0 atIndex:1]; [e setBytes:&u2 length:4 atIndex:2]; run1(n2);
      blur_full(invf, binv);
      for (int k = 0; k < njobs; k++) {
        // Af・w0 を作る
        zero(Af, N);
        d1(K_P_SCATTER, 0); [e setBuffer:Af offset:0 atIndex:0]; [e setBuffer:IDX offset:0 atIndex:1]; [e setBuffer:VA offset:size_t(k) * n2 * 4 atIndex:2]; [e setBytes:&u2 length:4 atIndex:3]; run1(n2);
        if (jobs[k].w_vals) {
          zero(W0_, N);
          d1(K_P_SCATTER, 0); [e setBuffer:W0_ offset:0 atIndex:0]; [e setBuffer:IDX offset:0 atIndex:1]; [e setBuffer:VW offset:size_t(k) * n2 * 4 atIndex:2]; [e setBytes:&u2 length:4 atIndex:3]; run1(n2);
        } else {
          size_t wbi = 0; for (int q = 0; q < k; q++) if (!jobs[q].w_vals) wbi++;
          d1(K_P_B2F, 0); [e setBuffer:WB offset:wbi * N atIndex:0]; [e setBuffer:W0_ offset:0 atIndex:1]; [e setBytes:&un length:4 atIndex:2]; run1(N);
        }
        // nblur と hh：X1 = Af·invf → blur_s2 → X3、hh = (Af − X3/max(binv,1e-8))·invf → X1
        d1(K_P_MUL, 0); [e setBuffer:Af offset:0 atIndex:0]; [e setBuffer:invf offset:0 atIndex:1]; [e setBuffer:X1 offset:0 atIndex:2]; [e setBytes:&un length:4 atIndex:3]; run1(N);
        blur_full(X1, X3);
        d1(K_P_HH, 0); [e setBuffer:Af offset:0 atIndex:0]; [e setBuffer:X3 offset:0 atIndex:1]; [e setBuffer:binv offset:0 atIndex:2]; [e setBuffer:invf offset:0 atIndex:3];
        [e setBuffer:X1 offset:0 atIndex:4]; [e setBytes:&un length:4 atIndex:5]; run1(N);
        // psync：w = w0 / max(blur_s2(h²), 1e-12)
        d1(K_P_SQ, 0); [e setBuffer:X1 offset:0 atIndex:0]; [e setBuffer:X3 offset:0 atIndex:1]; [e setBytes:&un length:4 atIndex:2]; run1(N);
        blur_full(X3, Af);
        d1(K_P_WDIV, 0); [e setBuffer:W0_ offset:0 atIndex:0]; [e setBuffer:Af offset:0 atIndex:1]; [e setBuffer:X3 offset:0 atIndex:2]; [e setBytes:&un length:4 atIndex:3]; run1(N);
        // 位相ごとに 3 面を抜き出して cell 付きでぼかし、平均する (抜き出し先は Af)
        zero(NUM, size_t(nph) * 3 * nl);
        phases(X1, X3, W0_, Af);
        means();
        // 出力（Af を出力の面に使う。全面 0 から）
        zero(Af, N);
        for (int ph = 0; ph < nph; ph++) {
          // ds＞1：引き算まで縮めた格子で行って T に置き、p_up で戻す
          PP d = ds == 1 ? PP{W, ws, hs, P, ph / P, ph % P, int(nl), cell ? 1 : 0} : PP{wl, wl, hl, 1, 0, 0, int(nl), cell ? 1 : 0};
          [e setComputePipelineState:g.pso[K_P_OUT]]; [e setBuffer:NUM offset:size_t(ph) * 3 * nl * 4 atIndex:0]; [e setBuffer:M offset:size_t(msel[ph]) * nl * 4 atIndex:1];
          [e setBuffer:ds == 1 ? Af : T offset:0 atIndex:2]; [e setBuffer:RN offset:0 atIndex:3]; [e setBytes:&d length:sizeof d atIndex:4];
          [e dispatchThreads:MTLSizeMake(d.b, d.c, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          if (ds > 1) {
            PP u{W, ws, hs, P, ph / P, ph % P, 0, 0};
            const int sz[3] = {wl, hl, ds};
            [e setComputePipelineState:g.pso[K_P_UP]]; [e setBuffer:T offset:0 atIndex:0]; [e setBuffer:Af offset:0 atIndex:1];
            [e setBytes:&u length:sizeof u atIndex:2]; [e setBytes:sz length:sizeof sz atIndex:3];
            [e dispatchThreads:MTLSizeMake(ws, hs, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          }
        }
        d1(K_P_SITES, 0); [e setBuffer:Af offset:0 atIndex:0]; [e setBuffer:SITES offset:0 atIndex:1]; [e setBuffer:RES offset:size_t(k) * nsites * 4 atIndex:2]; [e setBytes:&us length:4 atIndex:3]; run1(nsites);
      }
    }
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
      why = std::string("Metal command failed: ") + first_line(cb.error);
      return false;
    }
    g_psync_gpu += cb.GPUEndTime - cb.GPUStartTime;
    for (int k = 0; k < njobs; k++) std::memcpy(jobs[k].res, static_cast<const float*>(RES.contents) + size_t(k) * nsites, nsites * 4);
  }
  g_psync_wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
  g_psync_calls++;
  return true;
}

}  // namespace v10l
}  // namespace libraw_enhanced
