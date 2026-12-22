// V10L 段 1 ピラミッドの Metal 版（highlight_v10l_metal.h）。CPU 版（highlight_v10l_ops.cpp の blur_s2・resize_area・resize_linear と
// stage1.cpp の pyramid）の演算順を FMA まで合わせる。このファイルは -ffp-contract=off・fast-math 無しで作る（setup.py・CMakeLists.txt）。
// シェーダーは本ファイルに埋め込む（実行時の探索が要らない）。既存の gpu_accelerator とは別のライブラリ（fastMathEnabled=NO）。
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

#include "highlight_v10l_metal.h"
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

// INTER_LINEAR。a=sw b=sh c=dw d=dh e=xmax f=vec_end g=special(0/1) h=dx_end
kernel void lin_up(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant P8& d [[buffer(2)]],
                   device const Lin* xt [[buffer(3)]], device const Lin* yt [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
  const int sw = d.a, sh = d.b, dw = d.c, dh = d.d, dx = int(g.x), dy = int(g.y);
  if (dx >= dw || dy >= dh) return;
  device const float* s = src + size_t(g.z) * sw * sh;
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
  dst[size_t(g.z) * dw * dh + size_t(dy) * dw + dx] = o;
}

// 混合。a=w b=h c=np d=top(1 なら up 無し)。S：np 面（0 が A）、up：np 面、out：np 面
kernel void combine(device const float* S [[buffer(0)]], device const float* up [[buffer(1)]], device float* out [[buffer(2)]],
                    constant P8& d [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= d.a || int(g.y) >= d.b) return;
  const size_t n = size_t(d.a) * d.b, p = size_t(g.y) * d.a + g.x;
  const int np = d.c, nch = np - 1;
  const float Al = S[p];
  const float c = 1.0f * min(max(Al / 0.05f, 0.f), 1.f);
  const float den = max(Al, 1e-12f);
  for (int i = 0; i < np; i++) {
    const float nw = (i < nch) ? S[(i + 1) * n + p] / den : 1.0f;
    const float t = c * nw;
    out[i * n + p] = d.d ? t : (t + (1.f - c) * up[i * n + p]);
  }
}
)MSL";

struct P8 { int a, b, c, d, e, f, g, h; };

enum { K_PREMUL, K_BLUR_ROW, K_BLUR_COL, K_AREA_INT, K_AREA_GEN, K_LIN_UP, K_COMBINE, K_COUNT };
const char* const kNames[K_COUNT] = {"premul", "blur_row", "blur_col", "area_int", "area_gen", "lin_up", "combine"};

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
    id<MTLLibrary> lib = [c.dev newLibraryWithSource:[NSString stringWithUTF8String:kSource] options:o error:&e];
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

}  // namespace

bool pyramid_metal(const std::vector<const float*>& in, int H, int W, const std::vector<int64_t>& idx,
                   std::vector<std::vector<double>>& q, std::string& why) {
  Ctx& g = ctx();
  if (!g.err.empty()) { why = g.err; return false; }
  const int np = int(in.size());
  @autoreleasepool {
    std::vector<int> hs(N_LEVELS), ws(N_LEVELS);
    std::vector<size_t> soff(N_LEVELS + 1);
    {
      int h = H, w = W; size_t tot = 0;
      for (int l = 0; l < N_LEVELS; l++) { hs[l] = h; ws[l] = w; soff[l] = tot; tot += size_t(np) * h * w; h = (h + 1) / 2; w = (w + 1) / 2; }
      soff[N_LEVELS] = tot;
    }
    const size_t n0 = size_t(H) * W;
    const size_t plane_bytes = size_t(np) * n0 * 4;
    id<MTLBuffer> A = [g.dev newBufferWithLength:plane_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> B = [g.dev newBufferWithLength:plane_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> T = [g.dev newBufferWithLength:plane_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> S = [g.dev newBufferWithLength:soff[N_LEVELS] * 4 options:MTLResourceStorageModeShared];
    if (!A || !B || !T || !S) { why = "Metal buffer allocation failed"; return false; }
    for (int i = 0; i < np; i++) std::memcpy(static_cast<float*>(A.contents) + size_t(i) * n0, in[i], n0 * 4);

    // 係数表（ops.cpp と同じ関数）。l は縮小 l→l+1 と拡大 l+1→l の両方に使う
    struct Lv { bool is_int = false; P8 pa{}; id<MTLBuffer> xoff, xsi, xal, yoff, ysi, yal, lx, ly; P8 pl{}; };
    std::vector<Lv> tb(N_LEVELS);
    auto mkbuf = [&](const void* d, size_t n) { return [g.dev newBufferWithBytes:d length:std::max<size_t>(n, 4) options:MTLResourceStorageModeShared]; };
    for (int l = 0; l + 1 < N_LEVELS; l++) {
      Lv& t = tb[l];
      const int h = hs[l], w = ws[l], dh = hs[l + 1], dw = ws[l + 1];
      const double sx = double(w) / dw, sy = double(h) / dh;
      const int isx = int(sx), isy = int(sy);
      t.is_int = std::abs(sx - isx) < 2.220446049250313e-16 && std::abs(sy - isy) < 2.220446049250313e-16;
      if (t.is_int) t.pa = {w, h, dw, dh, isx, isy, 0, 0};
      else {
        t.pa = {w, h, dw, dh, (dw - 1) & ~3, 0, 0, 0};
        std::vector<int> xo, xs, yo, ys; std::vector<float> xa, ya;
        csr(area_tab(w, dw, sx), dw, xo, xs, xa); csr(area_tab(h, dh, sy), dh, yo, ys, ya);
        t.xoff = mkbuf(xo.data(), xo.size() * 4); t.xsi = mkbuf(xs.data(), xs.size() * 4); t.xal = mkbuf(xa.data(), xa.size() * 4);
        t.yoff = mkbuf(yo.data(), yo.size() * 4); t.ysi = mkbuf(ys.data(), ys.size() * 4); t.yal = mkbuf(ya.data(), ya.size() * 4);
      }
      const int sh2 = dh, sw2 = dw;  // 拡大元（l+1）
      int xmax = 0; auto xt = linear_tab(sw2, w, &xmax); auto yt = linear_tab(sh2, h, nullptr);
      t.lx = mkbuf(xt.data(), xt.size() * sizeof(Lin)); t.ly = mkbuf(yt.data(), yt.size() * sizeof(Lin));
      const bool special = w == 2 * sw2 && h == 2 * sh2 && sw2 >= 2;
      t.pl = {sw2, sh2, w, h, xmax, (xmax / 4) * 4, special ? 1 : 0, std::min(w, 8 * ((sw2 - 2) / 4) + 1)};
    }
    static const std::vector<float> ker = gaussian_kernel_f32(17, 2.0);

    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    auto disp = [&](int x, int y, int z) { [e dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)]; };
    { P8 d{W, H, np, 0, 0, 0, 0, 0}; [e setComputePipelineState:g.pso[K_PREMUL]]; [e setBuffer:A offset:0 atIndex:0]; [e setBytes:&d length:sizeof d atIndex:1]; disp(W, H, 1); }
    id<MTLBuffer> cur = A, oth = B;
    for (int l = 0; l < N_LEVELS; l++) {
      const int h = hs[l], w = ws[l]; const size_t so = soff[l] * 4;
      P8 d{w, h, np, 0, 0, 0, 0, 0};
      [e setComputePipelineState:g.pso[K_BLUR_ROW]]; [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:T offset:0 atIndex:1];
      [e setBytes:&d length:sizeof d atIndex:2]; [e setBytes:ker.data() length:17 * 4 atIndex:3]; disp(w, h, np);
      [e setComputePipelineState:g.pso[K_BLUR_COL]]; [e setBuffer:T offset:0 atIndex:0]; [e setBuffer:S offset:so atIndex:1];
      [e setBytes:&d length:sizeof d atIndex:2]; [e setBytes:ker.data() length:17 * 4 atIndex:3]; disp(w, h, np);
      if (l + 1 < N_LEVELS) {
        Lv& t = tb[l];
        if (t.is_int) {
          [e setComputePipelineState:g.pso[K_AREA_INT]]; [e setBuffer:S offset:so atIndex:0]; [e setBuffer:oth offset:0 atIndex:1];
          [e setBytes:&t.pa length:sizeof(P8) atIndex:2];
        } else {
          [e setComputePipelineState:g.pso[K_AREA_GEN]]; [e setBuffer:S offset:so atIndex:0]; [e setBuffer:oth offset:0 atIndex:1];
          [e setBytes:&t.pa length:sizeof(P8) atIndex:2];
          [e setBuffer:t.xoff offset:0 atIndex:3]; [e setBuffer:t.xsi offset:0 atIndex:4]; [e setBuffer:t.xal offset:0 atIndex:5];
          [e setBuffer:t.yoff offset:0 atIndex:6]; [e setBuffer:t.ysi offset:0 atIndex:7]; [e setBuffer:t.yal offset:0 atIndex:8];
        }
        disp(t.pa.c, t.pa.d, np);
        std::swap(cur, oth);
      }
    }
    id<MTLBuffer> Qc = cur, Qo = (cur == A) ? B : A;
    for (int l = N_LEVELS - 1; l >= 0; l--) {
      const int h = hs[l], w = ws[l]; const size_t so = soff[l] * 4;
      if (l != N_LEVELS - 1) {
        Lv& t = tb[l];
        [e setComputePipelineState:g.pso[K_LIN_UP]]; [e setBuffer:Qc offset:0 atIndex:0]; [e setBuffer:T offset:0 atIndex:1];
        [e setBytes:&t.pl length:sizeof(P8) atIndex:2]; [e setBuffer:t.lx offset:0 atIndex:3]; [e setBuffer:t.ly offset:0 atIndex:4];
        disp(w, h, np);
      }
      P8 d{w, h, np, l == N_LEVELS - 1 ? 1 : 0, 0, 0, 0, 0};
      id<MTLBuffer> dst = (l == N_LEVELS - 1) ? Qc : Qo;
      [e setComputePipelineState:g.pso[K_COMBINE]]; [e setBuffer:S offset:so atIndex:0]; [e setBuffer:T offset:0 atIndex:1];
      [e setBuffer:dst offset:0 atIndex:2]; [e setBytes:&d length:sizeof d atIndex:3]; disp(w, h, 1);
      if (l != N_LEVELS - 1) std::swap(Qc, Qo);
    }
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

}  // namespace v10l
}  // namespace libraw_enhanced
