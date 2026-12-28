// V10L 段 B1：段 1 と post。-ffp-contract=off（FMA 無し）・fast-math 無しが前提（FMA は ops 側で明示した所だけ）。
// 式・定数・型は tools/highlight_recovery/v10l/ref.py。numpy の f32/f64 の使い分けを同じにしてある（設計 5.16）。
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#ifdef __FAST_MATH__
#error "highlight_v10l_stage1.cpp must be compiled without fast-math"
#endif
#include "highlight_v10l_stage1.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>

#include "highlight_v10l_ops.h"
#ifdef __APPLE__
#include <iostream>
#include "highlight_v10l_metal.h"
#endif

namespace libraw_enhanced {
namespace v10l {
namespace {

using Plane = std::vector<float>;
constexpr double EPS = 1e-6;
constexpr int Q_E = 4, N_LEVELS = 9;
constexpr double SIG_CHI = 0.15, FLOOR = 1e-3, A0 = 0.05;
constexpr float P_BRIGHT_F = 3.0f;
constexpr double P_BRIGHT = 3.0;
#ifdef __APPLE__
static_assert(Q_E == V10L_Q_E && P_BRIGHT_F == V10L_P_BRIGHT_F, "GPU の pow4・pow3 は指数 4・3 の専用実装（highlight_v10l_metal_cr.h）");
#endif
constexpr int RAD_E = 3;
// 5.13b 格子の直し（ref.py と同じく sep_e でぼかす、LATTICE_CONF）
constexpr float LATTICE_CONF = 0.25f;

struct Timer {
  std::vector<std::pair<std::string, double>>* out;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  explicit Timer(std::vector<std::pair<std::string, double>>* o) : out(o) {}
  void lap(const char* name) {
    auto t1 = std::chrono::steady_clock::now();
    out->emplace_back(name, std::chrono::duration<double>(t1 - t0).count());
    t0 = t1;
  }
};

Plane sepe(const Plane& a, int H, int W) {
  Plane o(a.size());
  sep_e(a.data(), H, W, o.data());
  return o;
}
Plane blur(const Plane& a, int H, int W) {
  Plane o(a.size());
  blur_s2(a.data(), H, W, o.data());
  return o;
}

#ifdef __APPLE__
// 段 1（own_place・share・源・分散・ピラミッド F/K/M）を GPU に置いたまま流すか。LIBRAW_ENHANCED_V10L_FRONT_METAL=0 でそこだけ CPU に戻す（計測用）
bool front_metal_on() {
  const char* e = std::getenv("LIBRAW_ENHANCED_V10L_FRONT_METAL");
  return !(e && e[0] == '0');
}
// テスト用：LIBRAW_ENHANCED_V10L_FRONT_FAIL=<段> でその段の GPU 処理を失敗させる（段＝start・share・var・pyr_fm・pyr_k。1 は start）。stage1 が GPU の結果を捨てて
// 最初から CPU 版で流し直し、結果が CPU 版とビット一致することを確かめる（tests/v10l/test_metal_front.py）
bool front_force_fail(const char* stage) {
  const char* e = std::getenv("LIBRAW_ENHANCED_V10L_FRONT_FAIL");
  if (!e || !e[0]) return false;
  return std::string(e) == stage || (std::string(e) == "1" && std::string(stage) == "start");
}
void log_front_unavailable(const char* what, const std::string& why) {
  static std::string logged;   // 同じ理由は 1 回だけ出す
  if (why != logged) { logged = why; std::cout << "[v10l] Metal " << what << " unavailable (" << why << "); using CPU" << std::endl; }
}
// post の sepE（delta_bar・lattice・spread）を Metal にするか。LIBRAW_ENHANCED_V10L_POST_METAL=0 でそこだけ CPU に戻す（計測用）
bool post_metal_on() {
  const char* e = std::getenv("LIBRAW_ENHANCED_V10L_POST_METAL");
  return !(e && e[0] == '0');
}
// post の点の計算（案 A の経路）も GPU（float-float）にするか。LIBRAW_ENHANCED_V10L_POST_F32=0 で CPU（double）に戻す。POST_METAL=0 でも戻る
bool post_f32_on() {
  const char* e = std::getenv("LIBRAW_ENHANCED_V10L_POST_F32");
  return post_metal_on() && !(e && e[0] == '0');
}
// テスト用：LIBRAW_ENHANCED_V10L_POST_FAIL=1 で post の Metal 処理を失敗させ、CPU 版に戻った結果が CPU 版とビット一致することを確かめる（tests/v10l/test_metal_post.py）
bool post_force_fail() {
  const char* e = std::getenv("LIBRAW_ENHANCED_V10L_POST_FAIL");
  return e && e[0] && e[0] != '0';
}
#endif

// sepE を np 面まとめて（疎）：fill(k, SparseSites&) が面 k の入力（位置と値。ほかは 0）を作り、sepE した結果の idx2 の位置の値を use(k, out[n2]) に渡す（out[r]＝idx2[r] の位置）。
// Metal：zero・書き込み・ぼかし・取り出しをすべて GPU で 1 コマンドバッファ（CPU の sep_e とビット一致、CPU は O(点数)）。失敗したら CPU で 1 面ずつ（密な面を作って sep_e）。
template <class Fill, class Use>
void sepe_sites(int np, int H, int W, const std::vector<int64_t>& idx2, Fill fill, Use use) {
  const size_t N = size_t(H) * W, n2 = idx2.size();
  std::vector<SparseSites> in(np);
  for (int k = 0; k < np; k++) fill(k, in[k]);
  RawVec<float> res;
#ifdef __APPLE__
  if (metal_enabled() && post_metal_on()) {
    std::string why;
    res.resize(n2 * np);
    if (post_force_fail()) why = "forced failure";
    else if (sepe_sparse_metal(np, H, W, idx2, in, res.data(), why)) {
      for (int k = 0; k < np; k++) use(k, res.data() + size_t(k) * n2);
      return;
    }
    log_front_unavailable("post sepE", why);
  }
#endif
  res.resize(n2);
  for (int k = 0; k < np; k++) {
    Plane a(N, 0.f);
    for (size_t j = 0; j < in[k].pos.size(); j++) a[in[k].pos[j]] = in[k].val[j];
    const Plane o = sepe(a, H, W);
    for (size_t r = 0; r < n2; r++) res[r] = o[idx2[r]];
    use(k, res.data());
  }
}
// idx2 の全サイトに val(r)（対象外は 0）を置く。push_back の直列走査を避ける（面の 0 に 0 を置くので入力は同じ）。
template <class Val>
void all_sites(const std::vector<int64_t>& idx2, SparseSites& s, Val val) {
  const int64_t n2 = int64_t(idx2.size());
  s.pos.resize(n2); s.val.resize(n2);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < n2; r++) { s.pos[r] = idx2[r]; s.val[r] = val(r); }
}
// post の 3 色（delta_bar・lattice・spread）
template <class Fill, class Use>
void sepe3(int H, int W, const std::vector<int64_t>& idx2, Fill fill, Use use) { sepe_sites(3, H, W, idx2, fill, use); }

// e（自色の隣）と d の 2 つの他チャンネル（ref の e = where(c==0,1,0)、d = where(c==2,1,2)）
inline void other_ch(int c, int& e, int& d) {
  e = (c == 0) ? 1 : 0;
  d = (c == 2) ? 1 : 2;
}

// ---------------------------------------------------------------- 5.4 φ（全画面 [3]）
void share_planes(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat, const Plane Ssat[3], Plane P[3]) {
  const size_t n = size_t(H) * W;
  for (int k = 0; k < 3; k++) {
    Plane a(n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) {
      const float v = std::max(m[i], 0.f);
      const bool al = label[i] == k;
      a[i] = v * float(al && !sat[i]);
    }
    Plane Sm = sepe(a, H, W);
    P[k].resize(n);
    const float sk = lv.s[k];
    const bool hk = lv.has[k];
    const float* Sk = Ssat[k].data();
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) {
      const float ss = hk ? Sk[i] * sk : 0.f;
      const float tot = Sm[i] + ss;
      P[k][i] = (tot > 1e-30f) ? Sm[i] / std::max(tot, 1e-30f) : 1.f;
    }
  }
}

// ---------------------------------------------------------------- 5.4 M_k
void own_place(const float* m, const uint8_t* label, int H, int W, const uint8_t* sat, Plane M[3]) {
  const size_t n = size_t(H) * W;
  const float lo = float(std::pow(EPS, double(Q_E)));
  Plane vq(n);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < int64_t(n); i++) vq[i] = std::pow(std::max(m[i], 0.f), float(Q_E));
  for (int k = 0; k < 3; k++) {
    Plane a(n), b(n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) {
      const bool me = label[i] == k && !sat[i];
      a[i] = vq[i] * float(me);
      b[i] = float(me);
    }
    Plane Sm = sepe(a, H, W), Nm = sepe(b, H, W);
    M[k].resize(n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++)
      M[k][i] = std::log(std::max(Sm[i] / std::max(Nm[i], 1e-8f), lo)) / float(Q_E);
  }
}

// ---------------------------------------------------------------- 5.6 ピラミッド
struct Pyr {
  std::vector<std::vector<double>> q;  // chans の idx での値
  std::vector<double> C;               // 確信度の面の idx での値
};

// in[0]＝a、in[1..]＝チャンネル。ref._pyramid(a, chans, idx)（fade なし）。sig の面は ref では使われないので作らない。
// use_metal：Metal 版（CPU 版とビット一致）を試す。使えなければログ 1 行で CPU 版に戻る。
Pyr pyramid(const std::vector<const float*>& in, int H, int W, const std::vector<int64_t>& idx, bool use_metal = false, bool* used_metal = nullptr) {
  const int nch = int(in.size()) - 1;
#ifdef __APPLE__
  if (use_metal) {
    std::vector<std::vector<double>> q;
    std::string why;
    if (pyramid_metal(in, H, W, idx, q, why)) {
      Pyr out;
      out.C = std::move(q[nch]);
      q.pop_back();
      out.q = std::move(q);
      if (used_metal) *used_metal = true;
      return out;
    }
    static std::string logged;  // 同じ理由は 1 回だけ出す
    if (why != logged) { logged = why; std::cout << "[v10l] Metal pyramid unavailable (" << why << "); using CPU" << std::endl; }
  }
#endif
  const float a0f = float(A0);
  std::vector<int> hs(N_LEVELS), ws(N_LEVELS);
  std::vector<std::vector<Plane>> S(N_LEVELS);
  {
    std::vector<Plane> P(nch + 1);
    const size_t n = size_t(H) * W;
    P[0].assign(in[0], in[0] + n);
    for (int i = 0; i < nch; i++) {
      P[i + 1].resize(n);
#pragma omp parallel for schedule(static)
      for (int64_t p = 0; p < int64_t(n); p++) P[i + 1][p] = in[0][p] * in[i + 1][p];
    }
    int h = H, w = W;
    for (int l = 0; l < N_LEVELS; l++) {
      hs[l] = h; ws[l] = w;
      S[l].resize(nch + 1);
      for (int i = 0; i <= nch; i++) S[l][i] = blur(P[i], h, w);
      if (l + 1 < N_LEVELS) {
        const int dh = (h + 1) / 2, dw = (w + 1) / 2;
        for (int i = 0; i <= nch; i++) {
          Plane r(size_t(dh) * dw);
          resize_area(S[l][i].data(), h, w, r.data(), dh, dw);
          P[i] = std::move(r);
        }
        h = dh; w = dw;
      }
    }
  }
  std::vector<Plane> Q;  // nch 本の chan と 1 本の「1」（確信度）
  for (int l = N_LEVELS - 1; l >= 0; l--) {
    const int h = hs[l], w = ws[l];
    const size_t n = size_t(h) * w;
    const Plane& Al = S[l][0];
    Plane c(n), den(n);
#pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < int64_t(n); p++) {
      c[p] = 1.0f * std::min(std::max(Al[p] / a0f, 0.f), 1.f);
      den[p] = std::max(Al[p], 1e-12f);
    }
    std::vector<Plane> Qn(nch + 1, Plane(n));
    std::vector<Plane> up;
    if (l != N_LEVELS - 1) {
      up.resize(nch + 1);
      for (int i = 0; i <= nch; i++) {
        up[i].resize(n);
        resize_linear(Q[i].data(), hs[l + 1], ws[l + 1], up[i].data(), h, w);
      }
    }
    for (int i = 0; i <= nch; i++) {
#pragma omp parallel for schedule(static)
      for (int64_t p = 0; p < int64_t(n); p++) {
        const float nw = (i < nch) ? S[l][i + 1][p] / den[p] : 1.0f;
        Qn[i][p] = (l == N_LEVELS - 1) ? c[p] * nw : c[p] * nw + (1.f - c[p]) * up[i][p];
      }
    }
    Q = std::move(Qn);
    S[l].clear(); S[l].shrink_to_fit();
  }
  Pyr out;
  out.q.assign(nch, std::vector<double>(idx.size()));
  out.C.resize(idx.size());
  for (size_t r = 0; r < idx.size(); r++) {
    for (int i = 0; i < nch; i++) out.q[i][r] = double(Q[i][idx[r]]);
    out.C[r] = double(Q[nch][idx[r]]);
  }
  return out;
}

// ---------------------------------------------------------------- 試作 P1（案 2 の時間の上限。絵は見ない）
// LIBRAW_ENHANCED_V10L_COARSE_TRUNC=1|2：全画面の own_place・源・分散・v0・F のピラミッドの代わりに、区画 2^L0 の粗い格子で源を作り、
// 段 L0 からピラミッドを回して ℓ_F を idx2 で双一次に読む（近くの帯なし）。GPU 版の経路だけ。
int coarse_trunc() {
  const char* e = std::getenv("LIBRAW_ENHANCED_V10L_COARSE_TRUNC");
  return (e && (e[0] == '1' || e[0] == '2') && !e[1]) ? e[0] - '0' : 0;
}

// 7 タップ σ1（_GE）の分離ぼかし、境界は REFLECT
Plane blur_ge_reflect(const Plane& a, int h, int w) {
  const std::vector<float>& k = sep_e_kernel();
  const int r = int(k.size()) / 2;
  auto ref = [](int p, int len) { while (p < 0 || p >= len) p = p < 0 ? -p - 1 : 2 * len - 1 - p; return p; };
  Plane t(a.size()), o(a.size());
#pragma omp parallel for schedule(static)
  for (int y = 0; y < h; y++) {
    const float* s = a.data() + size_t(y) * w;
    float* d = t.data() + size_t(y) * w;
    for (int j = -r; j <= r; j++) {
      const float c = k[j + r];
      const int x0 = std::min(std::max(-j, 0), w), x1 = std::max(std::min(w - j, w), x0);
      for (int x = x0; x < x1; x++) d[x] += c * s[x + j];
      for (int x = 0; x < x0; x++) d[x] += c * s[ref(x + j, w)];
      for (int x = x1; x < w; x++) d[x] += c * s[ref(x + j, w)];
    }
  }
#pragma omp parallel for schedule(static)
  for (int y = 0; y < h; y++) {
    float* d = o.data() + size_t(y) * w;
    for (int j = -r; j <= r; j++) {
      const float c = k[j + r];
      const float* s = t.data() + size_t(ref(y + j, h)) * w;
      for (int x = 0; x < w; x++) d[x] += c * s[x];
    }
  }
  return o;
}

float variance_v0(const float* a, const float* lvar, size_t N);

Pyr coarse_field(const float* m, const uint8_t* label, const uint8_t* sat, int H, int W, const SatLevels& lv, float lnfl, float ratio, int L0,
                 const std::vector<int64_t>& idx2, bool use_metal, Timer& tm) {
  const int g = 1 << L0;
  int hs = H, ws = W;
  for (int l = 0; l < L0; l++) { hs = (hs + 1) / 2; ws = (ws + 1) / 2; }
  const size_t n = size_t(hs) * ws;
  // D：区画の中心から d＝-3.5..3.5 の 8 タップ、exp(-d²/2)、画像の外は 0。最初のタップは区画の先頭＋off
  constexpr int NT = 8, PAD = 16;
  const int off = g / 2 - 4;
  float wt[NT], sum = 0;
  for (int t = 0; t < NT; t++) { const float d = float(t) - 3.5f; wt[t] = std::exp(-0.5f * d * d); sum += wt[t]; }
  for (int t = 0; t < NT; t++) wt[t] /= sum;

  Plane a(n), u(n), v(n);
  {
    RawVec<float> hor[6];   // num_k（0..2）、den_k（3..5）の行方向の結果 [H*ws]
    for (auto& p : hor) p.resize(size_t(H) * ws);
    std::vector<uint8_t> hd(size_t(H) * ws, 0);   // 行 y、区画 bx の列の範囲（±2）に sat があるか
#pragma omp parallel
    {
      std::vector<float> row(6 * size_t(W + 2 * PAD));
#pragma omp for schedule(static)
      for (int y = 0; y < H; y++) {
        std::fill(row.begin(), row.end(), 0.f);
        const size_t base = size_t(y) * W;
        for (int x = 0; x < W; x++) {
          const int k = label[base + x];
          if (sat[base + x] || k > 2) continue;
          float q = std::max(m[base + x], 0.f);
          q *= q;
          row[size_t(k) * (W + 2 * PAD) + PAD + x] = q * q;
          row[size_t(k + 3) * (W + 2 * PAD) + PAD + x] = 1.f;
        }
        for (int c = 0; c < 6; c++) {
          const float* s = row.data() + size_t(c) * (W + 2 * PAD) + PAD + off;
          float* d = hor[c].data() + size_t(y) * ws;
          for (int bx = 0; bx < ws; bx++) {
            float acc = 0;
            for (int t = 0; t < NT; t++) acc += wt[t] * s[bx * g + t];
            d[bx] = acc;
          }
        }
        for (int bx = 0; bx < ws; bx++)
          for (int x = std::max(bx * g - 2, 0); x < std::min(bx * g + g + 2, W); x++)
            if (sat[base + x]) { hd[size_t(y) * ws + bx] = 1; break; }
      }
    }
    const float lo = float(std::pow(EPS, double(Q_E)));
#pragma omp parallel
    {
      std::vector<float> acc(6 * size_t(ws));
      std::vector<uint8_t> dil(ws);
#pragma omp for schedule(static)
      for (int by = 0; by < hs; by++) {
        std::fill(acc.begin(), acc.end(), 0.f);
        std::fill(dil.begin(), dil.end(), 0);
        for (int t = 0; t < NT; t++) {
          const int y = by * g + off + t;
          if (y < 0 || y >= H) continue;
          for (int c = 0; c < 6; c++) {
            const float* s = hor[c].data() + size_t(y) * ws;
            float* d = acc.data() + size_t(c) * ws;
            for (int bx = 0; bx < ws; bx++) d[bx] += wt[t] * s[bx];
          }
        }
        for (int y = std::max(by * g - 2, 0); y < std::min(by * g + g + 2, H); y++)
          for (int bx = 0; bx < ws; bx++) dil[bx] |= hd[size_t(y) * ws + bx];
        for (int bx = 0; bx < ws; bx++) {
          float M[3];
          for (int k = 0; k < 3; k++)
            M[k] = std::log(std::max(acc[size_t(k) * ws + bx] / std::max(acc[size_t(k + 3) * ws + bx], 1e-8f), lo)) / float(Q_E);
          float t5 = std::numeric_limits<float>::infinity(), t4 = 0.f;
          for (int k = 0; k < 3; k++)
            if (lv.has[k]) { const float r = std::exp(M[k]) / lv.s[k]; t5 = std::min(t5, r); t4 = std::max(t4, r); }
          t5 *= ratio;
          const float tmv = std::min(t4, t5);
          const bool ok = !dil[bx] && M[0] > lnfl && M[1] > lnfl && M[2] > lnfl;
          const size_t i = size_t(by) * ws + bx;
          a[i] = ok ? std::pow(std::min(std::max(tmv, 0.f), 1.f), P_BRIGHT_F) : 0.f;
          u[i] = M[0] - M[1];
          v[i] = M[2] - M[1];
        }
      }
    }
  }
  tm.lap("coarse_src");

  Plane P0, P1(n), P2(n);
  {
    Plane B0 = blur_ge_reflect(a, hs, ws), B1, B2, B3;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) P1[i] = a[i] * u[i];
    B1 = blur_ge_reflect(P1, hs, ws);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) P1[i] = a[i] * v[i];
    B2 = blur_ge_reflect(P1, hs, ws);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) P1[i] = a[i] * (u[i] * u[i] + v[i] * v[i]);
    B3 = blur_ge_reflect(P1, hs, ws);
    Plane var(n), lvar(n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) {
      const float den = std::max(B0[i], 1e-12f);
      const float q1 = B1[i] / den, q2 = B2[i] / den;
      var[i] = std::max(B3[i] / den - q1 * q1 - q2 * q2, 1e-12f);
      lvar[i] = a[i] > 0.f ? std::log(var[i]) : 0.f;
    }
    const float v0 = variance_v0(a.data(), lvar.data(), n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) a[i] *= std::min(1.0f, v0 / var[i]);
    P0 = blur_ge_reflect(a, hs, ws);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) { u[i] *= a[i]; v[i] *= a[i]; }
    P1 = blur_ge_reflect(u, hs, ws);
    P2 = blur_ge_reflect(v, hs, ws);
  }
  tm.lap("coarse_var");

  // pyramid() は in[0] と in[i] の積を段の入力にするので、P̃ を P̃0 で割って渡す（積で P̃ に戻る）
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < int64_t(n); i++) {
    const float d = std::max(P0[i], 1e-30f);
    P1[i] /= d; P2[i] /= d;
  }
  // 双一次の 4 点。読む粗い画素だけを pyramid に頼む
  const size_t n2 = idx2.size();
  auto corners = [&](int64_t p, size_t c[4], float& fx, float& fy) {
    const float x = std::min(std::max((float(p % W) + 0.5f) / g - 0.5f, 0.f), float(ws - 1));
    const float y = std::min(std::max((float(p / W) + 0.5f) / g - 0.5f, 0.f), float(hs - 1));
    const int x0 = int(x), y0 = int(y), x1 = std::min(x0 + 1, ws - 1), y1 = std::min(y0 + 1, hs - 1);
    fx = x - x0; fy = y - y0;
    c[0] = size_t(y0) * ws + x0; c[1] = size_t(y0) * ws + x1; c[2] = size_t(y1) * ws + x0; c[3] = size_t(y1) * ws + x1;
  };
  std::vector<uint8_t> need(n, 0);
  for (size_t r = 0; r < n2; r++) {
    size_t c[4]; float fx, fy;
    corners(idx2[r], c, fx, fy);
    for (int j = 0; j < 4; j++) need[c[j]] = 1;
  }
  std::vector<int64_t> list;
  for (size_t i = 0; i < n; i++) if (need[i]) list.push_back(int64_t(i));
  const Pyr p = pyramid({P0.data(), P1.data(), P2.data()}, hs, ws, list, use_metal);
  Plane Q[3] = {Plane(n), Plane(n), Plane(n)};
  for (size_t j = 0; j < list.size(); j++) {
    Q[0][list[j]] = float(p.q[0][j]); Q[1][list[j]] = float(p.q[1][j]); Q[2][list[j]] = float(p.C[j]);
  }
  Pyr out;
  out.q.assign(2, std::vector<double>(n2));
  out.C.resize(n2);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < int64_t(n2); r++) {
    size_t c[4]; float fx, fy;
    corners(idx2[r], c, fx, fy);
    float val[3];
    for (int j = 0; j < 3; j++)
      val[j] = (1 - fy) * ((1 - fx) * Q[j][c[0]] + fx * Q[j][c[1]]) + fy * ((1 - fx) * Q[j][c[2]] + fx * Q[j][c[3]]);
    out.q[0][r] = val[0]; out.q[1][r] = val[1]; out.C[r] = val[2];
  }
  tm.lap("coarse_pyr");
  return out;
}

// ---------------------------------------------------------------- 5.9 _fill3
inline double fill3(double Ls, int c, const double Lo[3], const double Ph[3], const double lb[3]) {
  int e, d; other_ch(c, e, d);
  double a[3];
  for (int k = 0; k < 3; k++) a[k] = Lo[k] - lb[k];
  a[c] = Ls - lb[c];
  const double Lb = std::max(std::max(a[0], a[1]), a[2]);
  const double pe = Ph[e], pd = Ph[d];
  const double Lm = (pe * a[e] + pd * a[d]) / std::max(pe + pd, 1e-12);
  const double psi = 1 - (1 - pe) * (1 - pd);
  return psi * Lm + (1 - psi) * Lb + lb[c];
}

// ---------------------------------------------------------------- 5.11 N1L の縁の重み（付録 A.6）
inline float edge_w(int r2) {
  if (r2 <= 0 || r2 >= 9) return 0.f;
  float d;
  switch (r2) {
    case 1: d = 1.f; break; case 2: d = std::sqrt(2.f); break; case 4: d = 2.f; break;
    case 5: d = std::sqrt(5.f); break; case 8: d = std::sqrt(8.f); break;
    default: return 0.f;  // 3, 6, 7 は 5×5 の箱に存在しない
  }
  return std::min(std::max(1.f - d / float(RAD_E), 0.f), 1.f);
}

// 5.11 N1L（ref.smooth_fill_edge）。x＝[H*W]（sat のサイトの値を平滑化で置き換える）。l＝[n2,3]（f32）。
// 戻り＝idx2 の順の値（置き換えないサイトは x の値）。全面の複製は要る側（stage1）だけが作る。
std::vector<float> smooth_fill_edge(const Plane& x, const float* m, const uint8_t* label, int H, int W, const uint8_t* sat,
                                    const std::vector<int64_t>& idx2, const std::vector<float>& l) {
  const size_t N = size_t(H) * W, n2 = idx2.size();
  const float epsf = float(EPS);
  (void)N;
  // 値を読む点は idx2 だけなので、面（valid・lo・lam）は作らず idx2 の順の配列で持つ。den＝sepE(valid)、num＝sepE(lam·valid)（valid＝1 なので lam·1＝lam）
  std::vector<float> lo(n2), lam(n2), den(n2), num(n2);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < int64_t(n2); r++) {
    const int64_t p = idx2[r];
    lo[r] = l[r * 3 + (label[p] < 3 ? label[p] : 0)];
    lam[r] = std::exp(std::log(std::max(x[p], epsf)) - lo[r]);
  }
  sepe_sites(2, H, W, idx2, [&](int k, SparseSites& in) {
    all_sites(idx2, in, [&](int64_t r) { return k == 0 ? 1.f : lam[r]; });
  }, [&](int k, const float* out) { std::copy(out, out + n2, k == 0 ? den.begin() : num.begin()); });
  std::vector<float> v(n2);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < int64_t(n2); r++) {
    const int64_t p = idx2[r];
    v[r] = x[p];
    if (!sat[p] || !(den[r] > 1e-6f)) continue;
    const float xs = num[r] / std::max(den[r], 1e-8f) * std::exp(lo[r]);
    const float o = std::max(m[p], xs);
    // 縁の重み：5×5 の箱で非 sat サイトへの最小の r²
    const int y = int(p / W), xq = int(p % W);
    int best = 99;
    for (int dy = -2; dy <= 2; dy++)
      for (int dx = -2; dx <= 2; dx++) {
        const int yy = y + dy, xx = xq + dx;
        if (yy < 0 || yy >= H || xx < 0 || xx >= W || (dy == 0 && dx == 0)) continue;
        if (!sat[size_t(yy) * W + xx]) best = std::min(best, dy * dy + dx * dx);
      }
    const float w = edge_w(best);
    v[r] = std::max(m[p], w * o + (1.f - w) * x[p]);
  }
  return v;
}

}  // namespace

// テスト用：pyramid の Q を idx で読んだ値（in.size() 本、最後が確信度）。used_metal＝Metal 版で作ったか。
std::vector<std::vector<double>> pyramid_q(const std::vector<const float*>& in, int H, int W, const std::vector<int64_t>& idx,
                                           bool use_metal, bool* used_metal) {
  if (used_metal) *used_metal = false;
  Pyr p = pyramid(in, H, W, idx, use_metal, used_metal);
  p.q.push_back(std::move(p.C));
  return std::move(p.q);
}

FullPlanes make_shared_planes(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat) {
  FullPlanes S;
  const size_t n = size_t(H) * W;
  for (int k = 0; k < 3; k++) {
    Plane a(n), b(n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++) { a[i] = float(label[i] == k && sat[i]); b[i] = float(label[i] == k); }
    S.Ssat[k] = sepe(a, H, W);
    S.Slab[k] = sepe(b, H, W);
  }
  Plane P[3];
  share_planes(m, label, H, W, lv, sat, S.Ssat, P);
  for (int k = 0; k < 3; k++) S.Pf[k] = std::move(P[k]);
  return S;
}

namespace {
// 全面を idx2 の順の一覧にする。1 面ずつ写して全面を返す
SharedPlanes gather_shared(FullPlanes&& F, const std::vector<int64_t>& idx2) {
  SharedPlanes S;
  const int64_t n2 = int64_t(idx2.size());
  auto take = [&](Plane& full, Plane& out) {
    out.resize(n2);
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n2; r++) out[r] = full[idx2[r]];
    Plane().swap(full);
  };
  for (int k = 0; k < 3; k++) { take(F.Pf[k], S.pf2[k]); take(F.Ssat[k], S.ssat2[k]); take(F.Slab[k], S.slab2[k]); }
  return S;
}
}  // namespace

// ---------------------------------------------------------------- 段 1
namespace {
#ifdef __APPLE__
// sat を半径 r の箱（行→列、端は切る）で膨らませた画素の一覧（昇順）。limit 個を超えるなら空（呼び出し側は全面の経路を使う）
std::vector<uint32_t> dilated_sites(const uint8_t* sat, int H, int W, int r, size_t limit) {
  const size_t N = size_t(H) * W;
  std::vector<uint8_t> dil(N, 0);
  {
    std::vector<uint8_t> hd(N, 0);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++)
        for (int xx = std::max(x - r, 0); xx <= std::min(x + r, W - 1); xx++)
          if (sat[size_t(y) * W + xx]) { hd[size_t(y) * W + x] = 1; break; }
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++)
        for (int yy = std::max(y - r, 0); yy <= std::min(y + r, H - 1); yy++)
          if (hd[size_t(yy) * W + x]) { dil[size_t(y) * W + x] = 1; break; }
  }
  const int64_t BL = 1 << 16, nb = (int64_t(N) + BL - 1) / BL;
  std::vector<int64_t> off(nb + 1, 0);
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < nb; b++) {
    int64_t c = 0;
    for (int64_t i = b * BL; i < std::min<int64_t>(int64_t(N), (b + 1) * BL); i++) c += dil[i];
    off[b + 1] = c;
  }
  for (int64_t b = 0; b < nb; b++) off[b + 1] += off[b];
  std::vector<uint32_t> u;
  if (size_t(off[nb]) > limit) return u;
  u.resize(off[nb]);
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < nb; b++) {
    int64_t o = off[b];
    for (int64_t i = b * BL; i < std::min<int64_t>(int64_t(N), (b + 1) * BL); i++) if (dil[i]) u[o++] = uint32_t(i);
  }
  return u;
}
#endif

// GPU 版の途中の失敗（stage1 が最初から CPU 版で流し直す）
struct GpuFail { std::string why; };

// 分散の重み（5.6 の 4）の中央値 v0：a>0 の画素の log var（lvar、他は 0）を a を重みにヒストグラム（600 区間）に入れ、重みの中央値の区間の右端の exp。CPU 版・GPU 版で共通
float variance_v0(const float* a, const float* lvar, size_t N) {
  RawVec<float> lx; RawVec<double> lw;   // 下で全要素を書く
  {   // a>0 の画素を元の順に詰める（ブロックごとに数えて前置和）
    const int64_t BL = 1 << 16, nb = (int64_t(N) + BL - 1) / BL;
    std::vector<int64_t> off(nb + 1, 0);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nb; b++) {
      int64_t c = 0;
      for (int64_t i = b * BL; i < std::min<int64_t>(int64_t(N), (b + 1) * BL); i++) c += a[i] > 0.f;
      off[b + 1] = c;
    }
    for (int64_t b = 0; b < nb; b++) off[b + 1] += off[b];
    lx.resize(off[nb]); lw.resize(off[nb]);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nb; b++) {
      int64_t o = off[b];
      for (int64_t i = b * BL; i < std::min<int64_t>(int64_t(N), (b + 1) * BL); i++)
        if (a[i] > 0.f) { lx[o] = lvar[i]; lw[o] = double(a[i]); o++; }
    }
  }
  std::vector<double> hh; std::vector<float> ed;
  np_histogram_f32(lx.data(), lw.data(), int64_t(lx.size()), 600, hh, ed);
  const double total = np_sum(hh.data(), 600), target = 0.5 * total;
  double cum = 0; int k = 0;
  for (; k < 600; k++) { cum += hh[k]; if (cum >= target) break; }  // cumsum と searchsorted(left)
  if (k > 599) k = 599;
  return std::exp(ed[k + 1]);
}

// gpu_front：own_place から ピラミッド F/K/M まで GPU に置いたまま流す（CPU 版とビット一致。失敗したら GpuFail）。false で CPU の面の計算（ピラミッドは use_metal なら Metal）
Stage1Result stage1_run(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat, const float* bn, bool want_xp,
                        bool use_metal, bool gpu_front) {
  Stage1Result R;
  const size_t N = size_t(H) * W;
  Timer tm(&R.timings);
  {   // idx＝sat のサイト（昇順）。ブロックごとに数えて前置和
    const int64_t BL = 1 << 16, nb = (int64_t(N) + BL - 1) / BL;
    std::vector<int64_t> off(nb + 1, 0);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nb; b++) {
      int64_t c = 0;
      for (int64_t i = b * BL; i < std::min<int64_t>(int64_t(N), (b + 1) * BL); i++) c += sat[i] != 0;
      off[b + 1] = c;
    }
    for (int64_t b = 0; b < nb; b++) off[b + 1] += off[b];
    R.idx.resize(off[nb]);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nb; b++) {
      int64_t o = off[b];
      for (int64_t i = b * BL; i < std::min<int64_t>(int64_t(N), (b + 1) * BL); i++) if (sat[i]) R.idx[o++] = i;
    }
  }
  if (R.idx.empty()) { R.no_sat = true; return R; }
  R.no_sat = false;
  const size_t n = R.idx.size();
  const float epsf = float(EPS);

  // Ls、Lo、c
  RawVec<int> cc(n);
  RawVec<double> Ls(n), Lo(n * 3);   // 下で全要素を書く
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n; r++) {
    const int64_t p = R.idx[r];
    cc[r] = label[p];
    Ls[r] = double(std::log(std::max(m[p], epsf)));
    for (int k = 0; k < 3; k++) Lo[r * 3 + k] = double(std::log(std::max(bn[p * 3 + k], epsf)));
    Lo[r * 3 + cc[r]] = Ls[r];
  }
  tm.lap("setup");

  // 源 a の閾値（5.6 の 1〜2）
  double smax = -std::numeric_limits<double>::infinity(), smin = std::numeric_limits<double>::infinity();
  for (int k = 0; k < 3; k++) if (lv.has[k]) { smax = std::max(smax, double(lv.s[k])); smin = std::min(smin, double(lv.s[k])); }
  const float lnfl = float(std::log(FLOOR * smax));
  const float ratio = float(smax / smin);

#ifdef __APPLE__
  const int trunc = coarse_trunc();
  FrontGpuPtr fg;
  std::vector<uint32_t> U;   // GPU 版が共有の面を作る画素（空なら全面）
  if (gpu_front) {
    std::string why;
    if (front_force_fail("start")) throw GpuFail{"forced (LIBRAW_ENHANCED_V10L_FRONT_FAIL)"};
    fg = front_gpu_start(m, label, sat, H, W, lv.s, lv.has, lnfl, ratio, float(std::pow(EPS, double(Q_E))), why, trunc != 0);
    if (!fg) throw GpuFail{why};
    // own_place が GPU で走る間に、共有の面が要る画素を決める。半分を超える時は一覧にしても得が無いので全面（テスト用に環境変数で全面を強制できる）
    const char* full = std::getenv("LIBRAW_ENHANCED_V10L_FRONT_FULL");
    if (!(full && full[0] == '1')) U = dilated_sites(sat, H, W, int(sep_e_kernel().size() / 2), N / 2);
    if (!front_gpu_share(*fg, U, why)) throw GpuFail{why};
  }
#else
  const bool fg = false;
  (void)gpu_front;
#endif
  Plane Mf[3];
  if (!fg) own_place(m, label, H, W, sat, Mf);
  tm.lap("own_place");

  // φ と idx2。Pf は画素の一覧 u の順（u が null なら全画素）。at[r]＝idx2[r] の画素が Pf の何番目か（u が null なら空のまま＝idx2 そのもの）
  std::vector<int64_t> at;
  std::vector<size_t> pos(n);  // idx の idx2 での位置
  auto build_idx2 = [&](const float* Pf0, const float* Pf1, const float* Pf2, const uint32_t* u, size_t len) {
    const float* Pf[3] = {Pf0, Pf1, Pf2};
    // idx2：昇順（ブロックごとに数えて前置和）
    const int64_t BL = 1 << 16, nb = (int64_t(len) + BL - 1) / BL;
    auto pix = [&](size_t i) { return u ? size_t(u[i]) : i; };
    auto in2 = [&](size_t i) { return sat[pix(i)] || Pf0[i] < 1.f || Pf1[i] < 1.f || Pf2[i] < 1.f; };
    std::vector<int64_t> off(nb + 1, 0);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nb; b++) {
      int64_t c = 0;
      for (int64_t i = b * BL; i < std::min<int64_t>(int64_t(len), (b + 1) * BL); i++) c += in2(size_t(i));
      off[b + 1] = c;
    }
    for (int64_t b = 0; b < nb; b++) off[b + 1] += off[b];
    R.idx2.resize(off[nb]);
    if (u) at.resize(off[nb]);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nb; b++) {
      int64_t o = off[b];
      for (int64_t i = b * BL; i < std::min<int64_t>(int64_t(len), (b + 1) * BL); i++)
        if (in2(size_t(i))) {
          if (u) at[o] = i;
          R.idx2[o++] = int64_t(pix(size_t(i)));
        }
    }
    {
      size_t j = 0;
      for (size_t r = 0; r < n; r++) {
        while (R.idx2[j] < R.idx[r]) j++;
        pos[r] = j;
      }
    }
    R.phi.resize(n * 3);
    const std::vector<int64_t>& where = u ? at : R.idx2;
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < n; r++)
      for (int k = 0; k < 3; k++) R.phi[r * 3 + k] = double(Pf[k][where[pos[r]]]);
  };
#ifdef __APPLE__
  if (fg) {
    std::string why;
    const float* Pg[3];
    if (front_force_fail("share")) throw GpuFail{"forced (LIBRAW_ENHANCED_V10L_FRONT_FAIL)"};
    if (!front_gpu_wait_share(*fg, Pg, why)) throw GpuFail{why};
    build_idx2(Pg[0], Pg[1], Pg[2], U.empty() ? nullptr : U.data(), U.empty() ? N : U.size());
    // 共有の面は idx2 の位置だけ写して、GPU のバッファはここで返す
    front_gpu_take_shared(*fg, R.idx2, at, R.shared.ssat2, R.shared.slab2, R.shared.pf2);
    std::vector<uint32_t>().swap(U); std::vector<int64_t>().swap(at);
  } else
#endif
  {
    FullPlanes full = make_shared_planes(m, label, H, W, lv, sat);
    build_idx2(full.Pf[0].data(), full.Pf[1].data(), full.Pf[2].data(), nullptr, N);
    R.shared = gather_shared(std::move(full), R.idx2);
  }
  const size_t n2 = R.idx2.size();
  tm.lap("share");

  // ℓ_M（5.8）の入力（sat のサイトの値。F・K の結果に依らないので先に作る）：wM、a1、a2
  RawVec<float> mvals(3 * n);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n; r++) {
    const int c = cc[r];
    int e, d; other_ch(c, e, d);
    double t[3] = {Lo[r * 3], Lo[r * 3 + 1], Lo[r * 3 + 2]};
    t[c] = 0.5 * (Lo[r * 3 + e] + Lo[r * 3 + d]);
    double wM = R.phi[r * 3 + e] * R.phi[r * 3 + d];
    wM = wM * std::pow(std::min(1.0, std::exp(t[c] - Ls[r])), P_BRIGHT);
    mvals[r] = float(wM); mvals[n + r] = float(t[0] - t[1]); mvals[2 * n + r] = float(t[2] - t[1]);
  }

  Pyr pf, pk, pm;
  bool have_pm = false;
#ifdef __APPLE__
  if (fg) {
    // 源・分散は cb1b で GPU が済ませている。CPU は中央値 v0（a と log var を共有メモリから直接読む）
    std::string why;
    float v0 = 0;
    if (trunc) {
      pf = coarse_field(m, label, sat, H, W, lv, lnfl, ratio, trunc, R.idx2, use_metal, tm);
    } else {
      const float *ga, *glv;
      if (front_force_fail("var")) throw GpuFail{"forced (LIBRAW_ENHANCED_V10L_FRONT_FAIL)"};
      if (!front_gpu_wait_var(*fg, &ga, &glv, why)) throw GpuFail{why};
      tm.lap("source");
      v0 = variance_v0(ga, glv, N);
      tm.lap("variance");
    }
    std::vector<std::vector<double>> qF, qM;
    if (front_force_fail("pyr_fm")) throw GpuFail{"forced (LIBRAW_ENHANCED_V10L_FRONT_FAIL)"};
    if (!front_gpu_pyr_fm(*fg, v0, R.idx, R.idx2, mvals.data(), qF, qM, why)) throw GpuFail{why};
    if (!trunc) { pf.C = std::move(qF[2]); qF.pop_back(); pf.q = std::move(qF); }
    pm.C = std::move(qM[2]); qM.pop_back(); pm.q = std::move(qM);
    have_pm = true;
  } else
#endif
  {
    Plane a(N), u(N), v(N);
    {
      // far：5×5 の箱に sat が無い
      std::vector<uint8_t> hd(N, 0), dil(N, 0);
#pragma omp parallel for schedule(static)
      for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
          uint8_t any = 0;
          for (int dx = -2; dx <= 2; dx++) { int xx = x + dx; if (xx >= 0 && xx < W && sat[size_t(y) * W + xx]) { any = 1; break; } }
          hd[size_t(y) * W + x] = any;
        }
#pragma omp parallel for schedule(static)
      for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
          uint8_t any = 0;
          for (int dy = -2; dy <= 2; dy++) { int yy = y + dy; if (yy >= 0 && yy < H && hd[size_t(yy) * W + x]) { any = 1; break; } }
          dil[size_t(y) * W + x] = any;
        }
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < int64_t(N); i++) {
        float t5 = std::numeric_limits<float>::infinity(), t4 = 0.f;
        for (int k = 0; k < 3; k++)
          if (lv.has[k]) {
            const float r = std::exp(Mf[k][i]) / lv.s[k];
            t5 = std::min(t5, r);
            t4 = std::max(t4, r);
          }
        t5 *= ratio;
        const float tmv = std::min(t4, t5);
        const bool ok = !dil[i] && Mf[0][i] > lnfl && Mf[1][i] > lnfl && Mf[2][i] > lnfl;
        a[i] = ok ? std::pow(std::min(std::max(tmv, 0.f), 1.f), P_BRIGHT_F) : 0.f;
        u[i] = Mf[0][i] - Mf[1][i];
        v[i] = Mf[2][i] - Mf[1][i];
      }
    }
    Mf[0].clear(); Mf[0].shrink_to_fit(); Mf[1].clear(); Mf[1].shrink_to_fit(); Mf[2].clear(); Mf[2].shrink_to_fit();
    tm.lap("source");

    // 分散の重み（5.6 の 4）
    {
      Plane t(N), B0, B1, B2, B3;
      B0 = blur(a, H, W);
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < int64_t(N); i++) t[i] = a[i] * u[i];
      B1 = blur(t, H, W);
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < int64_t(N); i++) t[i] = a[i] * v[i];
      B2 = blur(t, H, W);
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < int64_t(N); i++) t[i] = a[i] * (u[i] * u[i] + v[i] * v[i]);
      B3 = blur(t, H, W);
      Plane var(N), lvar(N);
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < int64_t(N); i++) {
        const float den = std::max(B0[i], 1e-12f);
        const float q1 = B1[i] / den, q2 = B2[i] / den;
        var[i] = std::max(B3[i] / den - q1 * q1 - q2 * q2, 1e-12f);
        lvar[i] = a[i] > 0.f ? std::log(var[i]) : 0.f;
      }
      const float v0 = variance_v0(a.data(), lvar.data(), N);
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < int64_t(N); i++) a[i] *= std::min(1.0f, v0 / var[i]);
    }
    tm.lap("variance");

    // ℓ_F（5.6 の 5〜6）
    pf = pyramid({a.data(), u.data(), v.data()}, H, W, R.idx2, use_metal);
  }
  const std::vector<double>& C2 = pf.C;
  RawVec<double> lbb2(n2 * 3);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n2; r++) {
    const double Cs = std::max(C2[r], 1e-12);
    lbb2[r * 3 + 0] = pf.q[0][r] / Cs; lbb2[r * 3 + 1] = 0.0; lbb2[r * 3 + 2] = pf.q[1][r] / Cs;
  }
  tm.lap("pyramid_F");

  // κ（5.7）
  RawVec<float> kv(2 * n);   // wf、cfp
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n; r++) {
    int e, d; other_ch(cc[r], e, d);
    const double cf = std::min(1.0, C2[pos[r]]);
    const double dl = (Lo[r * 3 + e] - Lo[r * 3 + d]) - (lbb2[pos[r] * 3 + e] - lbb2[pos[r] * 3 + d]);
    const double chk = std::exp(-dl * dl / (2 * (SIG_CHI * SIG_CHI)));
    const double w = R.phi[r * 3 + e] * R.phi[r * 3 + d] * cf;
    kv[r] = float(w); kv[n + r] = float(chk);
  }
  bool k_done = false;
#ifdef __APPLE__
  if (fg) {
    std::string why;
    std::vector<std::vector<double>> qK;
    if (front_force_fail("pyr_k")) throw GpuFail{"forced (LIBRAW_ENHANCED_V10L_FRONT_FAIL)"};
    if (!front_gpu_pyr_k(*fg, kv.data(), qK, why)) throw GpuFail{why};
    fg.reset();   // 後半の CPU 計算の間 GPU の面（X・T・S など 40MP で約 1.9GB）を抱えない
    pk.C = std::move(qK[1]); qK.pop_back(); pk.q = std::move(qK);
    k_done = true;
  }
#endif
  if (!k_done) {
    Plane wf(N, 0.f), cfp(N, 0.f);
    for (size_t r = 0; r < n; r++) { wf[R.idx[r]] = kv[r]; cfp[R.idx[r]] = kv[n + r]; }
    pk = pyramid({wf.data(), cfp.data()}, H, W, R.idx2, use_metal);
  }
  RawVec<double> kap2(n2);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n2; r++) kap2[r] = pk.q[0][r] + (1 - pk.C[r]) * 0.0;
  tm.lap("pyramid_K");

  // ℓ_M（5.8）
  if (!have_pm) {
    Plane wm(N, 0.f), a1(N, 0.f), a2(N, 0.f);
    for (size_t r = 0; r < n; r++) { wm[R.idx[r]] = mvals[r]; a1[R.idx[r]] = mvals[n + r]; a2[R.idx[r]] = mvals[2 * n + r]; }
    pm = pyramid({wm.data(), a1.data(), a2.data()}, H, W, R.idx2, use_metal);
  }
  tm.lap("pyramid_M");
  // ℓ（5.9）
  R.l.resize(n2 * 3);
  RawVec<double> l2(n2 * 3);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n2; r++) {
    const double cm = std::max(pm.C[r], 1e-12);
    const double lM[3] = {pm.q[0][r] / cm, 0.0 / cm, pm.q[1][r] / cm};
    const double wF = kap2[r] * std::min(1.0, C2[r] / A0);
    for (int k = 0; k < 3; k++) {
      l2[r * 3 + k] = wF * lbb2[r * 3 + k] + (1 - wF) * lM[k];
      R.l[r * 3 + k] = float(l2[r * 3 + k]);
    }
  }
  // x と δ
  R.x.assign(m, m + N);
  R.delta.resize(n);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n; r++) {
    const int c = cc[r];
    int e, d; other_ch(c, e, d);
    const double* lb = &l2[pos[r] * 3];
    const double pr = fill3(Ls[r], c, &Lo[r * 3], &R.phi[r * 3], lb);
    const double lnx = std::max(Ls[r], pr);
    const float mv = m[R.idx[r]];
    R.x[R.idx[r]] = (pr > Ls[r]) ? std::max(float(std::exp(lnx)), mv) : mv;
    R.delta[r] = float(R.phi[r * 3 + e] * R.phi[r * 3 + d] * std::max(Ls[r] - pr, 0.0));
  }
  tm.lap("fill3");

  // N1L（5.11）
  if (want_xp) {
    const std::vector<float> v = smooth_fill_edge(R.x, m, label, H, W, sat, R.idx2, R.l);
    R.xp = R.x;
    for (size_t r = 0; r < v.size(); r++) R.xp[R.idx2[r]] = v[r];
  }
  tm.lap("n1l");
  return R;
}

}  // namespace

Stage1Result stage1(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat, const float* bn, bool want_xp, bool use_metal) {
#ifdef __APPLE__
  if (use_metal && front_metal_on()) {
    try {
      return stage1_run(m, label, H, W, lv, sat, bn, want_xp, use_metal, true);
    } catch (const GpuFail& f) {
      log_front_unavailable("stage1", f.why);   // GPU の結果は捨てて、最初から CPU 版（ピラミッドだけ Metal）で流し直す
    }
  }
#endif
  return stage1_run(m, label, H, W, lv, sat, bn, want_xp, use_metal, false);
}

// ---------------------------------------------------------------- 5.13d PD の埋め
namespace {
// ref.carrier の 1 点：c＝clip(φ_R+φ_G+φ_B−1, 0, 1)（f32）。Pf＝share_planes の結果。全面は作らず、読む点（idx2・sat のサイト）だけ求める。r＝idx2 の中の番号
inline float carrier_at(const Plane pf2[3], size_t r) { return std::min(std::max(((pf2[0][r] + pf2[1][r]) + pf2[2][r]) - 1.f, 0.f), 1.f); }
// ref._nblur：_blur(a·w) / max(_blur(w),1e-8)。bw＝_blur(w)（呼び出し側が持つ）
Plane nblur(const Plane& a, const Plane& w, const Plane& bw, int H, int W) {
  const size_t N = a.size();
  Plane t(N);
  for (size_t i = 0; i < N; i++) t[i] = a[i] * w[i];
  Plane b = blur(t, H, W);
  for (size_t i = 0; i < N; i++) b[i] = b[i] / std::max(bw[i], 1e-8f);
  return b;
}
// blur(idx2 の指示面)：fill_sync と post の PD の同期除去で同じもの
const Plane& binv_of(SharedPlanes& S, const std::vector<int64_t>& idx2, int H, int W) {
  if (S.Binv.empty()) {
    Plane invf(size_t(H) * W, 0.f);
    for (size_t r = 0; r < idx2.size(); r++) invf[idx2[r]] = 1.f;
    S.Binv = blur(invf, H, W);
  }
  return S.Binv;
}
// ref.fill_sync（飽和サイトの λ＝ln x−ℓ_c の同期成分を引く）。xb＝案 G の持ち上げ後の x。sites＝sat のサイト（昇順）。戻り＝sites の順の値。
std::vector<float> fill_sync(const Plane& xb, const float* m, const uint8_t* label, int H, int W, const uint8_t* sat,
                             const std::vector<int64_t>& idx2, const std::vector<int64_t>& sites, const std::vector<float>& l, SharedPlanes& S) {
  const size_t n2 = idx2.size();
  const float epsf = float(EPS);
  std::vector<float> lam(n2);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < int64_t(n2); r++) {
    const int64_t p = idx2[r];
    const float lown = l[r * 3 + (label[p] < 3 ? label[p] : 0)];
    lam[r] = (std::log(std::max(xb[p], epsf)) - lown) * 1.f;   // invf[p]＝1（idx2 のサイト）
  }
  std::vector<float> res(sites.size());   // Sx を読むのは sat のサイトだけ（need も同じ）
  std::vector<PsyncSyncJob> jobs{{lam.data(), nullptr, sat, res.data()}};
  psync_sync_batch(label, H, W, true, idx2, sites, sat, jobs, &S, metal_enabled());
#pragma omp parallel for schedule(static)
  for (int64_t j = 0; j < int64_t(sites.size()); j++) { const size_t i = size_t(sites[j]); res[j] = std::max(m[i], xb[i] * std::exp(-res[j])); }
  return res;
}
}  // namespace

bool psync_sync_batch(const uint8_t* label, int H, int W, bool bycol, const std::vector<int64_t>& idx2, const std::vector<int64_t>& sites,
                      const uint8_t* need, std::vector<PsyncSyncJob>& jobs, SharedPlanes* sh, bool use_metal, int ds) {
  const size_t N = size_t(H) * W, n2 = idx2.size();
  const int P = phase_period(label, H, W);
#ifdef __APPLE__
  const char* env_e = std::getenv("LIBRAW_ENHANCED_V10L_PSYNC_METAL");
  const bool env_off = env_e && env_e[0] == '0';   // 計測用：psync だけ CPU に戻す
  if (use_metal && !env_off && H >= P && W >= P && !jobs.empty() && !sites.empty()) {
    std::vector<PsyncMetalJob> mj;
    for (auto& j : jobs) mj.push_back({j.a_vals, j.w_vals, j.w_bytes, j.res});
    std::string why;
    if (psync_sync_metal(H, W, P, bycol, label, need, idx2, sites, mj, why, ds)) return true;
    static std::string logged;
    if (why != logged) { logged = why; std::cout << "[v10l] Metal psync unavailable (" << why << "); using CPU" << std::endl; }
  }
#endif
  Plane invf(N, 0.f);
  for (size_t r = 0; r < n2; r++) invf[idx2[r]] = 1.f;
  Plane loc;
  const Plane* binv;
  if (sh) binv = &binv_of(*sh, idx2, H, W);
  else { loc = blur(invf, H, W); binv = &loc; }
  Plane Af(N), w0(N), hh(N), S(N);
  for (auto& j : jobs) {
    std::fill(Af.begin(), Af.end(), 0.f);
    for (size_t r = 0; r < n2; r++) Af[idx2[r]] = j.a_vals[r];
    if (j.w_vals) { std::fill(w0.begin(), w0.end(), 0.f); for (size_t r = 0; r < n2; r++) w0[idx2[r]] = j.w_vals[r]; }
    else for (size_t i = 0; i < N; i++) w0[i] = float(j.w_bytes[i]);
    const Plane nb = nblur(Af, invf, *binv, H, W);
    for (size_t i = 0; i < N; i++) hh[i] = (Af[i] - nb[i]) * invf[i];
    psync(hh.data(), w0.data(), label, H, W, P, bycol, S.data(), need, ds);
    for (size_t k = 0; k < sites.size(); k++) j.res[k] = S[sites[k]];
  }
  return false;
}

PdFillResult pd_fill(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat, const float* bn,
                     const std::vector<int64_t>& idx2, const std::vector<float>& l, std::vector<float> x, SharedPlanes* sh) {
  PdFillResult R;
  const size_t N = size_t(H) * W, n2 = idx2.size();
  Timer tm(&R.timings);
  const float epsf = float(EPS);
  SharedPlanes loc;
  if (!sh) { loc = gather_shared(make_shared_planes(m, label, H, W, lv, sat), idx2); sh = &loc; }
  const Plane* Pf = sh->pf2;
  tm.lap("pd_share");
  // 案 G（ref.lift_measured）：同色の飽和サイトに囲まれた実測を持ち上げる（上げるだけ）
  Plane& xg = x;   // 持ち上げは m だけを読むので、受け取った面の上で行う
  R.moved.assign(N, 0);
  {
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++) {
      const int64_t p = idx2[r];
      if (sat[p]) continue;
      const int c = label[p];
      // wf（自色の Ssat/Slab から。読むのは idx2 の点だけなので全面は作らない）
      const float wfp = (c >= 0 && c < 3) ? std::min(std::max(sh->ssat2[c][r] / std::max(sh->slab2[c][r], 1e-8f) / LATTICE_CONF, 0.f), 1.f) : 0.f;
      const double Ls = double(std::log(std::max(m[p], epsf)));
      double Lo[3], Ph[3], lb[3];
      for (int k = 0; k < 3; k++) { Lo[k] = double(std::log(std::max(bn[p * 3 + k], epsf))); Ph[k] = double(Pf[k][r]); lb[k] = double(l[r * 3 + k]); }
      Lo[c] = Ls;
      const double pr = fill3(Ls, c, Lo, Ph, lb);
      const double up = std::exp(double(wfp) * std::max(pr - Ls, 0.0));
      xg[p] = float(double(m[p]) * up);
      if (up > 1.0) R.moved[p] = 1;
    }
  }
  tm.lap("pd_lift");
  const std::vector<float> xj = smooth_fill_edge(xg, m, label, H, W, sat, idx2, l);   // idx2 の順
  tm.lap("pd_n1l");
  // sat のサイト（昇順）と、その idx2 内の位置。idx2 は sat を含む（stage1）
  std::vector<int64_t> sites, at;
  for (size_t r = 0; r < n2; r++) if (sat[idx2[r]]) { sites.push_back(idx2[r]); at.push_back(int64_t(r)); }
  const std::vector<float> xs = fill_sync(xg, m, label, H, W, sat, idx2, sites, l, *sh);   // sites の順
  tm.lap("pd_fill_sync");
#pragma omp parallel for schedule(static)
  for (int64_t j = 0; j < int64_t(sites.size()); j++) {
    const int64_t i = sites[j];
    xg[i] = xj[at[j]] + carrier_at(Pf, size_t(at[j])) * (xs[j] - xj[at[j]]);
  }
  R.xd = std::move(x);
  tm.lap("pd_mix");
  return R;
}

// 5.14 L1 の 1 画素：u＝max((Y(V6s)−Y(P))/max(Σ W_k P_k q_k,1e-9), −1)、out_k＝P_k(1＋q_k·u)（Yb＝Y(V6s)、Pd＝P の f64）
inline void l1_luma(double Yb, const double* Pd, const double* q, double* out) {
  const double W3[3] = {0.2126, 0.7152, 0.0722};
  const double Yp = (Pd[0] * W3[0] + Pd[1] * W3[1]) + Pd[2] * W3[2];
  const double D = std::max(((Pd[0] * q[0]) * W3[0] + (Pd[1] * q[1]) * W3[1]) + (Pd[2] * q[2]) * W3[2], 1e-9);
  const double u = std::max((Yb - Yp) / D, -1.0);
  for (int k = 0; k < 3; k++) out[k] = Pd[k] * (1 + q[k] * u);
}

// 5.13c 案A（ref.py post_a と同じ式・順序）。ov は post_model の出力（f64、下限なし）、prv は π（自色の欄は実測 1／sat 0）。
// 戻り：R.P＝モデル（π≥1 は V6s）、R.V1＝L1 を 3 回かけた最終出力。idx2 の外は V6s のまま。
void post_case_a(const float* V6s, const float* m, const uint8_t* label, const uint8_t* sat, int H, int W, const std::vector<int64_t>& idx2,
                 RawVec<double>& ov, const RawVec<double>& prv, float* P, float* V1, Timer& tm, const SharedPlanes& S) {
  const size_t N = size_t(H) * W, n2 = idx2.size(), n3 = n2 * 3;
  auto ownsat = [&](size_t r, int k) { const int64_t p = idx2[r]; return label[p] == k && sat[p]; };
  RawVec<double> qv(n3), r6(n3), v(n3), pre(n3), Rall(n3), r0(n3), r1(n3), rM(n3), L(n3);   // 各配列は読む前に全要素を書く
  RawVec<float> den_(n3), c_(n3);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < int64_t(n2); r++) {
    const int64_t p = idx2[r];
    for (int k = 0; k < 3; k++) {
      r6[r * 3 + k] = double(V6s[p * 3 + k]);
      if (prv[r * 3 + k] >= 1) ov[r * 3 + k] = r6[r * 3 + k];
      qv[r * 3 + k] = 1 - std::min(std::max(prv[r * 3 + k], 0.0), 1.0);
      if (P) P[p * 3 + k] = float(ov[r * 3 + k]);
    }
  }
  // 広げる重み（den、c）は sat サイトだけで決まり、パスによらず同じ
  for (int k = 0; k < 3; k++) {
    const Plane& den = S.ssat2[k]; const Plane& dk = S.slab2[k];   // sepE(自色 k の sat)、sepE(自色 k)
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++) {
      den_[r * 3 + k] = den[r];
      c_[r * 3 + k] = std::min(std::max(den[r] / std::max(dk[r], 1e-8f) / LATTICE_CONF, 0.f), 1.f);
    }
  }
  tm.lap("a_coef");
  auto shortfall = [&](const RawVec<double>& x, RawVec<double>& out) {   // 自色 sat のサイトの ln max(m,x)−ln x
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++)
      for (int k = 0; k < 3; k++)
        out[r * 3 + k] = !ownsat(r, k) ? 0.0
            : std::max(std::log(std::max(std::max(double(m[idx2[r]]), x[r * 3 + k]), EPS)) - std::log(std::max(x[r * 3 + k], EPS)), 0.0);
  };
  auto spread = [&](const RawVec<double>& rs) {   // rs（自色 sat のサイトの値）を _sepE で広げて c をかけた R_k
    sepe3(H, W, idx2, [&](int k, SparseSites& nm) {
      all_sites(idx2, nm, [&](int64_t r) { return ownsat(r, k) ? float(rs[r * 3 + k]) : 0.f; });
    }, [&](int k, const float* num) {
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < int64_t(n2); r++) {
        const float d = den_[r * 3 + k];
        const float Rk = (d > 1e-8f) ? num[r] / d : 0.f;
        Rall[r * 3 + k] = double(c_[r * 3 + k] * Rk);
      }
    });
  };
  auto pre_of = [&](const RawVec<double>& rs) {   // o に rs を足したモデル（π≥1 は V6s）
    spread(rs);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n3); i++) pre[i] = (prv[i] >= 1) ? r6[i] : ov[i] * std::exp((1 - prv[i]) * Rall[i]);
  };
  auto l1 = [&](const RawVec<double>& x) {   // x を P として L1（own_floor なし）→ v
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++) {
      const int64_t p = idx2[r];
      const float* b = V6s + p * 3;
      double Pd[3], out[3]; float pf[3];
      for (int k = 0; k < 3; k++) { pf[k] = float(x[r * 3 + k]); Pd[k] = double(pf[k]); }
      if (b[0] == pf[0] && b[1] == pf[1] && b[2] == pf[2]) { for (int k = 0; k < 3; k++) v[r * 3 + k] = double(b[k]); continue; }
      const double Yb = (double(b[0]) * 0.2126 + double(b[1]) * 0.7152) + double(b[2]) * 0.0722;
      l1_luma(Yb, Pd, &qv[r * 3], out);
      for (int k = 0; k < 3; k++) v[r * 3 + k] = double(float(out[k]));
    }
  };
  shortfall(ov, rM);
  l1(ov); tm.lap("a_l1_0");
  shortfall(v, r0);
  pre_of(r0); tm.lap("a_spread_1");
  l1(pre); tm.lap("a_l1_1");
  shortfall(v, r1);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < int64_t(n3); i++)
    L[i] = (r0[i] > 0) ? std::min((r0[i] > r1[i]) ? r0[i] * r0[i] / std::max(r0[i] - r1[i], 1e-12) : rM[i], rM[i]) : 0.0;
  pre_of(L); tm.lap("a_spread_2");
  l1(pre); tm.lap("a_l1_2");
  shortfall(v, r0);   // 最後に残った不足（r0 を使い回す）
  spread(r0); tm.lap("a_lift");
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < int64_t(n2); r++) {
    const int64_t p = idx2[r];
    for (int k = 0; k < 3; k++) {
      const size_t i = r * 3 + k;
      double o2 = v[i] * std::exp((prv[i] < 1 ? 1 - prv[i] : 0.0) * Rall[i]);
      if (ownsat(r, k)) o2 = std::max(o2, double(m[p]));
      if (prv[i] >= 1) o2 = v[i];
      V1[p * 3 + k] = float(o2);
    }
  }
  tm.lap("a_floor");
}

// 5.13b：自色が k で sat のサイトの不足を広げて ov に掛ける（ov を直接書き換える）
void apply_lattice(const float* m, const uint8_t* label, const uint8_t* sat, int H, int W, const std::vector<int64_t>& idx2,
                   RawVec<double>& ov, const RawVec<double>& prv, Timer& tm, const SharedPlanes& S) {
  const size_t N = size_t(H) * W, n2 = idx2.size();
    // 5.13b：自色が k で sat のサイトの r_k=ln max(m,o_k)−ln o_k を正規化ガウシアンで R_k に広げ、pi_k<1 の k 成分に exp((1−pi_k)·c·R_k) を掛ける
    sepe3(H, W, idx2, [&](int k, SparseSites& nm) {
      all_sites(idx2, nm, [&](int64_t r) {
        const int64_t p = idx2[r];
        if (!(label[p] == k && sat[p])) return 0.f;
        const double o = ov[r * 3 + k];
        return float(std::max(std::log(std::max(std::max(double(m[p]), o), EPS)) - std::log(std::max(o, EPS)), 0.0));
      });
    }, [&](int k, const float* num) {
      const Plane& den = S.ssat2[k]; const Plane& dk = S.slab2[k];
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < int64_t(n2); r++) {
        if (!(prv[r * 3 + k] < 1)) continue;
        const float Rk = (den[r] > 1e-8f) ? num[r] / den[r] : 0.f;
        const float c = std::min(std::max(den[r] / std::max(dk[r], 1e-8f) / LATTICE_CONF, 0.f), 1.f);
        ov[r * 3 + k] = ov[r * 3 + k] * std::exp((1 - prv[r * 3 + k]) * double(c * Rk));
      }
    });
    tm.lap("lattice");
}

// V1 = P0 + β(V1_A − P0)（float32 の演算順を ref.py と同じにする。FMA にしない）
// P0＝idx2 の順の [n2,3]。Pf 非 null（PD）：β_loc＝1−(1−β)c（c＝carrier_at、f32、ref.pd_post と同じ順）。
void blend_luma(const std::vector<int64_t>& idx2, const RawVec<float>& P0, float beta, float* V1, const Plane* Pf = nullptr) {
  const float onem = 1.f - beta;
  const int64_t n2 = int64_t(idx2.size());
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < n2; r++) {
    const int64_t p = idx2[r];
    const float bl = Pf ? 1.f - onem * carrier_at(Pf, size_t(r)) : beta;
    for (int k = 0; k < 3; k++) {
      const float a = P0[r * 3 + k], d = V1[p * 3 + k] - a, t = bl * d;
      V1[p * 3 + k] = a + t;
    }
  }
}

#ifdef __APPLE__
// post の案 A の経路の GPU 版の入力を idx2 の順に集めて流し、P（null 可）・V1 の idx2 の位置に書く。syn が空なら PD でない。
bool post_f32(const SharedPlanes& S, const float* V6s, const float* m, const uint8_t* label, const uint8_t* sat, int H, int W,
              const std::vector<int64_t>& idx, const std::vector<int64_t>& idx2, const std::vector<float>& l, const std::vector<float>& delta,
              const RawVec<float>& syn, const std::vector<uint8_t>& Fv, float luma_match, float* P, float* V1) {
  const size_t n2 = idx2.size(), n3 = n2 * 3;
  const bool pd = !Fv.empty();
  std::string why;
  bool ok = false;
  if (post_force_fail()) why = "forced failure";
  else {
    RawVec<float> v6(n3), mm(n2), pi(n3), den(n3), dk(n3), p_out(n3), v_out(n3);
    RawVec<uint8_t> lb(n2), st(n2);
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++) {
      const int64_t p = idx2[r];
      mm[r] = m[p]; lb[r] = label[p]; st[r] = sat[p];
      for (int k = 0; k < 3; k++) {
        v6[r * 3 + k] = V6s[p * 3 + k]; pi[r * 3 + k] = S.pf2[k][r]; den[r * 3 + k] = S.ssat2[k][r]; dk[r * 3 + k] = S.slab2[k][r];
      }
    }
    SparseSites dm[3];
    for (int k = 0; k < 3; k++) {
      dm[k].pos.resize(idx.size()); dm[k].val.resize(idx.size());
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < int64_t(idx.size()); r++) { const int64_t p = idx[r]; dm[k].pos[r] = p; dm[k].val[r] = delta[r] * float(sat[p] && label[p] == k); }
    }
    PostF32In in{H, W, &idx2, v6.data(), mm.data(), pi.data(), l.data(), pd ? syn.data() : nullptr, den.data(), dk.data(),
                 lb.data(), st.data(), pd ? Fv.data() : nullptr, dm, EPS, LATTICE_CONF, luma_match, pd, pd || luma_match != 1.f};
    ok = post_f32_metal(in, p_out.data(), v_out.data(), why);
    if (ok) {
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < int64_t(n2); r++) {
        const int64_t p = idx2[r];
        for (int k = 0; k < 3; k++) { if (P) P[p * 3 + k] = p_out[r * 3 + k]; V1[p * 3 + k] = v_out[r * 3 + k]; }
      }
    }
  }
  if (!ok) log_front_unavailable("post", why);
  return ok;
}
#endif

// ---------------------------------------------------------------- post（5.13、5.14）
PostResult post(const float* V6raw, const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat,
                const std::vector<int64_t>& idx, const std::vector<int64_t>& idx2, const std::vector<float>& l,
                const std::vector<float>& delta, bool own_floor, bool lattice_fix, bool case_a, float luma_match, const float* pd_bn, SharedPlanes* sh,
                bool want_p, float* v1_out, float* v6_work) {
  PostResult R;
  const size_t N = size_t(H) * W, n2 = idx2.size();
  Timer tm(&R.timings);
  const bool pd = pd_bn != nullptr;
  // PD：案 H（自色でない補間値は bn を下回らない）。F＝下回った成分（idx2 のサイトだけ記録。idx2 の外は V6＝bn で最後の max が効かない）
  RawVec<float> V6b;
  std::vector<uint8_t> Fv;
  const float* V6s = V6raw;
  if (pd) {
    Fv.assign(n2 * 3, 0);
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n2; r++) {
      const int64_t p = idx2[r];
      for (int k = 0; k < 3; k++) Fv[r * 3 + k] = (k != label[p]) && V6raw[p * 3 + k] < pd_bn[p * 3 + k];
    }
    float* w = v6_work;
    if (!w) { V6b.resize(N * 3); w = V6b.data(); }
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(N); i++)
      for (int k = 0; k < 3; k++) {
        const float v = V6raw[i * 3 + k], b = pd_bn[i * 3 + k];
        w[i * 3 + k] = (k != label[i] && v < b) ? b : v;
      }
    V6s = w;
    tm.lap("pd_floorH");
  }
  const bool a_path = pd || (lattice_fix && case_a);
  if (!a_path) want_p = true;   // L1・P7Yown は P を読む
  // ここから pd_bn は読まない（v1_out と同じ面でよい）
#pragma omp parallel sections
  {
#pragma omp section
    if (want_p) R.P.assign(V6s, V6s + N * 3);
#pragma omp section
    if (v1_out) std::memcpy(v1_out, V6s, N * 3 * sizeof(float));
    else R.V1.assign(V6s, V6s + N * 3);
  }
  float* const P = want_p ? R.P.data() : nullptr;
  float* const V1 = v1_out ? v1_out : R.V1.data();
  RawVec<double> pi(n2 * 3);
  SharedPlanes loc;
  if (!sh) { loc = gather_shared(make_shared_planes(m, label, H, W, lv, sat), idx2); sh = &loc; }
  {
    const Plane* Pf = sh->pf2;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++)
      for (int k = 0; k < 3; k++) pi[r * 3 + k] = double(Pf[k][r]);
  }
  tm.lap("share");
  // PD：模型の λ の材料 a_k から、色ごとの位相の同期成分 psync(a_k の高域, π_k) を引く（ref._post_model(sync=True)）
  RawVec<float> syn;
  if (pd) {
    syn.resize(n2 * 3);
    std::vector<uint8_t> need2(N, 0);   // S を読むのは idx2 のサイトだけ
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++) need2[idx2[r]] = 1;
    RawVec<float> av[3], wv[3], rs[3];
    std::vector<PsyncSyncJob> jobs;
    for (int k = 0; k < 3; k++) {
      av[k].resize(n2); wv[k].resize(n2); rs[k].resize(n2);
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < int64_t(n2); r++) {
        const int64_t p = idx2[r];
        const bool nat = (k == label[p]);
        av[k][r] = float(std::log(std::max(double(V6s[p * 3 + k]), EPS)) - double(l[r * 3 + k]));
        wv[k][r] = float(nat ? (sat[p] ? 0.0 : 1.0) : pi[r * 3 + k]);
      }
      jobs.push_back({av[k].data(), wv[k].data(), nullptr, rs[k].data()});
    }
    const char* fast = std::getenv("LIBRAW_ENHANCED_V10L_PSYNC_FAST");   // 既定は近似（位相の格子を 1/4 で解く）。"0" で厳密な計算
    psync_sync_batch(label, H, W, false, idx2, idx2, need2.data(), jobs, sh, metal_enabled(), fast && std::string(fast) == "0" ? 1 : 4);
    for (int k = 0; k < 3; k++) {
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < int64_t(n2); r++) syn[r * 3 + k] = rs[k][r];
    }
    tm.lap("pd_psync_model");
  }
#ifdef __APPLE__
  // 案 A の経路は、ここから下（delta_bar〜下限）をまとめて GPU で。失敗したら P・V1 に触らずに下の CPU 版で続ける
  if (a_path && metal_enabled() && post_f32_on()) {
    if (post_f32(*sh, V6s, m, label, sat, H, W, idx, idx2, l, delta, syn, Fv, luma_match, P, V1)) { tm.lap("gpu_f32"); return R; }
  }
#endif
  const double W3[3] = {0.2126, 0.7152, 0.0722};
  RawVec<double> db(n2 * 3);
  sepe3(H, W, idx2, [&](int k, SparseSites& dm) {   // dq（idx の位置に delta、ほかは 0）× 自色 k の sat のサイト
    dm.pos.resize(idx.size()); dm.val.resize(idx.size());
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(idx.size()); r++) { const int64_t p = idx[r]; dm.pos[r] = p; dm.val[r] = delta[r] * float(sat[p] && label[p] == k); }
  }, [&](int k, const float* num) {
    const Plane& den = sh->ssat2[k];
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < int64_t(n2); r++) {
      db[r * 3 + k] = (den[r] > 1e-8f) ? double(num[r] / std::max(den[r], 1e-8f)) : 0.0;
    }
  });
  tm.lap("delta_bar");
  RawVec<double> ov(n2 * 3), prv(n2 * 3);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < int64_t(n2); r++) {
    const int64_t p = idx2[r];
    const int c = label[p] < 3 ? label[p] : -1;
    const bool st = sat[p];
    double pr[3], ln[3], lam_num = 0, lam_den = 0, prod = 1;
    bool nat[3];
    for (int k = 0; k < 3; k++) {
      nat[k] = (k == c);
      pr[k] = nat[k] ? (st ? 0.0 : 1.0) : pi[r * 3 + k];
      const double rgb = double(V6s[p * 3 + k]);
      ln[k] = std::log(std::max(rgb, EPS));
    }
    for (int k = 0; k < 3; k++) prod = prod * (1 - pr[k]);
    const double psi = 1 - prod;
    double aa[3];
    for (int k = 0; k < 3; k++) aa[k] = pd ? (ln[k] - double(l[r * 3 + k])) - double(syn[r * 3 + k]) : ln[k] - double(l[r * 3 + k]);
    lam_num = (pr[0] * aa[0] + pr[1] * aa[1]) + pr[2] * aa[2];
    lam_den = (pr[0] + pr[1]) + pr[2];
    const double lam = lam_num / std::max(lam_den, 1e-12);
    for (int k = 0; k < 3; k++)
      ov[r * 3 + k] = std::exp(pr[k] * ln[k] + (1 - pr[k]) * (psi * ((lam + double(l[r * 3 + k])) + db[r * 3 + k]) + (1 - psi) * ln[k]));
    for (int k = 0; k < 3; k++) prv[r * 3 + k] = pr[k];
  }
  pi = RawVec<double>(); db = RawVec<double>(); syn = RawVec<float>();   // この先は読まない
  tm.lap("post_model");
  if (a_path) {   // 案A（5.13c）／PD（案A の後段に局所の β を使う）。own_floor は見ない（下限は最後に自色 sat で max(V,m)）
    RawVec<float> P0;
    if (pd || luma_match != 1.f) {   // 明るさ合わせ前 P0（lattice＋下限）。β=1 のときは不要
      RawVec<double> ov0(ov.size());
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < int64_t(ov.size()); i++) ov0[i] = ov[i];
      apply_lattice(m, label, sat, H, W, idx2, ov0, prv, tm, *sh);
      P0.resize(n2 * 3);   // idx2 の順（blend_luma が読むのは idx2 のサイトだけ）
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < int64_t(n2); r++) {
        const int64_t p = idx2[r];
        for (int k = 0; k < 3; k++) {
          double ok = ov0[r * 3 + k];
          if (label[p] == k && sat[p]) ok = std::max(ok, double(m[p]));
          if (prv[r * 3 + k] >= 1) ok = double(V6s[p * 3 + k]);
          P0[r * 3 + k] = float(ok);
        }
      }
    }
    post_case_a(V6s, m, label, sat, H, W, idx2, ov, prv, P, V1, tm, *sh);
    if (pd || luma_match != 1.f) { blend_luma(idx2, P0, luma_match, V1, pd ? sh->pf2 : nullptr); tm.lap("a_blend"); }
    if (pd) {   // 案 H の下限（bn）と自色 sat の max(V,m)
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < int64_t(n2); r++) {
        const int64_t p = idx2[r];
        for (int k = 0; k < 3; k++) {
          float& v = V1[p * 3 + k];
          if (Fv[r * 3 + k]) v = std::max(v, V6s[p * 3 + k]);   // 下回った成分は V6s＝bn（pd_bn は v1_out で上書き済みでありうる）
          if (label[p] == k && sat[p]) v = std::max(v, m[p]);
        }
      }
      tm.lap("pd_floor");
    }
    return R;
  }
  if (lattice_fix) apply_lattice(m, label, sat, H, W, idx2, ov, prv, tm, *sh);
  for (size_t r = 0; r < n2; r++) {
    const int64_t p = idx2[r];
    const int c = label[p] < 3 ? label[p] : -1;
    const bool st = sat[p];
    for (int k = 0; k < 3; k++) {
      double ok = ov[r * 3 + k];
      if (k == c && st) ok = std::max(ok, double(m[p]));
      if (prv[r * 3 + k] >= 1) ok = double(V6s[p * 3 + k]);
      P[p * 3 + k] = float(ok);
    }
  }
  tm.lap("post_p");
  // P7Yown（ch の画素だけ。P≠V6s は idx2 の中にしか無い）。lattice_fix=true は L1（5.14）、false は従来
  for (size_t r = 0; r < n2; r++) {
    const int64_t p = idx2[r];
    const float* b = V6s + p * 3;
    const float* pp = P + p * 3;
    if (b[0] == pp[0] && b[1] == pp[1] && b[2] == pp[2]) continue;
    const int c = label[p] < 3 ? label[p] : -1;
    const double Yb = (double(b[0]) * W3[0] + double(b[1]) * W3[1]) + double(b[2]) * W3[2];
    if (lattice_fix) {
      // L1：q_k＝1−π_k（l1_luma）
      double q[3], Pd[3];
      for (int k = 0; k < 3; k++) { q[k] = 1 - std::min(std::max(prv[r * 3 + k], 0.0), 1.0); Pd[k] = double(pp[k]); }
      double o[3];
      l1_luma(Yb, Pd, q, o);
      for (int k = 0; k < 3; k++) V1[p * 3 + k] = float(o[k]);
      if (own_floor && sat[p] && c >= 0 && V1[p * 3 + c] < m[p]) {
        double ro[3], rq[3];   // 自色を 0 にした Σ W_k P_k と Σ W_k P_k q_k
        for (int k = 0; k < 3; k++) { ro[k] = (k == c ? 0.0 : Pd[k]) * W3[k]; rq[k] = (k == c ? 0.0 : (Pd[k] * q[k])) * W3[k]; }
        const double D2 = std::max((rq[0] + rq[1]) + rq[2], 1e-9);
        const double u2 = std::max((Yb - W3[c] * double(m[p]) - ((ro[0] + ro[1]) + ro[2])) / D2, -1.0);
        for (int k = 0; k < 3; k++) V1[p * 3 + k] = (k == c) ? m[p] : float(Pd[k] * (1 + q[k] * u2));
      }
      continue;
    }
    double fix_t[3], rest_t[3];
    bool nat[3];
    for (int k = 0; k < 3; k++) {
      nat[k] = (k == c) && !sat[p];
      fix_t[k] = (nat[k] ? double(pp[k]) : 0.0) * W3[k];
      rest_t[k] = (nat[k] ? 0.0 : double(pp[k])) * W3[k];
    }
    const double fix = (fix_t[0] + fix_t[1]) + fix_t[2];
    const double rest = std::max((rest_t[0] + rest_t[1]) + rest_t[2], 1e-9);
    const double t = std::max((Yb - fix) / rest, 0.0);
    for (int k = 0; k < 3; k++) V1[p * 3 + k] = float(nat[k] ? double(pp[k]) : double(pp[k]) * t);
    // 5.15 の 5：自色が sat の画素で V1_c<m なら V1_c＝m とし、残り 2 色の倍率を解き直す
    if (own_floor && sat[p] && c >= 0 && V1[p * 3 + c] < m[p]) {
      double terms[3];
      for (int k = 0; k < 3; k++) terms[k] = (k == c ? 0.0 : double(pp[k])) * W3[k];
      const double rest_o = std::max((terms[0] + terms[1]) + terms[2], 1e-9);
      const double t2 = std::max((Yb - W3[c] * double(m[p])) / rest_o, 0.0);
      for (int k = 0; k < 3; k++) V1[p * 3 + k] = (k == c) ? m[p] : float(double(pp[k]) * t2);
    }
  }
  tm.lap("p7yown");
  return R;
}

}  // namespace v10l
}  // namespace libraw_enhanced
