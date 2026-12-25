// V10L 段 1 の Metal 版が使う log・exp・pow(x,4)・pow(x,3) の「ほぼ正しく丸めた」GPU 関数（float-float、+ * fma のみ。Metal の組み込み超越関数は使わない）。
// macOS の libm（logf・expf・powf）は正しく丸めた値（RN）と最後の桁が 0.5+τ ulp 以内でずれる（τ の実測最大 0.0139 ulp、v62_cr/tau.c）。
// そこで GPU は「正確な値の float-float 近似 y=h+l」を作り、y が丸めの境目（中点）から DELTA ulp 以内なら bad を立てる。
// bad でない要素は libm と必ず一致する（正確な値が中点から τ より離れていれば libm も RN と同じ側に丸める）。bad の要素は CPU の libm で計算し直す（呼び出し側）。
// DELTA＝1/32（τ の 2.25 倍）。float-float の誤差は 2^-40 程度（0.0001 ulp 未満）で、DELTA−τ に十分収まる。
// 設計：docs/highlight-recovery/v10l_gpu_design.md 7 節、検証：v62_cr/（全定義域で GPU＋bad→libm が libm と一致することを確かめるスクリプト）。
#pragma once

static const char kCrSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct FF { float h, l; };
inline FF ff_two_sum(float a, float b) { const float s = a + b; const float bb = s - a; return FF{s, (a - (s - bb)) + (b - bb)}; }
inline FF ff_fast_sum(float a, float b) { const float s = a + b; return FF{s, b - (s - a)}; }
inline FF ff_two_prod(float a, float b) { const float p = a * b; return FF{p, fma(a, b, -p)}; }
inline FF ff_add(FF a, FF b) {
  FF s = ff_two_sum(a.h, b.h); const FF t = ff_two_sum(a.l, b.l);
  s.l += t.h; s = ff_fast_sum(s.h, s.l); s.l += t.l; return ff_fast_sum(s.h, s.l);
}
inline FF ff_addf(FF a, float b) { FF s = ff_two_sum(a.h, b); s.l += a.l; return ff_fast_sum(s.h, s.l); }
inline FF ff_mul(FF a, FF b) { FF p = ff_two_prod(a.h, b.h); p.l = fma(a.h, b.l, fma(a.l, b.h, p.l)); return ff_fast_sum(p.h, p.l); }
inline FF ff_mulf(FF a, float b) { FF p = ff_two_prod(a.h, b); p.l = fma(a.l, b, p.l); return ff_fast_sum(p.h, p.l); }
inline FF ff_div(FF a, FF b) {
  const float q1 = a.h / b.h;
  const FF p1 = ff_mulf(b, q1);
  FF r = ff_add(a, FF{-p1.h, -p1.l});
  const float q2 = r.h / b.h;
  const FF p2 = ff_mulf(b, q2);
  r = ff_add(r, FF{-p2.h, -p2.l});
  const float q3 = r.h / b.h;
  return ff_add(ff_fast_sum(q1, q2), FF{q3, 0.f});
}
constant float CR_DELTA = 0.03125f;   // 中点からこの ulp 以内なら bad
// y＝h+l が丸めの境目に近い（または float として扱えない）なら true
inline bool ff_near_mid(FF y) {
  const uint hb = as_type<uint>(y.h); const uint ex = (hb >> 23) & 255u;
  if ((hb << 1) == 0u && y.l == 0.f) return false;   // 正確な 0
  if (ex < 40u || ex == 255u) return true;   // 小さい結果は l が非正規数になって境目の判定ができない（下限 2^-87）
  if (y.l == 0.f) return false;   // float で正確に表せる
  float ul = as_type<float>((ex - 23u) << 23);
  if ((hb & 0x7fffffu) == 0u && (y.l < 0.f) != (y.h < 0.f)) ul *= 0.5f;   // 2 のべきの絶対値が小さい側（h と l の符号が逆）は ulp が半分
  return fabs(y.l) > (0.5f - CR_DELTA) * ul;
}
// ---- log の float-float 値（x は正の正規数）
inline FF ff_logf(float x) {
  const uint b = as_type<uint>(x);
  int e = int(b >> 23) - 127;
  float m = as_type<float>((b & 0x7fffffu) | 0x3f800000u);
  if (m > 1.41421354f) { m *= 0.5f; e += 1; }
  const float f = m - 1.f;                      // 正確（m は [0.7,1.42]）
  const FF s = ff_div(FF{f, 0.f}, ff_two_sum(2.f, f));
  const FF z = ff_mul(s, s);
  float t = 0.05882352963089943f;               // 1/17
  t = fma(t, z.h, 0.06666667014360428f); t = fma(t, z.h, 0.07692307978868484f); t = fma(t, z.h, 0.09090909361839294f); t = fma(t, z.h, 0.1111111119389534f);   // 1/15..1/9
  FF u = ff_add(FF{0.1428571492433548f, -6.38621200366174e-09f}, ff_mulf(z, t));    // 1/7
  u = ff_add(FF{0.20000000298023224f, -2.9802322831784522e-09f}, ff_mul(z, u));      // 1/5
  u = ff_add(FF{0.3333333432674408f, -9.934107758624577e-09f}, ff_mul(z, u));        // 1/3
  u = ff_addf(ff_mul(z, u), 1.f);
  FF lm = ff_mul(s, u); lm.h *= 2.f; lm.l *= 2.f;                                  // 2·atanh(s)
  const float E = float(e);
  FF acc = ff_add(ff_two_sum(E * 0.69140625f, E * 0.001739501953125f), ff_two_prod(E, 1.428606765330187e-06f));
  acc = ff_addf(acc, E * 5.497923018708371e-14f);
  return ff_add(acc, lm);
}
// ---- logf。x が正の正規数でなければ bad（CPU に任せる）
inline float cr_logf(float x, thread bool& bad) {
  if (as_type<uint>(x) - 0x00800000u >= 0x7f000000u) { bad = true; return 0.f; }
  const FF y = ff_logf(x);
  bad = bad || ff_near_mid(y);
  return y.h;
}
// ---- exp の float-float 値（引数も float-float。|x.h|<=80）
inline FF ff_expff(FF x) {
  const float kf = rint(x.h * 1.4426950216293335f);
  FF r = ff_two_sum(x.h, -(kf * 0.69140625f));
  r = ff_add(r, FF{-(kf * 0.001739501953125f), 0.f});
  r = ff_add(r, ff_two_prod(-kf, 1.428606765330187e-06f));
  r = ff_addf(r, -(kf * 5.497923018708371e-14f));
  if (x.l != 0.f) r = ff_addf(r, x.l);
  float t = 2.5052107943679403e-08f;            // 1/11!
  t = fma(t, r.h, 2.755731998149713e-07f); t = fma(t, r.h, 2.7557318844628753e-06f); t = fma(t, r.h, 2.4801587642286904e-05f);
  t = fma(t, r.h, 0.00019841270113829523f); t = fma(t, r.h, 0.0013888889225199819f); t = fma(t, r.h, 0.008333333767950535f);   // 1/10!..1/5!
  FF u = ff_add(FF{0.0416666679084301f, -1.2417634698280722e-09f}, ff_mulf(r, t));   // 1/24
  u = ff_add(FF{0.1666666716337204f, -4.967053879312289e-09f}, ff_mul(r, u));        // 1/6
  u = ff_addf(ff_mul(r, u), 0.5f);
  u = ff_addf(ff_mul(r, u), 1.f);
  u = ff_addf(ff_mul(r, u), 1.f);
  const float sc = as_type<float>(uint(int(kf) + 127) << 23);                          // 2^k（|k|≤116、正規数）
  return FF{u.h * sc, u.l * sc};
}
// ---- expf。|x|>80（NaN 含む）は bad
inline float cr_expf(float x, thread bool& bad) {
  if (!(fabs(x) <= 80.f)) { bad = true; return 0.f; }
  const FF y = ff_expff(FF{x, 0.f});
  bad = bad || ff_near_mid(y);
  return y.h;
}
// ---- powf(x,4)。x＝0 は 0。|x| が [2^-19, 2^31) の外（下限は float-float の下位項が非正規数にならないため）（NaN 含む）は bad。結果は偶数べきなので符号は無視
inline float cr_pow4(float x, thread bool& bad) {
  const uint ex = (as_type<uint>(x) >> 23) & 255u;
  if (fabs(x) == 0.f) return 0.f;
  if (ex < 108u || ex > 157u) { bad = true; return 0.f; }
  const FF s = ff_two_prod(x, x);
  const FF hh = ff_two_prod(s.h, s.h);
  const FF cr = ff_two_prod(s.h, s.l);
  FF y = ff_add(hh, FF{2.f * cr.h, 2.f * cr.l});
  y = ff_addf(y, s.l * s.l);
  bad = bad || ff_near_mid(y);
  return y.h;
}
// ---- powf(x,3)。x＝0 は 0。x が [2^-24, 2^42) の外・負・NaN は bad
inline float cr_pow3(float x, thread bool& bad) {
  const uint xb = as_type<uint>(x);
  if (x == 0.f) return 0.f;
  const uint ex = (xb >> 23) & 255u;
  if ((xb >> 31) != 0u || ex < 103u || ex > 168u) { bad = true; return 0.f; }
  const FF s = ff_two_prod(x, x);
  FF y = ff_two_prod(s.h, x);
  y = ff_addf(y, s.l * x);
  bad = bad || ff_near_mid(y);
  return y.h;
}
)MSL";
