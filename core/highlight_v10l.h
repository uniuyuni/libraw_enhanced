// V10L ハイライト復元 段 A：CPU のみの純粋カーネル（ラベル、plateau、s_k、site_sat、near-clip）。
// 設計書 docs/highlight-recovery/predemosaic_stage1_design_v10l.md 5.1〜5.3、12 節。
// Python 参照 tools/highlight_recovery/v10l/{plateau,ref}.py とビット一致させる（同じ m・s を入力にしたとき。
// ただし near-clip の直線当てはめだけは numpy の lstsq でなく 2×2 正規方程式なので λ・band は 1e-15 級の差、5.3 参照）。
// このファイルは -ffp-contract=off・fast-math 無しで作る（setup.py・CMakeLists.txt。cpp 側で #error により確認）。
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libraw_enhanced {
namespace v10l {

constexpr uint8_t kLabelNone = 255;  // 色のサイトでない（予約値）
// prepare の走査を飛ばす単位 (kBlock×kBlock の区画。番号は (y/kBlock)*((W+kBlock-1)/kBlock)+x/kBlock)。plateau の区画と同じ大きさ
constexpr int kBlock = 128;

// ---- ラベル面（R=0, G=1（G2 も 1）, B=2, 255）----
// pattern は period×period（2 か 6）の LibRaw 色番号（0..3）。label(y,x)=map(pattern[(y+row0)%p][(x+col0)%p])。
void build_label_pattern(const uint8_t* pattern, int period, int H, int W, int row0, int col0, uint8_t* label);
// Bayer：LibRaw の FC(row,col)＝(filters >> (((row<<1&14)|(col&1))<<1) & 3)。
void build_label_bayer(unsigned filters, int H, int W, int row0, int col0, uint8_t* label);
// X-Trans：xtrans[6][6]（LibRaw の idata.xtrans と同じ並び）。
void build_label_xtrans(const char xtrans[6][6], int H, int W, int row0, int col0, uint8_t* label);

// ---- plateau（5.1、可視範囲） ----
struct PlateauDiag {
  std::vector<int64_t> peaks[3];  // 色ごとの山の値（高い順）
  int64_t a_value[3] = {0, 0, 0}, a_count[3] = {0, 0, 0};  // (a) で足した天井の山の値と数（count==0 なら足していない）
  int64_t near_white_adjacent[3] = {0, 0, 0};             // missed_plateau_counts の数（prepare が入れる。記録用）
  // (c) の走査で発火した幅のある盛り上がり。value は i* の値、S・L・U は i*・下（値 −d）・上（値 +d）の窓の度数、
  // T は clipped の下限（採用したときだけ使う）。
  struct Hump {
    bool fired = false, adopted = false;
    int64_t value = 0, S = 0, L = 0, U = 0, T = 0;
    double z = 0;
  } hump[3];
  int64_t hump_d = 0;  // 走査の幅 d
};
// raw：可視範囲の整数値（黒込み）、label：同じ形。clipped（uint8 0/1）を H*W に書く。
// stride＝raw の 1 行の要素数 (0 は W)。hot 非 null：区画ごとに「clipped がありうる (raw の最大が top−span 以上)」を書く。
template <typename T>
void plateau_visible(const T* raw, const uint8_t* label, int H, int W, double black, double white,
                     uint8_t* clipped, PlateauDiag* diag = nullptr, size_t stride = 0, std::vector<uint8_t>* hot = nullptr);

// ---- s_k（5.1）----
struct SatLevels {
  float s[3] = {0, 0, 0};
  bool has[3] = {false, false, false};  // 「なし」はフラグ（NaN を持ち回らない）
};
// clipped なサイトの m の中央値（f32、偶数は中央 2 つの f32 平均）。
// hot 非 null (plateau_visible が書いた区画の目印、W＝画像の幅) の時は、立たない区画を読まない (そこは clipped が無い)。
SatLevels sat_levels(const float* m, const uint8_t* label, const uint8_t* clipped, size_t n, int W = 0, const uint8_t* hot = nullptr);

// ---- 白の近くの隣接数（設計 10 節。記録だけ）----
constexpr int kMinPeak = 20;  // plateau の MIN_PEAK と同じ
// 山の無いチャンネル k（lv.has[k]==false）ごとに、「label==k かつ raw ≥ white−0.05·(white−black) のサイトのうち、
// 自分を中心とする 5×5（端は内側だけ）に label≠k の clipped が立つもの」の数を out[k] に書く。山のあるチャンネルは 0。
void missed_plateau_counts(const uint16_t* raw, const uint8_t* label, const uint8_t* clipped, int H, int W,
                           double black, double white, const SatLevels& lv, int64_t out[3], size_t stride = 0);

// ---- site_sat（5.2）----
struct SiteSatResult {
  double tau[3] = {0, 0, 0};
  bool has_tau[3] = {false, false, false};  // 飽和サイトの無いチャンネルは false
};
// mmax 非 null：区画ごと・色ごと (区画の番号*3+色) の m の最大。山のヒストグラム・sat0 に入りえない区画を飛ばす。
SiteSatResult site_sat(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, uint8_t* sat0, const float* mmax = nullptr);

// ---- near-clip（5.3）----
struct NearClipInfo {
  bool present = false;  // false＝τ なし（Python の None）
  double lam = 0.0, band = 0.0;
  int64_t n = 0;
};
// sat0 から sat（広げたもの）を作る。k は帯の倍率（V10L は 3）。
void near_clip(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat0,
               const SiteSatResult& ss, double k, uint8_t* sat, NearClipInfo info[3]);

}  // namespace v10l
}  // namespace libraw_enhanced
