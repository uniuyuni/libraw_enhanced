// V10L 段 B2：製品のパイプラインに差し込む入口（設計書 3.1）。CPU のみ。
// wrapper 側は「準備（prepare）」と「完了（finish）」を呼ぶだけ。式は highlight_v10l*.cpp にある
// （-fno-fast-math -ffp-contract=off の対象ファイル。wrapper 本体は -Ofast -flto なので、ここに置く）。
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "highlight_v10l.h"
#include "sun_glow.h"

namespace libraw_enhanced {
namespace v10l {

struct PipelineConfig {
  int H = 0, W = 0;
  bool is_xtrans = false;
  unsigned filters = 0;            // Bayer のとき（LibRaw の filters）
  char xtrans[6][6] = {};          // X-Trans のとき
  const uint16_t* raw = nullptr;   // 可視範囲の左上（黒込みの raw 整数）
  size_t raw_stride = 0;           // raw の 1 行の要素数
  std::vector<std::array<int, 3>> hot_pixels;  // 修復したサイト（可視の行・列・黒込みの新しい値）。raw の写しにだけ書く
  double black = 0, white = 0;     // plateau 用：black＝min(適用した黒[:3])、white＝color.maximum（黒込み）
  float maximum = 0;               // 正規化の maximum（adjust_maximum 後）
  bool use_metal = false;          // 段 1 のピラミッドを Metal で（Accelerator::should_use_gpu() かつ LIBRAW_ENHANCED_V10L_METAL!=0）
  bool g_split = false;            // Bayer で G1/G2 の WB が違う（G の飽和の水準が 2 つ）
  sun_glow::SunGlow* sun = nullptr;  // 非 null なら、prepare が飽和サイトから太陽の候補を選ばせる
  bool pd = true;                  // 5.13d PD（既定）。false で従来（案A＋β=0.3 の明るさ合わせ）
};

// デバッグ出口（環境変数 LIBRAW_ENHANCED_V10L_DEBUG=1 のときだけ最後の 1 回分を保持する）。
struct DebugStore {
  bool valid = false;
  int H = 0, W = 0;
  bool no_sat = false;
  double black = 0, white = 0;
  float maximum = 0;
  SatLevels lv;
  int64_t missed[3] = {0, 0, 0};  // 山の見落としの数（設計 10 節）
  SiteSatResult ss;
  NearClipInfo nc[3];
  std::vector<uint8_t> label, clipped, sat0, sat;
  std::vector<float> m, bn, x, xp, V6s, P, V1, l, delta;
  std::vector<int64_t> idx, idx2;
  std::vector<double> phi;
};
DebugStore& last_debug();
bool debug_enabled();  // getenv(LIBRAW_ENHANCED_V10L_DEBUG)==1
// 直近の処理の段ごとの秒（デバッグ無効でも保持する。小さい）
const std::vector<std::pair<std::string, double>>& last_timings();
// 直近の prepare の山の見落としの数（退避したときも残る。デバッグ無効でも保持）
const int64_t* last_missed();
// 直近の prepare の plateau の判定（同上）
const PlateauDiag& last_plateau_diag();

class Pipeline {
 public:
  // rgb2：[H*W][3]、黒引き・WB 後（サイトの自色の欄だけ値、他は 0）。bn を要しない。
  // true：V10L を使う。false：reason に退避の理由（復元の段だけ従来の recover_highlights）。
  bool prepare(const PipelineConfig& cfg, const float* rgb2, std::string& reason);
  bool no_sat() const { return no_sat_; }
  // G1≠G2 のとき、1 回目のデモザイクの前に呼ぶ（rgb2 を書き換える。G1＝G2 なら何もしない）。prepare が true のときだけ。
  void clamp_rgb2_for_demosaic(float* rgb2) const;
  // 2 回目のデモザイク。in は rgb_buffer2 と同じ形、out は [H*W][3]。
  using DemosaicFn = std::function<bool(const float* in, float* out)>;
  // 2 回目のデモザイクの近似（X-Trans の 1-pass）用：2 回目の入力の全面を作らず、値が変わった画素だけを渡す。
  // changed[H*W]＝入力が rgb2 と違う画素、own＝その画素の自色の値（changed の所だけ有効）、label＝各画素の色、out は [H*W][3]。3 面とも先頭はページ境界。
  using SparseDemosaicFn = std::function<bool(const uint8_t* changed, const float* own, const uint8_t* label, float* out)>;
  // bn（1 回目のデモザイク）を読み、V1 を同じバッファに書く。sat0 が空なら何もしない（V1＝bn）。
  // sparse があれば demosaic の代わりに使う。
  // before_write があれば、bn に書き始める前に 1 回呼ぶ（bn を読んでいる別スレッドとの合流用）。
  // これを呼んだ後は rgb2 を読まず、false も返さない（呼び先で rgb2 を解放してよい）。
  bool finish(const float* rgb2, float* bn_to_v1, const DemosaicFn& demosaic, const SparseDemosaicFn& sparse = nullptr,
              const std::function<void()>& before_write = nullptr);

 private:
  PipelineConfig cfg_;
  bool no_sat_ = true;
  std::vector<uint8_t> label_, sat_;
  std::vector<float> m_, m_real_;   // m_real_：G1≠G2 のときだけ、頭打ちにする前の m
  SatLevels lv_;
  SiteSatResult ss_;
  NearClipInfo nc_[3];
  std::vector<std::pair<std::string, double>> timings_;
};

}  // namespace v10l
}  // namespace libraw_enhanced
