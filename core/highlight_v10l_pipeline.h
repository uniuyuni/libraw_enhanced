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

namespace libraw_enhanced {
namespace v10l {

struct PipelineConfig {
  int H = 0, W = 0;
  bool is_xtrans = false;
  unsigned filters = 0;            // Bayer のとき（LibRaw の filters）
  char xtrans[6][6] = {};          // X-Trans のとき
  const uint16_t* raw = nullptr;   // 可視範囲の左上（黒込みの raw 整数）
  size_t raw_stride = 0;           // raw の 1 行の要素数
  double black = 0, white = 0;     // plateau 用：black＝min(適用した黒[:3])、white＝color.maximum（黒込み）
  float maximum = 0;               // 正規化の maximum（adjust_maximum 後）
  // データが公称の白（黒引き後の color.maximum、adjust_maximum の前）に届いている＝飽和の可能性を LibRaw 側の値が示す。
  // plateau が何も見つけないとき、true なら退避（見落とし）、false なら飽和なし（V1＝bn）。
  bool saturation_indicated = true;
};

// デバッグ出口（環境変数 LIBRAW_ENHANCED_V10L_DEBUG=1 のときだけ最後の 1 回分を保持する）。
struct DebugStore {
  bool valid = false;
  int H = 0, W = 0;
  bool no_sat = false;
  double black = 0, white = 0;
  float maximum = 0;
  SatLevels lv;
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

class Pipeline {
 public:
  // rgb2：[H*W][3]、黒引き・WB 後（サイトの自色の欄だけ値、他は 0）。bn を要しない。
  // true：V10L を使う。false：reason に退避の理由（復元の段だけ従来の recover_highlights）。
  bool prepare(const PipelineConfig& cfg, const float* rgb2, std::string& reason);
  bool no_sat() const { return no_sat_; }
  // 2 回目のデモザイク。in は rgb_buffer2 と同じ形、out は [H*W][3]。
  using DemosaicFn = std::function<bool(const float* in, float* out)>;
  // bn（1 回目のデモザイク）を読み、V1 を同じバッファに書く。sat0 が空なら何もしない（V1＝bn）。
  bool finish(const float* rgb2, float* bn_to_v1, const DemosaicFn& demosaic);

 private:
  PipelineConfig cfg_;
  bool no_sat_ = true;
  std::vector<uint8_t> label_, sat0_, sat_, clipped_;
  std::vector<float> m_;
  SatLevels lv_;
  SiteSatResult ss_;
  NearClipInfo nc_[3];
  std::vector<std::pair<std::string, double>> timings_;
};

}  // namespace v10l
}  // namespace libraw_enhanced
