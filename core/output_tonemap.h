//
// output_tonemap.h
// 整数出力向けの局所ハイライト肩（docs/highlight-recovery/output_tonemap_design.md）。
//
#pragma once

#include "accelerator.h"

namespace libraw_enhanced {

// 参照実装（tools/highlight_recovery/prototypes/v116_output_tonemap/otm.py）の k60c95 の値。
// CPU と Metal（OutputTonemapParams）で同じ値を使う。
struct OutputTonemapConstants {
  static constexpr float k = 0.6f;       // この値以下は恒等
  static constexpr float white = 4.0f;   // W = +2EV
  static constexpr float alpha = 0.7f;   // 細部の残し方
  static constexpr float ceil = 0.95f;   // 肩の上限（平らな白の出力値）
  static constexpr float eps = 0.25f;    // ガイデッドフィルタ（log2 の段^2）
  static constexpr int down = 4;         // ガイドの縮小率
};

// 縮小面の画素で数える半径。参照実装の round() と同じ偶数丸め。
inline int output_tonemap_radius(size_t width, size_t height) {
  return std::max(2, static_cast<int>(std::nearbyint(std::max(width, height) / 1000.0)));
}

// 線形 RGB を in-place で [.., 1] に収める（画素ごとのスカラーゲインのみ）。
void output_tonemap_cpu(ImageBufferFloat &rgb);

} // namespace libraw_enhanced
