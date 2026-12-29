// 太陽を明るくする処理（sun glow）。V10L の復元の直後、倍率色収差の補正の前に掛ける。CPU のみ。
// 設計：docs/highlight-recovery/sun_option_design.md。
// 数式の参照：tools/highlight_recovery/prototypes/sun-glow-20261229/sun_glow.py（同じ絵になる。ビット一致ではない）。
//
// 使う順：find（飽和サイトから候補の芯を選ぶ）→ capture（復元前の画素を控える）→ apply（復元後の画像を書き換える）。
// 候補が無ければ find の後の 2 つは何もしない。
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace libraw_enhanced {
namespace sun_glow {

constexpr float kStrengthEv = 3.f;  // 芯の持ち上げの上限（EV）

// 太陽の見かけの半径（画素）。35mm 判換算の焦点距離が無ければ 0（白い太陽は探さない）。
float sun_radius_px(float focal_35mm, int H, int W);

// 光らせる前の画素（書き換えた範囲を囲む長方形）。光らせていなければ rgb は空。
struct Before {
  int y0 = 0, x0 = 0, h = 0, w = 0;
  std::vector<float> rgb;  // [h*w*3]
};

struct Lifted {
  bool white = false;
  int y0 = 0, x0 = 0, y1 = 0, x1 = 0;  // 成分の窓
  double r_in = 0;                     // 芯の内接半径（画素）
  double gate = 0;                     // 効き 0〜1
};

struct Report {
  std::vector<Lifted> lifted;
  std::string white_reason;  // 白い太陽を光らせた／光らせなかった理由
};

// 飽和した画素のつながり 1 つ。
struct Component {
  struct Run { int y, x0, x1; };       // [x0, x1)
  std::vector<Run> runs;
  int y0 = 0, x0 = 0, y1 = 0, x1 = 0;  // 窓（余白つき）
  int64_t n_core = 0;                  // 3 色とも飽和した画素の数
  bool core_touches_frame = false;
  double r_in = 0, size_gate = 0;
  std::vector<float> before;           // 窓の復元前の画素
};

class SunGlow {
 public:
  // label：各画素の色、sat0：飽和サイト。どちらも [H*W]。
  void find(const uint8_t* label, const uint8_t* sat0, int H, int W);
  bool active() const { return !components_.empty(); }
  // before：1 回目のデモザイク [H*W*3]。green：カメラ RGB → 線形 sRGB の G の行。
  void capture(const float* before, const std::array<float, 3>& green, float r_sun_px);
  // image：復元後 [H*W*3]。margin：undo の長方形を広げる画素数。undo は null でよい。
  Report apply(float* image, float strength_ev, int margin, Before* undo);

 private:
  int H_ = 0, W_ = 0;
  std::vector<uint8_t> clip_;          // 色ごとの飽和の範囲（ビット 0〜2 が R・G・B）
  std::vector<Component> components_;
  float r_sun_ = 0;
  // 白い太陽の位置探し用の 1/4 の縮小（要る時だけ）
  int qh_ = 0, qw_ = 0;
  std::vector<float> q_green_;
  std::vector<uint8_t> q_any_, q_core_;
};

}  // namespace sun_glow
}  // namespace libraw_enhanced
