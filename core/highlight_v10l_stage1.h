// V10L 段 B1：段 1（φ、M、色の場、照合、ℓ_M、_fill3、δ、N1L）と post（P7、P7Yown）の純粋カーネル（CPU のみ）。
// 設計書 docs/highlight-recovery/predemosaic_stage1_design_v10l.md 5.4〜5.16、12 節。式・定数・型は
// tools/highlight_recovery/v10l/ref.py（stage1_v10l / post_p / post_luma）が正。
// 入力 sat は near-clip 込みの飽和サイト（段 A の結果）。デモザイク（V6s）は呼び出し側が作って post に渡す。
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "highlight_v10l.h"

namespace libraw_enhanced {
namespace v10l {

struct Stage1Result {
  bool no_sat = true;             // sat が空なら true（x'＝m、他は空）
  std::vector<int64_t> idx;       // sat のサイト（昇順、n 個）
  std::vector<int64_t> idx2;      // φ<1 のどれかか sat の画素（昇順、n2 個）
  std::vector<double> phi;        // [n,3] sat のサイトでの φ（f64 に広げた f32）
  std::vector<float> l;           // [n2,3] ℓ（f32、post へ渡す形）
  std::vector<float> delta;       // [n] δ_q
  std::vector<float> x;           // [H*W] N1L の前
  std::vector<float> xp;          // [H*W] x'（N1L の後）
  std::vector<std::pair<std::string, double>> timings;  // 段ごとの秒
};

// m：[H*W] f32、label：0/1/2、sat：0/1（near-clip 込み）、bn：[H*W*3] f32（飽和を直す前のデモザイク）。
Stage1Result stage1(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat, const float* bn);

struct PostResult {
  std::vector<float> P;   // [H*W*3] post_p の出力
  std::vector<float> V1;  // [H*W*3] P7Yown の出力
  std::vector<std::pair<std::string, double>> timings;
};
// own_floor：5.15 の 5 の直し（自色が sat の画素で V1_c≥m）。false で従来（B1 と同じ）。
// lattice_fix：GL（5.13b post_p の G×(1−π) と 5.14 の L1 post_luma）。false で従来の post_p・P7Yown。
// V6s：2 回目のデモザイク [H*W*3]。idx2 / idx / l / delta は stage1 の結果（φ は内部で作り直す、5.13）。
PostResult post(const float* V6s, const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat,
                const std::vector<int64_t>& idx, const std::vector<int64_t>& idx2, const std::vector<float>& l,
                const std::vector<float>& delta, bool own_floor = true, bool lattice_fix = true);

}  // namespace v10l
}  // namespace libraw_enhanced
