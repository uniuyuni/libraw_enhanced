// V10L 段 1 のピラミッド（5.6）の Metal 版。CPU 版（highlight_v10l_stage1.cpp の pyramid）と出力がビット一致する。
// 実装は highlight_v10l_metal.mm（-ffp-contract=off・fast-math 無し、シェーダーも fastMath 無し・FMA は明示のみ）。
// Metal が使えない・コンパイル失敗・実行エラーのときは false を返す（呼び出し側は CPU 版を使う）。
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace libraw_enhanced {
namespace v10l {

// in[0]＝a、in[1..]＝チャンネル（CPU 版 pyramid と同じ）。Q の全面のうち idx の位置の値を q[面][k] に書く（面は in.size() 本、最後が確信度の面）。
// 失敗したら false を返し、why に理由を入れる。
bool pyramid_metal(const std::vector<const float*>& in, int H, int W, const std::vector<int64_t>& idx,
                   std::vector<std::vector<double>>& q, std::string& why);

}  // namespace v10l
}  // namespace libraw_enhanced
