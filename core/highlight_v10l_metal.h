// V10L 段 1 のピラミッド（5.6）の Metal 版。CPU 版（highlight_v10l_stage1.cpp の pyramid）と出力がビット一致する。
// 実装は highlight_v10l_metal.mm（-ffp-contract=off・fast-math 無し、シェーダーも fastMath 無し・FMA は明示のみ）。
// Metal が使えない・コンパイル失敗・実行エラーのときは false を返す（呼び出し側は CPU 版を使う）。
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace libraw_enhanced {
namespace v10l {

// in[0]＝a、in[1..]＝チャンネル（CPU 版 pyramid と同じ）。Q の全面のうち idx の位置の値を q[面][k] に書く（面は in.size() 本、最後が確信度の面）。
// 失敗したら false を返し、why に理由を入れる。
bool pyramid_metal(const std::vector<const float*>& in, int H, int W, const std::vector<int64_t>& idx,
                   std::vector<std::vector<double>>& q, std::string& why);

// psync_model・fill_sync の「nblur → hh → psync」を 1 つのコマンドバッファで（途中の面は GPU に置いたまま）。CPU 版 psync（ops.cpp）・nblur（stage1.cpp）とビット一致。
// idx2＝指示面 invf が 1 のサイト、sites＝出力を読むサイト（res に sites の順で入れる）、need＝psync の need（null なら全画素）。
// ジョブごとに Af の値（idx2 の順、n2 個）と w0（w_vals＝idx2 の順の値、または w_bytes＝[H*W] を f32 にしたもの）。H,W≥P。
struct PsyncMetalJob { const float* a_vals; const float* w_vals; const uint8_t* w_bytes; float* res; };
bool psync_sync_metal(int H, int W, int P, bool bycol, const uint8_t* label, const uint8_t* need, const std::vector<int64_t>& idx2,
                      const std::vector<int64_t>& sites, std::vector<PsyncMetalJob>& jobs, std::string& why);
// 計測用：psync_sync_metal の GPU 時間（MTLCommandBuffer の GPUStartTime/GPUEndTime）・壁時計（関数全体）・回数。reset で 0 に戻す。
void psync_metal_stats(double& gpu_sec, double& wall_sec, int& calls, bool reset);

// psync_sync_metal が使い回している GPU の面のバッファをすべて手放す（V10L の処理が終わったら呼ぶ）。
void metal_release_buffers();

// ---- 段 1 の前半。CPU 版（stage1.cpp の own_place・make_shared_planes・variance）とビット一致。log/exp/pow は CPU のまま（libm とビット一致しないため）。
// own_place：CPU が fill_vq(vq の面) で pow(max(m,0),4) を共有メモリに書く → GPU で 3 色の a・b をぼかして Q=max(Sm/max(Nm,1e-8),lo) → finish(Q[3 面、各 H*W])（log は CPU）。
bool own_place_metal(const uint8_t* label, const uint8_t* sat, int H, int W, float lo, const std::function<void(float*)>& fill_vq,
                     const std::function<void(const float*)>& finish, std::string& why);
// 共有の面：out[0..2]＝Ssat、out[3..5]＝Slab、out[6..8]＝Pf（各 H*W の書き込み先）。sk・hk は SatLevels の s・has。
bool shared_planes_metal(const float* m, const uint8_t* label, const uint8_t* sat, int H, int W, const float* sk, const bool* hk, float* const* out,
                         std::string& why);
// 分散の重み：a・u・v から var（max(B3/den−q1²−q2²,1e-12)）を GPU で作り、finish(var)（H*W）に渡す（log・ヒストグラム・a への掛け算は CPU）。
bool variance_metal(const float* a, const float* u, const float* v, int H, int W, const std::function<void(const float*)>& finish, std::string& why);
// post 段の sepE を nplanes 面まとめて（fill が X に入力を直接書き、finish が結果を直接読む）。CPU の sep_e とビット一致。統計は share の枠に足す。
bool sepe_planes_metal(int nplanes, int H, int W, const std::function<void(float*)>& fill, const std::function<void(const float*)>& finish, std::string& why);
// 計測用：[0]=own_place [1]=share [2]=variance の GPU 時間（GPUStartTime/GPUEndTime）・壁時計（CPU の callback と準備を含む関数全体）・回数
void front_metal_stats(double gpu_sec[3], double wall_sec[3], int calls[3], bool reset);

}  // namespace v10l
}  // namespace libraw_enhanced
