// V10L の Metal 版。ピラミッド（5.6）・psync・post の sepE・段 1 の GPU 常駐版（front_gpu_*）はすべて CPU 版とビット一致する。
// 段 1 の log・exp・pow は GPU の float-float 関数（highlight_v10l_metal_cr.h）が作り、丸めの境目に近い要素（約 6%）だけ CPU が libm で作り直す。
// 実装は highlight_v10l_metal.mm（-ffp-contract=off・fast-math 無し、シェーダーも fastMath 無し・FMA は明示のみ）。
// Metal が使えない・コンパイル失敗・実行エラーのときは false を返す（呼び出し側は CPU 版を使う）。
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace libraw_enhanced {
namespace v10l {

// 段 1 の pow の指数（stage1.cpp の Q_E・P_BRIGHT_F と同じ値であることを stage1.cpp の static_assert が固定する。GPU の pow4・pow3 はこの値の専用実装）
constexpr int V10L_Q_E = 4;
constexpr float V10L_P_BRIGHT_F = 3.0f;

// in[0]＝a、in[1..]＝チャンネル（CPU 版 pyramid と同じ）。Q の全面のうち idx の位置の値を q[面][k] に書く（面は in.size() 本、最後が確信度の面）。
// 失敗したら false を返し、why に理由を入れる。
bool pyramid_metal(const std::vector<const float*>& in, int H, int W, const std::vector<int64_t>& idx,
                   std::vector<std::vector<double>>& q, std::string& why);

// psync_model・fill_sync の「nblur → hh → psync」を 1 つのコマンドバッファで（途中の面は GPU に置いたまま）。CPU 版 psync（ops.cpp）・nblur（stage1.cpp）とビット一致。
// idx2＝指示面 invf が 1 のサイト、sites＝出力を読むサイト（res に sites の順で入れる）、need＝psync の need（null なら全画素）。
// ジョブごとに Af の値（idx2 の順、n2 個）と w0（w_vals＝idx2 の順の値、または w_bytes＝[H*W] を f32 にしたもの）。H,W≥P。
// sparse_ok：w_bytes の非 0 と sites が idx2 の中で、need が非 null なら sites の目印と同じ時だけ true。狭い時は idx2 の点だけを計算する (出力は同じ)。
struct PsyncMetalJob { const float* a_vals; const float* w_vals; const uint8_t* w_bytes; float* res; };
bool psync_sync_metal(int H, int W, int P, bool bycol, const uint8_t* label, const uint8_t* need, const std::vector<int64_t>& idx2,
                      const std::vector<int64_t>& sites, std::vector<PsyncMetalJob>& jobs, std::string& why, int ds = 1, bool sparse_ok = false);
// 計測用：psync_sync_metal の GPU 時間（MTLCommandBuffer の GPUStartTime/GPUEndTime）・壁時計（関数全体）・回数。reset で 0 に戻す。
void psync_metal_stats(double& gpu_sec, double& wall_sec, int& calls, bool reset);

// psync_sync_metal が使い回している GPU の面のバッファをすべて手放す（V10L の処理が終わったら呼ぶ）。
void metal_release_buffers();

// post 段の sepE（ガウス 7・σ1）の疎な版：面ごとに（位置 pos, 値 val）だけを置き（ほかは 0）、sepE して gather の位置の値だけを out[面*gather.size()+r] に返す。CPU の sep_e とビット一致。
// resize で 0 埋めしない（使う側が全要素を書く）。大きい作業配列の直列の初期化を避け、ページは並列ループが触る。
template <class T>
struct NoInit : std::allocator<T> {
  template <class U> struct rebind { using other = NoInit<U>; };
  template <class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
  template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
};
template <class T> using RawVec = std::vector<T, NoInit<T>>;
struct SparseSites { RawVec<int64_t> pos; RawVec<float> val; };
bool sepe_sparse_metal(int nplanes, int H, int W, const std::vector<int64_t>& gather, const std::vector<SparseSites>& in, float* out, std::string& why);

// post の案 A の経路（delta_bar・模型・lattice の P0・案 A・明るさ合わせ・下限）を 1 つのコマンドバッファで。CPU が double の所は float-float なので CPU 版とは丸め差がある。
// 配列は idx2 の順（[n2] か [n2*3]）。syn・Fv は PD でなければ null。delta＝delta_bar の sepE の入力（色ごと）。P＝案 A の模型、V1＝最終の値（[n2*3]）。
struct PostF32In {
  int H, W;
  const std::vector<int64_t>* idx2;
  const float *v6s, *m, *pi, *l, *syn, *den, *dk;   // den＝Ssat、dk＝Slab
  const uint8_t *label, *sat, *Fv;
  const SparseSites* delta;
  double eps;
  float lattice_conf, beta;
  int pd, blend;
};
bool post_f32_metal(const PostF32In& in, float* P, float* V1, std::string& why);
// 計測用の GPU 時間（GPUStartTime/GPUEndTime）・壁時計・回数。[0]＝front_gpu_start の cb1a（own_place）と front_gpu_share、[1]＝post の sepE、[2]＝cb1b（源・分散）、
// [3]＝ピラミッド F・M、[4]＝ピラミッド K。壁時計は [0]＝start の呼び出し、[2]＝wait_var、[3]・[4]＝その関数全体。
// listed＝直近の front_gpu_share が使った画素の一覧の長さ（0＝全面の経路）。
void front_metal_stats(double gpu_sec[5], double wall_sec[5], int calls[5], size_t* listed, bool reset);
// 計測用：GPU が「丸めの境目に近い」として CPU の libm で作り直した要素数の累計（[0]＝pow(m,4) の画素、[1]＝log(Q) の画素×色、[2]＝源の画素、[3]＝log(var) の画素）。
void front_metal_bad(size_t out[4], bool reset);
// 実行ごとの自己点検（front_gpu_start が行うもの）を単独で：GPU の log・exp・pow4・pow3 を固定の標本 4×2^18 点で libm と比べる。bad でないのに違う点があれば false（why に理由）。n_bad＝bad の点の数。
bool front_metal_selfcheck(std::string& why, size_t* n_bad);

// ---- 段 1 を GPU に置いたまま流す（GPU 設定時の既定。CPU 版とビット一致）。
// 順番：start（pow4 を作って bad を CPU で直し、own_place を積んで commit）→ share（共有の面を積んで commit）→ wait_share（own_place の bad を直し、源を積む。idx2 を決める CPU 処理へ Pf を渡す）→
// take_shared → wait_var（源の bad を直し、分散を回して bad を直す。a と log var を CPU がヒストグラムの中央値 v0 に使う）→ pyr_fm（a を v0 で直してピラミッド F と M）→ pyr_k。
// bad のリストが容量を超えたら失敗を返す（呼び出し側が CPU 版で流し直す）。
// どれかが false を返したら、呼び出し側は GPU の結果を捨てて最初から CPU 版で流し直す。
struct FrontGpu;
struct FrontGpuDeleter { void operator()(FrontGpu*) const; };
using FrontGpuPtr = std::unique_ptr<FrontGpu, FrontGpuDeleter>;
// s3・has3＝SatLevels の s・has、lnfl・ratio＝源の閾値と比（stage1.cpp）、lo＝pow(EPS,4)。失敗したら nullptr（why に理由）。
FrontGpuPtr front_gpu_start(const float* m, const uint8_t* label, const uint8_t* sat, int H, int W, const float* s3, const bool* has3,
                            float lnfl, float ratio, float lo, std::string& why);
// 共有の面（Ssat・Slab・Pf、3 色）を作って commit する。u が非空なら、u の画素の値だけを u の順の一覧に集める（sat を核の半径だけ膨らませた集合。外では
// Ssat＝+0 なので Pf は 1 か NaN になり、idx2 に入らない）。u が空なら全面を持つ。
bool front_gpu_share(FrontGpu& f, const std::vector<uint32_t>& u, std::string& why);
// share の完了を待ち、Pf[3]（u の順、u が空なら H*W。GPU の共有メモリ。take_shared まで有効）を返す。
bool front_gpu_wait_share(FrontGpu& f, const float* Pf[3], std::string& why);
// share の 9 面（Ssat・Slab・Pf を 3 色ずつ）から idx2 の順の値を写し、GPU のバッファを 1 色ずつ返す。share の u が非空の時は at[r]＝idx2[r] の画素が
// u の何番目かで引く（全面の時は idx2 で引き、at は読まない）。wait_share の後に 1 回だけ呼ぶ。2 回目や share の前は呼ぶ順の誤りなので std::logic_error を投げる
void front_gpu_take_shared(FrontGpu& f, const std::vector<int64_t>& idx2, const std::vector<int64_t>& at, std::vector<float> ssat[3],
                           std::vector<float> slab[3], std::vector<float> pf[3]);
// 分散の完了を待ち、a（H*W）と log var（a>0 の画素だけ、他は 0。H*W）を返す（GPU の共有メモリ）。
bool front_gpu_wait_var(FrontGpu& f, const float** a, const float** lvar, std::string& why);
// a *= min(1, v0/var) のあと、ピラミッド F（in＝a・u・v）と M（in＝mvals の 3 面＝wM・a1・a2、各 idx.size() 個を idx の位置に置く）を 1 つのコマンドバッファで回し、
// idx2 の位置の Q を qF・qM（3 行、最後が確信度）に。wait_var の後。
bool front_gpu_pyr_fm(FrontGpu& f, float v0, const std::vector<int64_t>& idx, const std::vector<int64_t>& idx2, const float* mvals,
                      std::vector<std::vector<double>>& qF, std::vector<std::vector<double>>& qM, std::string& why);
// ピラミッド K（in＝kvals の 2 面＝wf・cfp、各 idx.size() 個）。qK は 2 行（最後が確信度）。pyr_fm の後。
bool front_gpu_pyr_k(FrontGpu& f, const float* kvals, std::vector<std::vector<double>>& qK, std::string& why);

// X-Trans の 2 回目のデモザイクの 1-pass 近似（libraw_wrapper.cpp の demosaic2_xtrans_fast と同じ式・順序。ビット一致）。
// in1・out1＝1 回目の入力と出力（[H*W][3]）、changed・own は Pipeline::SparseDemosaicFn の通り、out は [H*W][3]（先頭がページ境界で長さがページの倍数）。
bool demosaic2_xtrans_fast_metal(const float* in1, const float* out1, const uint8_t* changed, const float* own, float* out,
                                 int H, int W, const char xtrans[6][6], float maximum, std::string& why);

}  // namespace v10l
}  // namespace libraw_enhanced
