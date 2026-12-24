// V10L 段 B1：段 1（φ、M、色の場、照合、ℓ_M、_fill3、δ、N1L）と post（P7、P7Yown）の純粋カーネル（CPU のみ）。
// 設計書 docs/highlight-recovery/predemosaic_stage1_design_v10l.md 5.4〜5.16、12 節。式・定数・型は
// tools/highlight_recovery/v10l/ref.py（stage1_v10l / post_p / post_luma）が正。
// 入力 sat は near-clip 込みの飽和サイト（段 A の結果）。デモザイク（V6s）は呼び出し側が作って post に渡す。
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "highlight_v10l.h"

namespace libraw_enhanced {
namespace v10l {

// 段 1・pd_fill・post が同じ入力（m、label、sat、idx2）から作る面を 1 回だけ作って共有する（出力は変わらない）。
// Pf＝φ（5.4）、Ssat[k]＝sepE(自色 k の sat のサイト)、Slab[k]＝sepE(自色 k のサイト)、Binv＝blur(idx2 の指示面)（PD の同期除去で使う、idx2 が決まってから）。
// 面の読み取り専用の見え方。CPU 版は std::vector を持ち、GPU 版は GPU の共有メモリ（MTLBuffer）をコピー無しでそのまま指す（owner が持ち主）。
struct PlaneView {
  const float* p = nullptr;
  size_t n = 0;
  std::shared_ptr<const void> owner;
  PlaneView() = default;
  PlaneView(std::vector<float>&& v) {
    auto o = std::make_shared<std::vector<float>>(std::move(v));
    p = o->data(); n = o->size(); owner = std::move(o);
  }
  PlaneView(const float* p_, size_t n_, std::shared_ptr<const void> o) : p(p_), n(n_), owner(std::move(o)) {}
  const float& operator[](size_t i) const { return p[i]; }
  const float* data() const { return p; }
  size_t size() const { return n; }
  const float* begin() const { return p; }
  const float* end() const { return p + n; }
};
struct SharedPlanes {
  PlaneView Pf[3], Ssat[3], Slab[3];
  std::vector<float> Binv;
};
// Pf・Ssat・Slab を作る（Binv は空）。
SharedPlanes make_shared_planes(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat);   // CPU 版（GPU 設定の stage1 は own_place から GPU で作って共有の面に写す）

// テスト用：ピラミッド（5.6）の Q を idx の位置で読んだ値（in.size() 本、最後が確信度）。in[0]＝a、in[1..]＝チャンネル。
// use_metal で Metal 版を試す（used_metal に実際に Metal で作ったかを返す。使えなければ CPU）。
std::vector<std::vector<double>> pyramid_q(const std::vector<const float*>& in, int H, int W, const std::vector<int64_t>& idx,
                                           bool use_metal, bool* used_metal = nullptr);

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
  SharedPlanes shared;            // pd_fill・post に渡せる共有の面
};

// m：[H*W] f32、label：0/1/2、sat：0/1（near-clip 込み）、bn：[H*W*3] f32（飽和を直す前のデモザイク）。
Stage1Result stage1(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat, const float* bn,
                   bool want_xp = true,    // want_xp=false で N1L（xp）を作らない（PD は使わない）
                   bool use_metal = false);  // 段 1（own_place・share・源・分散・ピラミッド F/K/M）を GPU に置いたまま流す（CPU 版とビット一致。log・exp・pow は丸めの境目に近い要素だけ CPU の libm）。失敗したら CPU 版（ピラミッドだけ Metal）

// psync_model・fill_sync：nblur → hh → psync（ref.psync）を、idx2（invf＝1 のサイト）の値から作って sites の値だけ返す。
// ジョブごとに a_vals（Af の idx2 の順の値）と w0（w_vals＝idx2 の順の値、または w_bytes＝[H*W] の 0/1 を f32 にしたもの）。res[j]＝sites[j] の出力。
// need＝psync の need（null なら全画素）、sh＝Binv の共有（null なら作る）。use_metal なら 1 つのコマンドバッファで GPU に（CPU 版とビット一致。使えなければ CPU）。
// 戻り＝Metal で計算したか。
struct PsyncSyncJob { const float* a_vals; const float* w_vals; const uint8_t* w_bytes; float* res; };
bool psync_sync_batch(const uint8_t* label, int H, int W, bool bycol, const std::vector<int64_t>& idx2, const std::vector<int64_t>& sites,
                      const uint8_t* need, std::vector<PsyncSyncJob>& jobs, SharedPlanes* sh, bool use_metal, int ds = 1);

// 5.13d PD の埋め：案 G の持ち上げ（実測サイト）→ N1L と同期除去の埋め（fill_sync）を担い手 c で混ぜる。
// x＝stage1 の R.x（N1L の前。この面の上で書き換えて xd にするので、要らなければ move で渡す）、idx2・l＝stage1 の結果（idx2 は sat を含むこと）、bn＝飽和を直す前のデモザイク [H*W*3]。ref.pd_fill と同じ。
struct PdFillResult {
  std::vector<float> xd;        // [H*W] x_pd（sat のサイトは混ぜた値、実測サイトは持ち上げ後の値）
  std::vector<uint8_t> moved;   // [H*W] 持ち上げた実測サイト
  std::vector<std::pair<std::string, double>> timings;
};
PdFillResult pd_fill(const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat, const float* bn,
                     const std::vector<int64_t>& idx2, const std::vector<float>& l, std::vector<float> x,
                     SharedPlanes* sh = nullptr);   // sh＝stage1 の共有（null なら作る）

// 案A の明るさ合わせの強さ β（12/19 ユーザー決定）。V1 = P0 + β(V1_A − P0)。ref.py の LUMA_MATCH と同じ値。
constexpr float LUMA_MATCH = 0.3f;

struct PostResult {
  std::vector<float> P;   // [H*W*3] post_p の出力（want_p=false なら空）
  std::vector<float> V1;  // [H*W*3] P7Yown の出力（v1_out を渡したら空）
  std::vector<std::pair<std::string, double>> timings;
};
// own_floor：5.15 の 5 の直し（自色が sat の画素で V1_c≥m）。false で従来（B1 と同じ）。
// lattice_fix：GL（5.13b post_p の G×(1−π) と 5.14 の L1 post_luma）。false で従来の post_p・P7Yown。
// case_a：lattice_fix=true のとき案A（5.13c：L1 を 3 回かけ、不足を模型に戻す。own_floor は見ない）。false で GL。
// luma_match：案A のとき V1 = P0 + β(V1_A − P0)（P0＝GL の P）。1 で案A そのもの、0 で P0。
// pd_bn（非 null）：5.13d PD の後段（ref.pd_post ＋ v10l_stage1 の案 H の下限）。V6s はデモザイクの出力そのまま、bn は飽和を直す前のデモザイク [H*W*3]。
//   案 H（補間値は bn を下回らない）→ 同期除去つきの模型 → V1 = P0 + β_loc(V1_A − P0)（β_loc＝1−(1−β)c、β＝luma_match）→ 下限（bn、自色 sat は m）。
//   lattice_fix・case_a・own_floor は見ない。
// V6s：2 回目のデモザイク [H*W*3]。idx2 / idx / l / delta は stage1 の結果（φ は内部で作り直す、5.13）。
PostResult post(const float* V6s, const float* m, const uint8_t* label, int H, int W, const SatLevels& lv, const uint8_t* sat,
                const std::vector<int64_t>& idx, const std::vector<int64_t>& idx2, const std::vector<float>& l,
                const std::vector<float>& delta, bool own_floor = true, bool lattice_fix = true, bool case_a = true, float luma_match = LUMA_MATCH,
                const float* pd_bn = nullptr, SharedPlanes* sh = nullptr,   // sh＝stage1 の共有（null なら作る）
                bool want_p = true,   // false：P を返さない（案A の経路は P を読まない。他の経路は読むので作る）
                float* v1_out = nullptr,    // 非 null：V1 をここに書く（[H*W*3]。pd_bn と同じ面でよい）
                float* v6_work = nullptr);  // 非 null：PD の下限後の V6s をここに作る（V6s と同じ面でよい）

}  // namespace v10l
}  // namespace libraw_enhanced
