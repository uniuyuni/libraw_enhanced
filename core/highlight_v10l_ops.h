// V10L 段 B1：cv2 と同じ意味の基本演算（f32、単一チャンネル、行優先）。設計書 付録 A。
// -ffp-contract=off・fast-math 無しで作る（FMA を使う所は std::fmaf で明示する）。
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace libraw_enhanced {
namespace v10l {

// cv2.getGaussianKernel(n, sigma, CV_32F)（sigma>0）と同じ f32 の核。
std::vector<float> gaussian_kernel_f32(int n, double sigma);

// 範囲の間、psync の Metal 版（stage1.h の psync_sync_batch）を有効にする（on=false なら何もしない）。
bool metal_enabled();
// 白飛びの近くだけを計算する経路 (出力は全面の経路とビット一致)。LIBRAW_ENHANCED_V10L_LOCAL：0＝使わない、1＝広くても使う (テスト用)、未設定＝自動 (狭い時だけ)
inline int local_mode() {
  const char* e = std::getenv("LIBRAW_ENHANCED_V10L_LOCAL");
  return e && e[0] ? (e[0] == '0' ? 0 : 1) : -1;
}
struct MetalScope {
  explicit MetalScope(bool on);
  ~MetalScope();
  MetalScope(const MetalScope&) = delete;
  MetalScope& operator=(const MetalScope&) = delete;
 private:
  bool prev_, on_;
};
// _sepE の核 GE＝gaussian_kernel_f32(7, 1.0)。CPU・Metal のぼかしと、段 1 が共有の面を作る範囲（核長÷2 の膨張）はこれを使う
const std::vector<float>& sep_e_kernel();
// _sepE：cv2.sepFilter2D(a, CV_32F, GE, GE, BORDER_CONSTANT)。
void sep_e(const float* src, int H, int W, float* dst);
// blur：cv2.GaussianBlur(a, (0,0), 2.0, BORDER_REFLECT)（核 17）。
void blur_s2(const float* src, int H, int W, float* dst);
// cv2.GaussianBlur(a, (0,0), sigma)（f32、BORDER_REFLECT_101、核長 round(sigma*8+1)|1）。
void gaussian_blur_r101(const float* src, int H, int W, double sigma, float* dst, const uint8_t* cell = nullptr);   // cell（H×W）非 null：1 の画素を含む列タイルのその行だけ出力（他の dst は触らない）
// 核を指定するガウスぼかし（縦横とも同じ核）。zero_border：外側を 0 とみなす。false なら BORDER_REFLECT（scipy の既定）。
void gaussian_blur(const float* src, int H, int W, const std::vector<float>& kernel, bool zero_border, float* dst);
// 5.13d：CFA の周期 P（Bayer＝2×2 の繰り返しなら 2、それ以外は 6）。
int phase_period(const uint8_t* label, int H, int W);
// 5.13d：高域 h の位相に同期した成分（ref.psync）。w0＝重み、bycol＝同じ色の位相だけの平均を引く。out は [H*W]。
// psync が計算する範囲の目印：need（[H*W]）のある位相の格子の画素 cm と行 rn（ds＞1 は 1/ds の格子で、1 画素広げる）。
void psync_cells(const uint8_t* need, int W, int P, int hs, int ws, int ds, std::vector<uint8_t>& cm, std::vector<uint8_t>& rn);
// ds＞1 は近似（位相の格子を 1/ds で解く。post 段は既定で ds＝4、env LIBRAW_ENHANCED_V10L_PSYNC_FAST=0 で 1）。
void psync(const float* h, const float* w0, const uint8_t* label, int H, int W, int P, bool bycol, float* out,
            const uint8_t* need = nullptr, int ds = 1);   // need 非 null：out を読む画素（full 解像度）。それ以外の out は 0 のまま
// resize の係数表（Metal 版も同じ表を使う）。area：1 次元の分解表（dx→sx の重み）。linear：xmax＝端の複製が始まる最初の出力。
struct Dec { int di, si; float alpha; };
std::vector<Dec> area_tab(int ssize, int dsize, double scale);
struct Lin { int s0, s1; float a0, a1; };
std::vector<Lin> linear_tab(int ssize, int dsize, int* xmax_out);
// cv2.resize(a, (dw, dh), INTER_AREA)（縮小のみ。dh,dw ≤ sh,sw）。
void resize_area(const float* src, int sh, int sw, float* dst, int dh, int dw);
// cv2.resize(a, (dw, dh), INTER_LINEAR)。
void resize_linear(const float* src, int sh, int sw, float* dst, int dh, int dw);

// numpy の add.reduce（f64、連続）と同じ順序の和（pairwise）。
double np_sum(const double* a, int64_t n);

// np.histogram(x(f32), 600, weights=w(f64)) の 重み和 hh（f64[600]）と bin_edges（f32[601]）。n=0 なら範囲 (0,1)。
void np_histogram_f32(const float* x, const double* w, int64_t n, int nbins, std::vector<double>& hh, std::vector<float>& edges);
// w>0 の要素を元の順に詰めた列 (x と w) の np_histogram_f32 と同じ結果を、詰めた列を作らずに (x・w は長さ N)。
void np_histogram_f32_positive(const float* x, const float* w, int64_t N, int nbins, std::vector<double>& hh, std::vector<float>& edges);

}  // namespace v10l
}  // namespace libraw_enhanced
