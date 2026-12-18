// V10L 段 B1：cv2 と同じ意味の基本演算（f32、単一チャンネル、行優先）。設計書 付録 A。
// -ffp-contract=off・fast-math 無しで作る（FMA を使う所は std::fmaf で明示する）。
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libraw_enhanced {
namespace v10l {

// cv2.getGaussianKernel(n, sigma, CV_32F)（sigma>0）と同じ f32 の核。
std::vector<float> gaussian_kernel_f32(int n, double sigma);

// _sepE：cv2.sepFilter2D(a, CV_32F, GE, GE, BORDER_CONSTANT)。GE＝gaussian_kernel_f32(7, 1.0)。
void sep_e(const float* src, int H, int W, float* dst);
// blur：cv2.GaussianBlur(a, (0,0), 2.0, BORDER_REFLECT)（核 17）。
void blur_s2(const float* src, int H, int W, float* dst);
// cv2.resize(a, (dw, dh), INTER_AREA)（縮小のみ。dh,dw ≤ sh,sw）。
void resize_area(const float* src, int sh, int sw, float* dst, int dh, int dw);
// cv2.resize(a, (dw, dh), INTER_LINEAR)。
void resize_linear(const float* src, int sh, int sw, float* dst, int dh, int dw);

// numpy の add.reduce（f64、連続）と同じ順序の和（pairwise）。
double np_sum(const double* a, int64_t n);

// np.histogram(x(f32), 600, weights=w(f64)) の 重み和 hh（f64[600]）と bin_edges（f32[601]）。n=0 なら範囲 (0,1)。
void np_histogram_f32(const float* x, const double* w, int64_t n, int nbins, std::vector<double>& hh, std::vector<float>& edges);

}  // namespace v10l
}  // namespace libraw_enhanced
