#include "libraw_wrapper.h"
#include "lateral_ca_estimator.h"
#include "highlight_v10l_pipeline.h"
#ifdef __APPLE__
#include "highlight_v10l_metal.h"
#endif
#include "metal/constants.h"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <deque>
#include <unordered_map>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <vector>

// LibRaw ヘッダー
#include <libraw/libraw.h>

#ifdef __arm64__
#include "accelerator.h"
#include "camera_matrices.h"
#include "cpu_accelerator.h"
#endif
#include "metal/shader_common.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace libraw_enhanced {

// ---------------------------------------------------------------------------
// box_filter_normalized — separable sliding-window box blur (float, planar)
//
// #pragma float_control(precise, on) is REQUIRED here.
//
// The build uses -Ofast which enables -fassociative-math, permitting the
// compiler to reorder floating-point operations for SIMD. The sliding-window
// accumulator (sum += / sum -=) is order-sensitive: different SIMD groupings
// of the same sum produce slightly different results due to FP rounding. The
// grouping depends on the data-pointer alignment at runtime; because heap
// allocations are ASLR-randomised between process runs, std::vector<float>
// buffers land at different alignments each run, causing different FP sums
// and therefore different output pixels. Forcing precise FP semantics for
// this function eliminates that run-to-run variation while leaving -Ofast in
// effect everywhere else.
// ---------------------------------------------------------------------------
#pragma float_control(precise, on, push)
static void box_filter_normalized(const std::vector<float> &src,
                                  std::vector<float> &dst,
                                  std::vector<float> &tmp,
                                  size_t width, size_t height, int radius) {
  if (src.size() != width * height || dst.size() != src.size() ||
      tmp.size() != src.size() || width == 0 || height == 0) {
    return;
  }

#ifdef _OPENMP
#pragma omp parallel for
#endif
  for (size_t y = 0; y < height; ++y) {
    const size_t row = y * width;
    float sum = 0.0f;
    const size_t first_right = std::min(width - 1, static_cast<size_t>(radius));
    for (size_t x = 0; x <= first_right; ++x) {
      sum += src[row + x];
    }

    for (size_t x = 0; x < width; ++x) {
      const size_t left = x > static_cast<size_t>(radius)
                              ? x - static_cast<size_t>(radius)
                              : 0;
      const size_t right = std::min(width - 1, x + static_cast<size_t>(radius));
      tmp[row + x] = sum / static_cast<float>(right - left + 1);

      const size_t remove_x = x >= static_cast<size_t>(radius)
                                  ? x - static_cast<size_t>(radius)
                                  : width;
      const size_t add_x = x + static_cast<size_t>(radius) + 1;
      if (remove_x < width) {
        sum -= src[row + remove_x];
      }
      if (add_x < width) {
        sum += src[row + add_x];
      }
    }
  }

#ifdef _OPENMP
#pragma omp parallel for
#endif
  for (size_t x = 0; x < width; ++x) {
    float sum = 0.0f;
    const size_t first_bottom = std::min(height - 1, static_cast<size_t>(radius));
    for (size_t y = 0; y <= first_bottom; ++y) {
      sum += tmp[y * width + x];
    }

    for (size_t y = 0; y < height; ++y) {
      const size_t top = y > static_cast<size_t>(radius)
                             ? y - static_cast<size_t>(radius)
                             : 0;
      const size_t bottom = std::min(height - 1, y + static_cast<size_t>(radius));
      dst[y * width + x] = sum / static_cast<float>(bottom - top + 1);

      const size_t remove_y = y >= static_cast<size_t>(radius)
                                  ? y - static_cast<size_t>(radius)
                                  : height;
      const size_t add_y = y + static_cast<size_t>(radius) + 1;
      if (remove_y < height) {
        sum -= tmp[remove_y * width + x];
      }
      if (add_y < height) {
        sum += tmp[add_y * width + x];
      }
    }
  }
}
#pragma float_control(pop)

class LibRawWrapper::Impl {
public:
  LibRaw processor;
  py::object sensor_snapshot = py::none();
  ProcessingTimes timing_info; // 処理時間情報
  std::vector<uint8_t> input_buffer;

#ifdef __arm64__
  std::unique_ptr<Accelerator> accelerator;

  ProcessingParams current_params;
  bool params_applied = false; // set_processing_params() has run
  std::array<float, 12> last_color_matrix;
  std::array<float, 12> last_color_matrix_prophoto;
  std::vector<float> last_highlight_mask;
  size_t last_highlight_mask_width = 0;
  size_t last_highlight_mask_height = 0;
  LateralCaField last_lateral_ca_field;
  float last_chroma_reference_level = 0.f;
  // Saturation threshold (maximum / data_maximum) the last decode used; the
  // decode takes it from adjust_maximum's float result, which is not exactly
  // what get_threshold() recomputes from LibRaw's integer fields.  0 = none.
  float last_decode_threshold = 0.f;
  // Per-channel (R, G, B) saturation levels the old highlight recovery used in
  // the last decode (see compute_saturation_levels); 0 = none.
  std::array<float, 3> last_decode_sat_levels{{0.f, 0.f, 0.f}};
  std::array<float, 4> last_effective_white_balance{{1.f, 1.f, 1.f, 1.f}};
  std::array<unsigned, 4> last_applied_black_levels{{0, 0, 0, 0}};
  bool last_black_levels_available = false;
  bool last_spatial_black_levels = false;
  float last_normalization_maximum = 0.f;
  HotPixelReport last_hot_pixels;
  std::vector<std::array<int, 3>> last_hot_visible;  // for the V10L raw copy
  std::shared_ptr<sun_glow::Before> last_pre_sun_glow;  // null = nothing was brightened
  struct HotOriginal { int row, col, channel, value; };  // black-subtracted
  std::vector<HotOriginal> last_hot_originals;
#endif

  //===============================================================
  // 高精度タイマーユーティリティ
  //===============================================================
  std::chrono::high_resolution_clock::time_point timer_start;

  void start_timer() {
    timer_start = std::chrono::high_resolution_clock::now();
  }

  double get_elapsed_time() {
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
        end - timer_start);
    return duration.count() / 1000000.0; // 秒単位で返す
  }

  //===============================================================
  // ゼロを無くす
  //===============================================================

  void remove_zeroes() {
    auto &imgdata = processor.imgdata;

    // === メイン処理: 全ピクセルをスキャンしてゼロ値を補間 ===

    for (unsigned row = 0; row < imgdata.sizes.height; row++) {
      for (unsigned col = 0; col < imgdata.sizes.width; col++) {

        // 現在のピクセル値を取得
        unsigned short &current_pixel =
            imgdata.image[((row) >> imgdata.rawdata.ioparams.shrink) *
                              imgdata.sizes.iwidth +
                          ((col) >> imgdata.rawdata.ioparams.shrink)]
                         [fcol_bayer_native(row, col, imgdata.idata.filters)];

        // ゼロピクセルが見つかった場合のみ処理
        if (current_pixel == 0) {

          // --- 周辺5x5領域から同色ピクセルを探して平均値を計算 ---

          unsigned int pixel_sum = 0;   // 有効ピクセル値の合計
          unsigned int valid_count = 0; // 有効ピクセルの個数

          // 中心から半径2ピクセルの5x5領域をスキャン
          for (int search_row = (int)row - 2; search_row <= (int)row + 2;
               search_row++) {
            for (int search_col = (int)col - 2; search_col <= (int)col + 2;
                 search_col++) {

              // --- 境界チェック ---
              if (search_row < 0 || search_row >= (int)imgdata.sizes.height ||
                  search_col < 0 || search_col >= (int)imgdata.sizes.width) {
                continue; // 画像範囲外はスキップ
              }

              // --- 同色ピクセルかつ非ゼロの場合のみ使用 ---
              unsigned short neighbor_pixel =
                  imgdata
                      .image[((search_row) >> imgdata.rawdata.ioparams.shrink) *
                                 imgdata.sizes.iwidth +
                             ((search_col) >> imgdata.rawdata.ioparams.shrink)]
                            [fcol_bayer_native(search_row, search_col,
                                               imgdata.idata.filters)];

              // 条件チェック:
              // 1. 同じ色チャンネル (R,G,B,G2)
              // 2. ゼロでない値
              if (fcol_bayer_native(search_row, search_col,
                                    imgdata.idata.filters) ==
                      fcol_bayer_native(row, col, imgdata.idata.filters) &&
                  neighbor_pixel != 0) {
                pixel_sum += neighbor_pixel;
                valid_count++;
              }
            }
          }

          // --- 補間値の計算と適用 ---
          if (valid_count > 0) {
            // 平均値を計算してゼロピクセルを置き換え
            current_pixel = pixel_sum / valid_count;
          }
          // 注意: 周辺にも同色の有効ピクセルがない場合は0のまま残る
        }
      }
    }
  }

  //===============================================================
  // ブラックレベル調整
  //===============================================================

  void adjust_bl() {
    // === ステップ1: ユーザー指定のブラックレベルを適用 ===
    bool user_values_applied = apply_user_black_levels();

    // === ステップ2: 2D配列形式のブラックレベルを処理 ===
    if (has_2d_black_level_pattern()) {
      process_2d_black_level_pattern();
    }

    // === ステップ3: 基本ブラックレベル配列から共通部分を抽出 ===
    extract_common_black_level_from_basic_array();

    // === ステップ4: 2D配列部分から共通部分を抽出 ===
    extract_common_black_level_from_2d_array();

    // === ステップ5: 最終的な調整 ===
    finalize_black_levels();
  }

  // ユーザー指定のブラックレベル値を適用
  bool apply_user_black_levels() {
    auto &imgdata = processor.imgdata;
    bool applied = false;

    // 全体のブラックレベルがユーザー指定されている場合
    if (imgdata.params.user_black >= 0) {
      imgdata.color.black = imgdata.params.user_black;
      applied = true;
    }

    // 色別のブラックレベルがユーザー指定されている場合
    for (int i = 0; i < 4; i++) {
      if (imgdata.params.user_cblack[i] > -1000000) {
        imgdata.color.cblack[i] = imgdata.params.user_cblack[i];
        applied = true;
      }
    }

    // ユーザー指定値が適用された場合、2D配列パターンをリセット
    if (applied) {
      imgdata.color.cblack[4] = 0; // 2D配列の幅
      imgdata.color.cblack[5] = 0; // 2D配列の高さ
    }

    return applied;
  }

  // 2D配列形式のブラックレベルパターンがあるかチェック
  bool has_2d_black_level_pattern() {
    auto &imgdata = processor.imgdata;
    return (imgdata.idata.filters > 1000 &&
            (imgdata.color.cblack[4] + 1) / 2 == 1 &&
            (imgdata.color.cblack[5] + 1) / 2 == 1);
  }

  // Bayerパターン用の2D配列処理
  void process_2d_black_level_pattern() {
    auto &imgdata = processor.imgdata;
    // 各位置の色を特定
    int color_at_position[4];
    int green_count = 0;
    int last_green_pos = -1;

    for (int pos = 0; pos < 4; pos++) {
      color_at_position[pos] = fcol_bayer_native(
          pos / 2, pos % 2, imgdata.idata.filters); // FC: Filter Color関数

      if (color_at_position[pos] == 1) { // Green
        green_count++;
        last_green_pos = pos;
      }
    }

    // 複数のGreenがある場合、最後のものを別色として扱う
    if (green_count > 1 && last_green_pos >= 0) {
      color_at_position[last_green_pos] = 3; // 第2のGreen
    }

    // 2D配列の値を対応する色のブラックレベルに加算
    for (int pos = 0; pos < 4; pos++) {
      int row = pos / 2;
      int col = pos % 2;
      int array_index =
          6 + (row % imgdata.color.cblack[4]) * imgdata.color.cblack[5] +
          (col % imgdata.color.cblack[5]);

      imgdata.color.cblack[color_at_position[pos]] +=
          imgdata.color.cblack[array_index];
    }

    // 2D配列パターンを無効化
    imgdata.color.cblack[4] = 0;
    imgdata.color.cblack[5] = 0;
  }

  // Fuji RAF DNG形式の特別処理
  void process_fuji_raf_format() {
    auto &imgdata = processor.imgdata;
    // 単純に全色に同じ値を加算
    for (int c = 0; c < 4; c++) {
      imgdata.color.cblack[c] += imgdata.color.cblack[6];
    }

    imgdata.color.cblack[4] = 0;
    imgdata.color.cblack[5] = 0;
  }

  // 基本ブラックレベル配列（cblack[0-3]）から共通部分を抽出
  void extract_common_black_level_from_basic_array() {
    auto &imgdata = processor.imgdata;
    // Fuji RAF DNG形式の特別処理
    if (imgdata.idata.filters <= 1000 && imgdata.color.cblack[4] == 1 &&
        imgdata.color.cblack[5] == 1) {
      process_fuji_raf_format();
    }

    // 4色の最小値を見つける
    int min_black = imgdata.color.cblack[3];
    for (int c = 0; c < 3; c++) {
      if (min_black > imgdata.color.cblack[c]) {
        min_black = imgdata.color.cblack[c];
      }
    }

    // 各色から最小値を引いて、共通部分をblackに移す
    for (int c = 0; c < 4; c++) {
      imgdata.color.cblack[c] -= min_black;
    }
    imgdata.color.black += min_black;
  }

  // 2D配列部分（cblack[6+]）から共通部分を抽出
  void extract_common_black_level_from_2d_array() {
    auto &imgdata = processor.imgdata;
    if (!imgdata.color.cblack[4] || !imgdata.color.cblack[5]) {
      return; // 2D配列がない場合は何もしない
    }

    int array_size = imgdata.color.cblack[4] * imgdata.color.cblack[5];

    // 2D配列の最小値を見つける
    int min_value = imgdata.color.cblack[6];
    for (int i = 1; i < array_size; i++) {
      if (min_value > imgdata.color.cblack[6 + i]) {
        min_value = imgdata.color.cblack[6 + i];
      }
    }

    // 各要素から最小値を引く
    int non_zero_count = 0;
    for (int i = 0; i < array_size; i++) {
      imgdata.color.cblack[6 + i] -= min_value;
      if (imgdata.color.cblack[6 + i] != 0) {
        non_zero_count++;
      }
    }

    // 共通部分をblackに移す
    imgdata.color.black += min_value;

    // すべてが0になった場合、2D配列を無効化
    if (non_zero_count == 0) {
      imgdata.color.cblack[4] = 0;
      imgdata.color.cblack[5] = 0;
    }
  }

  // 最終的なブラックレベルの調整
  void finalize_black_levels() {
    auto &imgdata = processor.imgdata;
    // 各色のブラックレベルに共通ブラックレベルを加算
    for (int c = 0; c < 4; c++) {
      imgdata.color.cblack[c] += imgdata.color.black;
    }
  }

  //===============================================================
  // LibRaw-compatible black level correction (internal function)
  //===============================================================
  void apply_black_level_correction(ImageBuffer &raw_buffer) {
    std::cout << "📋 Apply black level subtraction: "
              << processor.imgdata.color.black << std::endl;

    // Extract black level data from LibRaw
    int cblack[4];
    for (int i = 0; i < 4; i++) {
      cblack[i] = processor.imgdata.color.cblack[i];
    }
    const bool per_channel_black = cblack[0] || cblack[1] || cblack[2] || cblack[3];
    last_spatial_black_levels = processor.imgdata.color.cblack[4] && processor.imgdata.color.cblack[5];
    for (int i = 0; i < 4; ++i)
      last_applied_black_levels[i] = (per_channel_black || last_spatial_black_levels)
          ? cblack[i] : processor.imgdata.color.black;
    last_black_levels_available = true;

    size_t total_pixels = raw_buffer.width * raw_buffer.height;

    // Largest black-subtracted value (before clamping), as LibRaw's
    // subtract_black_internal records it in data_maximum
    int dmax = 0;

    // Check if we have positional black level data (cblack[4] and cblack[5])
    if (processor.imgdata.color.cblack[4] &&
        processor.imgdata.color.cblack[5]) {
      // Complex black level with position-dependent correction
      std::cout << "📋 Using position-dependent black level correction"
                << std::endl;

#ifdef _OPENMP
#pragma omp parallel for reduction(max : dmax)
#endif
      for (size_t q = 0; q < total_pixels; q++) {
        for (int c = 0; c < 4; c++) {
          int val = raw_buffer.image[q][c];

          // Position-dependent black level correction (LibRaw formula)
          int row = q / raw_buffer.width;
          int col = q % raw_buffer.width;
          int pos_black =
              processor.imgdata.color
                  .cblack[6 +
                          (row % processor.imgdata.color.cblack[4]) *
                              processor.imgdata.color.cblack[5] +
                          (col % processor.imgdata.color.cblack[5])];

          val -= pos_black;
          val -= cblack[c];
          dmax = std::max(dmax, val);

          // Clamp to valid range
          if (val < 0)
            val = 0;
          if (val > (int)processor.imgdata.color.maximum)
            val = processor.imgdata.color.maximum;

          raw_buffer.image[q][c] = val;
        }
      }

    } else if (cblack[0] || cblack[1] || cblack[2] || cblack[3]) {
      // Simple per-channel black level correction
      std::cout << "📋 Using per-channel black level correction: " << cblack[0]
                << "," << cblack[1] << "," << cblack[2] << "," << cblack[3]
                << std::endl;

#ifdef _OPENMP
#pragma omp parallel for reduction(max : dmax)
#endif
      for (size_t q = 0; q < total_pixels; q++) {
        for (int c = 0; c < 4; c++) {
          int val = raw_buffer.image[q][c];
          val -= cblack[c];
          dmax = std::max(dmax, val);

          // Clamp to valid range
          if (val < 0)
            val = 0;
          if (val > (int)processor.imgdata.color.maximum)
            val = processor.imgdata.color.maximum;

          raw_buffer.image[q][c] = val;
        }
      }

    } else {
      // Fallback: simple global black level
      std::cout << "📋 Using global black level: "
                << processor.imgdata.color.black << std::endl;

#ifdef _OPENMP
#pragma omp parallel for reduction(max : dmax)
#endif
      for (size_t q = 0; q < total_pixels; q++) {
        for (int c = 0; c < 4; c++) {
          int val = raw_buffer.image[q][c];
          val -= processor.imgdata.color.black;
          dmax = std::max(dmax, val);

          // Clamp to valid range
          if (val < 0)
            val = 0;
          if (val > (int)processor.imgdata.color.maximum)
            val = processor.imgdata.color.maximum;

          raw_buffer.image[q][c] = val;
        }
      }
    }

    processor.imgdata.color.data_maximum = dmax & 0xffff;

    std::cout << "✅ Black level subtraction completed for " << total_pixels
              << " pixels" << std::endl;
  }

  //===============================================================
  // Repair of listed hot pixels (on the black-subtracted 4-channel mosaic)
  //===============================================================
  // A listed site is replaced by the median of its 8 nearest same-colour sites
  // only if it exceeds all of them by more than the noise threshold and its 8
  // direct neighbours are not lifted with it (real light spreads to them).
  void repair_hot_pixels(ImageBuffer &raw_buffer,
                         const std::vector<std::array<int, 2>> &list) {
    auto &imgdata = processor.imgdata;
    last_hot_pixels = HotPixelReport{};
    last_hot_visible.clear();
    last_hot_originals.clear();
    if (list.empty()) return;
    last_hot_pixels.requested = int(list.size());
    // raw_image positions map 1:1 to the mosaic only for plain Bayer / X-Trans
    if (!imgdata.rawdata.raw_image || !imgdata.idata.filters ||
        imgdata.rawdata.ioparams.fuji_width || !last_black_levels_available) {
      std::cout << "📋 hot_pixels: not supported for this raw, skipped" << std::endl;
      return;
    }
    const auto &sz = imgdata.sizes;
    const bool xtrans_cfa = imgdata.idata.filters == FILTERS_XTRANS;
    const int shrink = imgdata.rawdata.ioparams.shrink;
    const int H = std::min<int>(sz.height, sz.raw_height - sz.top_margin);
    const int W = std::min<int>(sz.width, sz.raw_width - sz.left_margin);
    const size_t stride = xtrans_cfa ? size_t(sz.raw_width) : size_t(sz.raw_pitch) / 2;
    const auto channel = [&](int r, int c) -> int {
      return xtrans_cfa ? fcol_xtrans(r, c, imgdata.idata.xtrans)
                        : fcol_bayer_native(r, c, imgdata.idata.filters);
    };
    const auto colour = [&](int r, int c) {  // G2 counts as G
      const int k = channel(r, c);
      return k == 3 ? 1 : k;
    };
    const auto site = [&](int r, int c) -> unsigned short & {
      return raw_buffer.image[size_t(r >> shrink) * raw_buffer.width + (c >> shrink)]
                             [channel(r, c)];
    };
    const auto median = [](std::vector<int> &v) {
      std::sort(v.begin(), v.end());
      return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2.0;
    };

    std::set<std::pair<int, int>> listed;
    for (const auto &p : list) {
      const int r = p[0] - sz.top_margin, c = p[1] - sz.left_margin;
      if (r >= 0 && r < H && c >= 0 && c < W) listed.insert({r, c});
    }
    last_hot_pixels.in_frame = int(listed.size());

    const double black = std::min({last_applied_black_levels[0], last_applied_black_levels[1],
                                   last_applied_black_levels[2]});
    const double range = double(imgdata.color.maximum) - black;  // nominal white - black
    const double iso = imgdata.other.iso_speed > 0 ? imgdata.other.iso_speed : 3200.0;

    std::vector<std::array<int, 3>> fixes;  // (row, col, new value); applied after all are judged
    for (const auto &[r, c] : listed) {
      const int k = colour(r, c);
      const int r0 = std::max(r - 6, 0), r1 = std::min(r + 7, H);
      const int c0 = std::max(c - 6, 0), c1 = std::min(c + 7, W);
      std::vector<std::pair<int, int>> same;  // (squared distance, value)
      std::vector<int> ring[3];               // window without the central 5x5
      for (int y = r0; y < r1; ++y)
        for (int x = c0; x < c1; ++x) {
          const int q = colour(y, x);
          if (std::abs(y - r) > 2 || std::abs(x - c) > 2) ring[q].push_back(site(y, x));
          if (q == k && (y != r || x != c) && !listed.count({y, x}))
            same.push_back({(y - r) * (y - r) + (x - c) * (x - c), site(y, x)});
        }
      if (same.size() < 4) continue;
      std::stable_sort(same.begin(), same.end(),
                       [](const auto &a, const auto &b) { return a.first < b.first; });
      same.resize(std::min<size_t>(same.size(), 8));
      std::vector<int> values;
      for (const auto &s : same) values.push_back(s.second);
      const double med = median(values);
      const double excess = double(site(r, c)) - values.back();  // sorted by median()
      const double signal = std::max(med, 0.0) / range;
      const double limit = range * std::max(3.0 * std::sqrt(signal * iso / 2.5e6 + 1e-6), 0.002);
      if (!(excess > limit)) continue;

      double bg[3];
      for (int q = 0; q < 3; ++q) bg[q] = ring[q].empty() ? 0.0 : median(ring[q]);
      double lifted = -1e30;
      for (int y = std::max(r - 1, 0); y < std::min(r + 2, H); ++y)
        for (int x = std::max(c - 1, 0); x < std::min(c + 2, W); ++x)
          if (y != r || x != c)
            lifted = std::max(lifted, double(site(y, x)) - bg[colour(y, x)]);
      if (lifted > 0.2 * excess + limit) {
        ++last_hot_pixels.skipped_adjacent;
        continue;
      }
      fixes.push_back({r, c, int(std::lround(med))});
    }

    for (const auto &f : fixes) {
      unsigned short &v = site(f[0], f[1]);
      const int old_raw = imgdata.rawdata.raw_image[size_t(f[0] + sz.top_margin) * stride +
                                                    f[1] + sz.left_margin];
      const int new_raw = old_raw - (int(v) - f[2]);
      last_hot_originals.push_back({f[0], f[1], channel(f[0], f[1]), int(v)});
      v = static_cast<unsigned short>(f[2]);
      last_hot_pixels.repaired.push_back(
          {f[0] + sz.top_margin, f[1] + sz.left_margin, old_raw, new_raw});
      last_hot_visible.push_back({f[0], f[1], new_raw});
    }
    std::cout << "📋 hot_pixels: repaired " << fixes.size() << " of "
              << last_hot_pixels.in_frame << " listed" << std::endl;
  }

  // Demosaics a small crop around each repaired pixel with the original values
  // put back, into last_hot_pixels.patches.  `mosaic` is the white-balanced
  // input of the first demosaic; `run` is that demosaic.  A crop aligned to the
  // CFA period gives nearly the full-frame values away from its border (not bit
  // exact: the demosaics work in tiles laid out from the image origin).  A crop always keeps at least crop / 2 pixels around the
  // defect, or reaches the image edge (which it then treats like the full frame).
  bool build_unrepaired_patches(
      const ImageBufferFloat &mosaic, const float *wb,
      const std::function<bool(const ImageBufferFloat &, ImageBufferFloat &)> &run) {
    constexpr int crop = 96, period = 24;  // multiple of X-Trans (6) and Bayer (2 or 8) rows
    const int H = int(mosaic.height), W = int(mosaic.width);
    if (H < crop || W < crop) return true;
    const auto aligned = [&](int centre, int size) {
      return std::clamp(centre - crop / 2, 0, size - crop) / period * period;
    };
    for (const auto &h : last_hot_originals) {
      const int y0 = aligned(h.row, H), x0 = aligned(h.col, W);
      // longer than crop by the alignment, so that the last crops reach the edge
      const int rows = std::min(crop + period, H - y0), cols = std::min(crop + period, W - x0);
      AlignedFloatVec in(size_t(rows) * cols * 3), out(in.size(), 0.f);
      ImageBufferFloat src = {reinterpret_cast<float(*)[3]>(in.data()), size_t(cols), size_t(rows), 3};
      ImageBufferFloat dst = {reinterpret_cast<float(*)[3]>(out.data()), size_t(cols), size_t(rows), 3};
      for (int y = 0; y < rows; ++y)
        std::memcpy(&in[size_t(y) * cols * 3], mosaic.image[size_t(y0 + y) * W + x0],
                    size_t(cols) * 3 * sizeof(float));
      for (const auto &o : last_hot_originals)
        if (o.row >= y0 && o.row < y0 + rows && o.col >= x0 && o.col < x0 + cols)
          src.image[size_t(o.row - y0) * cols + o.col - x0][o.channel == 3 ? 1 : o.channel] =
              float(o.value) * wb[o.channel];
      if (!run(src, dst)) return false;
      const int py = std::clamp(h.row - kHotPatch / 2, y0, y0 + rows - kHotPatch);
      const int px = std::clamp(h.col - kHotPatch / 2, x0, x0 + cols - kHotPatch);
      last_hot_pixels.patch_origins.push_back({py, px});
      last_hot_pixels.patch_pixels.push_back({h.row, h.col});
      for (int y = py; y < py + kHotPatch; ++y) {
        const float *row = dst.image[size_t(y - y0) * cols + px - x0];
        last_hot_pixels.patches.insert(last_hot_pixels.patches.end(), row, row + kHotPatch * 3);
      }
    }
    return true;
  }

  // The same lateral CA shift as the full image got, applied to the patches.
  void apply_lateral_ca_to_patches(const LateralCaField &field) {
    for (size_t i = 0; i < last_hot_pixels.patch_origins.size(); ++i) {
      ImageBufferFloat patch = {
          reinterpret_cast<float(*)[3]>(&last_hot_pixels.patches[i * kHotPatch * kHotPatch * 3]),
          kHotPatch, kHotPatch, 3};
      LateralCaField at = field;
      at.origin_y = size_t(last_hot_pixels.patch_origins[i][0]);
      at.origin_x = size_t(last_hot_pixels.patch_origins[i][1]);
      accelerator->ca_apply_lateral(patch, patch, at);
    }
  }

  //===============================================================
  // LibRaw-compatible green matching (internal function)
  //===============================================================
  void apply_green_matching(ImageBuffer &raw_buffer, uint32_t filters) {
    std::cout << "📋 Apply green matching for G1/G2 equilibration" << std::endl;

    // Skip for XTrans sensors (only for Bayer)
    if (filters == FILTERS_XTRANS) {
      std::cout << "📋 Skipping green matching for XTrans sensor" << std::endl;
      return;
    }

    const int margin = 3;
    const float thr = 0.01f;
    const int width = raw_buffer.width;
    const int height = raw_buffer.height;
    const int maximum =
        processor.imgdata.color.maximum; // black-subtracted, after adjust_maximum

    // Find a G2 site the way LibRaw does: start at (2,2) and step to the
    // neighbour whose CFA colour is 3
    int oj = 2, oi = 2;
    if (cfa_channel_at(oj, oi) != 3)
      oj++;
    if (cfa_channel_at(oj, oi) != 3)
      oi++;
    if (cfa_channel_at(oj, oi) != 3)
      oj--;

    // Create working copy of image data
    uint16_t(*img)[4] =
        (uint16_t(*)[4])calloc(height * width, sizeof(uint16_t[4]));
    if (!img) {
      std::cerr << "❌ Failed to allocate memory for green matching"
                << std::endl;
      return;
    }

    // Copy original data
    memcpy(img, raw_buffer.image, height * width * sizeof(uint16_t[4]));

    int processed_pixels = 0;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+ : processed_pixels)
#endif
    for (int j = oj; j < height - margin; j += 2) {
      for (int i = oi; i < width - margin; i += 2) {
        // Ensure we don't go out of bounds
        if (j - 1 < 0 || j + 1 >= height || i - 1 < 0 || i + 1 >= width ||
            j - 2 < 0 || j + 2 >= height || i - 2 < 0 || i + 2 >= width) {
          continue;
        }

        // Get surrounding G1 pixels (channel[1])
        int o1_1 = img[(j - 1) * width + i - 1][1];
        int o1_2 = img[(j - 1) * width + i + 1][1];
        int o1_3 = img[(j + 1) * width + i - 1][1];
        int o1_4 = img[(j + 1) * width + i + 1][1];

        // Get surrounding G2 pixels (channel[3])
        int o2_1 = img[(j - 2) * width + i][3];
        int o2_2 = img[(j + 2) * width + i][3];
        int o2_3 = img[j * width + i - 2][3];
        int o2_4 = img[j * width + i + 2][3];

        // Calculate averages
        double m1 = (o1_1 + o1_2 + o1_3 + o1_4) / 4.0;
        double m2 = (o2_1 + o2_2 + o2_3 + o2_4) / 4.0;

        // Calculate consistency (variation) in each group
        double c1 = (abs(o1_1 - o1_2) + abs(o1_1 - o1_3) + abs(o1_1 - o1_4) +
                     abs(o1_2 - o1_3) + abs(o1_3 - o1_4) + abs(o1_2 - o1_4)) /
                    6.0;
        double c2 = (abs(o2_1 - o2_2) + abs(o2_1 - o2_3) + abs(o2_1 - o2_4) +
                     abs(o2_2 - o2_3) + abs(o2_3 - o2_4) + abs(o2_2 - o2_4)) /
                    6.0;

        // Apply correction only in flat areas and non-saturated pixels
        if ((img[j * width + i][3] < maximum * 0.95) && (c1 < maximum * thr) &&
            (c2 < maximum * thr) && (m2 > 0.1)) { // Avoid division by zero

          float correction = raw_buffer.image[j * width + i][3] * m1 / m2;
          raw_buffer.image[j * width + i][3] =
              correction > maximum ? maximum : (uint16_t)correction;
          processed_pixels++;
        }
      }
    }

    free(img);
    std::cout << "✅ Green matching completed: processed " << processed_pixels
              << " G2 pixels" << std::endl;
  }

  //===============================================================
  // カラースケール処理
  //===============================================================

  inline uint32_t cfa_channel_at(size_t row, size_t col) const {
    const auto &idata = processor.imgdata.idata;
    if (idata.filters == FILTERS_XTRANS) {
      return fcol_xtrans(static_cast<int>(row), static_cast<int>(col),
                         idata.xtrans);
    }
    return fcol_bayer_native(static_cast<int>(row), static_cast<int>(col),
                             idata.filters);
  }


  void scale_colors(ImageBuffer &raw_buffer, float scale_mul[4]) {
    auto &imgdata = processor.imgdata;

    // 変数宣言
    unsigned bottom, right, size, row, col, ur, uc, i, x, y, c, sum[8];
    int val;
    double dsum[8], dmin, dmax;
    float fr, fc;
    ushort *img = 0, *pix;

    // ========================================
    // 1. ユーザー指定の乗数設定
    // ========================================
    if (imgdata.params.user_mul[0]) {
      memcpy(imgdata.color.pre_mul, imgdata.params.user_mul,
             sizeof(imgdata.color.pre_mul));
    }

    // ========================================
    // 2. 自動ホワイトバランス計算
    // ========================================
    bool should_use_auto_wb =
        imgdata.params.use_auto_wb ||
        (imgdata.params.use_camera_wb &&
         (imgdata.color.cam_mul[0] <
              -0.5 // LibRaw 0.19以前: cam_mul[0]が-1の時のみ自動に戻る
          || (imgdata.color.cam_mul[0] <=
                  0.00001f // 新しいデフォルト:
                           // cam_mulがメタデータから解析されない場合
              && !(imgdata.rawparams.options &
                   LIBRAW_RAWOPTIONS_CAMERAWB_FALLBACK_TO_DAYLIGHT))));

    if (should_use_auto_wb) {
      // 各チャンネルのpノルムを計算
      double p = 1.0; // 6.0
      double norm[4] = {0.0, 0.0, 0.0, 0.0};
      double count[4] = {0.0, 0.0, 0.0, 0.0};
      uint32_t cc;

      for (int row = 0; row < raw_buffer.height; ++row) {
        for (int col = 0; col < raw_buffer.width; ++col) {
          if (imgdata.idata.filters == FILTERS_XTRANS) {
            cc = fcol_xtrans(row, col, imgdata.idata.xtrans);
          } else {
            cc = fcol_bayer_native(row, col, imgdata.idata.filters);
          }
          size_t idx = row * imgdata.sizes.iwidth + col;
          norm[cc] += std::pow(raw_buffer.image[idx][cc], p);
          count[cc] += 1;
        }
      }
      norm[1] += norm[3];
      count[1] += count[3];

      // p乗平均を計算
      for (cc = 0; cc < 3; ++cc) {
        norm[cc] = std::pow(norm[cc] / count[cc], 1.0 / p);
      }

      // ゲインを計算 (Gチャンネルを基準とする場合)
      imgdata.color.pre_mul[0] = norm[1] / norm[0];
      imgdata.color.pre_mul[1] = 1.0;
      imgdata.color.pre_mul[2] = norm[1] / norm[2];
      imgdata.color.pre_mul[3] = 1.0;
      /*
                  // RGBチャンネルを表すenum
                  enum ColorChannel {
                      RED = 0,
                      GREEN = 1,
                      BLUE = 2
                  };

                  // 画像統計情報を保持する構造体
                  struct ImageStats {
                      double min[3] = {0.0, 0.0, 0.0};
                      double max[3] = {0.0, 0.0, 0.0};
                      double mean[3] = {0.0, 0.0, 0.0};
                      int count[3] = {0, 0, 0};
                  };

                  // 画像統計を計算
                  ImageStats stats;
                  double sum[3] = {0.0, 0.0, 0.0};

                  // 各ピクセルを処理
      #ifdef _OPENMP
      //            #pragma omp parallel for collapse(2)
      #endif
                  for (size_t row = 0; row < imgdata.sizes.height; ++row) {
                      for (size_t col = 0; col < imgdata.sizes.width; ++col) {
                          int pixelIndex = row * imgdata.sizes.width + col;

                          // カラーフィルタ配列からカラーチャンネルを取得
                          int colorIndex;
                          if (imgdata.idata.filters == FILTERS_XTRANS) {
                              colorIndex = fcol_xtrans(row, col,
      imgdata.idata.xtrans); } else { colorIndex = fcol_bayer(row, col,
      imgdata.idata.filters);
                          }

                          unsigned short pixelValue =
      imgdata.image[pixelIndex][colorIndex];

                          // カラーチャンネルに応じて統計情報を更新
                          if (colorIndex >= 0 && colorIndex < 3) {
                              double value = static_cast<double>(pixelValue);

                              // 最小値更新
                              if (stats.count[colorIndex] == 0 || value <
      stats.min[colorIndex]) { stats.min[colorIndex] = value;
                              }

                              // 最大値更新
                              if (stats.count[colorIndex] == 0 || value >
      stats.max[colorIndex]) { stats.max[colorIndex] = value;
                              }

                              // 合計値更新
                              sum[colorIndex] += value;
                              stats.count[colorIndex]++;
                          }
                      }
                  }

                  // 平均値計算
                  for (int i = 0; i < 3; ++i) {
                      if (stats.count[i] > 0) {
                          stats.mean[i] = sum[i] / stats.count[i];
                      }
                  }

                  // グリーンチャンネルを基準としてホワイトバランス係数を計算
                  imgdata.color.pre_mul[RED] =
      static_cast<float>(stats.mean[GREEN] / stats.mean[RED]);
                  imgdata.color.pre_mul[GREEN] = 1.0f; //
      グリーンは基準なので1.0 imgdata.color.pre_mul[BLUE] =
      static_cast<float>(stats.mean[GREEN] / stats.mean[BLUE]);
                  imgdata.color.pre_mul[GREEN+2] = 1.0f;
      */
    }

    // ========================================
    // 3. カメラホワイトバランス処理
    // ========================================
    if (imgdata.params.use_camera_wb && imgdata.color.cam_mul[0] > 0.00001f) {
      memset(sum, 0, sizeof(sum));

      // ホワイトポイントサンプル処理
      for (row = 0; row < 8; row++) {
        for (col = 0; col < 8; col++) {
          c = fcol_bayer_native(row, col, imgdata.idata.filters);
          if ((val = imgdata.color.white[row][col] - imgdata.color.cblack[c]) >
              0) {
            sum[c] += val;
          }
          sum[c + 4]++;
        }
      }

      if (imgdata.color.as_shot_wb_applied) {
        // Nikon sRAW: カメラWBが既に適用済み
        imgdata.color.pre_mul[0] = imgdata.color.pre_mul[1] =
            imgdata.color.pre_mul[2] = imgdata.color.pre_mul[3] = 1.0;
      } else if (sum[0] && sum[1] && sum[2] && sum[3]) {
        // 全色のデータがある場合
        for (c = 0; c < 4; c++) {
          imgdata.color.pre_mul[c] = (float)sum[c + 4] / sum[c];
        }
      } else if (imgdata.color.cam_mul[0] > 0.00001f &&
                 imgdata.color.cam_mul[2] > 0.00001f) {
        // カメラ乗数を直接使用
        memcpy(imgdata.color.pre_mul, imgdata.color.cam_mul,
               sizeof(imgdata.color.pre_mul));
      } else {
        // 警告: カメラWBが不正
        imgdata.process_warnings |= LIBRAW_WARN_BAD_CAMERA_WB;
      }
    }

    // ========================================
    // 4. Nikon sRAW特別処理（昼光設定）
    // ========================================
    bool is_nikon_sraw_daylight =
        imgdata.color.as_shot_wb_applied && !imgdata.params.use_camera_wb &&
        !imgdata.params.use_auto_wb && imgdata.color.cam_mul[0] > 0.00001f &&
        imgdata.color.cam_mul[1] > 0.00001f &&
        imgdata.color.cam_mul[2] > 0.00001f;

    if (is_nikon_sraw_daylight) {
      for (c = 0; c < 3; c++) {
        imgdata.color.pre_mul[c] /= imgdata.color.cam_mul[c];
      }
    }

    // ========================================
    // 5. pre_mul値の正規化
    // ========================================
    if (imgdata.color.pre_mul[1] == 0) {
      imgdata.color.pre_mul[1] = 1;
    }
    if (imgdata.color.pre_mul[3] == 0) {
      imgdata.color.pre_mul[3] =
          imgdata.idata.colors < 4 ? imgdata.color.pre_mul[1] : 1;
    }

    // ========================================
    // 6. ウェーブレットノイズ除去（オプション）
    // ========================================
    /*
            if (threshold) {
                wavelet_denoise();
            }
    */
    // ========================================
    // 7. スケーリング係数計算
    // ========================================
    if (!should_use_auto_wb) {

      // 最小・最大乗数値を検索
      for (dmin = std::numeric_limits<double>::max(), c = 0; c < 4; c++) {
        if (dmin > imgdata.color.pre_mul[c]) {
          dmin = imgdata.color.pre_mul[c];
        }
      }

      // スケーリング乗数計算
      if (dmin > 0.00001 && imgdata.color.maximum > 0) {
        for (c = 0; c < 4; c++) {
          // scale_mul[c] = (imgdata.color.pre_mul[c] /= dmax) * 65535.0 /
          // imgdata.color.maximum;
          scale_mul[c] = imgdata.color.pre_mul[c] / dmin;
        }
      } else {
        for (c = 0; c < 4; c++) {
          scale_mul[c] = 1.0;
        }
      }
    } else {
      for (c = 0; c < 4; c++) {
        scale_mul[c] = imgdata.color.pre_mul[c];
      }
    }

    // ========================================
    // 8. ブラックレベル調整
    // ========================================
    if (imgdata.idata.filters > 1000 &&
        (imgdata.color.cblack[4] + 1) / 2 == 1 &&
        (imgdata.color.cblack[5] + 1) / 2 == 1) {
      for (c = 0; c < 4; c++) {
        imgdata.color
            .cblack[fcol_bayer_native(c / 2, c % 2, imgdata.idata.filters)] +=
            imgdata.color.cblack[6 +
                                 c / 2 % imgdata.color.cblack[4] *
                                     imgdata.color.cblack[5] +
                                 c % 2 % imgdata.color.cblack[5]];
      }
      imgdata.color.cblack[4] = imgdata.color.cblack[5] = 0;
    }

    // ========================================
    // 9. 倍率色収差補正（R/Bチャンネル）
    // ========================================
    //
    // The previous auto-estimation path for RAW-space radial CA has been
    // retired (it suffered from a sparse-bilinear bias on CFA planes and
    // produced visible radial artifacts on real images — e.g. sky banding
    // and magenta→green redistribution on X-Pro2 Yokohama at scale ≈0.998).
    //
    // Lateral CA correction now lives in post-demosaic dense RGB via the
    // Lucas-Kanade channel registration step
    // (ProcessingParams::lateral_ca_correction).
    //
    // The legacy per-channel radial scaling loop below remains for callers
    // that explicitly pass non-unity chromatic_aberration values.  When
    // chromatic_aberration is left at the default (1.0, 1.0) this block is
    // a no-op.
    size = imgdata.sizes.iheight * imgdata.sizes.iwidth;

    if ((imgdata.params.aber[0] != 1.0f || imgdata.params.aber[2] != 1.0f) &&
        imgdata.idata.colors == 3 && raw_buffer.is_valid() &&
        raw_buffer.width > 1 && raw_buffer.height > 1) {
      const float center_y = static_cast<float>(raw_buffer.height) * 0.5f;
      const float center_x = static_cast<float>(raw_buffer.width) * 0.5f;

      for (c = 0; c < 4; c += 2) {
        const float scale = imgdata.params.aber[c];
        if (std::fabs(scale - 1.0f) < 1e-6f || scale <= 0.0f) {
          continue;
        }

        std::vector<ushort> channel_plane(size);
        for (i = 0; i < size; i++) {
          channel_plane[i] = raw_buffer.image[i][c];
        }

#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int row_i = 0; row_i < static_cast<int>(raw_buffer.height); row_i++) {
          const size_t row_local = static_cast<size_t>(row_i);
          for (size_t col_local = 0; col_local < raw_buffer.width; col_local++) {
            const float src_col_f =
                (static_cast<float>(col_local) - center_x) * scale + center_x;
            const float src_row_local =
                (static_cast<float>(row_local) - center_y) * scale + center_y;
            const unsigned ur_local = static_cast<unsigned>(src_row_local);
            if (ur_local >= raw_buffer.height - 1) {
              continue;
            }
            const float fr_local = src_row_local - static_cast<float>(ur_local);
            const unsigned uc_local = static_cast<unsigned>(src_col_f);
            if (uc_local >= raw_buffer.width - 1) {
              continue;
            }
            const float fc_local = src_col_f - static_cast<float>(uc_local);

            const ushort *pix_local =
                channel_plane.data() + ur_local * raw_buffer.width + uc_local;
            const float corrected =
                (pix_local[0] * (1.0f - fc_local) + pix_local[1] * fc_local) *
                    (1.0f - fr_local) +
                (pix_local[raw_buffer.width] * (1.0f - fc_local) +
                 pix_local[raw_buffer.width + 1] * fc_local) *
                    fr_local;

            const float clamped =
                std::min(65535.0f, std::max(0.0f, corrected));
            raw_buffer.image[row_local * raw_buffer.width + col_local][c] =
                static_cast<ushort>(clamped);
          }
        }
      }
    }
  }

  //===============================================================
  // LibRaw-compatible adjust_maximum implementation
  //===============================================================

  // Pull maximum down to the measured data_maximum when the data stops short of
  // it.  Works on the black-subtracted, pre-white-balance integer values, as
  // LibRaw's adjust_maximum() does.
  MaximumResult adjust_maximum(float threshold) {
    auto &color = processor.imgdata.color;

    if (threshold >= 0.00001f) {
      // Use default threshold if too large (LibRaw compatibility)
      const float auto_threshold =
          threshold > 0.99999f ? 0.75f : threshold; // LIBRAW_DEFAULT_ADJUST_MAXIMUM_THRESHOLD
      const unsigned real_max = color.data_maximum;
      if (real_max > 0 && real_max < color.maximum &&
          real_max > color.maximum * auto_threshold) {
        std::cout << "✅ Adjusted maximum value: " << color.maximum << " → "
                  << real_max << " (threshold: " << auto_threshold << ")"
                  << std::endl;
        color.maximum = real_max;
      }
    }

    return {(float)color.data_maximum, (float)color.maximum};
  }

  static void build_highlight_mask(const ImageBufferFloat &rgb_buffer,
                                   float *highlight_mask_out,
                                   const float *wb_rgb) {
    // Soft highlight mask, two factors combined:
    //
    //   1) smoothstep of the *green* channel around the sensor saturation
    //      point.  Demosaic normalises by `maximum_result.maximum`, so a
    //      pixel where the raw green hit sensor saturation lands at exactly
    //      1.0 here.  R and B are inflated by WB multipliers (often
    //      1.5–2.0×) so `max(R,G,B) >= 1.0` would catch bright reds/blues
    //      that are nowhere near saturation; G has WB_G ≈ 1 and is the
    //      cleanest proxy for "this pixel hit the sensor ceiling".
    //      `saturation_threshold` (= maximum/data_maximum) is *not* a stable
    //      anchor — it varies with WB skew across cameras/scenes — so we use
    //      fixed edges in the normalised post-demosaic space.
    //
    //   2) Neutrality weight = 1 − smoothstep(chroma_n, t_lo, t_hi).
    //      When `wb_rgb` is supplied we virtually undo the per-channel WB
    //      multipliers before computing chroma — that gives a tight
    //      raw-space measurement where a *true* neutral white reads
    //      chroma_n ≈ 0 regardless of WB skew (post-WB whites would
    //      otherwise sit at chroma ≈ 0.3–0.5 just from the WB stretch and
    //      overlap with genuinely tinted highlights).  Edges of (0.10, 0.30)
    //      keep slight tints (chroma_n < 0.1, e.g. tiny gel cast) at full
    //      strength and cut off cleanly past chroma_n ≈ 0.25.
    //      When `wb_rgb` is null we fall back to the previous post-WB
    //      chroma with the looser (0.50, 0.70) edges — used by the
    //      standalone `recover_highlights_numpy` path which doesn't thread
    //      WB through.
    //
    // Computed from the *input* pixel values so the mask captures the
    // original highlight extent before this function rewrites any channels.
    const float mask_t_hi = 1.00f;
    const float mask_t_lo = 0.95f;
    const float mask_inv  = 1.f / std::max(1e-6f, mask_t_hi - mask_t_lo);

    const float chroma_t_lo = (wb_rgb != nullptr) ? 0.30f : 0.50f;
    const float chroma_t_hi = (wb_rgb != nullptr) ? 0.60f : 0.70f;
    const float chroma_inv  = 1.f / std::max(1e-6f, chroma_t_hi - chroma_t_lo);

    const float inv_wb_r = (wb_rgb != nullptr) ? 1.f / std::max(1e-6f, wb_rgb[0]) : 1.f;
    const float inv_wb_g = (wb_rgb != nullptr) ? 1.f / std::max(1e-6f, wb_rgb[1]) : 1.f;
    const float inv_wb_b = (wb_rgb != nullptr) ? 1.f / std::max(1e-6f, wb_rgb[2]) : 1.f;

    for (size_t idx = 0; idx < rgb_buffer.width * rgb_buffer.height; ++idx) {
      const float *pixel = rgb_buffer.image[idx];
      // Green-channel smoothstep weight.
      float t = (pixel[1] - mask_t_lo) * mask_inv;
      if (t < 0.f) t = 0.f; else if (t > 1.f) t = 1.f;
      const float w_g = t * t * (3.f - 2.f * t);

      // WB-undone triplet (purely a chroma-measurement transform; the
      // actual pixel values stay untouched and continue downstream).
      // When wb_rgb is null the *_n values equal the input and the
      // looser edges above keep the post-WB chroma behaviour.
      const float r_n = pixel[0] * inv_wb_r;
      const float g_n = pixel[1] * inv_wb_g;
      const float b_n = pixel[2] * inv_wb_b;
      const float mx = std::max(r_n, std::max(g_n, b_n));
      const float mn = std::min(r_n, std::min(g_n, b_n));
      const float chroma = (mx > 1e-6f) ? (mx - mn) / mx : 0.f;
      float ct = (chroma - chroma_t_lo) * chroma_inv;
      if (ct < 0.f) ct = 0.f; else if (ct > 1.f) ct = 1.f;
      const float neutrality = 1.f - ct * ct * (3.f - 2.f * ct);

      highlight_mask_out[idx] = w_g * neutrality;
    }
  }

  // Per-channel saturation level of the post-demosaic, white-balanced buffer
  // (the units recover_highlights compares in), decided per photo and per
  // channel from what the decode itself used:
  //
  //   raw_c  = min(white - black_c, maximum)   black-subtracted raw level at
  //            which channel c clips.  `white` is LibRaw's maximum with the
  //            black level still included.  `maximum` is that white minus the
  //            black, pulled down to data_maximum by adjust_maximum only when
  //            the data stops just short of it (a sensor that clips below the
  //            nominal white).  An unclipped photo whose data_maximum is far
  //            below white keeps the nominal white, so its own brightest
  //            pixels are never taken for clipped ones.
  //   level_c = raw_c * wb_c / maximum              (WB applied before the
  //            demosaic, demosaic divides by `maximum`)
  //   sat_c   = level_c * (1 - kSatMargin)
  //
  // kSatMargin covers the per-position spread of the sensor's clip level: the
  // plateau is not one value.  Measured on 24 X-T5 / Pentax photos, the
  // plateau V10L finds sits 0 to 0.82% below this nominal level (worst case
  // IMGP1792, 0.9918; X-T5 B channel typically 0.3-0.4%), so 1% covers it.
  // Kept small on purpose: widening it (3%, 5%) only lets more unsaturated
  // pixels in (IMGP1299: 347 unsaturated pixels selected at 1%, 537 at 3%).
  // With maximum unknown the old fixed level 1.0 is returned.
  static constexpr float kSatMargin = 0.01f;
  std::array<float, 3> compute_saturation_levels(
      double white_incl_black, const MaximumResult &mr,
      const float effective_wb[4]) const {
    std::array<float, 3> sat{{1.f, 1.f, 1.f}};
    if (!(std::isfinite(mr.maximum) && mr.maximum > 0.f)) return sat;
    for (int c = 0; c < 3; ++c) {
      const double raw = std::min(white_incl_black - double(last_applied_black_levels[c]),
                                  double(mr.maximum));
      const double level = raw * double(effective_wb[c]) / double(mr.maximum);
      sat[c] = float(level * (1.0 - double(kSatMargin)));
    }
    return sat;
  }

  //===============================================================
  // LibRaw recover_highlights equivalent for float32 processing
  //===============================================================

  // sat[c] = per-channel saturation level in the units of rgb_buffer (post
  // demosaic, white-balanced, divided by `maximum`); see
  // compute_saturation_levels().
  //
  // A pixel is selected when its G is at G's saturation level (G is the lost
  // channel this recovery rebuilds) and R and B are at least that level too
  // (so the rebuilt G = (R + B) / 2 never lowers G).  The old test was
  // R >= thr && B >= thr with one fixed thr = 1.0, which never looked at G:
  // on X-T5 R and B clip near 2.0, so it also rewrote bright pixels whose G
  // was not clipped at all.  Requiring R and B to clip at their own levels
  // (sat[0], sat[2]) was tried and rejected: it leaves the many pixels where
  // G has clipped but R and B have not magenta (X-T5 _DSF4124: 15k tinted
  // pixels in saturated areas before, 155k with that rule).
  //
  // The G test is a soft ramp, not a hard cut: demosaic interpolation pulls G
  // of some clipped pixels a little below its level, and a hard cut left them
  // alone and magenta among rewritten neighbours.  Between sat[1]*kRampLo and
  // sat[1] the rebuilt G' = max(G, (R + B) / 2) is blended in with the weight
  // w = smoothstep((G / sat[1] - kRampLo) / (1 - kRampLo)); w = 1 from sat[1]
  // up.  Every later step that treats a selected pixel (white-pixel
  // averaging, the LoCA compensation) is scaled by the same w, so nothing
  // jumps at the edge of the ramp.  kRampLo 0.95 over 0.90 (IMGP1299, X-T5
  // _DSF4124): fewer unsaturated pixels rewritten (4124: 1,034 vs 4,648), the
  // magenta count about the same.
  static constexpr float kRampLo = 0.95f;
  bool recover_highlights(ImageBufferFloat &rgb_buffer, float sat_all) {
    const float sat[3] = {sat_all, sat_all, sat_all};
    return recover_highlights(rgb_buffer, sat);
  }
  bool recover_highlights(ImageBufferFloat &rgb_buffer, const float sat[3]) {
    std::cout << "🔧 Starting highlight recovery... sat: " << sat[0] << ", "
              << sat[1] << ", " << sat[2] << std::endl;

    const size_t width = rgb_buffer.width;
    const size_t height = rgb_buffer.height;
    const size_t channels = rgb_buffer.channels;

    // ハイライト部のR/G, B/G比を求める
    float grf = 0.f, gbf = 0.f, count = 0.f;
    const float lo = kRampLo;
    std::vector<float> hw; // highlight と同じ順の重み w (G の肩)
    std::deque<size_t>
        highlight; // ついでにハイライト処理するピクセルインデクスを保持
    for (size_t idx = 0; idx < width * height; ++idx) {
      float *pixel = rgb_buffer.image[idx];


      if (pixel[1] >= sat[1] * lo && pixel[0] >= sat[1] && pixel[2] >= sat[1]) {
        {
          highlight.push_back(idx); // ハイライト
          const float gr = pixel[1] / sat[1];
          if (gr >= 1.f) {
            hw.push_back(1.f);
          } else {
            const float t = std::clamp((gr - lo) / (1.f - lo), 0.f, 1.f);
            hw.push_back(t * t * (3.f - 2.f * t));
          }
        }
        if (pixel[0] < 0.95f && pixel[1] >= sat[1] &&
            pixel[1] < 0.95f && pixel[2] < 0.95f) {
          // ハイライトだが、白飛びしてないピクセルの比率を平均化する
          grf += pixel[0] / pixel[1];
          gbf += pixel[2] / pixel[1];
          count += 1.f;
        }
      }
    }
    if (count > 0.f) {
      grf /= count;
      gbf /= count;
    } else {
      grf = 1.f;
      gbf = 1.f;
    }

    // highlight処理
    std::deque<size_t>
        white; // ついでに完全白飛び処理するピクセルインデクスを保持
    std::unordered_map<size_t, float> wmap; // idx -> w, only for w < 1
    float max_val = 0.f;
    size_t hi = 0;
    for (std::deque<size_t>::iterator it = highlight.begin();
         it != highlight.end(); ++it, ++hi) {
      const size_t idx = *it;
      float *pixel = rgb_buffer.image[idx];
      const float w = hw[hi];

      for (size_t i = 0; i < channels; ++i) {
        if (pixel[i] > max_val) {
          max_val = pixel[i];
        }
      }

      //            if (pixel[0] >= 0.95f || pixel[2] >= 0.95f) {
      //                if (pixel[0] > pixel[2]) {
      //                    pixel[1] = pixel[0] / grf;
      //                    pixel[1] = pixel[2] / gbf;
      //                } else {
      //                    pixel[1] = pixel[2] / gbf;
      //                    pixel[1] = pixel[0] / grf;
      //                }
      //                pixel[1] = (pixel[0] + pixel[2]) * 0.5f;
      //            }

      // The old code blended R and B toward G*grf by
      // sl = (min(min(R, B), 1) - thr) / thr.  Every selected pixel already
      // has R >= sat[1] and B >= sat[1], so with the level normalised per
      // channel the blend weight is exactly 0 (it was 0 for thr == 1 and a
      // stray negative value for thr > 1); R and B are left as they are.
      {
        const float rebuilt = (pixel[0] / grf + pixel[2] / gbf) * 0.5f;
        if (w >= 1.f) {
          pixel[1] = rebuilt;
        } else {
          const float g_new = std::max(pixel[1], rebuilt);
          pixel[1] = pixel[1] + w * (g_new - pixel[1]);
          wmap[idx] = w;
        }
      }

      if (pixel[1] >= 0.95f) {
        white.push_back(idx); // 白飛び
      }
    }
    std::cout << "　 Before max value: " << max_val << std::endl;

    // 白飛び部分のピクセルを馴染ませる
    // NOTE: 隣接ピクセルの平均値を事前に全て計算してから書き込む。
    //       in-place で処理すると書き込み順序によって結果が変わり非決定的になるため、
    //       必ず「元の状態」を参照した値を使うこと。
    float(*image)[3] = rgb_buffer.image;

    // Step 1: 全白飛びピクセルの平均値を計算（元の画像を読み取り専用で参照）
    struct PixelCorrection {
      size_t idx;
      float avg[3];
      float w;
    };
    std::vector<PixelCorrection> corrections;
    corrections.reserve(white.size());

    for (std::deque<size_t>::iterator it = white.begin(); it != white.end();
         ++it) {
      const size_t idx = *it;
      const size_t y = idx / width;
      const size_t x = idx % width;
      if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        continue;
      }

      PixelCorrection pc;
      pc.idx = idx;
      { auto f = wmap.find(idx); pc.w = (f == wmap.end()) ? 1.f : f->second; }
      for (uint32_t c = 0; c < channels; ++c) {
        pc.avg[c] = (image[idx - width - 1][c] + image[idx - width + 0][c] +
                     image[idx - width + 1][c] + image[idx - 1][c] +
                     image[idx + 1][c] + image[idx + width - 1][c] +
                     image[idx + width + 0][c] + image[idx + width + 1][c]) *
                    (1.f / 8.f);
      }
      corrections.push_back(pc);
    }

    // Step 2: 計算した平均値を一括書き込み（処理順序に依存しない）
    for (const auto &pc : corrections) {
      for (uint32_t c = 0; c < channels; ++c) {
        image[pc.idx][c] = (pc.w >= 1.f)
            ? pc.avg[c]
            : image[pc.idx][c] + pc.w * (pc.avg[c] - image[pc.idx][c]);
      }
    }

    // LoCA-specific green compensation on highlight boundaries:
    // if R/B remain dominant after highlight recovery, lift G locally and
    // slightly trim R/B to avoid purple halos while preserving detail.
    // Lowest level a selected pixel's channels reach (the old fixed threshold
    // when all channels share one level).
    const float ref_level = sat[1];
    size_t loca_compensated = 0;
    hi = 0;
    for (std::deque<size_t>::iterator it = highlight.begin();
         it != highlight.end(); ++it, ++hi) {
      const size_t idx = *it;
      const float hw_i = hw[hi];
      const size_t y = idx / width;
      const size_t x = idx % width;
      if (x <= 1 || x >= width - 2 || y <= 1 || y >= height - 2) {
        continue;
      }

      float *p = image[idx];
      const float l = std::max(p[0], std::max(p[1], p[2]));
      if (l < ref_level * 0.90f) {
        continue;
      }

      float local_max = 0.0f;
      float local_min = std::numeric_limits<float>::max();
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const size_t nidx = static_cast<size_t>(static_cast<int>(y) + dy) * width +
                              static_cast<size_t>(static_cast<int>(x) + dx);
          const float *np = image[nidx];
          const float nl = std::max(np[0], std::max(np[1], np[2]));
          local_max = std::max(local_max, nl);
          local_min = std::min(local_min, nl);
        }
      }
      if ((local_max - local_min) < 0.015f) {
        continue;
      }

      const float rb = 0.5f * (p[0] + p[2]);
      if (rb <= p[1] * 1.04f) {
        continue;
      }

      // Estimate local neutral/valid G/RB ratio from nearby highlight region.
      double ratio_sum = 0.0;
      double ratio_w = 0.0;
      for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
          const size_t nidx = static_cast<size_t>(static_cast<int>(y) + dy) * width +
                              static_cast<size_t>(static_cast<int>(x) + dx);
          const float *np = image[nidx];
          const float nrb = 0.5f * (np[0] + np[2]);
          const float nl = std::max(np[0], std::max(np[1], np[2]));
          if (nl < ref_level * 0.75f || nrb <= 1e-6f) {
            continue;
          }
          const float ratio = np[1] / nrb;
          if (ratio < 0.70f || ratio > 1.35f) {
            continue;
          }
          const double w = 1.0 / static_cast<double>(1 + std::abs(dx) + std::abs(dy));
          ratio_sum += ratio * w;
          ratio_w += w;
        }
      }

      const float local_ratio = static_cast<float>(ratio_w > 0.0 ? ratio_sum / ratio_w : 1.0);
      const float desired_g = rb * std::clamp(local_ratio, 0.95f, 1.08f);
      const float g_missing = desired_g - p[1];
      if (g_missing <= 0.0f) {
        continue;
      }

      const float sat_w = std::clamp((l - ref_level) /
                                         std::max(1e-6f, std::max(ref_level, max_val) - ref_level),
                                     0.0f, 1.0f);
      const float edge_w =
          std::clamp((local_max - local_min) / 0.08f, 0.0f, 1.0f);
      const float alpha = hw_i * std::clamp(0.30f + 0.55f * sat_w * edge_w, 0.0f, 0.90f);

      const float g_boost = alpha * std::min(g_missing, (rb - p[1]) * 0.90f);
      p[1] += g_boost;

      // Mild RB trim to prevent over-magenta ring after G lift.
      const float rb_residual = std::max(0.0f, 0.5f * (p[0] + p[2]) - p[1]);
      if (rb_residual > 0.0f) {
        const float trim = std::min(rb_residual * alpha * 0.45f,
                                    0.5f * (p[0] + p[2]) * 0.12f);
        p[0] = std::max(0.0f, p[0] - trim);
        p[2] = std::max(0.0f, p[2] - trim);
      }
      p[1] = std::max(0.0f, p[1]);
      loca_compensated++;
    }

    std::cout << "✅ Highlight recovery completed. Highlight: "
              << highlight.size() << " pixels.  White: " << white.size()
              << " pixels.  LoCA fixed: " << loca_compensated
              << " pixels." << std::endl;
    return max_val;
  }

  // box_filter_normalized is defined as a free function before the class
  // (see below) to allow #pragma float_control(precise) — that pragma cannot
  // appear inside a class declaration.

  float aces_tone_map_scalar(float x) const {
    static constexpr float a = 2.51f;
    static constexpr float b = 0.03f;
    static constexpr float c = 2.43f;
    static constexpr float d = 0.59f;
    static constexpr float e = 0.14f;
    return (x * (a * x + b)) / (x * (c * x + d) + e);
  }

  void apply_detail_preserving_tonemap(ImageBufferFloat &rgb_buffer) {
    if (!rgb_buffer.is_valid() || rgb_buffer.channels != 3) {
      return;
    }

    const size_t width = rgb_buffer.width;
    const size_t height = rgb_buffer.height;
    const size_t size = width * height;
    if (size == 0) {
      return;
    }

    constexpr int radius = 12;
    constexpr float eps = 0.0025f;
    constexpr float edge0 = 0.55f;
    constexpr float edge1 = 0.90f;

    std::vector<float> guide(size);
    std::vector<float> mean(size);
    std::vector<float> work(size);
    std::vector<float> b(size);
    std::vector<float> tmp(size);

#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t i = 0; i < size; ++i) {
      const float *p = rgb_buffer.image[i];
      guide[i] = std::max(0.0f, std::max(p[0], std::max(p[1], p[2])));
      work[i] = guide[i] * guide[i];
    }

    box_filter_normalized(guide, mean, tmp, width, height, radius);
    box_filter_normalized(work, work, tmp, width, height, radius);

#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t i = 0; i < size; ++i) {
      const float var = std::max(0.0f, work[i] - mean[i] * mean[i]);
      const float a = var / (var + eps);
      work[i] = a;
      b[i] = mean[i] * (1.0f - a);
    }

    box_filter_normalized(work, work, tmp, width, height, radius);
    box_filter_normalized(b, b, tmp, width, height, radius);

    long long mapped_pixels = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : mapped_pixels)
#endif
    for (size_t i = 0; i < size; ++i) {
      const float base = std::max(1e-6f, work[i] * guide[i] + b[i]);
      const float mapped_base = aces_tone_map_scalar(base);
      float gain = std::clamp(mapped_base / base, 0.0f, 1.0f);

      float w = (base - edge0) / (edge1 - edge0);
      w = std::clamp(w, 0.0f, 1.0f);
      w = w * w * (3.0f - 2.0f * w);
      if (w <= 0.0f) {
        continue;
      }

      gain = 1.0f + (gain - 1.0f) * w;
      rgb_buffer.image[i][0] *= gain;
      rgb_buffer.image[i][1] *= gain;
      rgb_buffer.image[i][2] *= gain;
      mapped_pixels++;
    }

    std::cout << "✅ Detail-preserving tone map completed. Mapped: "
              << mapped_pixels << " pixels." << std::endl;
  }

  // Fixed normalisation reference of the in-decode axial CA cleanup and
  // defringe: the sensor saturation level of the camera-RGB signal.  Never
  // derived from the image.
  //
  // The decoder divides the signal by `maximum`, so the nominal saturation is
  // 1.0.  When LibRaw found clipped pixels (threshold = maximum /
  // data_maximum < 1) they sit at ~1 / threshold.  With threshold >= 1 there
  // are no clipped pixels and 1 / threshold is merely the image's own maximum,
  // so it is not used.
  float highlight_stage_saturation_level(float threshold) {
    return std::max(1.f, 1.f / std::max(threshold, 1e-6f));
  }

  // True when apply_fuji_rotate() will change the image geometry.
  bool fuji_rotate_applies() {
    auto &imgdata = processor.imgdata;
    return imgdata.rawdata.ioparams.fuji_width > 0 && imgdata.params.use_fuji_rotate;
  }

  // LCA2 lateral CA estimate on `buf` (camera RGB).  `mask` is the soft
  // highlight mask or null; when null, `clip_level` > 0 marks pixels with any
  // channel at/above it as clipped.  Fills `field` (zero field when no
  // correction is warranted) and writes one summary line to `log`.
  bool estimate_lateral_ca(const ImageBufferFloat &buf, const float *mask,
                           float clip_level, LateralCaField &field,
                           std::ostream &log = std::cout) {
    Lca2Source src;
    src.rgb = buf.image;
    src.width = buf.width;
    src.height = buf.height;
    src.highlight_mask = mask;
    src.clip_level = clip_level;
    if (!lca2_estimate(src, field)) {
      log << "❌ Lateral CA estimation failed (invalid input)" << std::endl;
      return false;
    }
    const LateralCaInfo &i = field.info;
    log << "📷 LCA2 " << i.status << " cells=" << i.n_cells
        << " residual=" << i.robust_residual << "px";
    if (!i.reason.empty()) log << " (" << i.reason << ")";
    log << std::endl;
    return true;
  }

  // Fuji SuperCCD honeycomb sensors require an additional geometric
  // rotation/stretch step after demosaic to match the final orientation.
  // Rotates `buf` (backed by `storage`) in place; returns true if a rotation
  // was actually applied.
  bool apply_fuji_rotate(AlignedFloatVec &storage, ImageBufferFloat &buf) {
    auto &imgdata = processor.imgdata;
    bool rotated = false;
    if (imgdata.rawdata.ioparams.fuji_width > 0 && imgdata.params.use_fuji_rotate) {
      const int shrink = half_size_output(current_params) ? 1 : 0;
      int fuji_width = (imgdata.rawdata.ioparams.fuji_width - 1 + shrink) >> shrink;
      if (fuji_width > 0) {
        const double step = std::sqrt(0.5);
        const size_t src_w = buf.width;
        const size_t src_h = buf.height;
        const int wide_i = static_cast<int>(fuji_width / step);
        const int high_i = static_cast<int>((static_cast<int>(src_h) - fuji_width) / step);

        if (wide_i > 1 && high_i > 1) {
          const size_t wide = static_cast<size_t>(wide_i);
          const size_t high = static_cast<size_t>(high_i);
          AlignedFloatVec rotated_data(wide * high * 3, 0.0f);
          float (*rot)[3] = reinterpret_cast<float(*)[3]>(rotated_data.data());

          for (size_t row = 0; row < high; ++row) {
            for (size_t col = 0; col < wide; ++col) {
              const float r = static_cast<float>(
                  fuji_width + (static_cast<double>(row) - static_cast<double>(col)) * step);
              const float c = static_cast<float>(
                  (static_cast<double>(row) + static_cast<double>(col)) * step);
              const size_t ur = static_cast<size_t>(r);
              const size_t uc = static_cast<size_t>(c);
              if (ur >= src_h - 1 || uc >= src_w - 1) {
                continue;
              }

              const float fr = r - static_cast<float>(ur);
              const float fc = c - static_cast<float>(uc);
              const float *p00 = buf.image[ur * src_w + uc];
              const float *p01 = buf.image[ur * src_w + (uc + 1)];
              const float *p10 = buf.image[(ur + 1) * src_w + uc];
              const float *p11 = buf.image[(ur + 1) * src_w + (uc + 1)];
              float *dst = rot[row * wide + col];

              for (int ch = 0; ch < 3; ++ch) {
                const float top = p00[ch] * (1.0f - fc) + p01[ch] * fc;
                const float bottom = p10[ch] * (1.0f - fc) + p11[ch] * fc;
                dst[ch] = top * (1.0f - fr) + bottom * fr;
              }
            }
          }

          storage.swap(rotated_data);
          buf.width = wide;
          buf.height = high;
          buf.image =
              reinterpret_cast<float(*)[3]>(storage.data());
          rotated = true;
          std::cout << "✅ Applied Fuji rotate: " << src_w << "x" << src_h
                    << " -> " << buf.width << "x" << buf.height
                    << std::endl;
        }
      }
    }
    return rotated;
  }

  //===============================================================
  // half_size output
  //===============================================================

  // The pipeline always runs on the full-size mosaic.  half_size then
  // reduces it at the demosaic stage: each 2x2 block of a Bayer mosaic becomes
  // one RGB pixel directly, an X-Trans mosaic is demosaiced at full size and
  // averaged 2x2.  A preprocess (mosaic) output is always full size.
  bool half_size_output(const ProcessingParams &params) const {
    return params.half_size && !params.preprocess &&
           processor.imgdata.idata.filters != 0;
  }

  // Bayer half_size: R, B and the mean of the two greens of every 2x2 block,
  // normalised by maximum like the demosaic output.
  void bin_bayer_half(const ImageBufferFloat &mosaic, ImageBufferFloat &out,
                      uint32_t filters, float maximum) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t orow = 0; orow < out.height; ++orow) {
      for (size_t ocol = 0; ocol < out.width; ++ocol) {
        float sum[3] = {0.f, 0.f, 0.f};
        int count[3] = {0, 0, 0};
        for (size_t row = orow * 2; row < std::min(orow * 2 + 2, mosaic.height);
             ++row) {
          for (size_t col = ocol * 2;
               col < std::min(ocol * 2 + 2, mosaic.width); ++col) {
            const uint32_t c = fcol_bayer(row, col, filters);
            sum[c] += mosaic.image[row * mosaic.width + col][c];
            ++count[c];
          }
        }
        for (int c = 0; c < 3; ++c) {
          out.image[orow * out.width + ocol][c] =
              count[c] ? sum[c] / count[c] / maximum : 0.f;
        }
      }
    }
  }

  // X-Trans half_size: mean of each 2x2 block of the demosaiced image.
  void average_2x2(const ImageBufferFloat &full, ImageBufferFloat &out) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t orow = 0; orow < out.height; ++orow) {
      for (size_t ocol = 0; ocol < out.width; ++ocol) {
        float sum[3] = {0.f, 0.f, 0.f};
        int count = 0;
        for (size_t row = orow * 2; row < std::min(orow * 2 + 2, full.height);
             ++row) {
          for (size_t col = ocol * 2; col < std::min(ocol * 2 + 2, full.width);
               ++col) {
            for (int c = 0; c < 3; ++c) {
              sum[c] += full.image[row * full.width + col][c];
            }
            ++count;
          }
        }
        for (int c = 0; c < 3; ++c) {
          out.image[orow * out.width + ocol][c] = sum[c] / count;
        }
      }
    }
  }

  //===============================================================
  // Output orientation (LibRaw flip codes)
  //===============================================================

  // user_flip: -1 uses the orientation stored in the file; 90/180/270 are
  // mapped to flip codes 6/3/5 as LibRaw's raw2image_start does.
  int output_flip(int user_flip) const {
    int flip = user_flip >= 0 ? user_flip : processor.imgdata.sizes.flip;
    switch ((flip + 3600) % 360) {
    case 270:
      return 5;
    case 180:
      return 3;
    case 90:
      return 6;
    }
    return flip;
  }

  // Rotate/mirror rgb_buffer as LibRaw's flip_index(): bit 4 transposes, bit 2
  // flips the rows and bit 1 flips the columns of the source.
  void flip_image(ImageBufferFloat &image, int flip) {
    const size_t src_w = image.width, src_h = image.height;
    const bool transpose = flip & 4;
    const size_t out_w = transpose ? src_h : src_w;
    const size_t out_h = transpose ? src_w : src_h;
    AlignedFloatVec flipped(out_w * out_h * 3);
    float(*dst)[3] = reinterpret_cast<float(*)[3]>(flipped.data());

#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t row = 0; row < out_h; ++row) {
      for (size_t col = 0; col < out_w; ++col) {
        size_t r = row, c = col;
        if (transpose) {
          std::swap(r, c);
        }
        if (flip & 2) {
          r = src_h - 1 - r;
        }
        if (flip & 1) {
          c = src_w - 1 - c;
        }
        std::memcpy(dst[row * out_w + col], image.image[r * src_w + c],
                    3 * sizeof(float));
      }
    }

    rgb_buffer_image.swap(flipped);
    image.width = out_w;
    image.height = out_h;
    image.image = reinterpret_cast<float(*)[3]>(rgb_buffer_image.data());
  }

  //===============================================================
  // V10L highlight recovery (highlight_mode 3..6): eligibility, design 10
  //===============================================================

  // V10L is the default recovery for highlight_mode 3..6.  Emergency switch and
  // comparison hook: LIBRAW_ENHANCED_V10L=0 forces the old recover_highlights.
  // Test hook: LIBRAW_ENHANCED_V10L_FINISH_FAIL=1 makes V10L's main pass fail,
  // to exercise the fallback to recover_highlights.
  static bool v10l_force_finish_fail() {
    const char *v = std::getenv("LIBRAW_ENHANCED_V10L_FINISH_FAIL");
    return v && v[0] == '1';
  }

  static bool v10l_gate_open() {
    const char *e = std::getenv("LIBRAW_ENHANCED_V10L");
    return !(e && e[0] == '0');
  }

  // Empty string = eligible; otherwise the reason for falling back to the old
  // recover_highlights (the later stages of the mode still run).
  std::string v10l_ineligible_reason(const ProcessingParams &params) {
    auto &imgdata = processor.imgdata;
    if (imgdata.idata.filters == 0 || imgdata.idata.colors != 3)
      return "filters=0 or colors!=3 (not a 3-colour CFA)";
    if (imgdata.rawdata.ioparams.fuji_width > 0 || fuji_rotate_applies())
      return "Fuji SuperCCD";   // the mosaic is LibRaw's sheared layout, not raw_image (design doc 10)
    if (!imgdata.rawdata.raw_image) return "no raw_image (non-mosaic raw)";
    if (!last_black_levels_available) return "black level correction not applied by this pipeline";
    if (imgdata.idata.filters == FILTERS_XTRANS) {
      if (params.demosaic_algorithm == static_cast<int>(DemosaicAlgorithm::Linear))
        return "X-Trans demosaic is not the 3-pass";
    } else {
      // Bayer: AMaZE, Linear and AAHD pass the recovered (> maximum) values through.  DCB clips
      // every intermediate at maximum and breaks the recovered region.  Every other value is run
      // by Accelerator::demosaic_compute as AMaZE, so it is eligible as well.
      if (params.demosaic_algorithm == static_cast<int>(DemosaicAlgorithm::DCB))
        return "Bayer DCB demosaic clips at maximum";
      if (half_size_output(params)) return "Bayer half_size (mosaic is binned)";
    }
    return "";
  }

  // Fills the V10L pipeline config from LibRaw's visible raw (still intact in
  // rawdata.raw_image) and the values the decode actually used.
  v10l::PipelineConfig v10l_make_config(const ImageBufferFloat &rgb_buffer2,
                                        double white_incl_black,
                                        const MaximumResult &mr,
                                        const float effective_wb[4]) {
    auto &imgdata = processor.imgdata;
    const auto &sz = imgdata.sizes;
    v10l::PipelineConfig cfg;
    cfg.H = int(rgb_buffer2.height);
    cfg.W = int(rgb_buffer2.width);
    cfg.is_xtrans = (imgdata.idata.filters == FILTERS_XTRANS);
    cfg.filters = imgdata.idata.filters;
    if (cfg.is_xtrans)
      std::memcpy(cfg.xtrans, imgdata.idata.xtrans, sizeof(cfg.xtrans));
    // The same source and stride copy_bayer_image_mosaic / copy_xtrans_image read.
    const size_t stride = cfg.is_xtrans ? size_t(sz.raw_width) : size_t(sz.raw_pitch) / 2;
    cfg.raw = imgdata.rawdata.raw_image + size_t(sz.top_margin) * stride + sz.left_margin;
    cfg.raw_stride = stride;
    cfg.hot_pixels = last_hot_visible;  // raw_image itself stays as recorded
    // Bayer G1/G2 with different white-balance multipliers have two saturation levels (design doc 7)
    cfg.g_split = !cfg.is_xtrans && effective_wb[3] != effective_wb[1];
    cfg.black = double(std::min({last_applied_black_levels[0], last_applied_black_levels[1], last_applied_black_levels[2]}));
    cfg.white = white_incl_black;
    cfg.maximum = mr.maximum;
    // 5.13d PD（既定）。LIBRAW_ENHANCED_V10L_PD=0 で従来（案A＋β=0.3）
    const char *pd_env = std::getenv("LIBRAW_ENHANCED_V10L_PD");
    cfg.pd = !(pd_env && pd_env[0] == '0');
    // 段 1 のピラミッドの Metal 版：use_gpu_acceleration に従う。LIBRAW_ENHANCED_V10L_METAL=0 で強制 CPU
    cfg.use_metal = v10l_use_metal();
    return cfg;
  }

  bool v10l_use_metal() const {
    const char *metal_env = std::getenv("LIBRAW_ENHANCED_V10L_METAL");
    return accelerator && accelerator->should_use_gpu() && !(metal_env && metal_env[0] == '0');
  }

  //===============================================================
  // Sun glow (sun_glow.h): right after the V10L recovery, before lateral CA
  //===============================================================
  void capture_for_sun_glow(sun_glow::SunGlow &sun, const float *before, int H, int W) {
    const auto &imgdata = processor.imgdata;
    const auto &lens = imgdata.lens;
    const float focal = lens.FocalLengthIn35mmFormat > 0 ? float(lens.FocalLengthIn35mmFormat)
                                                         : lens.makernotes.FocalLengthIn35mmFormat;
    const auto &green = imgdata.color.rgb_cam[1];  // camera RGB -> linear sRGB G
    sun.capture(before, {green[0], green[1], green[2]}, sun_glow::sun_radius_px(focal, H, W));
  }

  // keep_before: keep the pixels as they were, for statistics of the plain image
  void apply_sun_glow(sun_glow::SunGlow &sun, ImageBufferFloat &image, bool keep_before) {
    auto before = std::make_shared<sun_glow::Before>();
    // the margin covers the reach of the lateral CA shift
    const sun_glow::Report report =
        sun.apply(&image.image[0][0], sun_glow::kStrengthEv, 16, keep_before ? before.get() : nullptr);
    std::cout << "[sun_glow] lifted " << report.lifted.size() << " (" << report.white_reason << ")" << std::endl;
    if (!before->rgb.empty()) last_pre_sun_glow = std::move(before);
  }

  // The same lateral CA shift as the full image got.
  void apply_lateral_ca_to_pre_sun_glow(const LateralCaField &field) {
    if (!last_pre_sun_glow) return;
    sun_glow::Before &b = *last_pre_sun_glow;
    ImageBufferFloat patch = {reinterpret_cast<float(*)[3]>(b.rgb.data()), size_t(b.w), size_t(b.h), 3};
    LateralCaField at = field;
    at.origin_y = size_t(b.y0);
    at.origin_x = size_t(b.x0);
    accelerator->ca_apply_lateral(patch, patch, at);
  }

  //===============================================================
  // V10L second demosaic restricted to where its input changed
  //===============================================================
  // AMaZE and the X-Trans 3-pass work tile by tile on a fixed grid, and a
  // tile's output depends only on its own input window.  Where no window
  // pixel changed, the second demosaic equals the first one (out1), so only
  // the other tiles are re-run, as crops aligned to that grid.  Bit-identical
  // to a full run.  `changed` (H*W, 0/1) marks the input pixels that differ from
  // the first pass.  `tiles` computes just the flagged tiles into an `out`
  // prefilled with out1; where it cannot (Bayer without Metal) the flagged tiles
  // are covered with rectangular crops run by `run`.  The X-Trans grid comes from
  // cpu_accelerator.h; the AMaZE constants mirror cpu_accelerator.cpp (TS=160,
  // start -16, step TS-32); change them together.
  bool demosaic_changed_region(
      const float *in, const uint8_t *changed, const float *out1, float *out,
      int H, int W, bool xtrans_cfa,
      const std::function<bool(const ImageBufferFloat &, ImageBufferFloat &)> &run,
      const std::function<bool(const ImageBufferFloat &, ImageBufferFloat &,
                               const uint8_t *, int, int)> &tiles) {
    const int step = xtrans_cfa ? kXTrans3passStep : 128;
    const int first = xtrans_cfa ? kXTrans3passFirst : -16;  // top of tile 0
    const int size = xtrans_cfa ? kXTrans3passTile : 160;
    const int pad = xtrans_cfa ? 8 : 16;        // reads beyond the tile (hex offsets, mirrored border)
    const int shift = xtrans_cfa ? 11 : 0;      // tile j writes [j*step+shift, (j+1)*step+shift)
    const int extra = xtrans_cfa ? 32 : 16;     // crop size past the last wanted tile
    const int align = xtrans_cfa ? 3 : 1;       // crop origin in tiles: 3*98 is also a multiple of the CFA period 6
    const int ny = xtrans_cfa ? xtrans_3pass_tiles(H) : (H + step - 1) / step;
    const int nx = xtrans_cfa ? xtrans_3pass_tiles(W) : (W + step - 1) / step;

    std::vector<uint8_t> dirty(size_t(ny) * nx, 0);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(dynamic, 8)
#endif
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const int top = first + j * step, left = first + i * step;
        // the first and last tiles also own the image border
        const int y0 = j ? std::max(top - pad, 0) : 0;
        const int y1 = j == ny - 1 ? H : std::min(top + size + pad, H);
        const int x0 = i ? std::max(left - pad, 0) : 0;
        const int x1 = i == nx - 1 ? W : std::min(left + size + pad, W);
        for (int y = y0; y < y1 && !dirty[size_t(j) * nx + i]; ++y)
          if (std::memchr(&changed[size_t(y) * W + x0], 1, size_t(x1 - x0)))
            dirty[size_t(j) * nx + i] = 1;
      }

    ImageBufferFloat full_in = {reinterpret_cast<float(*)[3]>(const_cast<float *>(in)), size_t(W), size_t(H), 3};
    ImageBufferFloat full_out = {reinterpret_cast<float(*)[3]>(out), size_t(W), size_t(H), 3};
    auto copy_out1 = [&] {
#ifdef _OPENMP
#pragma omp parallel for
#endif
      for (int y = 0; y < H; ++y)
        std::memcpy(out + size_t(y) * W * 3, out1 + size_t(y) * W * 3, size_t(W) * 3 * sizeof(float));
    };
    copy_out1();
    std::cout << "[v10l] demosaic2: " << std::count(dirty.begin(), dirty.end(), 1)
              << "/" << dirty.size() << " tiles changed" << std::endl;
    if (tiles(full_in, full_out, dirty.data(), ny, nx)) return true;

    // Cover the dirty tiles with rectangles, cutting while that lowers the
    // number of tiles the crops have to compute (lead and trailing tiles).
    struct Box { int j0, j1, i0, i1; };
    auto shrink = [&](const Box &b) {
      Box r = {b.j1, b.j0, b.i1, b.i0};
      for (int j = b.j0; j < b.j1; ++j)
        for (int i = b.i0; i < b.i1; ++i)
          if (dirty[size_t(j) * nx + i])
            r = {std::min(r.j0, j), std::max(r.j1, j + 1), std::min(r.i0, i), std::max(r.i1, i + 1)};
      return r;
    };
    auto extent = [&](int lo, int hi, int n) {
      return std::min(hi + 1, n) - std::max(lo - 1, 0) / align * align;
    };
    auto cost = [&](const Box &b) {
      return b.j0 < b.j1 ? extent(b.j0, b.j1, ny) * extent(b.i0, b.i1, nx) : 0;
    };
    std::vector<Box> boxes;
    std::function<void(const Box &)> split = [&](const Box &b) {
      int best = cost(b);
      Box a0{}, a1{};
      auto consider = [&](const Box &p, const Box &q) {
        const Box sp = shrink(p), sq = shrink(q);
        const int c = cost(sp) + cost(sq);
        if (c < best) { best = c; a0 = sp; a1 = sq; }
      };
      for (int j = b.j0 + 1; j < b.j1; ++j)
        consider({b.j0, j, b.i0, b.i1}, {j, b.j1, b.i0, b.i1});
      for (int i = b.i0 + 1; i < b.i1; ++i)
        consider({b.j0, b.j1, b.i0, i}, {b.j0, b.j1, i, b.i1});
      if (best == cost(b)) { boxes.push_back(b); return; }
      if (cost(a0)) split(a0);
      if (cost(a1)) split(a1);
    };
    const Box all = shrink({0, ny, 0, nx});
    if (cost(all)) split(all);

    int total = 0;
    for (const Box &b : boxes) total += cost(b);
    if (total >= ny * nx) return run(full_in, full_out);

    copy_out1();  // a failed tile path may have written part of out
    for (const Box &b : boxes) {
      // crop [y0, y1) x [x0, x1); paste back rows [py0, py1) x cols [px0, px1)
      auto span = [&](int j0, int j1, int n, int len, int &c0, int &c1, int &p0, int &p1) {
        c0 = std::max(j0 - 1, 0) / align * align * step;
        c1 = j1 == n ? len : std::min(j1 * step + extra, len);
        p0 = j0 ? j0 * step + shift : 0;
        p1 = j1 == n ? len : j1 * step + shift;
      };
      int y0, y1, py0, py1, x0, x1, px0, px1;
      span(b.j0, b.j1, ny, H, y0, y1, py0, py1);
      span(b.i0, b.i1, nx, W, x0, x1, px0, px1);
      const int h = y1 - y0, w = x1 - x0;
      AlignedFloatVec ci(size_t(h) * w * 3), co(size_t(h) * w * 3, 0.f);
      for (int y = 0; y < h; ++y)
        std::memcpy(&ci[size_t(y) * w * 3], in + (size_t(y0 + y) * W + x0) * 3, size_t(w) * 3 * sizeof(float));
      ImageBufferFloat src = {reinterpret_cast<float(*)[3]>(ci.data()), size_t(w), size_t(h), 3};
      ImageBufferFloat dst = {reinterpret_cast<float(*)[3]>(co.data()), size_t(w), size_t(h), 3};
      if (!run(src, dst)) return false;
      for (int y = py0; y < py1; ++y)
        std::memcpy(out + (size_t(y) * W + px0) * 3, &co[(size_t(y - y0) * w + px0 - x0) * 3],
                    size_t(px1 - px0) * 3 * sizeof(float));
    }
    return true;
  }

  // Approximate second demosaic for X-Trans (LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST=1,
  // or 2 = the default): out1 (the 3-pass of in1) plus the
  // 1-pass (RawTherapee fast_xtrans_interpolate, as run_1pass) of in - in1.
  // The 1-pass is a normalised 3x3 mean, hence linear, so it is applied to the
  // difference directly.  A pixel whose 3x3 input did not change keeps out1,
  // so no region seam is added.  Only the changed pixels of `in` are given
  // (their own-colour value in `own`).  The Metal version
  // (demosaic2_xtrans_fast_metal) uses the same expressions in the same order.
  //
  // detail > 0 (=2 and unset, CPU only): the missing
  // colours of a pixel near a change and 2 or more from the border also get
  //   detail * gate * (v - mean of the same colour in the 5x5, weights 1/d^2)
  // where v is the pixel's own-colour value in `in` and gate is the share of
  // its green 3x3 neighbours that changed.  Measured: what the 1-pass of the
  // difference misses is fine structure that the 3-pass carries from the
  // pixel's own colour once the clipped greens around it are replaced; it
  // follows (v - local mean) (correlation about 0.4) and no linear 5x5 filter
  // of the difference finds it.  detail = 0.15 is the least-squares fit on
  // crops of X-T5 Room and _DSF6748 (fitted on either, tested on the other).
  void demosaic2_xtrans_fast(const uint8_t *changed, const float *own, const float *in1,
                             const float *out1, float *out, int H, int W,
                             float maximum_value, float detail = 0.f) {
    const char(&xtrans)[6][6] = processor.imgdata.idata.xtrans;
    // per 6x6 phase: offsets of the green 3x3 neighbours and of the same colour
    // in the 5x5 (with normalised 1/d^2 weights)
    struct Phase { int ng = 0, ns = 0; ptrdiff_t g[8], s[24]; float k[24]; };
    std::vector<Phase> phase(detail > 0.f ? 36 : 0);
    for (size_t i = 0; i < phase.size(); ++i) {
      const int a = int(i / 6) + 6, b = int(i % 6) + 6, oc = fcol_xtrans(a, b, xtrans);
      Phase &ph = phase[i];
      float ks = 0.f;
      for (int v = -2; v <= 2; ++v)
        for (int h = -2; h <= 2; ++h) {
          if (!v && !h) continue;
          const int c = fcol_xtrans(a + v, b + h, xtrans);
          const ptrdiff_t o = ptrdiff_t(v) * W + h;
          if (std::abs(v) <= 1 && std::abs(h) <= 1 && c == 1) ph.g[ph.ng++] = o;
          if (c == oc) { ph.k[ph.ns] = 1.f / float(v * v + h * h); ks += ph.k[ph.ns]; ph.s[ph.ns++] = o; }
        }
      for (int j = 0; j < ph.ns; ++j) ph.k[j] /= ks;
    }
    std::vector<uint8_t> row(H);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int y = 0; y < H; ++y)
      row[y] = std::memchr(changed + size_t(y) * W, 1, W) != nullptr;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int y = 0; y < H; ++y) {
      const int y0 = std::max(y - 1, 0), y1 = std::min(y + 2, H);
      const size_t r = size_t(y) * W * 3;
      std::memcpy(out + r, out1 + r, size_t(W) * 3 * sizeof(float));
      if (!row[y0] && !row[y] && !row[y1 - 1]) continue;
      for (int x = 0; x < W; ++x) {
        const size_t p = size_t(y) * W + x;
        const int x0 = std::max(x - 1, 0), x1 = std::min(x + 2, W);
        bool near = false;
        for (int v = y0; v < y1 && !near; ++v)
          for (int h = x0; h < x1; ++h) near |= changed[size_t(v) * W + h] != 0;
        if (!near) continue;
        float sum[3] = {0.f, 0.f, 0.f}, weight[3] = {0.f, 0.f, 0.f};
        for (int v = y0; v < y1; ++v)
          for (int h = x0; h < x1; ++h) {
            if (v == y && h == x) continue;
            const int c = fcol_xtrans(v, h, xtrans);
            const float k = (v == y || h == x) ? 0.5f : 0.25f;
            const size_t q = size_t(v) * W + h;
            const float diff = changed[q] ? own[q] - in1[q * 3 + c] : 0.f;
            sum[c] += k * diff;
            weight[c] += k;
          }
        const int oc = fcol_xtrans(y, x, xtrans);
        float t = 0.f;
        if (detail > 0.f && y >= 2 && y < H - 2 && x >= 2 && x < W - 2) {
          const Phase &ph = phase[(y % 6) * 6 + x % 6];
          auto value = [&](size_t q) { return changed[q] ? own[q] : in1[q * 3 + oc]; };
          float gc = 0.f, mean = 0.f;
          for (int i = 0; i < ph.ng; ++i) gc += float(changed[p + ph.g[i]]);
          for (int i = 0; i < ph.ns; ++i) mean += ph.k[i] * value(p + ph.s[i]);
          if (ph.ng > 0) t = detail * (gc / float(ph.ng)) * (value(p) - mean);
        }
        for (int c = 0; c < 3; ++c) {
          const float d = c == oc ? (changed[p] ? own[p] - in1[p * 3 + c] : 0.f)
                                  : (weight[c] > 0.f ? sum[c] / weight[c] : 0.f) + t;
          out[p * 3 + c] = std::max(0.f, out1[p * 3 + c] + d / maximum_value);
        }
      }
    }
  }

  //===============================================================
  // Main RAW to RGB processing pipeline
  //===============================================================

  bool process_raw_to_rgb(ImageBuffer &raw_buffer, ImageBufferFloat &rgb_buffer,
                          const ProcessingParams &params) {
    std::cout << "🎯 Starting unified RAW→RGB processing pipeline" << std::endl;
    std::cout << "📋 Parameters: demosaic=" << params.demosaic_algorithm
              << std::endl;

    auto &imgdata = processor.imgdata;

    // Initialize LibRaw and check for raw data
    if (!accelerator) {
      std::cerr << "❌ Accelerator not initialized" << std::endl;
      return false;
    }

    // Set GPU acceleration flag from processing parameters
    accelerator->set_use_gpu_acceleration(params.use_gpu_acceleration);

    std::cout << "　 data_maximum: " << imgdata.color.data_maximum
              << ", maximum: " << imgdata.color.maximum << std::endl;

    if (imgdata.rawdata.ioparams.zero_is_bad) {
      remove_zeroes();
    }

    bool is_bayer = (imgdata.idata.filters || imgdata.idata.colors == 1);
    int subtract_inline = !imgdata.params.bad_pixels &&
                          !imgdata.params.dark_frame && is_bayer &&
                          !imgdata.rawdata.ioparams.zero_is_bad;

    /*
            if (subtract_inline) {
                adjust_bl();

                imgdata.color.data_maximum = 0;
                imgdata.color.maximum -= imgdata.color.black;
                imgdata.color.cblack[0] = imgdata.color.cblack[1] =
       imgdata.color.cblack[2] = imgdata.color.cblack[3] = 0;
                imgdata.color.black = 0;
            }
    */
    // Apply LibRaw-compatible black level subtraction
    if (!subtract_inline || !imgdata.color.data_maximum) {
      adjust_bl();
      apply_black_level_correction(raw_buffer);
    }

    // Before adjust_maximum, keeping the data_maximum measured above: the
    // normalisation (and so the brightness) stays that of the unrepaired frame.
    repair_hot_pixels(raw_buffer, params.hot_pixels);

    // maximum was recorded with the black level included; from here on all
    // values are black-subtracted (LibRaw does this in subtract_black_internal)
    // LibRaw's color.maximum with the black level still included (V10L plateau white)
    const double v10l_white_incl_black = double(imgdata.color.maximum);
    imgdata.color.maximum -= imgdata.color.black;

    // Pull maximum down to the measured data_maximum (pre-WB integer values)
    libraw_decoder_info_t di;
    processor.get_decoder_info(&di);
    MaximumResult maximum_result;
    if (!(di.decoder_flags & LIBRAW_DECODER_FIXEDMAXC)) {
      maximum_result = adjust_maximum(params.adjust_maximum_thr);
    } else {
      maximum_result.data_maximum = imgdata.color.data_maximum;
      maximum_result.maximum = imgdata.color.maximum;
    }
    if (imgdata.params.user_sat > 0) {
      imgdata.color.maximum = imgdata.params.user_sat;
      maximum_result.maximum = imgdata.params.user_sat;
    }
    last_normalization_maximum = maximum_result.maximum;

    // set filters and xtrans
    const uint32_t filters = imgdata.idata.filters;
    const char(&xtrans)[6][6] = imgdata.idata.xtrans;
    std::cout << "🔍 Filters value: 0x" << std::hex << filters
              << " (FILTERS_XTRANS=" << FILTERS_XTRANS << ")" << std::dec << std::endl;

    // Green equilibration for Bayer sensors (after black level, before
    // demosaic); off by default and skipped in half_size, as in LibRaw
    if (params.green_matching && !params.half_size) {
      apply_green_matching(raw_buffer, filters);
    }

    // rgb_buffer2 is temporary buffer
    const size_t rgb2_values = raw_buffer.width * raw_buffer.height * 3;
    std::unique_ptr<float, void (*)(void *)> rgb_buffer2_data(
        PageAlignedAllocator<float>().allocate(rgb2_values), &std::free);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t i = 0; i < rgb2_values; ++i)  // zero, first touched in parallel
      rgb_buffer2_data.get()[i] = 0.f;
    ImageBufferFloat rgb_buffer2 = {
        reinterpret_cast<float(*)[3]>(rgb_buffer2_data.get()),
        raw_buffer.width, raw_buffer.height, 3};

    // Calculate white balance multipliers (same logic as original)
    float effective_wb[4];
    if (!imgdata.params.no_auto_scale) {
      scale_colors(raw_buffer, effective_wb);
    } else {
      effective_wb[0] = 1.0;
      effective_wb[1] = 1.0;
      effective_wb[2] = 1.0;
      effective_wb[3] = 1.0;
    }
    std::cout << "📷 WB: " << effective_wb[0] << ", " << effective_wb[1] << ", "
              << effective_wb[2] << ", " << effective_wb[3] << std::endl;
    std::copy_n(effective_wb, 4, last_effective_white_balance.begin());

    // ===========================================================
    // Per-stage timing instrumentation.  Prints "[T] <stage> N ms"
    // for every major step so we can pinpoint where wall-clock
    // time is going (e.g. CA on/off comparisons).
    // ===========================================================
    using _clk = std::chrono::steady_clock;
    auto _t_total0 = _clk::now();
    auto _t_stage = _t_total0;
    auto _stage = [&](const char* name) {
        auto now = _clk::now();
        double ms = std::chrono::duration<double, std::milli>(now - _t_stage).count();
        _t_stage = now;
        std::cout << "[T] " << name << " " << std::fixed
                  << std::setprecision(1) << ms << " ms"
                  << std::defaultfloat << std::setprecision(6) << std::endl;  // 後のログの書式を既定に戻す
    };

    // Determine CFA type and apply appropriate WB processing
    if (!accelerator->apply_white_balance(raw_buffer, rgb_buffer2, effective_wb,
                                          filters, xtrans)) {
      return false;
    }
    _stage("apply_white_balance");
    // 4 枚組のセンサー画像はここから先は読まない（現像のたびに raw_image から作り直す）
    std::free(imgdata.image);
    imgdata.image = nullptr;
    raw_buffer.image = nullptr;

    // Clip (highlight_mode 0): like LibRaw, saturated sites are clipped at the
    // white level after white balance and before demosaic, so blown highlights
    // end up white instead of tinted.  The channel with the smallest
    // multiplier saturates exactly at maximum * min(effective_wb).
    if (params.highlight_mode == 0 && !imgdata.params.no_auto_scale) {
      const float clip_level =
          maximum_result.maximum *
          *std::min_element(effective_wb, effective_wb + 4);
      float *data = &rgb_buffer2.image[0][0];
      const size_t num_values =
          rgb_buffer2.width * rgb_buffer2.height * rgb_buffer2.channels;
#ifdef _OPENMP
#pragma omp parallel for
#endif
      for (size_t i = 0; i < num_values; ++i) {
        data[i] = std::min(data[i], clip_level);
      }
      _stage("clip_highlights");
    }

    // Camera -> XYZ (D65 white normalised) from LibRaw's rgb_cam, used by the
    // X-Trans demosaic and exposed through the Python API
    ColorTransformMatrix camera_matrix = compute_xyz_cam(imgdata.color.rgb_cam);

    // Store the camera matrix so it can be retrieved via Python API
    std::memcpy(last_color_matrix.data(), camera_matrix.transform,
                12 * sizeof(float));

    // Camera -> ProPhoto matrix: exactly what convert_color_space applies
    // when the output color space is ProPhotoRGB.
    {
      ColorTransformMatrix prophoto_matrix;
      if (imgdata.idata.colors == 1 ||
          processor.get_internal_data_pointer()
              ->internal_output_params.raw_color) {
        prophoto_matrix.set_default();
      } else {
        prophoto_matrix = compute_output_transform(
            imgdata.color.rgb_cam, static_cast<int>(ColorSpace::ProPhotoRGB));
      }
      std::memcpy(last_color_matrix_prophoto.data(), prophoto_matrix.transform,
                  12 * sizeof(float));
    }

    if (params.preprocess) {
      // Sparse preprocess output has a different normalization contract from
      // demosaiced camera RGB. Do not report stale/incorrect signal metadata.
      last_normalization_maximum = 0.f;
      std::cout << "📋 Preprocess flag is true. Skipping demosaic and "
                   "returning raw data."
                << std::endl;

      // Before returning, we must normalize the data to 0.0-1.0 range,
      // since the Python bindings expect that and will clamp to 0.0-1.0.
      // 14-bit data -> 16383, 12-bit data -> 4095
      float max_val = 16383.0f; // Default fallback
      if (imgdata.color.raw_bps > 0) {
        max_val = (float)((1 << imgdata.color.raw_bps) - 1);
      } else if (imgdata.color.maximum > 0) {
        max_val = (float)imgdata.color.maximum; // Theoretical max
      }

      size_t num_pixels = rgb_buffer.width * rgb_buffer.height;

#ifdef _OPENMP
#pragma omp parallel for
#endif
      for (size_t i = 0; i < num_pixels; ++i) {
        rgb_buffer.image[i][0] = rgb_buffer2.image[i][0] / max_val;
        rgb_buffer.image[i][1] = rgb_buffer2.image[i][1] / max_val;
        rgb_buffer.image[i][2] = rgb_buffer2.image[i][2] / max_val;
      }
      return true;
    }

    if (!last_hot_originals.empty() && !half_size_output(params) &&
        !build_unrepaired_patches(
            rgb_buffer2, effective_wb,
            [&](const ImageBufferFloat &src, ImageBufferFloat &dst) {
              return accelerator->demosaic_compute(
                  src, dst, params.demosaic_algorithm, filters, xtrans,
                  camera_matrix.transform, imgdata.color.cam_mul, maximum_result.maximum);
            })) {
      std::cerr << "❌ Demosaic processing failed" << std::endl;
      return false;
    }

    // V10L (highlight_mode 3..6): decide before the demosaic.  The
    // preparation (labels, plateau, site saturation) only needs rgb_buffer2.
    v10l::Pipeline v10l_pipe;
    sun_glow::SunGlow sun;
    last_pre_sun_glow.reset();
    bool use_v10l = false;
    if (params.highlight_mode > 2 && v10l_gate_open()) {
      std::string why = v10l_ineligible_reason(params);
      if (why.empty()) {
        v10l::PipelineConfig cfg = v10l_make_config(
            rgb_buffer2, v10l_white_incl_black, maximum_result, effective_wb);
        if (params.sun_glow) cfg.sun = &sun;
        use_v10l = v10l_pipe.prepare(cfg, &rgb_buffer2.image[0][0], why);
      }
      if (use_v10l) {
        // G1/G2 white balance differ: cap the saturated G sites for the first demosaic (no-op otherwise)
        v10l_pipe.clamp_rgb2_for_demosaic(&rgb_buffer2.image[0][0]);
        std::cout << "[v10l] V10L highlight recovery enabled" << std::endl;
      } else {
        std::cout << "[v10l] falling back to recover_highlights: " << why << std::endl;
      }
      _stage("v10l_prepare");
    }

    // Demosaic processing (unified CPU/GPU selection via accelerator)
    // Pass LibRaw cam_mul for dynamic initialGain calculation and maximum_value
    // for precise normalization
    bool demosaic_success;
    AlignedFloatVec full_data;  // X-Trans half_size: full-size demosaic kept for V10L
    ImageBufferFloat full = {nullptr, 0, 0, 3};
    if (half_size_output(params) && filters != FILTERS_XTRANS) {
      // Bayer half_size: every 2x2 block becomes one RGB pixel, no interpolation
      bin_bayer_half(rgb_buffer2, rgb_buffer, filters, maximum_result.maximum);
      demosaic_success = true;
    } else if (half_size_output(params)) {
      // X-Trans half_size: demosaic at full size, then average 2x2
      full_data.resize(rgb_buffer2.width * rgb_buffer2.height * 3);
      full = {reinterpret_cast<float(*)[3]>(full_data.data()), rgb_buffer2.width,
              rgb_buffer2.height, 3};
      demosaic_success = accelerator->demosaic_compute(
          rgb_buffer2, full, params.demosaic_algorithm, filters, xtrans,
          camera_matrix.transform, imgdata.color.cam_mul,
          maximum_result.maximum);
      if (demosaic_success) {
        average_2x2(full, rgb_buffer);
      }
    } else {
      demosaic_success = accelerator->demosaic_compute(
          rgb_buffer2, rgb_buffer, params.demosaic_algorithm, filters, xtrans,
          camera_matrix.transform, imgdata.color.cam_mul,
          maximum_result.maximum);
    }
    if (!demosaic_success) {
      std::cerr << "❌ Demosaic processing failed" << std::endl;
      return false;
    }
    _stage("demosaic");

    float threshold = 1.f;
    if (std::isfinite(maximum_result.maximum) &&
        std::isfinite(maximum_result.data_maximum) &&
        maximum_result.maximum > 0.f && maximum_result.data_maximum > 0.f) {
      threshold = maximum_result.maximum / maximum_result.data_maximum;
    } else {
      std::cout << "⚠️ Invalid maximum/data_maximum, using saturation threshold 1.0"
                << " (maximum=" << maximum_result.maximum
                << ", data_maximum=" << maximum_result.data_maximum << ")"
                << std::endl;
    }

    last_decode_threshold = threshold;
    const std::array<float, 3> sat_levels = compute_saturation_levels(
        v10l_white_incl_black, maximum_result, effective_wb);
    last_decode_sat_levels = sat_levels;

    // Soft highlight mask, used to keep clipped pixels out of the lateral CA
    // estimate and returned to the caller on request.  Only allocated when one
    // of those can use it: when requested by the caller, or when recovery and
    // lateral CA are both enabled.  The mask is built from the *pre-recovery*
    // pixel values so it captures the original highlight extent.
    AlignedFloatVec highlight_mask_data;
    float *highlight_mask = nullptr;
    // lateral_ca_highlight_mask makes the mask independent of highlight_mode:
    // it is built (and given to the LCA estimate) even with recovery off.
    const bool lca_uses_mask =
        params.lateral_ca_correction &&
        (params.highlight_mode > 2 || params.lateral_ca_highlight_mask);
    if (params.return_highlight_mask || lca_uses_mask) {
      highlight_mask_data.assign(rgb_buffer.width * rgb_buffer.height, 0.f);
      highlight_mask = highlight_mask_data.data();
    }

    // Pass the effective WB so the highlight-mask
    // chroma calculation can virtually undo the WB skew and discriminate
    // true neutrals from slightly-tinted highlights in raw space.  The
    // pixel data itself is unaffected; only the mask judgement uses this.
    const float wb_rgb[3] = { effective_wb[0], effective_wb[1], effective_wb[2] };
    if (highlight_mask != nullptr) {
      build_highlight_mask(rgb_buffer, highlight_mask, wb_rgb);
    }
    // V10L replaces only this recovery step; its LCA estimate below then runs
    // on the first demosaic (bn) and V10L itself runs right after it.
    if (params.highlight_mode > 2 && !use_v10l) {
      recover_highlights(rgb_buffer, sat_levels.data());
      _stage("highlight_recovery");
    }

    // Lateral CA estimation (LCA2).  It runs here, on the camera-RGB signal
    // after highlight reconstruction.  Clipped pixels are
    // excluded: with highlight_mode >= 3 by the soft highlight mask, below
    // that by the saturation level (`threshold`) the decoder already knows.
    // The field is applied further down, at the old lateral CA position.
    // (A rotated Fuji SuperCCD image changes size after this point, so for it
    // the estimate is made later, on the rotated pipeline image, without the
    // clipped-pixel exclusion.)
    const bool fuji_will_rotate = fuji_rotate_applies();
    LateralCaField lca_field;
    bool lca_estimated = false;
    std::ostringstream lca_log;     // lca_pending's messages; printed at the join so they do not split other lines
    // With V10L: runs beside finish, which only reads bn until post.  Declared
    // after everything it writes: if finish throws, its destructor waits first.
    std::future<bool> lca_pending;
    if (params.lateral_ca_correction && !fuji_will_rotate) {
      // Below highlight_mode 3 there is no mask: clipped = any channel at the
      // saturation level.  Demosaic normalises by `maximum`, so a sensor-
      // saturated pixel lands at data_maximum / maximum = 1 / threshold (at
      // most 1.0).
      const float clip_level = std::min(1.f, 1.f / std::max(threshold, 1e-6f));
      const float *lca_mask = lca_uses_mask ? highlight_mask : nullptr;
      if (use_v10l) {
        lca_pending = std::async(std::launch::async, [&, lca_mask, clip_level] {
          const auto t0 = _clk::now();
          const bool ok = estimate_lateral_ca(rgb_buffer, lca_mask, clip_level, lca_field, lca_log);
          // own duration (overlaps V10L), so _stage's clock is left alone
          lca_log << "[T] ca_estimate_lateral " << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double, std::milli>(_clk::now() - t0).count()
                  << " ms" << std::endl;
          return ok;
        });
      } else {
        lca_estimated = estimate_lateral_ca(rgb_buffer, lca_mask, clip_level, lca_field);
        _stage("ca_estimate_lateral");
      }
    }
    auto lca_join = [&] {
      if (!lca_pending.valid()) return;
      lca_estimated = lca_pending.get();
      std::cout << lca_log.str() << std::flush;
    };

    if (use_v10l) {
      // bn (first demosaic) -> V1.  X-Trans half_size works on the full-size
      // demosaic and averages 2x2 afterwards.
      const bool half_xtrans = (full.image != nullptr);
      ImageBufferFloat &bn = half_xtrans ? full : rgb_buffer;
      auto run_demosaic = [&](const ImageBufferFloat &src, ImageBufferFloat &dst) {
        return accelerator->demosaic_compute(
            src, dst, params.demosaic_algorithm, filters, xtrans,
            camera_matrix.transform, imgdata.color.cam_mul,
            maximum_result.maximum);
      };
      // Only the tiled demosaics (AMaZE, X-Trans 3-pass) can be re-run by region.
      const int alg = params.demosaic_algorithm;
      const bool tiled = alg != static_cast<int>(DemosaicAlgorithm::Linear) &&
                         (filters == FILTERS_XTRANS ||
                          (alg != static_cast<int>(DemosaicAlgorithm::AAHD) &&
                           alg != static_cast<int>(DemosaicAlgorithm::DCB)));
      const char *fast_env = std::getenv("LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST");
      // X-Trans 3-pass only (Linear, the 1-pass, is always exact).  "0": exact,
      // "1": the 1-pass approximation of the change, anything else including
      // unset: the same with own-colour detail (the default).  The whole value
      // is compared, ignoring surrounding whitespace.
      std::string mode = fast_env ? fast_env : "";
      mode.erase(0, mode.find_first_not_of(" \t\r\n"));
      mode.erase(mode.find_last_not_of(" \t\r\n") + 1);
      const int fast_mode = filters != FILTERS_XTRANS || !tiled ? 0
                            : mode == "0" ? 0 : mode == "1" ? 1 : 2;
      const bool fast = fast_mode != 0;
      v10l::Pipeline::SparseDemosaicFn demosaic2_sparse;
      if (tiled && !fast)
        demosaic2_sparse = [&](const uint8_t *changed, const float *own,
                               const uint8_t *label, float *out) {
          // The second input is rgb_buffer2 with the changed pixels replaced, in
          // place: nothing reads the first input after this.
          float *in = &rgb_buffer2.image[0][0];
          const size_t n = rgb_buffer2.width * rgb_buffer2.height;
#ifdef _OPENMP
#pragma omp parallel for
#endif
          for (size_t p = 0; p < n; ++p) {
            if (!changed[p]) continue;
            in[p * 3] = in[p * 3 + 1] = in[p * 3 + 2] = 0.f;
            in[p * 3 + label[p]] = own[p];
          }
          auto tiles = [&](const ImageBufferFloat &src, ImageBufferFloat &dst,
                           const uint8_t *only, int ny, int nx) {
            return accelerator->demosaic_tiles(
                src, dst, filters, xtrans, camera_matrix.transform,
                imgdata.color.cam_mul, maximum_result.maximum, only, ny, nx);
          };
          return demosaic_changed_region(in, changed, &bn.image[0][0], out,
                                         int(rgb_buffer2.height), int(rgb_buffer2.width),
                                         filters == FILTERS_XTRANS, run_demosaic, tiles);
        };
      if (fast)
        demosaic2_sparse = [&](const uint8_t *changed, const float *own,
                               const uint8_t *, float *out) {
          const float *in1 = &rgb_buffer2.image[0][0], *out1 = &bn.image[0][0];
          const int H = int(rgb_buffer2.height), W = int(rgb_buffer2.width);
#ifdef __APPLE__
          // Metal only with LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST_METAL=1: it gives
          // the same bits but was not faster than the CPU version
          const char *metal_env = std::getenv("LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST_METAL");
          if (fast_mode == 1 && v10l_use_metal() && metal_env && metal_env[0] == '1') {
            std::string why;
            if (v10l::demosaic2_xtrans_fast_metal(in1, out1, changed, own, out, H, W, imgdata.idata.xtrans,
                                                  maximum_result.maximum, why)) {
              std::cout << "[v10l] demosaic2: X-Trans 1-pass approximation (Metal)" << std::endl;
              return true;
            }
            std::cout << "[v10l] demosaic2: Metal failed, using CPU: " << why << std::endl;
          }
#endif
          std::cout << "[v10l] demosaic2: X-Trans 1-pass approximation"
                    << (fast_mode == 2 ? " with own-colour detail" : "") << " (CPU)" << std::endl;
          demosaic2_xtrans_fast(changed, own, in1, out1, out, H, W, maximum_result.maximum,
                                fast_mode == 2 ? 0.15f : 0.f);
          return true;
        };
      // the other demosaics take the whole second input
      auto demosaic2 = [&](const float *in, float *out) {
        ImageBufferFloat src = {reinterpret_cast<float(*)[3]>(const_cast<float *>(in)),
                                rgb_buffer2.width, rgb_buffer2.height, 3};
        ImageBufferFloat dst = {reinterpret_cast<float(*)[3]>(out),
                                rgb_buffer2.width, rgb_buffer2.height, 3};
        return run_demosaic(src, dst);
      };
      // finish leaves bn untouched when it fails (it writes bn only after the
      // last step that can fail), so the old recovery can run on it as if
      // V10L had been ineligible from the start.
      // Called once, after the second demosaic (the last reader of rgb_buffer2)
      // and before bn is overwritten.  finish cannot fail after this.
      auto before_write = [&] {
        lca_join();
        rgb_buffer2_data.reset();
        rgb_buffer2.image = nullptr;
        // The LCA estimate was the last reader of the mask, unless the caller
        // wants it back.
        if (!params.return_highlight_mask) {
          AlignedFloatVec().swap(highlight_mask_data);
          highlight_mask = nullptr;
        }
        capture_for_sun_glow(sun, &bn.image[0][0], int(bn.height), int(bn.width));
      };
      const bool v10l_ok = !v10l_force_finish_fail() &&
          v10l_pipe.finish(&rgb_buffer2.image[0][0], &bn.image[0][0], demosaic2, demosaic2_sparse,
                           before_write);
      lca_join();  // finish may fail or return before reaching it
      const bool sun_applied = v10l_ok && sun.active();
      if (sun_applied) apply_sun_glow(sun, bn, !half_xtrans);
      if (half_xtrans) average_2x2(full, rgb_buffer);
      if (v10l_ok) {
        for (const auto &kv : v10l::last_timings())
          std::cout << "[T] v10l_" << kv.first << " " << std::fixed
                    << std::setprecision(1) << kv.second * 1000.0 << " ms"
                    << std::defaultfloat << std::setprecision(6) << std::endl;
        _stage(sun_applied ? "highlight_recovery_v10l+sun_glow" : "highlight_recovery_v10l");
      } else {
        std::cout << "[v10l] falling back to recover_highlights: V10L finish failed" << std::endl;
        recover_highlights(rgb_buffer, sat_levels.data());
        _stage("highlight_recovery");
        // The old path estimates the LCA field after its recovery.
        if (params.lateral_ca_correction && !fuji_will_rotate) {
          const float clip_level = std::min(1.f, 1.f / std::max(threshold, 1e-6f));
          lca_field = LateralCaField();
          lca_estimated = estimate_lateral_ca(rgb_buffer, lca_uses_mask ? highlight_mask : nullptr,
                                              clip_level, lca_field);
        }
      }
    }

    // Fuji SuperCCD honeycomb sensors require an additional geometric
    // rotation/stretch step after demosaic to match the final orientation.
    const bool fuji_rotated = apply_fuji_rotate(rgb_buffer_image, rgb_buffer);

    // Lateral chromatic aberration correction: apply the LCA2 shift field in
    // post-demosaic dense RGB.  Runs BEFORE defringe so the chroma cleanup
    // step sees properly aligned R/G/B channels.  A skipped / failed estimate
    // leaves the image untouched (zero field).
    if (params.lateral_ca_correction) {
      if (fuji_rotated) {
        lca_estimated = estimate_lateral_ca(rgb_buffer, nullptr, 0.f, lca_field);
      }
      if (lca_estimated) {
        if (lca_field.info.status == "ok") {
          accelerator->ca_apply_lateral(rgb_buffer, rgb_buffer, lca_field);
          apply_lateral_ca_to_patches(lca_field);
          apply_lateral_ca_to_pre_sun_glow(lca_field);
        }
        last_lateral_ca_field = std::move(lca_field);
      }
      _stage("ca_apply_lateral");
    }

    // Hand the highlight soft mask to the caller (pixel-indexed on the
    // unrotated image, so it is not available after a Fuji rotation).
    if (params.return_highlight_mask && highlight_mask) {
      if (fuji_rotated) {
        std::cout << "ℹ️ Highlight mask is unavailable for rotated SuperCCD "
                     "output"
                  << std::endl;
      } else {
        last_highlight_mask.assign(highlight_mask_data.begin(),
                                   highlight_mask_data.end());
        last_highlight_mask_width = rgb_buffer.width;
        last_highlight_mask_height = rgb_buffer.height;
      }
    }
    AlignedFloatVec().swap(highlight_mask_data);  // この先は使わない
    highlight_mask = nullptr;

    // Axial CA cleanup (guided filter).  Runs AFTER lateral registration so
    // R/G/B are aligned, and BEFORE defringe so chroma suppression sees
    // halo-tightened channels.
    float chroma_reference_level = 0.f;
    if (params.axial_ca_correction || params.defringe) {
      chroma_reference_level = highlight_stage_saturation_level(threshold);
      last_chroma_reference_level = chroma_reference_level;
    }
    if (params.axial_ca_correction) {
      std::cout << "🔧 Applying axial CA cleanup (radius="
                << params.axial_ca_radius
                << " eps=" << params.axial_ca_epsilon
                << " strength=" << params.axial_ca_strength << ")"
                << std::endl;
      accelerator->ca_axial_cleanup(rgb_buffer, rgb_buffer,
                                    params.axial_ca_radius,
                                    params.axial_ca_epsilon,
                                    params.axial_ca_strength,
                                    chroma_reference_level);
      _stage("ca_axial_cleanup");
    }

    // Defringe in linear camera RGB before output color-space conversion and
    // gamma. This keeps detection stable for gamma=(1,1) and for different
    // output color spaces.
    if (params.defringe) {
      std::cout << "🔧 Applying linear defringe (radius=" << params.defringe_radius
                << " strength=" << params.defringe_strength
                << " green=" << (params.defringe_green ? "on" : "off")
                << " green_strength=" << params.defringe_green_strength
                << ")" << std::endl;
      accelerator->defringe(rgb_buffer, rgb_buffer,
                            params.defringe_radius,
                            params.defringe_edge_threshold,
                            params.defringe_chroma_threshold,
                            params.defringe_strength,
                            params.defringe_green,
                            params.defringe_green_strength,
                            chroma_reference_level, kDefringeEdgeReference);
      _stage("defringe");
    }

    if (params.output_color_space == ColorSpace::Raw) {
      std::cout << "✅ Output color Raw, skipping color space conversion"
                << std::endl;
    } else {
      // Camera -> output colour space, as LibRaw convert_to_rgb(); with no
      // usable camera matrix (raw_color) the camera RGB is left untouched.
      if (imgdata.idata.colors == 1 ||
          processor.get_internal_data_pointer()
              ->internal_output_params.raw_color) {
        camera_matrix.set_default();
      } else {
        camera_matrix = compute_output_transform(imgdata.color.rgb_cam,
                                                 params.output_color_space);
      }

      // Convert Color space
      if (!accelerator->convert_color_space(rgb_buffer, rgb_buffer,
                                            camera_matrix.transform)) {
        return false;
      }
    }
    _stage("convert_color_space");

    // bright and exp_shift scale the linear image before the output gamma
    // (no auto-brightness; exp_preserve_highlights is not implemented)
    const float gain = params.bright * params.exp_shift;
    if (gain != 1.0f) {
      float *data = &rgb_buffer.image[0][0];
      const size_t num_values =
          rgb_buffer.width * rgb_buffer.height * rgb_buffer.channels;
#ifdef _OPENMP
#pragma omp parallel for
#endif
      for (size_t i = 0; i < num_values; ++i) {
        data[i] *= gain;
      }
      _stage("bright_exp_shift");
    }

    // Rebuild の整数出力だけ、ガンマの前（線形）で [.., 1] に収める。
    // float 出力は白より明るい値をそのまま渡す
    if (params.output_tonemap && params.highlight_mode > 2 &&
        (params.output_bps == 8 || params.output_bps == 16)) {
      accelerator->output_tonemap(rgb_buffer);
      _stage("output_tonemap");
    }

    // Gamma correction with color space awareness
    if (!accelerator->gamma_correct(rgb_buffer, rgb_buffer, params.gamma_power,
                                    params.gamma_slope,
                                    params.output_color_space)) {
      return false;
    }
    _stage("gamma_correct");

    // Only integer outputs need display-range clipping.  Float32 output keeps
    // HDR/superwhite values for downstream tone mapping or analysis.
    if (params.output_bps == 8 || params.output_bps == 16) {
      const size_t num_pixels = rgb_buffer.width * rgb_buffer.height;
#ifdef _OPENMP
#pragma omp parallel for
#endif
      for (size_t i = 0; i < num_pixels; ++i) {
        rgb_buffer.image[i][0] = std::clamp(rgb_buffer.image[i][0], 0.0f, 1.0f);
        rgb_buffer.image[i][1] = std::clamp(rgb_buffer.image[i][1], 0.0f, 1.0f);
        rgb_buffer.image[i][2] = std::clamp(rgb_buffer.image[i][2], 0.0f, 1.0f);
      }
      _stage("integer_output_clamp");
    }

    if (const int flip = output_flip(params.user_flip)) {
      flip_image(rgb_buffer, flip);
      _stage("flip");
    }

    {
      double total_ms = std::chrono::duration<double, std::milli>(
          _clk::now() - _t_total0).count();
      std::cout << "[T] === PIPELINE TOTAL " << std::fixed
                << std::setprecision(1) << total_ms << " ms ==="
                << std::defaultfloat << std::setprecision(6) << std::endl;
    }
    std::cout << "✅ Unified RAW→RGB processing pipeline completed successfully"
              << std::endl;
    return true;
  }

  //===============================================================
  // LibRaw raw2image_ex equivalent implementation (excluding subtract_black)
  //===============================================================
  int convert_raw_to_image() {
    std::cout << "🔧 Converting raw data to image..." << std::endl;

    auto &imgdata = processor.imgdata;

    // Step 1: raw2image_start equivalent - initialization
    raw2image_start();

    // Step 2: Rebuild the processed image every time. The downstream pipeline
    // mutates imgdata.image in-place, so reusing it makes repeated postprocess()
    // calls subtract black level and green-balance more than once.
    if (imgdata.image) {
      std::cout << "ℹ️ Resetting existing image data before conversion"
                << std::endl;
      std::free(imgdata.image);
      imgdata.image = nullptr;
    }

    // Step 3: Check for raw data availability
    if (!imgdata.rawdata.raw_image && !imgdata.rawdata.color4_image &&
        !imgdata.rawdata.color3_image) {
      std::cerr << "❌ No raw data available for conversion" << std::endl;
      return LIBRAW_REQUEST_FOR_NONEXISTENT_IMAGE;
    }

    // Step 4: Calculate allocation dimensions
    int do_crop = 0;

    // === ステップ1: クロップ処理が必要かチェック ===
    // Treat crop as active only when LibRaw did not leave width/height at the
    // all-bits-one "unset" sentinel AND the dimensions are positive.  Some
    // callers initialise cropbox to all-zero to mean "no crop"; the old
    // bitwise-~ test interpreted that as an active 0x0 crop and threw an int
    // exception, which reached Python as "Caught an unknown exception" before
    // image allocation.
    const bool has_crop =
        ~imgdata.params.cropbox[2] && ~imgdata.params.cropbox[3] &&
        imgdata.params.cropbox[2] > 0 && imgdata.params.cropbox[3] > 0;
    if (has_crop) {

      // --- クロップ座標の初期化と検証 ---
      int crop[4]; // [left, top, width, height]
      for (int q = 0; q < 4; q++) {
        crop[q] = imgdata.params.cropbox[q];
        if (crop[q] < 0) {
          crop[q] = 0; // 負の値は0にクランプ
        }
      }

      // --- センサータイプ別のアライメント調整 ---

      if (imgdata.rawdata.ioparams.fuji_width &&
          imgdata.idata.filters >= 1000) {
        // === Fujiセンサー（X-Trans以外のBayer）の処理 ===

        // 開始位置を4ピクセル境界に合わせる
        crop[0] = (crop[0] / 4) * 4; // left
        crop[1] = (crop[1] / 4) * 4; // top

        // Fujiの特殊レイアウト処理
        if (!processor.get_internal_data_pointer()->unpacker_data.fuji_layout) {
          // 45度回転レイアウトの場合の幅・高さ補正
          crop[2] *= sqrt(2.0); // width を√2倍
          crop[3] /= sqrt(2.0); // height を√2で割る
        }

        // サイズを4ピクセル境界に合わせる（切り上げ）
        crop[2] = (crop[2] / 4 + 1) * 4; // width
        crop[3] = (crop[3] / 4 + 1) * 4; // height
      } else if (imgdata.idata.filters == 1) {
        // === モノクローム/特殊センサーの処理 ===
        // 16ピクセル境界にアライメント
        crop[0] = (crop[0] / 16) * 16; // left
        crop[1] = (crop[1] / 16) * 16; // top
      } else if (imgdata.idata.filters == FILTERS_XTRANS) {
        // === Fuji X-Transセンサーの処理 ===
        // 6x6パターンの境界に合わせる
        crop[0] = (crop[0] / 6) * 6; // left
        crop[1] = (crop[1] / 6) * 6; // top
      }
      // 通常のBayerセンサー（filters >= 1000）の場合は特別な調整なし

      do_crop = 1; // クロップ実行フラグをセット

      // --- クロップサイズの最終検証と調整 ---

      // 画像境界内に収める
      crop[2] =
          std::min(crop[2], (signed)imgdata.sizes.width - crop[0]); // width制限
      crop[3] = std::min(crop[3],
                         (signed)imgdata.sizes.height - crop[1]); // height制限

      // 無効なクロップサイズの検出
      if (crop[2] <= 0 || crop[3] <= 0) {
        std::cerr << "⚠️ Ignoring invalid cropbox after bounds check: left=" << crop[0]
                  << " top=" << crop[1] << " width=" << crop[2]
                  << " height=" << crop[3]
                  << " image=" << imgdata.sizes.width << "x"
                  << imgdata.sizes.height << std::endl;
        do_crop = 0;
      } else {

        // --- 画像サイズ情報の更新 ---

        // マージン調整（クロップ開始位置分だけマージンを増加）
        imgdata.sizes.left_margin += crop[0];
        imgdata.sizes.top_margin += crop[1];

        // 新しい画像サイズを設定
        imgdata.sizes.width = crop[2];
        imgdata.sizes.height = crop[3];

        // 縮小処理を考慮した最終画像サイズ
        imgdata.sizes.iheight =
            (imgdata.sizes.height + imgdata.rawdata.ioparams.shrink) >>
            imgdata.rawdata.ioparams.shrink; // >> IO.shrink は /2^shrink と同じ
        imgdata.sizes.iwidth =
            (imgdata.sizes.width + imgdata.rawdata.ioparams.shrink) >>
            imgdata.rawdata.ioparams.shrink;

        // --- Bayerフィルターパターンの再計算 ---
        // 通常のBayerセンサー（Fuji以外）でクロップした場合
        if (!imgdata.rawdata.ioparams.fuji_width && imgdata.idata.filters &&
            imgdata.idata.filters >= 1000) {

          int filt, c;

          // 新しいクロップ位置での4x4 Bayerパターンを再計算
          for (filt = c = 0; c < 16; c++) {
            // 4x4グリッドの各位置での色を計算
            int row = (c >> 1) + crop[1]; // 行位置 = (c/2) + top_offset
            int col = (c & 1) + crop[0];  // 列位置 = (c%2) + left_offset

            // FC関数で該当位置の色を取得し、2ビットずつ格納
            filt |= fcol_bayer_native(row, col, imgdata.idata.filters) << (c * 2);
          }

          // 新しいフィルターパターンを設定
          imgdata.idata.filters = filt;
        }
      }
    }

    // === ステップ2: メモリ割り当てサイズの計算 ===

    // デフォルトの割り当てサイズ
    int alloc_width = imgdata.sizes.iwidth;
    int alloc_height = imgdata.sizes.iheight;

    // Fujiセンサーでクロップが実行された場合の特殊計算
    if (imgdata.rawdata.ioparams.fuji_width && do_crop) {

      // --- Fuji特殊レイアウト用のメモリサイズ計算 ---

      // レイアウトタイプに基づく幅の調整
      int IO_fw =
          imgdata.sizes.width >> int(!processor.get_internal_data_pointer()
                                          ->unpacker_data.fuji_layout);
      // fuji_layout == 1 の場合: imgdata.sizes.width >> 0 = imgdata.sizes.width
      // (シフトなし) fuji_layout == 0 の場合: imgdata.sizes.width >> 1 =
      // imgdata.sizes.width / 2

      // Fuji特殊フォーマットでの必要メモリサイズ計算
      int t_alloc_width =
          (imgdata.sizes.height >>
           processor.get_internal_data_pointer()->unpacker_data.fuji_layout) +
          IO_fw;
      // fuji_layout == 1 の場合: imgdata.sizes.height >> 1 + IO_fw
      // fuji_layout == 0 の場合: imgdata.sizes.height >> 0 + IO_fw =
      // imgdata.sizes.height + IO_fw

      int t_alloc_height = t_alloc_width - 1;

      // 縮小処理を考慮した最終的な割り当てサイズ
      alloc_height = (t_alloc_height + imgdata.rawdata.ioparams.shrink) >>
                     imgdata.rawdata.ioparams.shrink;
      alloc_width = (t_alloc_width + imgdata.rawdata.ioparams.shrink) >>
                    imgdata.rawdata.ioparams.shrink;
    }

    // Step 5: Allocate image buffer
    size_t alloc_sz = alloc_width * alloc_height;
    imgdata.image =
        (unsigned short(*)[4])calloc(alloc_sz, sizeof(*imgdata.image));

    if (!imgdata.image) {
      std::cerr << "❌ Failed to allocate image buffer" << std::endl;
      return LIBRAW_UNSUFFICIENT_MEMORY;
    }

    std::cout << "✅ Allocated image buffer (" << alloc_sz << " pixels)"
              << std::endl;

    // Step 6: Copy data based on source type
    const bool has_mosaic_raw = imgdata.rawdata.raw_image && imgdata.idata.filters;
    if (has_mosaic_raw) {
      std::cout << "🔧 Copying from raw_image (Bayer/X-Trans)..." << std::endl;
      copy_bayer_image();
    } else if (imgdata.rawdata.color4_image) {
      std::cout << "🔧 Copying from color4_image..." << std::endl;
      copy_color4_image();
    } else if (imgdata.rawdata.color3_image) {
      std::cout << "🔧 Copying from color3_image..." << std::endl;
      copy_color3_image();
    } else if (imgdata.rawdata.raw_image) {
      std::cout << "🔧 Copying from raw_image (Bayer/X-Trans)..." << std::endl;
      copy_bayer_image();
    } else {
      std::cerr << "❌ Unsupported raw data format" << std::endl;
      return LIBRAW_UNSUPPORTED_THUMBNAIL;
    }

    std::cout << "✅ Raw to image conversion completed successfully"
              << std::endl;
    return 0;
  }

  // raw2image_start equivalent - setup and initialization
  void raw2image_start() {
    std::cout << "🔧 raw2image_start: Initializing conversion parameters..."
              << std::endl;

    auto &imgdata = processor.imgdata;

    // Restore metadata from raw data structures
    if (imgdata.rawdata.color.maximum > 0) {
      memcpy(&imgdata.color, &imgdata.rawdata.color, sizeof(imgdata.color));
    }

    // The mosaic is always kept at full size; half_size is applied after white
    // balance (see half_size_output / bin_bayer_half)
    auto &S = imgdata.sizes;
    S.iheight = S.height;
    S.iwidth = S.width;
    std::cout << "   - Image size: " << S.iwidth << "x" << S.iheight
              << std::endl;

    std::cout << "✅ raw2image_start completed" << std::endl;
  }

  // Copy from 4-channel processed data
  void copy_color4_image() {
    auto &sizes = processor.imgdata.sizes;
    size_t total_pixels = sizes.iwidth * sizes.iheight;

    for (size_t i = 0; i < total_pixels; i++) {
      for (int c = 0; c < 4; c++) {
        processor.imgdata.image[i][c] =
            processor.imgdata.rawdata.color4_image[i][c];
      }
    }

    std::cout << "✅ Copied " << total_pixels << " pixels from color4_image"
              << std::endl;
  }

  // Copy from 3-channel processed data
  void copy_color3_image() {
    auto &sizes = processor.imgdata.sizes;
    size_t total_pixels = sizes.iwidth * sizes.iheight;

    for (size_t i = 0; i < total_pixels; i++) {
      for (int c = 0; c < 3; c++) {
        processor.imgdata.image[i][c] =
            processor.imgdata.rawdata.color3_image[i][c];
      }
      processor.imgdata.image[i][3] = 0; // Alpha channel
    }

    std::cout << "✅ Copied " << total_pixels << " pixels from color3_image"
              << std::endl;
  }

  // Copy from raw Bayer/X-Trans data
  void copy_bayer_image() {
    auto &sizes = processor.imgdata.sizes;
    auto &idata = processor.imgdata.idata;

    std::cout << "🔧 Processing Bayer/X-Trans pattern..." << std::endl;
    std::cout << "   - Raw size: " << sizes.raw_width << "x" << sizes.raw_height
              << std::endl;
    std::cout << "   - Output size: " << sizes.iwidth << "x" << sizes.iheight
              << std::endl;
    std::cout << "   - Filters: 0x" << std::hex << idata.filters << std::dec
              << std::endl;

    // Initialize all image data to zero
    size_t total_pixels = sizes.iwidth * sizes.iheight;
    memset(processor.imgdata.image, 0,
           total_pixels * sizeof(*processor.imgdata.image));

    // Handle Foveon X3 sensors (special case)
    if (idata.is_foveon) {
      copy_foveon_image();
      return;
    }

    // Handle special formats (Phase One, Leaf, etc.)
    if (copy_special_formats()) {
      return;
    }

    if (idata.filters == FILTERS_XTRANS) {
      copy_xtrans_image();
      return;
    }

    copy_bayer_image_mosaic();

    std::cout << "✅ Copied Bayer data to image buffer" << std::endl;
  }

  // Handle Foveon X3 sensors
  void copy_foveon_image() {
    auto &sizes = processor.imgdata.sizes;
    size_t total_pixels = sizes.iwidth * sizes.iheight;

    std::cout << "🔧 Processing Foveon X3 sensor..." << std::endl;

    // Foveon has 3 color values per pixel position
    for (size_t i = 0; i < total_pixels; i++) {
      // In Foveon, each layer corresponds to a color
      processor.imgdata.image[i][0] =
          processor.imgdata.rawdata.raw_image[i * 3 + 0]; // Red
      processor.imgdata.image[i][1] =
          processor.imgdata.rawdata.raw_image[i * 3 + 1]; // Green
      processor.imgdata.image[i][2] =
          processor.imgdata.rawdata.raw_image[i * 3 + 2]; // Blue
      processor.imgdata.image[i][3] = 0;                  // Alpha
    }

    std::cout << "✅ Copied Foveon X3 data" << std::endl;
  }

  // Handle special camera formats
  bool copy_special_formats() {
    auto &idata = processor.imgdata.idata;

    // Kodak cameras
    if (strstr(idata.make, "KODAK") || strstr(idata.model, "KODAK")) {
      std::cout << "🔧 Processing Kodak format..." << std::endl;
      return copy_kodak_image();
    }

    // Hasselblad cameras
    /*
            if (strstr(idata.make, "Hasselblad") || strstr(idata.model,
       "Hasselblad")) { std::cout << "🔧 Processing Hasselblad format..." <<
       std::endl; return copy_hasselblad_image();
            }
    */
    return false; // No special format detected
  }

  // Kodak specific processing
  bool copy_kodak_image() {
    auto &sizes = processor.imgdata.sizes;
    size_t total_pixels = sizes.iwidth * sizes.iheight;

    for (size_t i = 0; i < total_pixels; i++) {
      int row = i / sizes.iwidth;
      int col = i % sizes.iwidth;

      int color_channel = get_kodak_color(row, col);
      unsigned short val = processor.imgdata.rawdata.raw_image[i];

      processor.imgdata.image[i][color_channel] = val;
    }

    std::cout << "✅ Processed Kodak format" << std::endl;
    return true;
  }

  // Hasselblad specific processing
  bool copy_hasselblad_image() {
    auto &sizes = processor.imgdata.sizes;
    size_t total_pixels = sizes.iwidth * sizes.iheight;

    for (size_t i = 0; i < total_pixels; i++) {
      int row = i / sizes.iwidth;
      int col = i % sizes.iwidth;

      int color_channel = get_hasselblad_color(row, col);
      unsigned short val = processor.imgdata.rawdata.raw_image[i];

      processor.imgdata.image[i][color_channel] = val;
    }

    std::cout << "✅ Processed Hasselblad format" << std::endl;
    return true;
  }

  bool copy_xtrans_image() {
    auto &sizes = processor.imgdata.sizes;

    // Standard X-Trans processing
    for (int row = 0;
         row < sizes.height && row < sizes.raw_height - sizes.top_margin;
         row++) {
      for (int col = 0;
           col < sizes.width && col < sizes.raw_width - sizes.left_margin;
           col++) {

        // Calculate source pixel position
        int src_row = row + sizes.top_margin;
        int src_col = col + sizes.left_margin;
        int src_idx = src_row * (sizes.raw_width) + src_col;

        // Destination pixel position
        int dst_idx = row * sizes.iwidth + col;

        // Skip if destination is out of bounds
        if (row >= sizes.iheight || col >= sizes.iwidth)
          continue;

        // Get raw pixel value
        unsigned short val = processor.imgdata.rawdata.raw_image[src_idx];

        // Determine color channel using filter pattern
        int color_channel =
            fcol_xtrans(row, col, processor.imgdata.idata.xtrans);

        // Store pixel value in appropriate channel
        processor.imgdata.image[dst_idx][color_channel] = val;
      }
    }
    return true;
  }

  bool copy_bayer_image_mosaic() {
    auto &sizes = processor.imgdata.sizes;
    auto &ioparams = processor.imgdata.rawdata.ioparams;
    const bool is_fuji_honeycomb =
        (ioparams.fuji_width > 0 && processor.imgdata.idata.filters >= 1000);
    const bool fuji_layout =
        processor.get_internal_data_pointer()->unpacker_data.fuji_layout != 0;

    // Fuji CCD honeycomb mapping path (aligned with upstream LibRaw raw2image).
    if (is_fuji_honeycomb) {
      const int copy_rows = std::max(0, sizes.raw_height - sizes.top_margin * 2);
      const int copy_cols =
          ioparams.fuji_width << static_cast<int>(!fuji_layout);

      for (int row = 0; row < copy_rows; row++) {
        for (int col = 0; col < copy_cols; col++) {
          int r, c;
          if (fuji_layout) {
            r = ioparams.fuji_width - 1 - col + (row >> 1);
            c = col + ((row + 1) >> 1);
          } else {
            r = ioparams.fuji_width - 1 + row - (col >> 1);
            c = row + ((col + 1) >> 1);
          }

          const int src_row = row + sizes.top_margin;
          const int src_col = col + sizes.left_margin;
          if (src_row < 0 || src_row >= sizes.raw_height || src_col < 0 ||
              src_col >= sizes.raw_width) {
            continue;
          }
          if (r < 0 || c < 0 || r >= sizes.height || c >= sizes.width) {
            continue;
          }

          if (r >= sizes.iheight || c >= sizes.iwidth) {
            continue;
          }

          const int src_idx = src_row * sizes.raw_pitch / 2 + src_col;
          const int dst_idx = r * sizes.iwidth + c;
          const uint16_t val = processor.imgdata.rawdata.raw_image[src_idx];
          const uint32_t color_channel =
              fcol_bayer_native(r, c, processor.imgdata.idata.filters);

          processor.imgdata.image[dst_idx][color_channel] = val;
          if (color_channel == 3) {
            processor.imgdata.image[dst_idx][1] = val;
          }
        }
      }
      return true;
    }

    // Standard Bayer processing.  Rows write disjoint pixels.
    const int rows = std::min<int>(sizes.height, sizes.raw_height - sizes.top_margin);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int row = 0; row < rows; row++) {
      for (int col = 0;
           col < sizes.width && col < sizes.raw_width - sizes.left_margin;
           col++) {

        // Calculate source pixel position
        int src_row = row + sizes.top_margin;
        int src_col = col + sizes.left_margin;
        int src_idx = src_row * sizes.raw_pitch / 2 + src_col;

        // Destination pixel position
        int dst_idx = row * sizes.iwidth + col;

        // Skip if destination is out of bounds
        if (row >= sizes.iheight || col >= sizes.iwidth)
          continue;

        // Get raw pixel value
        uint16_t val = processor.imgdata.rawdata.raw_image[src_idx];

        // Determine color channel using filter pattern
        uint32_t color_channel =
            fcol_bayer_native(row, col, processor.imgdata.idata.filters);
        /*
                        if (val > processor.imgdata.color.cblack[color_channel])
           { val -= processor.imgdata.color.cblack[color_channel]; } else { val
           = 0;
                        }
        */
        // Store pixel value in appropriate channel
        processor.imgdata.image[dst_idx][color_channel] = val;
        if (color_channel == 3) {
          // If G2 channel, copy to G1 for averaging
          processor.imgdata.image[dst_idx][1] = val;
        }
      }
    }
    return true;
  }

  // Kodak color channel determination
  int get_kodak_color(int row, int col) {
    // Kodak often uses unique color filter arrays
    // Some use GRBG, others use RGGB variants
    if ((row & 1) == 0) {
      return (col & 1) == 0 ? 1 : 0; // G or R
    } else {
      return (col & 1) == 0 ? 2 : 1; // B or G
    }
  }

  // Hasselblad color channel determination
  int get_hasselblad_color(int row, int col) {
    // Hasselblad typically uses standard Bayer RGGB
    if ((row & 1) == 0) {
      return (col & 1) == 0 ? 0 : 1; // R or G
    } else {
      return (col & 1) == 0 ? 1 : 2; // G or B
    }
  }

  explicit Impl(bool metadata_only) {
#ifdef __arm64__
    // Metal加速器初期化
    if (!metadata_only) {
      accelerator = std::make_unique<Accelerator>();
      accelerator->initialize();
    }
#else
    std::cout << "Metal acceleration not compiled in" << std::endl;
#endif
  }

  void clear_processed_buffers() {
    sensor_snapshot = py::none();
#ifdef __arm64__
    rgb_buffer = ImageBufferFloat{};
    rgb_buffer_image.clear();
    last_color_matrix.fill(0.0f);
    last_color_matrix_prophoto.fill(0.0f);
    clear_decode_extras();
#endif
  }

#ifdef __arm64__
  // Per-decode extras (highlight mask, lateral CA field); reset at the start
  // of every process() so a decode without them reports none.
  void clear_decode_extras() {
    last_highlight_mask.clear();
    last_highlight_mask.shrink_to_fit();
    last_highlight_mask_width = 0;
    last_highlight_mask_height = 0;
    last_lateral_ca_field = LateralCaField{};
    last_chroma_reference_level = 0.f;
    last_decode_threshold = 0.f;
    last_decode_sat_levels.fill(0.f);
    last_effective_white_balance.fill(1.f);
    last_applied_black_levels.fill(0);
    last_black_levels_available = false;
    last_spatial_black_levels = false;
    last_normalization_maximum = 0.f;
    last_hot_pixels = HotPixelReport{};
    last_hot_visible.clear();
    last_pre_sun_glow.reset();
  }
#endif

  int load_file(const std::string &filename) {
    start_timer();
    processor.recycle();
    input_buffer.clear();
    clear_processed_buffers();
    int result = processor.open_file(filename.c_str());
    timing_info.file_load_time = get_elapsed_time();

    return result;
  }

  int load_buffer(const std::vector<uint8_t> &buffer) {
    start_timer();
    processor.recycle();
    input_buffer = buffer;
    clear_processed_buffers();

    if (input_buffer.empty()) {
      timing_info.file_load_time = get_elapsed_time();
      return LIBRAW_FILE_UNSUPPORTED;
    }

    int result = processor.open_buffer(input_buffer.data(), input_buffer.size());
    if (result != LIBRAW_SUCCESS) {
      input_buffer.clear();
    }
    timing_info.file_load_time = get_elapsed_time();

    return result;
  }

  int unpack() {
    start_timer();
    int result = processor.unpack();
    timing_info.unpack_time = get_elapsed_time();

    return result;
  }

  int process() {
    start_timer();
#ifdef __arm64__
    clear_decode_extras();
#endif

    if (current_params.highlight_mode == 2) {
      throw std::runtime_error(
          "highlight_mode Blend (2) is not implemented; use Clip (0), "
          "Unclip (1) or a Rebuild mode (3 and above)");
    }

    // Ensure the default parameters reach LibRaw if none were set
    if (!params_applied) {
      set_processing_params(current_params);
    }

    if (accelerator && accelerator->is_available()) {
      std::cout << "🚀 Using unified accelerated pipeline (automatic GPU/CPU "
                   "selection)"
                << std::endl;

      // Step 1: Convert raw sensor data to processed image (LibRaw raw2image_ex
      // equivalent)
      std::cout << "🔧 Converting raw sensor data to processed image format..."
                << std::endl;
      int raw2image_result = convert_raw_to_image();
      if (raw2image_result != 0) {
        return false;
      }

      // Prepare RAW data buffer (now properly initialized)
      ImageBuffer raw_buffer;
      raw_buffer.width =
          processor.imgdata.sizes.iwidth; // Use iwidth (processed width)
      raw_buffer.height =
          processor.imgdata.sizes.iheight; // Use iheight (processed height)
      raw_buffer.channels = 4;
      raw_buffer.image = processor.imgdata.image; // Now guaranteed non-null

      // Prepare output RGB buffer (half the mosaic size for half_size)
      const int half = half_size_output(current_params) ? 1 : 0;
      rgb_buffer.width = (processor.imgdata.sizes.iwidth + half) >> half;
      rgb_buffer.height = (processor.imgdata.sizes.iheight + half) >> half;
      rgb_buffer.channels = 3;
      size_t float_elements =
          rgb_buffer.width * rgb_buffer.height * rgb_buffer.channels;
      rgb_buffer_image.resize(
          float_elements); // Resize vector to hold float data
      rgb_buffer.image = reinterpret_cast<float(*)[3]>(rgb_buffer_image.data());

      // Use unified processing pipeline
      if (process_raw_to_rgb(raw_buffer, rgb_buffer, current_params)) {
        timing_info.total_time = get_elapsed_time();
        return LIBRAW_SUCCESS;

      } else {
        std::cout << "❌ Unified pipeline failed, NO FALLBACK (testing mode)"
                  << std::endl;
        return LIBRAW_UNSPECIFIED_ERROR; // フォールバック無効
      }
    }

    // FALLBACK DISABLED FOR TESTING
    std::cout << "❌ LibRaw dcraw_process fallback DISABLED for testing"
              << std::endl;
    timing_info.total_time = get_elapsed_time();
    return LIBRAW_UNSPECIFIED_ERROR;

    // Fall back to standard LibRaw CPU processing (DISABLED)
    // int result = processor.dcraw_process();
    // return result;
  }

#ifdef __arm64__
  // Store processing results
  AlignedFloatVec rgb_buffer_image;
  ImageBufferFloat rgb_buffer;
#endif

  // 画素の持ち主を結果に移す（to_numpy の写しと、close までの保持を無くす）
  ProcessedImageData take_processed_image() {
    ProcessedImageData result = get_processed_image();
#ifdef __arm64__
    if (result.data && result.data == rgb_buffer_image.data()) {
      // move しても画素の場所は変わらない
      result.owner = std::make_shared<AlignedFloatVec>(std::move(rgb_buffer_image));
      rgb_buffer_image = AlignedFloatVec();
      rgb_buffer = ImageBufferFloat{};
    }
#endif
    return result;
  }

  ProcessedImageData get_processed_image() {
    ProcessedImageData result;

#ifdef __arm64__
    // Check if we have Metal-processed data
    if (rgb_buffer.is_valid()) {
      result.width = rgb_buffer.width;
      result.height = rgb_buffer.height;
      result.channels = rgb_buffer.channels;

      switch (current_params.output_bps) {
      case 8:
        result.bits_per_sample = 8;
        break;
      case 16:
        result.bits_per_sample = 16;
        break;
      default:
        result.bits_per_sample = 32;
        break;
      }
      result.data = reinterpret_cast<float *>(rgb_buffer.image);

      result.error_code = LIBRAW_SUCCESS;
      result.timing_info = timing_info; // 計測情報を含める

      // カラーマトリックス情報を設定
      result.color_matrix = last_color_matrix;
      result.color_matrix_prophoto = last_color_matrix_prophoto;
      result.highlight_mask = last_highlight_mask;
      result.highlight_mask_width = last_highlight_mask_width;
      result.highlight_mask_height = last_highlight_mask_height;
      result.lateral_ca_map_w = last_lateral_ca_field.map_w;
      result.lateral_ca_map_h = last_lateral_ca_field.map_h;
      result.lateral_ca_clamp_shift = last_lateral_ca_field.clamp_shift;
      result.lateral_ca_dx_r = last_lateral_ca_field.dx_r;
      result.lateral_ca_dy_r = last_lateral_ca_field.dy_r;
      result.lateral_ca_dx_b = last_lateral_ca_field.dx_b;
      result.lateral_ca_dy_b = last_lateral_ca_field.dy_b;
      result.lateral_ca_info = last_lateral_ca_field.info;
      result.chroma_reference_level = last_chroma_reference_level;
      result.effective_white_balance = last_effective_white_balance;
      result.applied_black_levels = last_applied_black_levels;
      result.black_levels_available = last_black_levels_available;
      result.hot_pixels = last_hot_pixels;
      result.pre_sun_glow = std::move(last_pre_sun_glow);
      result.spatial_black_levels = last_spatial_black_levels;
      result.normalization_maximum = last_normalization_maximum;
      result.decode_saturation_threshold = last_decode_threshold;
      result.decode_saturation_levels = last_decode_sat_levels;

      return result;
    }

    // 画素は take_processed_image で結果に移した後か、まだ現像していない
    result.error_code = LIBRAW_OUT_OF_ORDER_CALL;
    return result;
#else
    // Standard LibRaw processing
    int error_code;
    libraw_processed_image_t *processed_image =
        processor.dcraw_make_mem_image(&error_code);

    if (!processed_image) {
      result.error_code = error_code;
      return result;
    }

    result.width = processed_image->width;
    result.height = processed_image->height;
    result.channels = processed_image->colors;
    result.bits_per_sample = processed_image->bits;

    // データをコピー
    // size_t data_size = result.width * result.height * result.channels *
    // (result.bits_per_sample / 8); result.data.resize(data_size);
    // memcpy(result.data.data(), processed_image->data, data_size);

    result.error_code = LIBRAW_SUCCESS;
    result.timing_info = timing_info; // 計測情報を含める

    LibRaw::dcraw_clear_mem(processed_image);
    return result;
#endif
  }

#ifdef __arm64__
  void set_processing_params(const ProcessingParams &params) {
    current_params = params;
    // 4 and above (rawpy's stronger Rebuild levels) behave like 3.
    current_params.highlight_mode = std::min(current_params.highlight_mode, 3);
    params_applied = true;

    // Map all parameters to LibRaw

    // Basic processing parameters
    processor.imgdata.params.use_camera_wb = params.use_camera_wb ? 1 : 0;
    processor.imgdata.params.half_size = params.half_size ? 1 : 0;
    processor.imgdata.params.four_color_rgb = params.four_color_rgb ? 1 : 0;
    processor.imgdata.params.output_bps = params.output_bps;
    processor.imgdata.params.user_flip = params.user_flip;

    // Demosaicing parameters
    processor.imgdata.params.user_qual = params.demosaic_algorithm;
    processor.imgdata.params.dcb_iterations = params.dcb_iterations;
    processor.imgdata.params.dcb_enhance_fl = params.dcb_enhance ? 1 : 0;
    processor.imgdata.params.green_matching = params.green_matching ? 1 : 0;

    // Noise reduction parameters
    processor.imgdata.params.fbdd_noiserd = params.fbdd_noise_reduction;
    processor.imgdata.params.threshold = params.noise_thr;
    processor.imgdata.params.med_passes = params.median_filter_passes;

    // White balance parameters
    processor.imgdata.params.use_auto_wb = params.use_auto_wb ? 1 : 0;
    processor.imgdata.params.user_mul[0] = params.user_wb[0];
    processor.imgdata.params.user_mul[1] = params.user_wb[1];
    processor.imgdata.params.user_mul[2] = params.user_wb[2];
    processor.imgdata.params.user_mul[3] = params.user_wb[3];

    // Color space and output parameters
    processor.imgdata.params.output_color = params.output_color_space;

    // Brightness and exposure parameters
    processor.imgdata.params.bright = params.bright;
    processor.imgdata.params.no_auto_bright = params.no_auto_bright ? 1 : 0;
    processor.imgdata.params.auto_bright_thr = params.auto_bright_thr;
    processor.imgdata.params.adjust_maximum_thr = params.adjust_maximum_thr;

    // Highlight processing
    processor.imgdata.params.highlight = current_params.highlight_mode;

    // Exposure correction parameters
    processor.imgdata.params.exp_shift = params.exp_shift;
    processor.imgdata.params.exp_preser = params.exp_preserve_highlights;

    // Gamma correction parameters
    processor.imgdata.params.gamm[0] =
        (std::isfinite(params.gamma_power) && params.gamma_power > 0.f)
            ? 1.0f / params.gamma_power
            : 0.0f;
    processor.imgdata.params.gamm[1] =
        std::isfinite(params.gamma_slope) ? params.gamma_slope : 0.0f;
    processor.imgdata.params.no_auto_scale = params.no_auto_scale ? 1 : 0;

    // Color correction parameters
    processor.imgdata.params.aber[0] = params.chromatic_aberration_red;
    processor.imgdata.params.aber[1] = 1.0; // Green channel (no correction)
    processor.imgdata.params.aber[2] = params.chromatic_aberration_blue;
    processor.imgdata.params.aber[3] = 1.0; // Green channel (no correction)

    // User adjustments (every call sets them, so none persists to the next)
    processor.imgdata.params.user_black = params.user_black;
    processor.imgdata.params.user_sat = params.user_sat;

    // File-based corrections; the string lives in current_params
    processor.imgdata.params.bad_pixels =
        current_params.bad_pixels_path.empty()
            ? nullptr
            : const_cast<char *>(current_params.bad_pixels_path.c_str());
  }

  std::string get_device_info() const {
    if (accelerator) {
      return accelerator->get_device_info();
    }
    return "Metal not available";
  }

  std::vector<uint16_t> get_raw_image() {
    if (!processor.imgdata.rawdata.raw_image) {
      throw std::runtime_error("RAW data not available - call unpack() first");
    }

    size_t raw_width = processor.imgdata.sizes.raw_width;
    size_t raw_height = processor.imgdata.sizes.raw_height;
    size_t pixel_count = raw_width * raw_height;

    std::vector<uint16_t> raw_data(pixel_count);
    std::copy(processor.imgdata.rawdata.raw_image,
              processor.imgdata.rawdata.raw_image + pixel_count,
              raw_data.begin());

    return raw_data;
  }

  py::array_t<uint16_t> get_raw_image_as_numpy() {
    if (!processor.imgdata.rawdata.raw_image) {
      throw std::runtime_error("RAW data not available - call unpack() first");
    }

    size_t raw_width = processor.imgdata.sizes.raw_width;
    size_t raw_height = processor.imgdata.sizes.raw_height;
    size_t total_pixels = raw_width * raw_height;

    // Create numpy array with copied data (safer than direct memory reference)
    auto result = py::array_t<uint16_t>({raw_height, raw_width});
    auto buf = result.request();
    uint16_t *ptr = static_cast<uint16_t *>(buf.ptr);

    // Copy data from LibRaw buffer
    std::copy(processor.imgdata.rawdata.raw_image,
              processor.imgdata.rawdata.raw_image + total_pixels, ptr);

    return result;
  }
#endif
};

// LibRawWrapper実装
LibRawWrapper::LibRawWrapper() : LibRawWrapper(false) {}
LibRawWrapper::LibRawWrapper(bool metadata_only) : pimpl(std::make_unique<Impl>(metadata_only)) {}

LibRawWrapper::~LibRawWrapper() {}

int LibRawWrapper::load_file(const std::string &filename) {
  return pimpl->load_file(filename);
}

int LibRawWrapper::unpack() {
  pimpl->sensor_snapshot = py::none();
  const int result = pimpl->unpack();
  if (result == LIBRAW_SUCCESS) pimpl->sensor_snapshot = capture_sensor_metadata();
  return result;
}

int LibRawWrapper::process() { return pimpl->process(); }

ProcessedImageData LibRawWrapper::get_processed_image() {
  return pimpl->get_processed_image();
}

void LibRawWrapper::set_processing_params(const ProcessingParams &params) {
  pimpl->set_processing_params(params);
}

void LibRawWrapper::set_gpu_acceleration(bool enable) {
  pimpl->accelerator->set_use_gpu_acceleration(enable);
}

std::string LibRawWrapper::get_device_info() const {
  return pimpl->get_device_info();
}

// New methods for high-level API support
int LibRawWrapper::load_buffer(const std::vector<uint8_t> &buffer) {
  return pimpl->load_buffer(buffer);
}

std::vector<uint16_t> LibRawWrapper::get_raw_image() {
  return pimpl->get_raw_image();
}

py::array_t<uint16_t> LibRawWrapper::get_raw_image_as_numpy() {
  auto vec = pimpl->get_raw_image();
  return py::array_t<uint16_t>(vec.size(), vec.data());
}

ImageInfo LibRawWrapper::get_image_info() {
  ImageInfo info;
  // Extract info from LibRaw
  libraw_image_sizes_t &sizes = pimpl->processor.imgdata.sizes;
  libraw_iparams_t &iparams = pimpl->processor.imgdata.idata;

  info.width = sizes.width;
  info.height = sizes.height;
  info.raw_width = sizes.raw_width;
  info.raw_height = sizes.raw_height;
  info.colors = iparams.colors;
  info.camera_make = std::string(iparams.make);
  info.camera_model = std::string(iparams.model);
  info.is_xtrans = (iparams.filters == 9);

  if (iparams.cdesc[0] != '\0') {
    info.color_desc = std::string(iparams.cdesc);
  } else {
    // Default fallback if libraw doesn't present it
    info.color_desc = "RGBG";
  }

  // Copy white balance multipliers if available
  if (pimpl->processor.imgdata.color.cam_mul[0] > 0) {
    for (int i = 0; i < 4; i++) {
      info.cam_mul[i] = pimpl->processor.imgdata.color.cam_mul[i];
      info.pre_mul[i] = pimpl->processor.imgdata.color.pre_mul[i];
    }
  }

  return info;
}

py::dict LibRawWrapper::read_sensor_metadata_file(const std::string &filename) {
  LibRawWrapper raw(true);
  const int open_result = raw.load_file(filename);
  if (open_result != LIBRAW_SUCCESS) throw std::runtime_error("LibRaw open failed: " + std::to_string(open_result));
  const int unpack_result = raw.unpack();
  if (unpack_result != LIBRAW_SUCCESS) throw std::runtime_error("LibRaw unpack failed: " + std::to_string(unpack_result));
  return raw.get_sensor_metadata();
}

py::dict LibRawWrapper::read_sensor_observation_file(
    const std::string &filename, const std::array<int, 4> &region) {
  LibRawWrapper raw(true);
  const int opened = raw.load_file(filename);
  if (opened != LIBRAW_SUCCESS)
    throw std::runtime_error("LibRaw open failed: " + std::to_string(opened));
  const int unpacked = raw.unpack();
  if (unpacked != LIBRAW_SUCCESS)
    throw std::runtime_error("LibRaw unpack failed: " + std::to_string(unpacked));
  auto &data = raw.pimpl->processor.imgdata;
  const auto &s = data.sizes; const auto &rs = data.rawdata.sizes;
  const int top=region[0], left=region[1], height=region[2], width=region[3];
  if (top < 0 || left < 0 || height <= 0 || width <= 0 ||
      static_cast<long long>(top)+height > s.raw_height ||
      static_cast<long long>(left)+width > s.raw_width)
    throw std::invalid_argument("region must be positive and inside raw bounds");
  if (!data.rawdata.raw_image || data.rawdata.ioparams.fuji_width ||
      !(data.idata.filters==9 || data.idata.filters>=1000))
    throw std::runtime_error("unsupported RAW: requires rectangular single-channel uint16 CFA data");
  if (s.raw_width!=rs.raw_width || s.raw_height!=rs.raw_height ||
      s.raw_pitch!=rs.raw_pitch || s.raw_pitch%sizeof(uint16_t)!=0 ||
      s.raw_pitch<static_cast<unsigned>(s.raw_width)*sizeof(uint16_t))
    throw std::runtime_error("unsupported or inconsistent RAW geometry/row stride");
  py::array_t<uint16_t> pixels({height,width});
  auto *dst=pixels.mutable_data();
  const auto *base=reinterpret_cast<const unsigned char *>(data.rawdata.raw_image);
  for (int row=0;row<height;++row) {
    const auto *src=base+static_cast<size_t>(top+row)*s.raw_pitch+
                    static_cast<size_t>(left)*sizeof(uint16_t);
    std::memcpy(dst+static_cast<size_t>(row)*width,src,
                static_cast<size_t>(width)*sizeof(uint16_t));
  }
  py::dict result;
  result["raw_dn"]=pixels; result["metadata"]=raw.get_sensor_metadata();
  result["raw_origin"]=py::make_tuple(top,left);
  return result;
}

py::dict LibRawWrapper::get_sensor_metadata() {
  if (pimpl->sensor_snapshot.is_none()) throw std::runtime_error("RAW data must be unpacked first");
  return py::module_::import("copy").attr("deepcopy")(pimpl->sensor_snapshot).cast<py::dict>();
}

py::dict LibRawWrapper::capture_sensor_metadata() {
  auto &processor = pimpl->processor;
  auto &data = processor.imgdata;
  if (!data.rawdata.raw_alloc && !data.rawdata.raw_image &&
      !data.rawdata.color4_image && !data.rawdata.color3_image &&
      !data.rawdata.float_image && !data.rawdata.float3_image &&
      !data.rawdata.float4_image)
    throw std::runtime_error("RAW data must be unpacked first");
  const auto &s = data.sizes; const auto &c = data.color;
  const auto &id = data.idata; const auto &other = data.other;
  py::dict result, geometry, sensor, colour, capture, unavailable;
  geometry["raw_width"] = s.raw_width; geometry["raw_height"] = s.raw_height;
  geometry["active_width"] = s.width; geometry["active_height"] = s.height;
  geometry["top_margin"] = s.top_margin; geometry["left_margin"] = s.left_margin;
  geometry["flip"] = s.flip; geometry["pixel_aspect"] = s.pixel_aspect; geometry["raw_pitch_bytes"] = s.raw_pitch;
  py::list insets; for (int i=0;i<2;++i) { const auto &v=s.raw_inset_crops[i]; py::list crop; crop.append(v.cleft);crop.append(v.ctop);crop.append(v.cwidth);crop.append(v.cheight);insets.append(crop); } geometry["raw_inset_crops_left_top_width_height"]=insets;
  py::list masks; for (int i=0;i<8;++i) { py::list row; for(int j=0;j<4;++j) row.append(s.mask[i][j]); masks.append(row); }
  geometry["masked_areas_tlbr"] = masks;
  geometry["camera_make"] = std::string(id.make); geometry["camera_model"] = std::string(id.model); geometry["colour_count"] = id.colors;
  geometry["filters"] = id.filters; geometry["colour_description"] = std::string(id.cdesc, strnlen(id.cdesc,4));
  geometry["cfa_index_convention"] = "LibRaw COLOR 0..3; index 3 is not merged with index 1";
  const bool rectangular = !data.rawdata.ioparams.fuji_width;
  const int rows = id.filters == 9 ? 6 : (id.filters >= 1000 ? 8 : 0);
  const int cols = id.filters == 9 ? 6 : (id.filters >= 1000 ? 2 : 0);
  if (rectangular && rows) {
    py::list rawpattern, activepattern; const int offset=rows*cols*65536;
    for(int y=0;y<rows;++y) { py::list r,a; for(int x=0;x<cols;++x) {
      r.append(processor.COLOR(y+offset-s.top_margin,x+offset-s.left_margin));
      a.append(processor.COLOR(y,x));
    } rawpattern.append(r); activepattern.append(a); }
    geometry["raw_origin_pattern"] = rawpattern; geometry["active_origin_pattern"] = activepattern;
    geometry["pattern_period"] = py::make_tuple(rows,cols);
  } else { geometry["raw_origin_pattern"] = py::none(); geometry["active_origin_pattern"] = py::none(); geometry["pattern_period"] = py::none(); }
  sensor["black_base"] = c.black; sensor["black_cblack_full"] = py::cast(std::vector<unsigned>(c.cblack,c.cblack+LIBRAW_CBLACK_SIZE));
  sensor["black_repeat_rows"] = c.cblack[4]; sensor["black_repeat_cols"] = c.cblack[5];
  sensor["maximum"] = c.maximum; sensor["data_maximum"] = c.data_maximum;
  sensor["fmaximum"] = c.fmaximum; sensor["fnorm"] = c.fnorm; sensor["raw_bits_per_sample"] = c.raw_bps;
  sensor["black_stat"] = py::cast(std::vector<unsigned>(c.black_stat,c.black_stat+8));
  sensor["channel_linear_max"] = py::cast(std::vector<unsigned>(c.linear_max,c.linear_max+4));
  sensor["decoder_curve"] = py::cast(std::vector<unsigned short>(c.curve,c.curve+65536));
  bool curve_identity=true;for(int i=0;i<65536;++i)if(c.curve[i]!=i){curve_identity=false;break;}
  sensor["decoder_curve_identity"] = curve_identity;
  sensor["decoder_curve_semantics"] = "LibRaw interpreted curve; origin and application status unknown";
  sensor["dng_parsedfields"] = c.dng_levels.parsedfields;
  sensor["dng_black"] = c.dng_levels.dng_black;
  sensor["dng_cblack_full"] = py::cast(std::vector<unsigned>(c.dng_levels.dng_cblack,c.dng_levels.dng_cblack+LIBRAW_CBLACK_SIZE));
  sensor["dng_fblack"] = c.dng_levels.dng_fblack;
  sensor["dng_fcblack_full"] = py::cast(std::vector<float>(c.dng_levels.dng_fcblack,c.dng_levels.dng_fcblack+LIBRAW_CBLACK_SIZE));
  sensor["dng_whitelevel"] = py::cast(std::vector<unsigned>(c.dng_levels.dng_whitelevel,c.dng_levels.dng_whitelevel+4));
  sensor["dng_linear_response_limit"] = c.dng_levels.LinearResponseLimit;
  sensor["dng_default_crop"] = py::cast(std::vector<unsigned short>(c.dng_levels.default_crop,c.dng_levels.default_crop+4));
  sensor["dng_user_crop"] = py::cast(std::vector<float>(c.dng_levels.user_crop,c.dng_levels.user_crop+4));
  py::list opcode_lengths; for(int i=0;i<3;++i) opcode_lengths.append(c.dng_levels.rawopcodes[i].len); sensor["dng_opcode_lengths"] = opcode_lengths;
  colour["camera_wb_4"] = py::cast(std::vector<float>(c.cam_mul,c.cam_mul+4));
  colour["pre_mul_4"] = py::cast(std::vector<float>(c.pre_mul,c.pre_mul+4));
  colour["as_shot_wb_applied"] = c.as_shot_wb_applied;
  py::list cmatrix,ccm; for(int i=0;i<3;++i){py::list a,b;for(int j=0;j<4;++j){a.append(c.cmatrix[i][j]);b.append(c.ccm[i][j]);}cmatrix.append(a);ccm.append(b);} colour["cmatrix_3x4"]=cmatrix;colour["ccm_3x4"]=ccm;
  py::list dngcolour;for(int n=0;n<2;++n){const auto &v=c.dng_color[n];py::dict item;item["parsedfields"]=v.parsedfields;item["illuminant"]=v.illuminant;py::list calibration,matrix,forward;for(int i=0;i<4;++i){py::list row,xyz;for(int j=0;j<4;++j)row.append(v.calibration[i][j]);for(int j=0;j<3;++j)xyz.append(v.colormatrix[i][j]);calibration.append(row);matrix.append(xyz);}for(int i=0;i<3;++i){py::list row;for(int j=0;j<4;++j)row.append(v.forwardmatrix[i][j]);forward.append(row);}item["calibration_4x4"]=calibration;item["colormatrix_4x3"]=matrix;item["forwardmatrix_3x4"]=forward;dngcolour.append(item);}colour["dng_color_2"]=dngcolour;
  colour["dng_as_shot_neutral_4"] = py::cast(std::vector<float>(c.dng_levels.asshotneutral,c.dng_levels.asshotneutral+4));
  colour["dng_analog_balance_4"] = py::cast(std::vector<float>(c.dng_levels.analogbalance,c.dng_levels.analogbalance+4));
  py::list camxyz; for(int i=0;i<4;++i) {py::list row; for(int j=0;j<3;++j) row.append(c.cam_xyz[i][j]); camxyz.append(row);} colour["cam_xyz_4x3"] = camxyz;
  py::list rgbcam; for(int i=0;i<3;++i) {py::list row; for(int j=0;j<4;++j) row.append(c.rgb_cam[i][j]); rgbcam.append(row);} colour["rgb_cam_3x4"] = rgbcam;
  capture["timestamp"] = static_cast<long long>(other.timestamp);  // EXIF capture time as local time, 0 = unknown
  capture["body_serial"] = std::string(data.shootinginfo.BodySerial);
  capture["internal_body_serial"] = std::string(data.shootinginfo.InternalBodySerial);
  capture["iso_speed"] = other.iso_speed > 0 ? py::cast(other.iso_speed) : py::none();
  capture["exposure_seconds"] = other.shutter > 0 ? py::cast(other.shutter) : py::none();
  capture["aperture_f_number"] = other.aperture > 0 ? py::cast(other.aperture) : py::none();
  const auto &common=data.makernotes.common; py::dict reported;
  reported["camera"] = common.CameraTemperature; reported["sensor"] = common.SensorTemperature;
  reported["sensor_2"] = common.SensorTemperature2; reported["ambient"] = common.AmbientTemperature;
  reported["exif_ambient"] = common.exifAmbientTemperature;
  capture["temperature_reported_raw_unverified"] = reported;
  capture["temperature_status"] = "sentinel and presence unverified; not calibrated temperature";
  capture["real_iso_reported_raw_unverified"] = common.real_ISO;
  unavailable["spectral_sensitivity"] = "not exposed by LibRaw colour matrices";
  unavailable["electron_conversion_gain"] = "external calibration required"; unavailable["full_well_electrons"] = "external calibration required";
  unavailable["read_noise_electrons"] = "external calibration required"; unavailable["noise_profile"] = "not exposed by LibRaw public metadata";
  result["geometry"]=geometry; result["sensor"]=sensor; result["colour"]=colour; result["capture"]=capture; result["unavailable"]=unavailable;
  result["stage"]="unpack_snapshot"; result["dng_version"]=id.dng_version; result["provenance"]="LibRaw interpreted metadata after unpack; may include defaults or camera database values";
  return result;
}

std::string LibRawWrapper::get_camera_make() const {
  return std::string(pimpl->processor.imgdata.idata.make);
}

std::string LibRawWrapper::get_camera_model() const {
  return std::string(pimpl->processor.imgdata.idata.model);
}

ProcessedImageData LibRawWrapper::process_with_dict(
    const std::map<std::string, float> &float_params,
    const std::map<std::string, int> &int_params,
    const std::map<std::string, bool> &bool_params,
    const std::map<std::string, std::string> &string_params,
    const std::vector<std::array<int, 2>> &hot_pixels) {

  // Convert parameters to ProcessingParams
  ProcessingParams params;
  params.hot_pixels = hot_pixels;

  // Extract parameters from maps
  for (const auto &p : bool_params) {
    if (p.first == "use_camera_wb")
      params.use_camera_wb = p.second;
    else if (p.first == "half_size")
      params.half_size = p.second;
    else if (p.first == "four_color_rgb")
      params.four_color_rgb = p.second;
    else if (p.first == "use_auto_wb")
      params.use_auto_wb = p.second;
    else if (p.first == "no_auto_bright")
      params.no_auto_bright = p.second;
    else if (p.first == "dcb_enhance")
      params.dcb_enhance = p.second;
    else if (p.first == "green_matching")
      params.green_matching = p.second;
    else if (p.first == "no_auto_scale")
      params.no_auto_scale = p.second;
    else if (p.first == "use_gpu_acceleration")
      params.use_gpu_acceleration = p.second;
    else if (p.first == "preprocess")
      params.preprocess = p.second;
    else if (p.first == "output_tonemap")
      params.output_tonemap = p.second;
    else if (p.first == "sun_glow")
      params.sun_glow = p.second;
    else if (p.first == "defringe")
      params.defringe = p.second;
    else if (p.first == "defringe_green")
      params.defringe_green = p.second;
    else if (p.first == "lateral_ca_correction")
      params.lateral_ca_correction = p.second;
    else if (p.first == "axial_ca_correction")
      params.axial_ca_correction = p.second;
    else if (p.first == "return_highlight_mask")
      params.return_highlight_mask = p.second;
    else if (p.first == "lateral_ca_highlight_mask")
      params.lateral_ca_highlight_mask = p.second;
  }

  for (const auto &p : int_params) {

    if (p.first == "demosaic_algorithm")
      params.demosaic_algorithm = p.second;
    else if (p.first == "output_bps")
      params.output_bps = p.second;
    else if (p.first == "user_flip")
      params.user_flip = p.second;
    else if (p.first == "dcb_iterations")
      params.dcb_iterations = p.second;
    else if (p.first == "fbdd_noise_reduction")
      params.fbdd_noise_reduction = p.second;
    else if (p.first == "median_filter_passes")
      params.median_filter_passes = p.second;
    else if (p.first == "output_color_space")
      params.output_color_space = p.second;
    else if (p.first == "highlight_mode")
      params.highlight_mode = p.second;
    else if (p.first == "user_black")
      params.user_black = p.second;
    else if (p.first == "user_sat")
      params.user_sat = p.second;
    else if (p.first == "axial_ca_radius")
      params.axial_ca_radius = p.second;
  }

  for (const auto &p : float_params) {
    if (p.first == "noise_thr")
      params.noise_thr = p.second;
    else if (p.first == "bright")
      params.bright = p.second;
    else if (p.first == "auto_bright_thr")
      params.auto_bright_thr = p.second;
    else if (p.first == "adjust_maximum_thr")
      params.adjust_maximum_thr = p.second;
    else if (p.first == "exp_shift")
      params.exp_shift = p.second;
    else if (p.first == "exp_preserve_highlights")
      params.exp_preserve_highlights = p.second;
    else if (p.first == "user_wb_0")
      params.user_wb[0] = p.second;
    else if (p.first == "user_wb_1")
      params.user_wb[1] = p.second;
    else if (p.first == "user_wb_2")
      params.user_wb[2] = p.second;
    else if (p.first == "user_wb_3")
      params.user_wb[3] = p.second;
    else if (p.first == "gamma_power")
      params.gamma_power = p.second;
    else if (p.first == "gamma_slope")
      params.gamma_slope = p.second;
    else if (p.first == "chromatic_aberration_red")
      params.chromatic_aberration_red = p.second;
    else if (p.first == "chromatic_aberration_blue")
      params.chromatic_aberration_blue = p.second;
    else if (p.first == "defringe_radius")
      params.defringe_radius = p.second;
    else if (p.first == "defringe_strength")
      params.defringe_strength = p.second;
    else if (p.first == "defringe_green_strength")
      params.defringe_green_strength = p.second;
    else if (p.first == "axial_ca_epsilon")
      params.axial_ca_epsilon = p.second;
    else if (p.first == "axial_ca_strength")
      params.axial_ca_strength = p.second;
  }

  for (const auto &p : string_params) {
    if (p.first == "bad_pixels_path")
      params.bad_pixels_path = p.second;
  }

  // Apply parameters and process
  pimpl->set_processing_params(params);

  // CRITICAL: Unpack the RAW data before processing (only if not already
  // unpacked)
  if (!(pimpl->processor.imgdata.progress_flags & LIBRAW_PROGRESS_LOAD_RAW)) {
    int unpack_result = pimpl->unpack();
    if (unpack_result != LIBRAW_SUCCESS) {

      ProcessedImageData error_result;
      error_result.error_code = unpack_result;
      return error_result;
    }
  }

  // Process the image
  int process_result = pimpl->process();

  if (process_result != LIBRAW_SUCCESS) {
    ProcessedImageData error_result;
    error_result.error_code = process_result;
    return error_result;
  }

  return pimpl->take_processed_image();
}

void LibRawWrapper::close() {
  // Reset LibRaw processor
  pimpl->processor.recycle();
  pimpl->input_buffer.clear();
  pimpl->clear_processed_buffers();
}

#ifdef __arm64__

// ---------------------------------------------------------------
// Standalone numpy-based image processing methods
// ---------------------------------------------------------------

// Helper: compute default threshold = maximum / data_maximum
static float compute_default_threshold(LibRaw &processor) {
  float maximum = (float)processor.imgdata.color.maximum;
  float data_maximum = (float)processor.imgdata.color.data_maximum;
  if (data_maximum > 0.f && maximum > 0.f) {
    return maximum / data_maximum;
  }
  return 1.f; // fallback: no adjustment
}

float LibRawWrapper::get_threshold() const {
  return compute_default_threshold(pimpl->processor);
}

float LibRawWrapper::highlight_stage_saturation_level() const {
  const float threshold = pimpl->last_decode_threshold > 0.f
                              ? pimpl->last_decode_threshold
                              : compute_default_threshold(pimpl->processor);
  return pimpl->highlight_stage_saturation_level(threshold);
}

py::dict LibRawWrapper::get_output_geometry_dict(bool half_size) const {
  const auto &imgdata = pimpl->processor.imgdata;
  const auto &sizes = imgdata.sizes;

  int width = static_cast<int>(sizes.width);
  int height = static_cast<int>(sizes.height);

  const bool has_mosaic_raw =
      imgdata.rawdata.raw_image && imgdata.idata.filters;
  const bool can_shrink = half_size && has_mosaic_raw;
  const int shrink = can_shrink ? 1 : 0;
  if (can_shrink) {
    width = (width + 1) >> 1;
    height = (height + 1) >> 1;
  }

  const bool is_fuji_honeycomb =
      imgdata.rawdata.ioparams.fuji_width > 0 && imgdata.idata.filters >= 1000;
  const bool use_fuji_rotate = imgdata.params.use_fuji_rotate != 0;
  int rotated_width = width;
  int rotated_height = height;

  if (is_fuji_honeycomb && use_fuji_rotate) {
    const int fuji_width =
        (imgdata.rawdata.ioparams.fuji_width - 1 + shrink) >> shrink;
    if (fuji_width > 0) {
      const double step = std::sqrt(0.5);
      const int wide = static_cast<int>(fuji_width / step);
      const int high = static_cast<int>((height - fuji_width) / step);
      if (wide > 1 && high > 1) {
        rotated_width = wide;
        rotated_height = high;
      }
    }
  }

  // Output orientation: transposing flips swap width and height
  if (pimpl->output_flip(pimpl->current_params.user_flip) & 4) {
    std::swap(rotated_width, rotated_height);
  }

  py::dict result;
  result["width"] = rotated_width;
  result["height"] = rotated_height;
  result["is_fuji_honeycomb"] = is_fuji_honeycomb;
  result["use_fuji_rotate"] = use_fuji_rotate;
  result["is_fuji_rotated_output"] = is_fuji_honeycomb && use_fuji_rotate;
  return result;
}

py::array_t<float>
LibRawWrapper::recover_highlights_numpy(py::array_t<float> image,
                                        float threshold) {
  py::buffer_info buf = image.request();
  if (buf.ndim != 3 || buf.shape[2] != 3) {
    throw std::invalid_argument(
        "recover_highlights_numpy: image must be shape (H, W, 3) float32");
  }
  // A scalar threshold applies to all channels.  The default is the
  // per-channel levels of the last decode when there was one.
  float sat[3] = {threshold, threshold, threshold};
  if (threshold < 0.f) {
    const auto &lv = pimpl->last_decode_sat_levels;
    if (lv[0] > 0.f && lv[1] > 0.f && lv[2] > 0.f) {
      sat[0] = lv[0]; sat[1] = lv[1]; sat[2] = lv[2];
    } else {
      sat[0] = sat[1] = sat[2] = compute_default_threshold(pimpl->processor);
    }
  }

  const size_t height = buf.shape[0];
  const size_t width = buf.shape[1];
  const size_t channels = 3;
  const size_t num_pixels = height * width;

  // Allocate output array
  py::array_t<float> output({height, width, channels});
  py::buffer_info out_buf = output.request();

  // Copy input to output
  std::memcpy(out_buf.ptr, buf.ptr, num_pixels * channels * sizeof(float));

  // Wrap output buffer as ImageBufferFloat (in-place on the copy)
  ImageBufferFloat rgb_buffer;
  rgb_buffer.image = reinterpret_cast<float(*)[3]>(out_buf.ptr);
  rgb_buffer.width = width;
  rgb_buffer.height = height;
  rgb_buffer.channels = channels;

  pimpl->recover_highlights(rgb_buffer, sat);

  return output;
}

py::array_t<float>
LibRawWrapper::detail_preserving_tonemap_numpy(py::array_t<float> image) {
  py::buffer_info buf = image.request();
  if (buf.ndim != 3 || buf.shape[2] != 3) {
    throw std::invalid_argument(
        "detail_preserving_tonemap_numpy: image must be shape (H, W, 3) float32");
  }

  const size_t height = buf.shape[0];
  const size_t width = buf.shape[1];
  const size_t channels = 3;
  const size_t num_pixels = height * width;

  py::array_t<float> output({height, width, channels});
  py::buffer_info out_buf = output.request();
  std::memcpy(out_buf.ptr, buf.ptr, num_pixels * channels * sizeof(float));

  ImageBufferFloat rgb_buffer;
  rgb_buffer.image = reinterpret_cast<float(*)[3]>(out_buf.ptr);
  rgb_buffer.width = width;
  rgb_buffer.height = height;
  rgb_buffer.channels = channels;

  if (!pimpl->accelerator) {
    throw std::runtime_error(
        "detail_preserving_tonemap_numpy: accelerator not initialized");
  }
  if (!pimpl->accelerator->apply_detail_preserving_tonemap_gpu(rgb_buffer,
                                                               rgb_buffer)) {
    pimpl->apply_detail_preserving_tonemap(rgb_buffer);
  }

  return output;
}

py::array_t<float>
LibRawWrapper::defringe_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> image,
                              float radius,
                              float strength,
                              bool defringe_green,
                              float edge_threshold,
                              float chroma_threshold,
                              float green_strength,
                              float reference_level,
                              float edge_reference,
                              py::object color_matrix) {
  py::buffer_info buf = image.request();
  if (buf.ndim != 3 || buf.shape[2] != 3) {
    throw std::invalid_argument(
        "defringe_numpy: image must be shape (H, W, 3) float32");
  }

  const size_t height   = buf.shape[0];
  const size_t width    = buf.shape[1];
  const size_t channels = 3;
  const size_t N        = height * width;

  // Optional camera -> output matrix (3x3, or 3x4 whose last column is added)
  float m[3][4] = {};
  size_t cols = 0;
  if (!color_matrix.is_none()) {
    auto a = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(color_matrix);
    if (!a || a.ndim() != 2 || a.shape(0) != 3 || (a.shape(1) != 3 && a.shape(1) != 4)) {
      throw std::invalid_argument("defringe_numpy: color_matrix must be 3x3 or 3x4");
    }
    cols = a.shape(1);
    for (size_t c = 0; c < 3; c++)
      for (size_t k = 0; k < cols; k++) m[c][k] = a.at(c, k);
  }

  // Allocate output and copy input
  py::array_t<float> output({height, width, channels});
  py::buffer_info out_buf = output.request();
  std::memcpy(out_buf.ptr, buf.ptr, N * channels * sizeof(float));

  // Wrap input and output as ImageBufferFloat
  ImageBufferFloat rgb_in, rgb_out;
  rgb_in.image    = reinterpret_cast<float(*)[3]>(buf.ptr);
  rgb_in.width    = width;
  rgb_in.height   = height;
  rgb_in.channels = channels;

  rgb_out.image    = reinterpret_cast<float(*)[3]>(out_buf.ptr);
  rgb_out.width    = width;
  rgb_out.height   = height;
  rgb_out.channels = channels;

  if (!pimpl->accelerator) {
    throw std::runtime_error("defringe_numpy: accelerator not initialized");
  }
  pimpl->accelerator->defringe(rgb_in, rgb_out,
                                radius, edge_threshold, chroma_threshold,
                                strength, defringe_green, green_strength,
                                reference_level, edge_reference);
  if (cols) {
    // `out @ M[:, :3].T + M[:, 3]` as an FMA chain, then the offset column.
    // Matches NumPy's float32 matmul within 1 ulp.
    float (*px)[3] = rgb_out.image;
#ifdef _OPENMP
    #pragma omp parallel for
#endif
    for (size_t i = 0; i < N; i++) {
      const float r = px[i][0], g = px[i][1], b = px[i][2];
      for (size_t c = 0; c < 3; c++) {
        const float v = std::fma(b, m[c][2], std::fma(g, m[c][1], r * m[c][0]));
        px[i][c] = cols == 4 ? v + m[c][3] : v;
      }
    }
  }
  return output;
}

py::array_t<float>
LibRawWrapper::ca_axial_cleanup_numpy(
    py::array_t<float, py::array::c_style | py::array::forcecast> image,
    int radius, float epsilon, float strength, float reference_level) {
  py::buffer_info buf = image.request();
  if (buf.ndim != 3 || buf.shape[2] != 3) {
    throw std::invalid_argument(
        "ca_axial_cleanup_numpy: image must be shape (H, W, 3) float32");
  }

  const size_t height   = buf.shape[0];
  const size_t width    = buf.shape[1];
  const size_t channels = 3;
  const size_t N        = height * width;

  // Allocate output and copy input.  The decode runs this stage in place
  // (input buffer == output buffer), so do the same here.
  py::array_t<float> output({height, width, channels});
  py::buffer_info out_buf = output.request();
  std::memcpy(out_buf.ptr, buf.ptr, N * channels * sizeof(float));

  ImageBufferFloat rgb_buffer;
  rgb_buffer.image    = reinterpret_cast<float(*)[3]>(out_buf.ptr);
  rgb_buffer.width    = width;
  rgb_buffer.height   = height;
  rgb_buffer.channels = channels;

  if (!pimpl->accelerator) {
    throw std::runtime_error(
        "ca_axial_cleanup_numpy: accelerator not initialized");
  }
  pimpl->accelerator->ca_axial_cleanup(rgb_buffer, rgb_buffer,
                                       radius, epsilon, strength,
                                       reference_level);
  return output;
}

py::array_t<float> LibRawWrapper::output_tonemap_numpy(
    py::array_t<float, py::array::c_style | py::array::forcecast> image) {
  py::buffer_info buf = image.request();
  if (buf.ndim != 3 || buf.shape[2] != 3 || buf.shape[0] < 1 || buf.shape[1] < 1) {
    throw std::invalid_argument(
        "output_tonemap_numpy: image must be shape (H, W, 3) float32");
  }
  if (!pimpl->accelerator) {
    throw std::runtime_error("output_tonemap_numpy: accelerator not initialized");
  }
  const size_t height = buf.shape[0];
  const size_t width = buf.shape[1];
  const size_t n = height * width * 3;
  // Page-aligned like the decode buffer, which the Metal path wraps without a copy
  AlignedFloatVec work(static_cast<const float *>(buf.ptr),
                       static_cast<const float *>(buf.ptr) + n);
  ImageBufferFloat rgb_buffer;
  rgb_buffer.image = reinterpret_cast<float(*)[3]>(work.data());
  rgb_buffer.width = width;
  rgb_buffer.height = height;
  rgb_buffer.channels = 3;
  pimpl->accelerator->output_tonemap(rgb_buffer);

  py::array_t<float> output({height, width, size_t(3)});
  std::memcpy(output.request().ptr, work.data(), n * sizeof(float));
  return output;
}

py::array_t<float> LibRawWrapper::amaze_demosaic_numpy(
    py::array_t<float, py::array::c_style | py::array::forcecast> image,
    uint32_t filters, const std::array<float, 4> &cam_mul, float maximum_value) {
  py::buffer_info buf = image.request();
  if (buf.ndim != 3 || buf.shape[2] != 3 || buf.shape[0] < 2 || buf.shape[1] < 2) {
    throw std::invalid_argument(
        "amaze_demosaic_numpy: image must be shape (H, W, 3) float32");
  }
  if (!pimpl->accelerator) {
    throw std::runtime_error("amaze_demosaic_numpy: accelerator not initialized");
  }
  const size_t height = buf.shape[0];
  const size_t width = buf.shape[1];
  const size_t n = height * width * 3;

  // page-aligned copies, like the decode's buffers
  const float *p = static_cast<const float *>(buf.ptr);
  AlignedFloatVec in(p, p + n), out(n, 0.f);
  ImageBufferFloat src = {reinterpret_cast<float(*)[3]>(in.data()), width, height, 3};
  ImageBufferFloat dst = {reinterpret_cast<float(*)[3]>(out.data()), width, height, 3};
  float mul[4] = {cam_mul[0], cam_mul[1], cam_mul[2], cam_mul[3]};
  if (!pimpl->accelerator->demosaic_bayer_amaze(src, dst, filters, mul, maximum_value)) {
    throw std::runtime_error("amaze_demosaic_numpy: demosaic failed");
  }
  py::array_t<float> output({height, width, size_t(3)});
  std::memcpy(output.request().ptr, out.data(), n * sizeof(float));
  return output;
}

py::tuple LibRawWrapper::demosaic2_tiles_numpy(
    py::array_t<float, py::array::c_style | py::array::forcecast> first,
    py::array_t<float, py::array::c_style | py::array::forcecast> second,
    uint32_t filters, const std::array<std::array<int, 6>, 6> &xtrans,
    const std::array<float, 4> &cam_mul, float maximum_value) {
  py::buffer_info a = first.request(), b = second.request();
  if (a.ndim != 3 || a.shape[2] != 3 || b.shape != a.shape) {
    throw std::invalid_argument(
        "demosaic2_tiles_numpy: both images must be the same (H, W, 3) float32");
  }
  if (!pimpl->accelerator) {
    throw std::runtime_error("demosaic2_tiles_numpy: accelerator not initialized");
  }
  const size_t H = a.shape[0], W = a.shape[1], n = H * W * 3;
  const float *pa = static_cast<const float *>(a.ptr), *pb = static_cast<const float *>(b.ptr);
  AlignedFloatVec in1(pa, pa + n), in2(pb, pb + n), out1(n, 0.f), tiled(n, 0.f), full(n, 0.f);
  std::vector<uint8_t> changed(H * W);
  for (size_t p = 0; p < H * W; ++p)
    changed[p] = std::memcmp(pa + p * 3, pb + p * 3, 3 * sizeof(float)) != 0;
  char cfa[6][6];
  for (int y = 0; y < 6; ++y)
    for (int x = 0; x < 6; ++x) cfa[y][x] = char(xtrans[y][x]);
  const float transform[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
  float mul[4] = {cam_mul[0], cam_mul[1], cam_mul[2], cam_mul[3]};
  auto buffer = [&](AlignedFloatVec &v) {
    return ImageBufferFloat{reinterpret_cast<float(*)[3]>(v.data()), W, H, 3};
  };
  auto run = [&](const ImageBufferFloat &src, ImageBufferFloat &dst) {
    return pimpl->accelerator->demosaic_compute(
        src, dst, static_cast<int>(DemosaicAlgorithm::AMaZE), filters, cfa, transform, mul, maximum_value);
  };
  auto tiles = [&](const ImageBufferFloat &src, ImageBufferFloat &dst,
                   const uint8_t *only, int ny, int nx) {
    return pimpl->accelerator->demosaic_tiles(src, dst, filters, cfa, transform, mul,
                                              maximum_value, only, ny, nx);
  };
  ImageBufferFloat src1 = buffer(in1), dst1 = buffer(out1), src2 = buffer(in2), dst2 = buffer(full);
  if (!run(src1, dst1) || !run(src2, dst2) ||
      !pimpl->demosaic_changed_region(in2.data(), changed.data(), out1.data(), tiled.data(),
                                      int(H), int(W), filters == FILTERS_XTRANS, run, tiles)) {
    throw std::runtime_error("demosaic2_tiles_numpy: demosaic failed");
  }
  auto output = [&](const AlignedFloatVec &v) {
    py::array_t<float> o({H, W, size_t(3)});
    std::memcpy(o.request().ptr, v.data(), n * sizeof(float));
    return o;
  };
  return py::make_tuple(output(tiled), output(full), output(out1));
}

#endif // __arm64__

// rawpy完全互換性のための処理パラメータ変換関数
ProcessingParams create_params_from_rawpy_args(
    // Basic parameters
    bool use_camera_wb, bool half_size, bool four_color_rgb, int output_bps,
    int user_flip,

    // Demosaicing parameters
    int demosaic_algorithm, int dcb_iterations, bool dcb_enhance,

    // Noise reduction parameters
    int fbdd_noise_reduction, float noise_thr, int median_filter_passes,

    // White balance parameters
    bool use_auto_wb, const std::array<float, 4> &user_wb,

    // Color and output parameters
    int output_color,

    // Brightness and exposure parameters
    float bright, bool no_auto_bright, float auto_bright_thr,
    float adjust_maximum_thr,

    // Highlight processing
    int highlight_mode,

    // Exposure correction parameters
    float exp_shift, float exp_preserve_highlights,

    // Gamma and scaling
    const std::pair<float, float> &gamma, bool no_auto_scale,

    // Color correction parameters
    float chromatic_aberration_red, float chromatic_aberration_blue,

    // User adjustments
    int user_black, int user_sat,

    // File-based corrections
    const std::string &bad_pixels_path,

    // LibRaw Enhanced extensions
    bool use_gpu_acceleration, bool preprocess, bool green_matching) {
  ProcessingParams params;

  // Map all parameters to ProcessingParams structure

  // Basic processing parameters
  params.use_camera_wb = use_camera_wb;
  params.half_size = half_size;
  params.four_color_rgb = four_color_rgb;
  params.output_bps = output_bps;
  params.user_flip = user_flip;

  // Demosaicing parameters
  params.demosaic_algorithm = demosaic_algorithm;
  params.dcb_iterations = dcb_iterations;
  params.dcb_enhance = dcb_enhance;
  params.green_matching = green_matching;

  // Noise reduction parameters
  params.fbdd_noise_reduction = fbdd_noise_reduction;
  params.noise_thr = noise_thr;
  params.median_filter_passes = median_filter_passes;

  // White balance parameters
  params.use_auto_wb = use_auto_wb;
  params.user_wb[0] = user_wb[0];
  params.user_wb[1] = user_wb[1];
  params.user_wb[2] = user_wb[2];
  params.user_wb[3] = user_wb[3];

  // Color space and output parameters
  params.output_color_space = output_color;

  // Brightness and exposure parameters
  params.bright = bright;
  params.no_auto_bright = no_auto_bright;
  params.auto_bright_thr = auto_bright_thr;
  params.adjust_maximum_thr = adjust_maximum_thr;

  // Highlight processing
  params.highlight_mode = highlight_mode;

  // Exposure correction parameters
  params.exp_shift = exp_shift;
  params.exp_preserve_highlights = exp_preserve_highlights;

  // Gamma correction parameters
  params.gamma_power = gamma.first;
  params.gamma_slope = gamma.second;
  params.no_auto_scale = no_auto_scale;

  // Color correction parameters
  params.chromatic_aberration_red = chromatic_aberration_red;
  params.chromatic_aberration_blue = chromatic_aberration_blue;

  // User adjustments
  params.user_black = user_black;
  params.user_sat = user_sat;

  // File-based corrections
  params.bad_pixels_path = bad_pixels_path;

  // Metal-specific settings
  params.use_gpu_acceleration = use_gpu_acceleration;
  params.preprocess = preprocess;

  return params;
}

// Platform detection functions implementation

bool is_apple_silicon() {
#ifdef __arm64__
  return true;
#else
  return false;
#endif
}

bool is_available() {
  // Backward compatibility helper used by Python package initialization.
#ifdef __arm64__
  return true;
#else
  return false;
#endif
}

std::vector<std::string> get_device_list() {
  std::vector<std::string> device_list;

#ifdef __arm64__
#ifdef __OBJC__
  @autoreleasepool {
    NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
    for (id<MTLDevice> device in devices) {
      std::string device_name = std::string([device.name UTF8String]);
      device_list.push_back(device_name);
    }
  }
#endif
#endif

  return device_list;
}

} // namespace libraw_enhanced
