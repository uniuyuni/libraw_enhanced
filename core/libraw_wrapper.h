#pragma once

#include <array>
#include <map>
#include <memory>
#include <pybind11/numpy.h>
#include <string>
#include <vector>

#include "lateral_ca_info.h"
#include "sun_glow.h"

namespace py = pybind11;

namespace libraw_enhanced {

#ifdef __arm64__
// Forward declarations for common types (defined in accelerator.h)
struct ProcessingParams;
#endif

// 処理時間計測構造体
struct ProcessingTimes {
  double total_time = 0.0;
  double file_load_time = 0.0;
  double unpack_time = 0.0;
  double demosaic_time = 0.0;
  double color_correction_time = 0.0;
  double gamma_correction_time = 0.0;
  double memory_copy_time = 0.0;
  double postprocess_time = 0.0;
  std::string demosaic_algorithm_name;

  ProcessingTimes() = default;
};

// 処理済み画像データ構造体
// What the hot_pixels argument did in the last decode (empty request: all zero).
struct HotPixelReport {
  int requested = 0;
  int in_frame = 0;
  int skipped_adjacent = 0;  // stood out, but a neighbour was lifted too
  // (row, col, old value, new value): full raw frame, raw values with black
  std::vector<std::array<int, 4>> repaired;
  // The same frame without the repair, around each repaired pixel: camera RGB
  // after demosaic and lateral CA (V10L is not applied), so a caller can take
  // statistics of the unrepaired image without decoding twice.  Patch i is
  // kHotPatch x kHotPatch x 3 floats whose top-left output pixel is
  // patch_origins[i] (row, col); patch_pixels[i] is the repaired pixel.  Both
  // are coordinates of the visible frame before user_flip rotation (unlike
  // `repaired`, without margins).  Empty for half_size and preprocess.
  // Exposed to Python as unrepaired_patches, not as part of signal_metadata.
  std::vector<std::array<int, 2>> patch_origins, patch_pixels;
  std::vector<float> patches;
};

constexpr int kHotPatch = 49;

struct ProcessedImageData {
  size_t width = 0;
  size_t height = 0;
  size_t channels = 0;
  size_t bits_per_sample = 0;
  int error_code = 0;
  float *data = nullptr;
  std::shared_ptr<void> owner; // data の持ち主（空なら data は借り物）
  // std::vector<uint8_t> data;
  ProcessingTimes timing_info;        // 追加: 処理時間情報
  std::array<float, 12> color_matrix; // 追加: カメラカラーマトリックス (3x4)

  // Camera -> ProPhoto 3x4 matrix (row-major, 4th column = additive offset)
  std::array<float, 12> color_matrix_prophoto;
  // Highlight soft mask (H*W), empty when not requested/available
  std::vector<float> highlight_mask;
  size_t highlight_mask_width = 0;
  size_t highlight_mask_height = 0;
  // Lateral CA shift field (empty when lateral CA was not run)
  size_t lateral_ca_map_w = 0;
  size_t lateral_ca_map_h = 0;
  float lateral_ca_clamp_shift = 0.f;
  std::vector<float> lateral_ca_dx_r, lateral_ca_dy_r, lateral_ca_dx_b,
      lateral_ca_dy_b;
  // Status and diagnostics of the lateral CA estimate (status empty = not run)
  LateralCaInfo lateral_ca_info;
  // Fixed reference level the in-decode axial CA cleanup / defringe used
  // (0 = neither ran).
  float chroma_reference_level = 0.f;
  // Exact signal metadata, independent of diagnostic stream formatting.
  std::array<float, 4> effective_white_balance{{1.f, 1.f, 1.f, 1.f}};
  std::array<unsigned, 4> applied_black_levels{{0, 0, 0, 0}};
  bool black_levels_available = false;
  bool spatial_black_levels = false;
  float normalization_maximum = 0.f;
  float decode_saturation_threshold = 0.f;
  // Per-channel (R, G, B) levels the old highlight recovery tests against.
  std::array<float, 3> decode_saturation_levels{{0.f, 0.f, 0.f}};
  HotPixelReport hot_pixels;
  // The pixels sun_glow replaced (camera RGB after lateral CA); null when it did
  // nothing, and for half_size.
  std::shared_ptr<sun_glow::Before> pre_sun_glow;

  ProcessedImageData() {
    color_matrix.fill(0.0f);
    color_matrix_prophoto.fill(0.0f);
  }

  // データサイズの計算
  size_t get_data_size() const {
    return width * height * channels * (bits_per_sample / 8);
  }

  // データの有効性チェック
  bool is_valid() const {
    return width > 0 && height > 0 && channels > 0 && bits_per_sample > 0 &&
           error_code == 0 && data != nullptr;
  }
};

// 画像メタデータ構造体
struct ImageInfo {
  size_t width = 0;
  size_t height = 0;
  size_t raw_width = 0;
  size_t raw_height = 0;
  int colors = 3;
  float cam_mul[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float pre_mul[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  std::string camera_make;
  std::string camera_model;
  std::string color_desc;
  bool is_xtrans = false;

  ImageInfo() = default;
};

struct MaximumResult {
  float data_maximum;
  float maximum;
};

// LibRawWrapper クラス宣言
class LibRawWrapper {
public:
  LibRawWrapper();
  static py::dict read_sensor_metadata_file(const std::string &filename);
  static py::dict read_sensor_observation_file(const std::string &filename,
                                                const std::array<int, 4> &region);
  ~LibRawWrapper();

  // ファイル操作
  int load_file(const std::string &filename);
  int load_buffer(const std::vector<uint8_t> &buffer);
  int unpack();
  int process();

  // 画像データ取得
  ProcessedImageData get_processed_image();
  ImageInfo get_image_info();
  py::dict get_sensor_metadata();
  std::vector<uint16_t> get_raw_image();
  py::array_t<uint16_t> get_raw_image_as_numpy();

  // メタデータアクセス
  std::string get_camera_make() const;
  std::string get_camera_model() const;

  // rawpy互換processing method (Python dict will be converted to
  // ProcessingParams)
  ProcessedImageData
  process_with_dict(const std::map<std::string, float> &float_params,
                    const std::map<std::string, int> &int_params,
                    const std::map<std::string, bool> &bool_params,
                    const std::map<std::string, std::string> &string_params,
                    const std::vector<std::array<int, 2>> &hot_pixels = {});

  // 設定メソッド
  void close();

#ifdef __arm64__
  // Metal関連メソッド（実装はlibraw_wrapper.cppで定義）
  void set_processing_params(const ProcessingParams &params);
  void set_gpu_acceleration(bool enable);
  std::string get_device_info() const;
  py::dict get_output_geometry_dict(bool half_size = false) const;

  // Standalone image processing methods (accept numpy float32 array, return new
  // array)
  float get_threshold() const;
  // Sensor saturation level: the fixed reference the in-decode axial CA
  // cleanup / defringe use.
  float highlight_stage_saturation_level() const;
  py::array_t<float> recover_highlights_numpy(py::array_t<float> image,
                                              float threshold = -1.f);
  py::array_t<float>
  detail_preserving_tonemap_numpy(py::array_t<float> image);
  // Highlight shoulder for 8/16-bit output on a linear RGB array (returns a copy).
  py::array_t<float>
  output_tonemap_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> image);
  py::array_t<float>
  defringe_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> image,
                 float radius           = 10.0f,
                 float strength         = 10.0f,
                 bool defringe_green    = false,
                 float edge_threshold   = 0.1f,
                 float chroma_threshold = 0.15f,
                 float green_strength   = 0.3f,
                 float reference_level  = 0.f,
                 float edge_reference   = 0.f,
                 py::object color_matrix = py::none());

  py::array_t<float>
  ca_axial_cleanup_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> image,
                         int radius     = 6,
                         float epsilon  = 1e-4f,
                         float strength = 0.3f,
                         float reference_level = 0.f);

  // AMaZE demosaic of a (H,W,3) float32 CFA image, through the same CPU/GPU selection as the decode.
  py::array_t<float>
  amaze_demosaic_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> image,
                       uint32_t filters, const std::array<float, 4> &cam_mul, float maximum_value);

  // Test hook for the V10L second demosaic: (tiles re-run only where `second`
  // differs from `first`, full run of `second`, full run of `first`).
  py::tuple
  demosaic2_tiles_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> first,
                        py::array_t<float, py::array::c_style | py::array::forcecast> second,
                        uint32_t filters, const std::array<std::array<int, 6>, 6> &xtrans,
                        const std::array<float, 4> &cam_mul, float maximum_value);
#endif

private:
  explicit LibRawWrapper(bool metadata_only);
  py::dict capture_sensor_metadata();
  class Impl;
  std::unique_ptr<Impl> pimpl;
};

#ifdef __arm64__
// rawpy完全互換パラメータ変換関数（実装はlibraw_wrapper.cppで定義）
ProcessingParams create_params_from_rawpy_args(
    // Basic parameters
    bool use_camera_wb = true, bool half_size = false,
    bool four_color_rgb = false, int output_bps = 16, int user_flip = 0,

    // Demosaicing parameters
    int demosaic_algorithm = 1, int dcb_iterations = 0,
    bool dcb_enhance = false,

    // Noise reduction parameters
    int fbdd_noise_reduction = 0, float noise_thr = 0.0f,
    int median_filter_passes = 0,

    // White balance parameters
    bool use_auto_wb = false,
    const std::array<float, 4> &user_wb = {0.0f, 0.0f, 0.0f, 0.0f},

    // Color and output parameters
    int output_color = 1,

    // Brightness and exposure parameters
    float bright = 1.0f, bool no_auto_bright = false,
    float auto_bright_thr = 0.01f, float adjust_maximum_thr = 0.75f,

    // Highlight processing
    int highlight_mode = 0,

    // Exposure correction parameters
    float exp_shift = 1.0f, float exp_preserve_highlights = 0.0f,

    // Gamma and scaling
    const std::pair<float, float> &gamma = {0.f, 0.f}, //{2.222f, 4.5f},
    bool no_auto_scale = false,

    // Color correction parameters
    float chromatic_aberration_red = 1.0f,
    float chromatic_aberration_blue = 1.0f,

    // User adjustments
    int user_black = -1, int user_sat = -1,

    // File-based corrections
    const std::string &bad_pixels_path = "",

    // LibRaw Enhanced extensions
    bool use_gpu_acceleration = false, bool preprocess = false,
    bool green_matching = false);

// Platform detection functions
bool is_apple_silicon();
bool is_available();
std::vector<std::string> get_device_list();

#endif

} // namespace libraw_enhanced
