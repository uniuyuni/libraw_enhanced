#include "libraw_wrapper.h"
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#ifdef __arm64__
#include "accelerator.h"
#include "camera_matrices.h"
#include "cpu_accelerator.h"
#endif

namespace py = pybind11;
using namespace libraw_enhanced;

void bind_v10l(py::module_ &m);  // core/highlight_v10l_bindings.cpp

namespace {

bool is_c_contiguous(const py::buffer_info &info) {
  if (info.ndim <= 0) {
    return true;
  }

  py::ssize_t expected_stride = info.itemsize;
  for (py::ssize_t axis = info.ndim - 1; axis >= 0; --axis) {
    if (info.shape[axis] == 0) {
      return true;
    }
    if (info.strides[axis] != expected_stride) {
      return false;
    }
    expected_stride *= info.shape[axis];
  }
  return true;
}

std::vector<uint8_t> bytes_from_python_buffer(py::buffer buffer) {
  py::buffer_info info = buffer.request();
  if (!is_c_contiguous(info)) {
    throw py::value_error("load_buffer requires a contiguous byte buffer");
  }

  const size_t byte_count =
      static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
  std::vector<uint8_t> result(byte_count);
  if (byte_count > 0) {
    std::memcpy(result.data(), info.ptr, byte_count);
  }
  return result;
}

} // namespace

PYBIND11_MODULE(_core, m) {
  bind_v10l(m);  // V10L 段 A（テスト・デバッグ用）
  m.doc() = "LibRaw Enhanced Core Module with Metal acceleration";

  // バージョン情報
  m.attr("__version__") = VERSION_INFO;

  // ProcessingTimes構造体のバインディング
  py::class_<ProcessingTimes>(m, "ProcessingTimes")
      .def(py::init<>())
      .def_readonly("total_time", &ProcessingTimes::total_time)
      .def_readonly("file_load_time", &ProcessingTimes::file_load_time)
      .def_readonly("unpack_time", &ProcessingTimes::unpack_time)
      .def_readonly("demosaic_time", &ProcessingTimes::demosaic_time)
      .def_readonly("color_correction_time",
                    &ProcessingTimes::color_correction_time)
      .def_readonly("gamma_correction_time",
                    &ProcessingTimes::gamma_correction_time)
      .def_readonly("memory_copy_time", &ProcessingTimes::memory_copy_time)
      .def_readonly("postprocess_time", &ProcessingTimes::postprocess_time)
      .def_readonly("demosaic_algorithm_name",
                    &ProcessingTimes::demosaic_algorithm_name);

#ifdef __arm64__
  // ProcessingParams構造体のバインディング (完全なrawpy互換)
  py::class_<ProcessingParams>(m, "ProcessingParams")
      .def(py::init<>())
      // Basic processing parameters
      .def_readwrite("use_camera_wb", &ProcessingParams::use_camera_wb)
      .def_readwrite("half_size", &ProcessingParams::half_size)
      .def_readwrite("four_color_rgb", &ProcessingParams::four_color_rgb)
      .def_readwrite("output_bps", &ProcessingParams::output_bps)
      .def_readwrite("user_flip", &ProcessingParams::user_flip)

      // Demosaicing parameters
      .def_readwrite("demosaic_algorithm",
                     &ProcessingParams::demosaic_algorithm)
      .def_readwrite("dcb_iterations", &ProcessingParams::dcb_iterations)
      .def_readwrite("dcb_enhance", &ProcessingParams::dcb_enhance)
      .def_readwrite("green_matching", &ProcessingParams::green_matching)

      // Noise reduction parameters
      .def_readwrite("fbdd_noise_reduction",
                     &ProcessingParams::fbdd_noise_reduction)
      .def_readwrite("noise_thr", &ProcessingParams::noise_thr)
      .def_readwrite("median_filter_passes",
                     &ProcessingParams::median_filter_passes)

      // White balance parameters
      .def_readwrite("use_auto_wb", &ProcessingParams::use_auto_wb)
      .def_property(
          "user_wb",
          [](ProcessingParams &self) -> py::array_t<float> {
            return py::array_t<float>(4, self.user_wb);
          },
          [](ProcessingParams &self, py::array_t<float> input) {
            py::buffer_info buf = input.request();
            if (buf.size != 4) {
              throw std::runtime_error("user_wb must have 4 elements");
            }
            std::copy_n(static_cast<float *>(buf.ptr), 4, self.user_wb);
          })

      // Color space and output parameters
      .def_readwrite("output_color_space",
                     &ProcessingParams::output_color_space)

      // Brightness and exposure parameters
      .def_readwrite("bright", &ProcessingParams::bright)
      .def_readwrite("no_auto_bright", &ProcessingParams::no_auto_bright)
      .def_readwrite("auto_bright_thr", &ProcessingParams::auto_bright_thr)
      .def_readwrite("adjust_maximum_thr",
                     &ProcessingParams::adjust_maximum_thr)

      // Highlight processing
      .def_readwrite("highlight_mode", &ProcessingParams::highlight_mode)
      .def_readwrite("output_tonemap", &ProcessingParams::output_tonemap)
      .def_readwrite("sun_glow", &ProcessingParams::sun_glow)

      // Exposure correction parameters
      .def_readwrite("exp_shift", &ProcessingParams::exp_shift)
      .def_readwrite("exp_preserve_highlights",
                     &ProcessingParams::exp_preserve_highlights)

      // Gamma correction parameters
      .def_readwrite("gamma_power", &ProcessingParams::gamma_power)
      .def_readwrite("gamma_slope", &ProcessingParams::gamma_slope)
      .def_readwrite("no_auto_scale", &ProcessingParams::no_auto_scale)

      // Color correction parameters
      .def_readwrite("chromatic_aberration_red",
                     &ProcessingParams::chromatic_aberration_red)
      .def_readwrite("chromatic_aberration_blue",
                     &ProcessingParams::chromatic_aberration_blue)

      // User adjustments
      .def_readwrite("user_black", &ProcessingParams::user_black)
      .def_readwrite("user_sat", &ProcessingParams::user_sat)

      // File-based corrections
      .def_readwrite("bad_pixels_path", &ProcessingParams::bad_pixels_path)

      // Metal-specific settings
      .def_readwrite("use_gpu_acceleration",
                     &ProcessingParams::use_gpu_acceleration)
      .def_readwrite("return_highlight_mask",
                     &ProcessingParams::return_highlight_mask)
      .def_readwrite("lateral_ca_highlight_mask",
                     &ProcessingParams::lateral_ca_highlight_mask)
      .def_readwrite("defringe", &ProcessingParams::defringe)
      .def_readwrite("defringe_green", &ProcessingParams::defringe_green)
      .def_readwrite("defringe_radius", &ProcessingParams::defringe_radius)
      .def_readwrite("defringe_strength", &ProcessingParams::defringe_strength)
      .def_property(
          "color_matrix",
          [](ProcessingParams &self) -> py::array_t<float> {
            return py::array_t<float>(9, self.color_matrix);
          },
          [](ProcessingParams &self, py::array_t<float> input) {
            py::buffer_info buf = input.request();
            if (buf.size != 9) {
              throw std::runtime_error("Color matrix must have 9 elements");
            }
            std::copy_n(static_cast<float *>(buf.ptr), 9, self.color_matrix);
          });

  // ImageBuffer構造体のバインディング
  py::class_<ImageBuffer>(m, "ImageBuffer")
      .def(py::init<>())
      .def_readonly("width", &ImageBuffer::width)
      .def_readonly("height", &ImageBuffer::height)
      .def_readonly("channels", &ImageBuffer::channels)
      .def_property_readonly("image", [](ImageBuffer &self) -> py::object {
        if (self.image == nullptr) {
          return py::none();
        }
        // Return image data as array
        size_t total_size = self.height * self.width * self.channels;
        return py::array_t<uint16_t>(total_size,
                                     reinterpret_cast<uint16_t *>(self.image));
      });

  // ImageInfo構造体のバインディング
  py::class_<ImageInfo>(m, "ImageInfo")
      .def(py::init<>())
      .def_readonly("width", &ImageInfo::width)
      .def_readonly("height", &ImageInfo::height)
      .def_readonly("raw_width", &ImageInfo::raw_width)
      .def_readonly("raw_height", &ImageInfo::raw_height)
      .def_readonly("colors", &ImageInfo::colors)
      .def_readonly("camera_make", &ImageInfo::camera_make)
      .def_readonly("camera_model", &ImageInfo::camera_model)
      .def_readonly("color_desc", &ImageInfo::color_desc)
      .def_readonly("is_xtrans", &ImageInfo::is_xtrans)
      .def_property_readonly("cam_mul",
                             [](ImageInfo &self) -> py::array_t<float> {
                               return py::array_t<float>(4, self.cam_mul);
                             })
      .def_property_readonly("pre_mul",
                             [](ImageInfo &self) -> py::array_t<float> {
                               return py::array_t<float>(4, self.pre_mul);
                             });

  // ImageBufferFloat32構造体のバインディング
  py::class_<ImageBufferFloat>(m, "ImageBufferFloat")
      .def(py::init<>())
      .def_readonly("width", &ImageBufferFloat::width)
      .def_readonly("height", &ImageBufferFloat::height)
      .def_readonly("channels", &ImageBufferFloat::channels)
      .def("is_valid", &ImageBufferFloat::is_valid)
      .def_property_readonly(
          "data", [](ImageBufferFloat &self) -> py::array_t<float> {
            if (!self.image || self.width == 0 || self.height == 0 ||
                self.channels == 0) {
              return py::array_t<float>();
            }
            size_t total_pixels = self.width * self.height;
            return py::array_t<float>(
                {total_pixels, self.channels},
                {sizeof(float) * self.channels, sizeof(float)},
                reinterpret_cast<float *>(self.image),
                py::cast(self) // Keep object alive
            );
          });

  // Camera matrix functions
  py::class_<ColorTransformMatrix>(m, "ColorTransformMatrix")
      .def(py::init<>())
      .def_readonly("valid", &ColorTransformMatrix::valid)
      .def_property_readonly(
          "transform",
          [](const ColorTransformMatrix &self) -> py::array_t<float> {
            return py::array_t<float>({3, 4},
                                      {4 * sizeof(float), sizeof(float)},
                                      &self.transform[0][0]);
          });

#endif

  // ProcessedImageData構造体のバインディング
  py::class_<ProcessedImageData>(m, "ProcessedImageData")
      .def(py::init<>())
      .def_readonly("width", &ProcessedImageData::width)
      .def_readonly("height", &ProcessedImageData::height)
      .def_readonly("channels", &ProcessedImageData::channels)
      .def_readonly("bits_per_sample", &ProcessedImageData::bits_per_sample)
      .def_readonly("error_code", &ProcessedImageData::error_code)
      .def_readonly("timing_info", &ProcessedImageData::timing_info)
      .def("get_data_size", &ProcessedImageData::get_data_size)
      .def("is_valid", &ProcessedImageData::is_valid)
      .def(
          "to_numpy",
          [](ProcessedImageData &self) -> py::array {
            if (!self.is_valid()) {
              char errmsg[200];
              snprintf(errmsg, sizeof(errmsg),
                       "ProcessedImageData is invalid: width=%zu height=%zu "
                       "channels=%zu bps=%zu err=%d data=%p",
                       self.width, self.height, self.channels,
                       self.bits_per_sample, self.error_code, self.data);
              throw std::runtime_error(errmsg);
            }

            size_t height = self.height;
            size_t width = self.width;
            size_t channels = self.channels;

            if (self.bits_per_sample == 8) {
              // Return as uint8 array for 8-bit data
              py::array_t<uint8_t> array_8({height, width, channels});
              float *in_ptr = self.data;
              uint8_t *out_ptr = static_cast<uint8_t *>(array_8.request().ptr);

#ifdef _OPENMP
#pragma omp parallel for
#endif
              for (size_t i = 0; i < height * width * channels; i++) {
                out_ptr[i] = std::clamp(in_ptr[i], 0.f, 1.f) * 255.0f + 0.5f;
              }
              return array_8;

            } else if (self.bits_per_sample == 16) {
              // Return as uint16 array for 16-bit data
              py::array_t<uint16_t> array_16({height, width, channels});
              float *in_ptr = self.data;
              uint16_t *out_ptr =
                  static_cast<uint16_t *>(array_16.request().ptr);

#ifdef _OPENMP
#pragma omp parallel for
#endif
              for (size_t i = 0; i < height * width * channels; i++) {
                out_ptr[i] = std::clamp(in_ptr[i], 0.f, 1.f) * 65535.0f + 0.5f;
              }
              return array_16;

            } else {
              // Return as float32 array for 32-bit data
              if (self.owner) {  // no copy: the array shares the decode buffer
                auto *hold = new std::shared_ptr<void>(self.owner);
                py::capsule base(hold, [](void *p) {
                  delete static_cast<std::shared_ptr<void> *>(p);
                });
                return py::array_t<float>({height, width, channels}, self.data,
                                          base);
              }
              py::array_t<float> array_32({height, width, channels});
              float *in_ptr = self.data;
              float *out_ptr = static_cast<float *>(array_32.request().ptr);

#ifdef _OPENMP
#pragma omp parallel for
#endif
              for (size_t i = 0; i < height * width * channels; i++) {
                out_ptr[i] = in_ptr[i];
              }
              return array_32;
              /*
                              return py::array_t<float>(
                                  {height, width, channels},
                                  {sizeof(float) * width * channels,
                 sizeof(float) * channels, sizeof(float)}, self.data
                              );
              */
            }
          },
          "Convert to numpy array with proper shape and dtype")
      .def_property_readonly(
          "data",
          [](ProcessedImageData &self) -> py::array_t<float> {
            if (!self.is_valid()) {
              return py::array_t<float>();
            }
            return py::array_t<float>(
                {self.height, self.width, self.channels},
                {self.width * self.channels * sizeof(float),
                 self.channels * sizeof(float), sizeof(float)},
                self.data, py::cast(self));
          })
#ifdef __arm64__
      .def_property_readonly(
          "color_matrix",
          [](ProcessedImageData &self) -> py::array_t<float> {
            return py::array_t<float>({3, 4}, self.color_matrix.data(),
                                      py::cast(self));
          })
      .def_property_readonly(
          "color_matrix_prophoto",
          [](ProcessedImageData &self) -> py::array_t<float> {
            return py::array_t<float>({3, 4},
                                      self.color_matrix_prophoto.data(),
                                      py::cast(self));
          })
      .def_property_readonly(
          "signal_metadata", [](const ProcessedImageData &self) -> py::object {
            if (!(self.normalization_maximum > 0.f)) return py::none();
            py::dict info;
            const auto &wb = self.effective_white_balance;
            const auto &bl = self.applied_black_levels;
            info["white_balance"] = py::make_tuple(wb[0], wb[1], wb[2], wb[3]);
            info["normalization_maximum"] = self.normalization_maximum;
            info["saturation_threshold"] = self.decode_saturation_threshold;
            const auto &sl = self.decode_saturation_levels;
            info["saturation_levels"] = py::make_tuple(sl[0], sl[1], sl[2]);
            info["black_levels"] = self.black_levels_available
                ? py::object(py::make_tuple(bl[0], bl[1], bl[2], bl[3])) : py::object(py::none());
            info["spatial_black_levels"] = self.spatial_black_levels;
            if (self.hot_pixels.requested) {
              py::dict hot;
              hot["requested"] = self.hot_pixels.requested;
              hot["in_frame"] = self.hot_pixels.in_frame;
              hot["skipped_adjacent"] = self.hot_pixels.skipped_adjacent;
              hot["repaired"] = py::cast(self.hot_pixels.repaired);
              info["hot_pixels"] = std::move(hot);
            }
            return std::move(info);
          })
      .def_property_readonly(
          "unrepaired_patches",
          [](ProcessedImageData &self) -> py::object {
            const auto &hot = self.hot_pixels;
            if (hot.patch_origins.empty()) return py::none();
            py::dict out;
            out["origins"] = py::cast(hot.patch_origins);
            out["pixels"] = py::cast(hot.patch_pixels);
            out["rgb"] = py::array_t<float>(
                std::vector<py::ssize_t>{py::ssize_t(hot.patch_origins.size()), kHotPatch, kHotPatch, 3},
                hot.patches.data());  // copies
            return std::move(out);
          })
      .def_property_readonly(
          "pre_sun_glow",
          [](ProcessedImageData &self) -> py::object {
            if (!self.pre_sun_glow) return py::none();
            auto *held = new std::shared_ptr<sun_glow::Before>(self.pre_sun_glow);
            py::capsule owner(held, [](void *p) { delete static_cast<std::shared_ptr<sun_glow::Before> *>(p); });
            sun_glow::Before &b = **held;
            py::dict out;
            out["origin"] = py::make_tuple(b.y0, b.x0);
            out["rgb"] = py::array_t<float>({b.h, b.w, 3}, b.rgb.data(), owner);  // no copy
            return std::move(out);
          })
      .def_property_readonly(
          "highlight_mask",
          [](ProcessedImageData &self) -> py::object {
            if (self.highlight_mask.empty() ||
                self.highlight_mask.size() !=
                    self.highlight_mask_width * self.highlight_mask_height) {
              return py::none();
            }
            return py::array_t<float>(
                {self.highlight_mask_height, self.highlight_mask_width},
                self.highlight_mask.data());  // copies
          })
      .def_property_readonly(
          "chroma_reference_level",
          [](ProcessedImageData &self) -> py::object {
            if (self.chroma_reference_level <= 0.f) return py::none();
            return py::float_(self.chroma_reference_level);
          })
      .def_property_readonly(
          "lateral_ca_field",
          [](ProcessedImageData &self) -> py::object {
            const size_t n = self.lateral_ca_map_w * self.lateral_ca_map_h;
            if (n == 0 || self.lateral_ca_dx_r.size() != n) {
              return py::none();
            }
            auto to_array = [&](const std::vector<float> &v) {
              return py::array_t<float>(
                  {self.lateral_ca_map_h, self.lateral_ca_map_w}, v.data());
            };
            py::dict d;
            d["width"] = self.width;      // image size the field was estimated on
            d["height"] = self.height;
            d["map_w"] = self.lateral_ca_map_w;
            d["map_h"] = self.lateral_ca_map_h;
            d["clamp_shift"] = self.lateral_ca_clamp_shift;
            d["dx_r"] = to_array(self.lateral_ca_dx_r);
            d["dy_r"] = to_array(self.lateral_ca_dy_r);
            d["dx_b"] = to_array(self.lateral_ca_dx_b);
            d["dy_b"] = to_array(self.lateral_ca_dy_b);
            // Status and diagnostics of the LCA2 estimate
            const auto &i = self.lateral_ca_info;
            auto vec = [](const std::vector<float> &v) {
              return py::array_t<float>(v.size(), v.data());   // copies
            };
            auto pair = [](const std::array<double, 2> &a) {
              return py::make_tuple(a[0], a[1]);
            };
            d["status"] = i.status;
            d["reason"] = i.reason;
            d["n_cells"] = i.n_cells;
            d["coef_r"] = pair(i.coef_r);
            d["coef_b"] = pair(i.coef_b);
            d["shift_r"] = pair(i.shift_r);
            d["shift_b"] = pair(i.shift_b);
            d["edge_shift"] = pair(i.edge_shift);
            d["robust_residual"] = i.robust_residual;
            d["tangential_residual"] = i.tangential_residual;
            d["edge_max"] = i.edge_max;
            d["scale"] = pair(i.scale);
            d["before"] = pair(i.before);
            d["after"] = pair(i.after);
            d["reduction"] = pair(i.reduction);
            if (i.grid_h > 0) {
              auto grid = [&](const std::vector<float> &g) {
                return py::array_t<float>(
                    {static_cast<size_t>(i.grid_h), static_cast<size_t>(i.grid_w),
                     static_cast<size_t>(2)},
                    g.data());
              };
              d["grid_r"] = grid(i.grid_r);
              d["grid_b"] = grid(i.grid_b);
            }
            py::dict cells;
            cells["x"] = vec(i.cell_x);
            cells["y"] = vec(i.cell_y);
            cells["dx_r"] = vec(i.cell_dx_r);
            cells["dy_r"] = vec(i.cell_dy_r);
            cells["w_r"] = vec(i.cell_w_r);
            cells["dx_b"] = vec(i.cell_dx_b);
            cells["dy_b"] = vec(i.cell_dy_b);
            cells["w_b"] = vec(i.cell_w_b);
            d["cells"] = cells;
            return d;
          })
#endif
      ;

  m.def("read_sensor_metadata_file", &LibRawWrapper::read_sensor_metadata_file, py::arg("filename"),
        "Read unpacked RAW metadata without initializing image acceleration.");

  m.def("read_sensor_observation_file", &LibRawWrapper::read_sensor_observation_file,
        py::arg("filename"), py::arg("region"),
        "Copy a raw-origin uint16 CFA region without initializing acceleration.");

  // LibRawWrapper クラスのバインディング

  py::class_<LibRawWrapper>(m, "LibRawWrapper")
      .def(py::init<>())
      .def("load_file", &LibRawWrapper::load_file)
      .def(
          "load_buffer",
          [](LibRawWrapper &self, py::object source) {
            if (PyObject_CheckBuffer(source.ptr())) {
              return self.load_buffer(bytes_from_python_buffer(
                  py::reinterpret_borrow<py::buffer>(source)));
            }
            return self.load_buffer(source.cast<std::vector<uint8_t>>());
          },
          py::arg("buffer"))
      .def("unpack", &LibRawWrapper::unpack)
      .def("process", &LibRawWrapper::process)
      .def("get_processed_image", &LibRawWrapper::get_processed_image)
      .def("get_image_info", &LibRawWrapper::get_image_info)
      .def("get_sensor_metadata", &LibRawWrapper::get_sensor_metadata)
      .def("get_raw_image_as_numpy",
           [](LibRawWrapper &self) { return self.get_raw_image_as_numpy(); })
      .def("get_camera_make", &LibRawWrapper::get_camera_make)
      .def("get_camera_model", &LibRawWrapper::get_camera_model)
      .def("process_with_dict", &LibRawWrapper::process_with_dict)
      .def("close", &LibRawWrapper::close)
#ifdef __arm64__
      .def("set_processing_params",
           [](LibRawWrapper &self, const ProcessingParams &params) {
             self.set_processing_params(params);
           })
      .def("set_gpu_acceleration", &LibRawWrapper::set_gpu_acceleration)
      .def("get_device_info", &LibRawWrapper::get_device_info)
      .def("get_output_geometry", &LibRawWrapper::get_output_geometry_dict,
           py::arg("half_size") = false,
           "Get expected output geometry after sensor-specific transforms.")
      // Standalone numpy image processing
      .def("get_threshold", &LibRawWrapper::get_threshold,
           "Get threshold value = maximum / data_maximum (computed from "
           "current RAW metadata)")
      .def("highlight_stage_saturation_level",
           &LibRawWrapper::highlight_stage_saturation_level,
           "Sensor saturation level max(1, 1/threshold): the fixed reference "
           "the decode uses for axial CA cleanup / defringe. Call after "
           "postprocess() (threshold is only known then).")
      .def("recover_highlights", &LibRawWrapper::recover_highlights_numpy,
           py::arg("image"), py::arg("threshold") = -1.f,
           "Recover highlights on a (H,W,3) float32 numpy array. "
           "threshold<0 uses the per-channel saturation levels of the last "
           "decode (maximum/data_maximum if there was none); a scalar "
           "threshold applies to R, G and B alike. "
           "Returns a new array.")
      .def("detail_preserving_tonemap",
           &LibRawWrapper::detail_preserving_tonemap_numpy, py::arg("image"),
           "Apply detail-preserving tone mapping on a (H,W,3) float32 numpy "
           "array. Uses GPU when available and falls back to the CPU reference. "
           "Returns a new array.")
      .def("defringe",
           &LibRawWrapper::defringe_numpy, py::arg("image"),
           py::arg("radius") = 10.0f,
           py::arg("strength") = 10.0f,
           py::arg("defringe_green") = false,
           py::arg("edge_threshold") = 0.1f,
           py::arg("chroma_threshold") = 0.15f,
           py::arg("green_strength") = 0.3f,
           py::arg("reference_level") = 0.0f,
           py::arg("edge_reference") = 0.0f,
           py::arg("color_matrix") = py::none(),
           "Remove chromatic aberration fringe on a linear (H,W,3) float32 numpy array.\n"
           "Uses guide-green local log(R/G), log(B/G) ratio suppression.\n"
           "Pipeline defringe runs before output color-space conversion and gamma.\n"
           "  radius: Gaussian blur radius in pixels (default 10.0)\n"
           "  strength: correction strength and detection sensitivity (default 10.0)\n"
           "  defringe_green: also correct green fringes (default false)\n"
           "  edge_threshold: edge gate threshold (default 0.1)\n"
           "  chroma_threshold: chroma gate threshold (default 0.15)\n"
           "  green_strength: green fringe amount multiplier [0,1] (default 0.3)\n"
           "  reference_level: fixed guide-green reference (same unit as the pixels)\n"
           "    replacing the image-global max(G). > 0 also disables the scene-wide\n"
           "    highlight gate. <= 0 (default): derive from the image\n"
           "  edge_reference: fixed Sobel-edge reference (on the sqrt(G/reference_level)\n"
           "    guide signal) replacing the image-global max edge. <= 0 (default): derive\n"
           "    from the image\n"
           "  color_matrix: 3x3 or 3x4 matrix applied to the result (no clipping).\n"
           "    The fourth column is added. None (default): no matrix\n"
           "Returns a new float32 array.")
      .def("amaze_demosaic", &LibRawWrapper::amaze_demosaic_numpy, py::arg("image"),
           py::arg("filters"), py::arg("cam_mul"), py::arg("maximum_value"),
           "AMaZE demosaic of a (H,W,3) float32 CFA image (the CFA channel of each "
           "pixel holds the value). Same CPU/GPU selection as the decode. Returns a "
           "new float32 array.")
      .def("demosaic2_tiles", &LibRawWrapper::demosaic2_tiles_numpy, py::arg("first"),
           py::arg("second"), py::arg("filters"), py::arg("xtrans"), py::arg("cam_mul"),
           py::arg("maximum_value"),
           "Test hook: demosaic `second` by re-running only the tiles where it differs "
           "from `first`, and in full. Returns (tiles, full, full of first).")
      .def("output_tonemap", &LibRawWrapper::output_tonemap_numpy,
           py::arg("image"))
      .def("ca_axial_cleanup",
           &LibRawWrapper::ca_axial_cleanup_numpy, py::arg("image"),
           py::arg("radius") = 6,
           py::arg("epsilon") = 1e-4f,
           py::arg("strength") = 0.3f,
           py::arg("reference_level") = 0.0f,
           "Axial chromatic aberration cleanup (cross-channel guided filter) on a\n"
           "linear (H,W,3) float32 numpy array. Same code path as the decode stage\n"
           "(GPU when available, CPU otherwise).\n"
           "  radius: guided filter radius in pixels (default 6)\n"
           "  epsilon: guided filter regularisation (default 1e-4)\n"
           "  strength: correction strength (default 0.3)\n"
           "  reference_level: fixed normalisation reference replacing the image-global\n"
           "    max(G). <= 0 (default): use max(G)\n"
           "Returns a new float32 array.")
#endif
      ;

  // ヘルパー関数のバインディング
#ifdef __arm64__
  m.def("is_apple_silicon", &is_apple_silicon,
        "Check if running on Apple Silicon");
  m.def("get_device_list", &get_device_list, "Get list of devices");

  m.def("create_params_from_rawpy_args", &create_params_from_rawpy_args,
        "Create ProcessingParams from complete rawpy-compatible arguments",
        // Basic parameters
        py::arg("use_camera_wb") = true, py::arg("half_size") = false,
        py::arg("four_color_rgb") = false, py::arg("output_bps") = 16,
        py::arg("user_flip") = 0,

        // Demosaicing parameters
        py::arg("demosaic_algorithm") = 1, py::arg("dcb_iterations") = 0,
        py::arg("dcb_enhance") = false,

        // Noise reduction parameters
        py::arg("fbdd_noise_reduction") = 0, py::arg("noise_thr") = 0.0f,
        py::arg("median_filter_passes") = 0,

        // White balance parameters
        py::arg("use_auto_wb") = false,
        py::arg("user_wb") = std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f},

        // Color and output parameters
        py::arg("output_color") = 1,

        // Brightness and exposure parameters
        py::arg("bright") = 1.0f, py::arg("no_auto_bright") = false,
        py::arg("auto_bright_thr") = 0.01f,
        py::arg("adjust_maximum_thr") = 0.75f,

        // Highlight processing
        py::arg("highlight_mode") = 0,

        // Exposure correction parameters
        py::arg("exp_shift") = 1.0f, py::arg("exp_preserve_highlights") = 0.0f,

        // Gamma and scaling
        py::arg("gamma") =
            std::make_pair(0.f, 0.f), // std::make_pair(2.222f, 4.5f),
        py::arg("no_auto_scale") = false,

        // Color correction parameters
        py::arg("chromatic_aberration_red") = 1.0f,
        py::arg("chromatic_aberration_blue") = 1.0f,

        // User adjustments
        py::arg("user_black") = -1, py::arg("user_sat") = -1,

        // File-based corrections
        py::arg("bad_pixels_path") = std::string(""),

        // LibRaw Enhanced extensions
        py::arg("use_gpu_acceleration") = false, py::arg("preprocess") = false,
        py::arg("green_matching") = false);
#else

  // Metal非対応環境用のスタブ関数
  m.def(
      "is_apple_silicon", []() { return false; },
      "Check if running on Apple Silicon (always false on non-Apple "
      "platforms)");
  m.def(
      "is_available", []() { return false; },
      "Check if available (always false on non-Apple platforms)");
  m.def(
      "get_device_list", []() { return std::vector<std::string>(); },
      "Get list of Metal devices (empty on non-Apple platforms)");
#endif

  // 定数のバインディング
  py::module constants = m.def_submodule("constants", "Constants and enums");

  // LibRAW定数 (libraw/libraw_const.h から)
  constants.attr("LIBRAW_SUCCESS") = py::int_(0);
  constants.attr("LIBRAW_UNSPECIFIED_ERROR") = py::int_(-1);
  constants.attr("LIBRAW_FILE_UNSUPPORTED") = py::int_(-2);
  constants.attr("LIBRAW_REQUEST_FOR_NONEXISTENT_IMAGE") = py::int_(-3);
  constants.attr("LIBRAW_OUT_OF_ORDER_CALL") = py::int_(-4);
  constants.attr("LIBRAW_NO_THUMBNAIL") = py::int_(-5);
  constants.attr("LIBRAW_UNSUPPORTED_THUMBNAIL") = py::int_(-6);
  constants.attr("LIBRAW_INPUT_CLOSED") = py::int_(-7);
  constants.attr("LIBRAW_INSUFFICIENT_MEMORY") = py::int_(-100007);
  constants.attr("LIBRAW_DATA_ERROR") = py::int_(-100008);
  constants.attr("LIBRAW_IO_ERROR") = py::int_(-100009);
  constants.attr("LIBRAW_CANCELLED_BY_CALLBACK") = py::int_(-100010);
  constants.attr("LIBRAW_BAD_CROP") = py::int_(-100011);

  // カラースペース定数
  constants.attr("COLORSPACE_RAW") = py::int_(0);
  constants.attr("COLORSPACE_SRGB") = py::int_(1);
  constants.attr("COLORSPACE_ADOBE_RGB") = py::int_(2);
  constants.attr("COLORSPACE_WIDE_GAMUT_RGB") = py::int_(3);
  constants.attr("COLORSPACE_PROPHOTO_RGB") = py::int_(4);
  constants.attr("COLORSPACE_XYZ") = py::int_(5);

  // ハイライト処理モード
  constants.attr("HIGHLIGHT_CLIP") = py::int_(0);
  constants.attr("HIGHLIGHT_UNCLIP") = py::int_(1);
  constants.attr("HIGHLIGHT_BLEND") = py::int_(2);
  constants.attr("HIGHLIGHT_REBUILD") = py::int_(3);

  // デモザイクアルゴリズム
  constants.attr("DEMOSAIC_LINEAR") = py::int_(0);
  constants.attr("DEMOSAIC_VNG") = py::int_(1);
  constants.attr("DEMOSAIC_PPG") = py::int_(2);
  constants.attr("DEMOSAIC_AHD") = py::int_(3);
  constants.attr("DEMOSAIC_DCB") = py::int_(4);
  constants.attr("DEMOSAIC_DHT") = py::int_(11);
  constants.attr("DEMOSAIC_AAHD") = py::int_(12);

  // ユーティリティ関数
  m.def(
      "get_version_info", []() { return std::string(VERSION_INFO); },
      "Get version information");

  m.def(
      "get_build_info",
      []() {
        py::dict info;
        info["version"] = VERSION_INFO;
        info["platform"] = py::str(
#ifdef APPLE_PLATFORM
            "Apple"
#else
            "Generic"
#endif
        );
        info["metal_support"] = py::bool_(
#ifdef __arm64__
            true
#else
            false
#endif
        );
        info["apple_silicon"] = py::bool_(
#ifdef __arm64__
            true
#else
            false
#endif
        );
        return info;
      },
      "Get build configuration information");

  // 例外処理
  py::register_exception<std::runtime_error>(m, "LibRawError");
  py::register_exception<std::invalid_argument>(m, "LibRawInvalidArgument");
  py::register_exception<std::out_of_range>(m, "LibRawOutOfRange");
}
