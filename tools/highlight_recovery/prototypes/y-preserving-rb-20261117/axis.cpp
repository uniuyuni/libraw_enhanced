#include "cpu_accelerator.h"
#include "camera_matrices.h"
#include "metal/constants.h"
#include <libraw/libraw.h>
#include <iostream>
#include <deque>
#include <limits>
#include <algorithm>
using namespace libraw_enhanced;
static float ya=0.2126f, yb=0.0722f;
static long skipped=0, attempted=0;
extern "C" void set_coeff(float a,float b){ya=a;yb=b;}
extern "C" long get_skipped(){return skipped;}
extern "C" long get_attempted(){return attempted;}
  bool recover_highlights(ImageBufferFloat &rgb_buffer,
                          float saturation_threshold,
                          float *highlight_mask_out = nullptr,
                          const float *wb_rgb = nullptr, int phase = 3) {
    std::cout << "🔧 Starting highlight recovery... sat: "
              << saturation_threshold << std::endl;

    const size_t width = rgb_buffer.width;
    const size_t height = rgb_buffer.height;
    const size_t channels = rgb_buffer.channels;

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

    // ハイライト部のR/G, B/G比を求める
    float grf = 0.f, gbf = 0.f, count = 0.f;
    std::deque<size_t>
        highlight; // ついでにハイライト処理するピクセルインデクスを保持
    for (size_t idx = 0; idx < width * height; ++idx) {
      float *pixel = rgb_buffer.image[idx];

      if (highlight_mask_out != nullptr) {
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

      if (pixel[0] >= saturation_threshold &&
          pixel[2] >= saturation_threshold) {
        {
          highlight.push_back(idx); // ハイライト
        }
        if (pixel[0] < 0.95f && pixel[1] >= saturation_threshold &&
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
    float max_val = 0.f;
    for (std::deque<size_t>::iterator it = highlight.begin();
         it != highlight.end(); ++it) {
      const size_t idx = *it;
      float *pixel = rgb_buffer.image[idx];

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
      pixel[1] = (pixel[0] / grf + pixel[2] / gbf) * 0.5f;
      //            }

      float sp = (pixel[0] < pixel[2]) ? pixel[0] : pixel[2];
      float sl =
          (std::min(sp, 1.f) - saturation_threshold) / (saturation_threshold);
      /*
                  pixel[0] = pixel[0] * (1.f-sl) + (pixel[0] *
         saturation_threshold) * sl; pixel[2] = pixel[2] * (1.f-sl) + (pixel[2]
         * saturation_threshold) * sl; pixel[1] = (pixel[0] + pixel[2]) * 0.5f;
      */
      if (phase == 2 || phase == 3) {
      attempted++;
      const double k = double(grf)/double(gbf);
      const double denom = double(ya)*k+double(yb);
      const double L = double(ya)*pixel[0]+double(yb)*pixel[2];
      const double tr=k*L/denom, tb=L/denom;
      if (std::isfinite(k) && std::isfinite(denom) && std::abs(denom)>8.0*std::numeric_limits<double>::epsilon()*(std::abs(double(ya)*k)+std::abs(double(yb))) &&
          std::isfinite(tr) && std::isfinite(tb) && tr>=0 && tb>=0 &&
          std::isfinite(sl) && sl>=0 && sl<=1) {
        pixel[0] = float(pixel[0]*(1.0-double(sl))+tr*double(sl));
        pixel[2] = float(pixel[2]*(1.0-double(sl))+tb*double(sl));
      } else { skipped++; }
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
    };
    std::vector<PixelCorrection> corrections;
    corrections.reserve(white.size()); white.clear();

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
        image[pc.idx][c] = pc.avg[c];
      }
    }

    // LoCA-specific green compensation on highlight boundaries:
    // if R/B remain dominant after highlight recovery, lift G locally and
    // slightly trim R/B to avoid purple halos while preserving detail.
    if (phase < 3) return true;
    size_t loca_compensated = 0;
    for (std::deque<size_t>::iterator it = highlight.begin();
         it != highlight.end(); ++it) {
      const size_t idx = *it;
      const size_t y = idx / width;
      const size_t x = idx % width;
      if (x <= 1 || x >= width - 2 || y <= 1 || y >= height - 2) {
        continue;
      }

      float *p = image[idx];
      const float l = std::max(p[0], std::max(p[1], p[2]));
      if (l < saturation_threshold * 0.90f) {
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
          if (nl < saturation_threshold * 0.75f || nrb <= 1e-6f) {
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

      const float sat_w = std::clamp((l - saturation_threshold) /
                                         std::max(1e-6f, std::max(1.0f, max_val) - saturation_threshold),
                                     0.0f, 1.0f);
      const float edge_w =
          std::clamp((local_max - local_min) / 0.08f, 0.0f, 1.0f);
      const float alpha = std::clamp(0.30f + 0.55f * sat_w * edge_w, 0.0f, 0.90f);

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

extern "C" int ablation(float *rgb, int h, int w, float threshold, int phase) {
  skipped=0; attempted=0;
  ImageBufferFloat b{reinterpret_cast<float(*)[3]>(rgb),size_t(w),size_t(h),3};
  recover_highlights(b, threshold, nullptr, nullptr, phase);
  return 0;
}
