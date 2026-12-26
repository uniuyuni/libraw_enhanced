//
// output_tonemap.metal
// GPU port of core/output_tonemap.cpp (計算の順も同じ)。fast-math を切ってコンパイルする。
//

#include "shader_types.h"
#include "shader_common.h"
#include "constants.h"

inline float ot_sanitize(float v) {
    if (isnan(v)) return 0.0f;
    if (isinf(v)) return v > 0.0f ? 1e6f : 0.0f;
    return v;
}

inline float ot_norm(const device float* p) {
    return max(max(max(ot_sanitize(p[0]), ot_sanitize(p[1])), ot_sanitize(p[2])), 0.0f);
}

inline float ot_log(float n, float k) { return log2(max(n, k / 8.0f)); }

inline float ot_shoulder(float x, float kappa, float w) {
    kappa = min(kappa, 1.0f);
    if (x <= kappa) return x;
    if (x >= w) return 1.0f;
    if (kappa >= 1.0f - 1e-6f) return min(x, 1.0f);
    const float d = max(1.0f - kappa, 1e-6f);
    const float t = min(max((w - x) / (w - kappa), 0.0f), 1.0f);
    return 1.0f - d * pow(t, (w - kappa) / d);
}

inline float ot_curve(float x, constant OutputTonemapParams& p) {
    if (x <= p.k) return x;
    return p.ceil * ot_shoulder(x / p.ceil, p.k / p.ceil, p.white / p.ceil);
}

// L = log2(max(N, k/8)) のブロック平均とその 2 乗
kernel void output_tonemap_down(
    const device float* image [[buffer(0)]],
    device float2* plane [[buffer(1)]],
    constant OutputTonemapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint x0 = gid.x * p.down, y0 = gid.y * p.down;
    const uint x1 = min(x0 + p.down, p.width), y1 = min(y0 + p.down, p.height);
    float sum = 0.0f;
    for (uint y = y0; y < y1; ++y) {
        for (uint x = x0; x < x1; ++x) {
            sum += ot_log(ot_norm(image + (ulong(y) * p.width + x) * 3), p.k);
        }
    }
    const float m = sum / float((y1 - y0) * (x1 - x0));
    plane[gid.y * p.small_width + gid.x] = float2(m, m * m);
}

// 個数で正規化した箱平均（縦か横の 1 回）
kernel void output_tonemap_box(
    const device float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant OutputTonemapParams& p [[buffer(2)]],
    constant uint& vertical [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const int n = vertical ? p.small_height : p.small_width;
    const int step = vertical ? p.small_width : 1;
    const int i = vertical ? gid.y : gid.x;
    const int r = p.radius;
    const int lo = max(i - r, 0), hi = min(i + r + 1, n);
    const int index = gid.y * p.small_width + gid.x;
    float2 sum = 0.0f;
    for (int j = lo; j < hi; ++j) {
        sum += src[index + (j - i) * step];
    }
    dst[index] = sum / float(hi - lo);
}

kernel void output_tonemap_ab(
    const device float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant OutputTonemapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint index = gid.y * p.small_width + gid.x;
    const float mean = src[index].x;
    const float var_ = max(src[index].y - mean * mean, 0.0f);
    const float a = var_ / (var_ + p.eps);
    dst[index] = float2(a, (1.0f - a) * mean);
}

kernel void output_tonemap_apply(
    const device float2* plane [[buffer(0)]],
    device float* image [[buffer(1)]],
    constant OutputTonemapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // 画素中心をそろえた双線形
    const uint sw = p.small_width, sh = p.small_height;
    const float ty = min(max((gid.y + 0.5f) / p.down - 0.5f, 0.0f), float(sh - 1));
    const float tx = min(max((gid.x + 0.5f) / p.down - 0.5f, 0.0f), float(sw - 1));
    const uint y0 = min(uint(ty), sh >= 2 ? sh - 2 : 0), y1 = min(y0 + 1, sh - 1);
    const uint x0 = min(uint(tx), sw >= 2 ? sw - 2 : 0), x1 = min(x0 + 1, sw - 1);
    const float fy = ty - y0, fx = tx - x0;
    const float2 left = plane[y0 * sw + x0] + (plane[y1 * sw + x0] - plane[y0 * sw + x0]) * fy;
    const float2 right = plane[y0 * sw + x1] + (plane[y1 * sw + x1] - plane[y0 * sw + x1]) * fy;
    const float2 ab = left + (right - left) * fx;

    device float* px = image + (ulong(gid.y) * p.width + gid.x) * 3;
    const float n = ot_norm(px);
    const float l = ot_log(n, p.k);
    const float base = l - p.alpha * (l - (ab.x * l + ab.y));
    const float bh = max(exp2(base), p.k);
    const float kappa = ot_curve(bh, p);
    // kappa == bh と np == n は割らずに 1 にする（暗部をビット一致に保つ）
    const float n1 = kappa == bh ? n : n * (kappa / bh);
    const float np = ot_shoulder(n1, kappa, p.white);
    const float gain = (n > 0.0f && np != n) ? np / n : 1.0f;
    for (int c = 0; c < 3; ++c) {
        px[c] = min(ot_sanitize(px[c]) * gain, 1.0f);
    }
}
