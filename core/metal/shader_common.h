//
// shader_common.h
// LibRaw Enhanced - Common Metal definitions and utilities
//

#ifndef SHADER_COMMON_H
#define SHADER_COMMON_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#include <simd/simd.h>
#define CONSTANT constant
#define STATIC_CONSTANT constant
using namespace metal;
#else
#include <cstdint>
#include <algorithm> // Required for std::min and std::max
#define CONSTANT const
#define STATIC_CONSTANT static const
using namespace std;
#endif

STATIC_CONSTANT uint32_t bayer_to3[4] = {0, 1, 2, 1}; // Maps Bayer filter to RGBG

inline uint32_t fcol_bayer_native(uint32_t row, uint32_t col, uint32_t filters) {
    return filters >> (((row << 1 & 14) | (col & 1)) << 1) & 3;
}

inline uint32_t fcol_bayer(uint32_t row, uint32_t col, uint32_t filters) {
    return bayer_to3[fcol_bayer_native(row, col, filters)];
}

inline uint32_t fcol_xtrans(uint32_t row, uint32_t col, CONSTANT char xtrans[6][6]) {
    return xtrans[(row + 6) % 6][(col + 6) % 6];
}

template<typename T, typename U, typename V>
inline T ulim_generic(T val, U upper, V lower) {
    if (val > upper) return static_cast<T>(upper);
    if (val < lower) return static_cast<T>(lower);
    return val;
}

template<typename T>
inline T SQR(T x) {
    return x * x;
}

template<typename T>
inline T LIM(T val, T low, T high) {
    return max(low, min(val, high));
}

template<typename T>
inline T median(T a, T b, T c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    if (a > b) { float t = a; a = b; b = t; }
    return b;
//    return std::max(std::min(a, b), std::min(std::max(a, b), c));
}

// ---------------------------------------------------------------------------
// Defringe correction target (docs/chroma-correction-v2-design.md section 10.3).
// Shared by CPUAccelerator::defringe and core/metal/defringe.metal so that both
// backends use the same constants.  The target of the correction is the colour
// expected at the pixel's brightness between the colours on the two sides of
// the luminance edge (a linear mix); only the target uses these, never the
// detection.
// ---------------------------------------------------------------------------
// Sigma (px) of the blur applied to the guide signal before its Sobel gradient
// gives the edge direction.
#define DEFRINGE_TARGET_DIR_SIGMA 1.5f
// Gradient magnitude (of the blurred guide signal, units of sqrt(G/reference))
// below which the edge direction is undefined: the old target is used.
#define DEFRINGE_TARGET_FLAT_GRAD 1e-6f
// Distance (px, capped at the defringe radius) of the two side colours from the
// pixel, along the edge normal.
#define DEFRINGE_TARGET_SIDE_DIST 5.0f
// The two sides must differ in G by more than this fraction of the brighter
// side, otherwise the mix position is undefined: the old target is used.
#define DEFRINGE_TARGET_EDGE_MIN 0.05f
// Distance (log ratio units) from the expected colour within which a pixel is
// kept as is; the target moves to the expected colour over the next TOL.
#define DEFRINGE_TARGET_TOL 0.04f

#endif // SHADER_COMMON_H