//
// camera_matrices.cpp
// LibRaw Enhanced - Camera Color Matrix Management
// Output colour matrices built from LibRaw's imgdata.color.rgb_cam
//

#include "camera_matrices.h"

namespace libraw_enhanced {

namespace {

// sRGB(D65, linear) -> XYZ (LibRaw_constants::xyz_rgb)
constexpr double xyz_rgb[3][3] = {
    {0.4124564, 0.3575761, 0.1804375},
    {0.2126729, 0.7151522, 0.0721750},
    {0.0193339, 0.1191920, 0.9503041}};

constexpr double d65_white[3] = {0.95047, 1.0, 1.08883};

// sRGB(D65, linear) -> linear output colour space, indexed by ColorSpace.
// Entries 1-5, 7 and 8 are LibRaw's out_rgb tables (every row sums to 1, so
// neutral stays neutral).  Index 0 (Raw) is unused.
// 6 (ACEScg, AP1) is not in LibRaw: it is AP1 from XYZ (D60) combined with
// Bradford D65->D60 and xyz_rgb, rounded to 6 digits.
constexpr double out_rgb[][3][3] = {
    {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
    // 1: sRGB
    {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
    // 2: Adobe RGB (1998)
    {{0.715146, 0.284856, 0.000000},
     {0.000000, 1.000000, 0.000000},
     {0.000000, 0.041166, 0.958839}},
    // 3: Wide Gamut RGB (D65)
    {{0.593087, 0.404710, 0.002206},
     {0.095413, 0.843149, 0.061439},
     {0.011621, 0.069091, 0.919288}},
    // 4: ProPhoto RGB (D65)
    {{0.529317, 0.330092, 0.140588},
     {0.098368, 0.873465, 0.028169},
     {0.016879, 0.117663, 0.865457}},
    // 5: XYZ
    {{0.4124564, 0.3575761, 0.1804375},
     {0.2126729, 0.7151522, 0.0721750},
     {0.0193339, 0.1191920, 0.9503041}},
    // 6: ACEScg (AP1)
    {{0.613161, 0.339470, 0.047369},
     {0.070205, 0.916348, 0.013447},
     {0.020623, 0.109584, 0.869793}},
    // 7: Display P3 (D65)
    {{0.822488, 0.177511, 0.000000},
     {0.033200, 0.966800, 0.000000},
     {0.017089, 0.072411, 0.910499}},
    // 8: Rec.2020
    {{0.627452, 0.329249, 0.043299},
     {0.069109, 0.919531, 0.011360},
     {0.016398, 0.088030, 0.895572}},
};

// The pipeline holds three channels, so only the first three camera columns
// are used (a fourth column of rgb_cam is dropped, not added as an offset).
ColorTransformMatrix multiply(const double m[3][3], const float rgb_cam[3][4]) {
    ColorTransformMatrix result;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double sum = 0.0;
            for (int k = 0; k < 3; k++) {
                sum += m[i][k] * rgb_cam[k][j];
            }
            result.transform[i][j] = static_cast<float>(sum);
        }
    }
    result.valid = true;
    return result;
}

} // namespace

ColorTransformMatrix compute_output_transform(const float rgb_cam[3][4], int color_space) {
    if (color_space < 1 || color_space > 8) {
        color_space = 1; // Default to sRGB
    }
    return multiply(out_rgb[color_space], rgb_cam);
}

ColorTransformMatrix compute_xyz_cam(const float rgb_cam[3][4]) {
    ColorTransformMatrix result = multiply(xyz_rgb, rgb_cam);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            result.transform[i][j] = static_cast<float>(result.transform[i][j] / d65_white[i]);
        }
    }
    return result;
}

} // namespace libraw_enhanced
