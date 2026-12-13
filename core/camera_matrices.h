//
// camera_matrices.h
// LibRaw Enhanced - Camera Color Matrix Management
// Output colour matrices built from LibRaw's imgdata.color.rgb_cam
//

#pragma once

#include <cstring>

namespace libraw_enhanced {

// Camera matrix computation result
struct ColorTransformMatrix {
    float transform[3][4];  // Final camera->output color space matrix
    bool valid;
    
    ColorTransformMatrix() : valid(false) {
        memset(transform, 0, sizeof(transform));
    }

    void set_default() {
        transform[0][0] = 1.0f; transform[0][1] = 0.0f; transform[0][2] = 0.0f; transform[0][3] = 0.0f;
        transform[1][0] = 0.0f; transform[1][1] = 1.0f; transform[1][2] = 0.0f; transform[1][3] = 0.0f;
        transform[2][0] = 0.0f; transform[2][1] = 0.0f; transform[2][2] = 1.0f; transform[2][3] = 0.0f;
        valid = true;
    }
};

// Camera -> output colour space, as LibRaw convert_to_rgb() builds out_cam:
// out_rgb[color_space] * rgb_cam.  rgb_cam is imgdata.color.rgb_cam (camera ->
// linear sRGB, already reflecting adobe_coeff / DNG matrices), so a neutral
// (1,1,1) stays (1,1,1).  color_space follows ColorSpace (1..8, not Raw).
ColorTransformMatrix compute_output_transform(const float rgb_cam[3][4], int color_space);

// Camera -> XYZ normalised by the D65 white, as LibRaw's xyz_cam used by the
// X-Trans demosaic.
ColorTransformMatrix compute_xyz_cam(const float rgb_cam[3][4]);

} // namespace libraw_enhanced
