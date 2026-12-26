//
// gpu_accelerator.mm
// LibRaw Enhanced - True GPU Metal Accelerator Implementation
//

#include "gpu_accelerator.h"
#include "accelerator.h"
#include "metal/shader_types.h"
#include "metal/shader_common.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <dlfcn.h>
#include <stdlib.h>
#include <unistd.h>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <cstring>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <simd/simd.h>
using namespace simd;
#endif

namespace libraw_enhanced {

namespace {

// Directory holding the Metal shader sources, as an absolute path (empty if not found).
// Resolved once per process: relative to this binary first, so the cwd does not matter.
const std::string& shader_dir() {
    static const std::string dir = [] {
        std::vector<std::string> candidates;
        Dl_info info;
        if (dladdr(reinterpret_cast<const void*>(&shader_dir), &info) && info.dli_fname) {
            const std::string binary = info.dli_fname;
            const std::string here = binary.substr(0, binary.find_last_of('/'));
            candidates = {here + "/metal",            // installed package
                          here + "/../core/metal"};   // in-tree build
        }
        // Last resort: the old cwd-relative search.
        for (const char* p : {"metal", "core/metal", "../core/metal", "../../core/metal"}) {
            candidates.push_back(p);
        }
        for (const auto& c : candidates) {
            char resolved[PATH_MAX];
            if (::realpath(c.c_str(), resolved) &&
                ::access((std::string(resolved) + "/shader_types.h").c_str(), R_OK) == 0) {
                return std::string(resolved);
            }
        }
        char cwd[1024] = {0};
        if (!getcwd(cwd, sizeof(cwd))) std::strcpy(cwd, "<unknown>");
        std::cerr << "[SHADER] WARNING: Metal shader sources not found. GPU stages that need them "
                     "run on CPU and results may differ. (cwd=" << cwd << ") searched:";
        for (const auto& c : candidates) std::cerr << " " << c;
        std::cerr << std::endl;
        return std::string();
    }();
    return dir;
}

// Per-stage shader errors: silent when the single warning above already explains them.
std::ostream& shader_err() {
    static std::ostream null_stream(nullptr);
    return shader_dir().empty() ? null_stream : std::cerr;
}

} // namespace

class GPUAccelerator::Impl {
public:
    Impl() : initialized(false) {}

    bool initialized;
    std::string device_info = "Apple Silicon GPU";

#ifdef __OBJC__
    id<MTLDevice> device;
    id<MTLCommandQueue> command_queue;
    id<MTLLibrary> library;
#endif
};

GPUAccelerator::GPUAccelerator() : pimpl_(std::make_unique<Impl>()) {}
GPUAccelerator::~GPUAccelerator() = default;

bool GPUAccelerator::initialize() {    
#ifdef __OBJC__
    @autoreleasepool {
        std::cout << "🚀 Initializing GPU..." << std::endl;
        pimpl_->device = MTLCreateSystemDefaultDevice();
        if (!pimpl_->device) {
            std::cout << "❌ FAILED: MTLCreateSystemDefaultDevice() returned nil." << std::endl;
            return false;
        }
        std::cout << "📋 Metal device created: " << [[pimpl_->device name] UTF8String] << std::endl;
        
        pimpl_->command_queue = [pimpl_->device newCommandQueue];
        if (!pimpl_->command_queue) {
            std::cout << "❌ FAILED: newCommandQueue() returned nil." << std::endl;
            return false;
        }
        std::cout << "📋 Command queue created." << std::endl;
        
        // ==== Production diagnostic banner ====
        // Logs device capabilities, working-set caps, cwd, and resolved
        // shader directories.  When users report "works in dev, crashes
        // in prod", this single banner usually identifies the cause.
        {
            id<MTLDevice> dev = pimpl_->device;
            char cwd[1024] = {0};
            if (!getcwd(cwd, sizeof(cwd))) std::strcpy(cwd, "<unknown>");
            const uint64_t maxBuf  = (uint64_t)[dev maxBufferLength];
            const uint64_t recSet  = (uint64_t)[dev recommendedMaxWorkingSetSize];
            std::cout << "[GPU INIT] device=" << [[dev name] UTF8String]
                      << " unified=" << (int)[dev hasUnifiedMemory]
                      << " lowPower=" << (int)[dev isLowPower]
                      << " maxBuffer_MB=" << (maxBuf >> 20)
                      << " recommendedMaxWorkingSet_MB=" << (recSet >> 20)
                      << std::endl;
            std::cout << "[GPU INIT] cwd=" << cwd << std::endl;
            const std::string& dir_found = shader_dir();
            std::cout << "[GPU INIT] shader_dir="
                      << (dir_found.empty() ? "NOT FOUND" : dir_found) << std::endl;
        }

        pimpl_->initialized = true;
        std::cout << "✅ GPU Initialization SUCCESSFUL." << std::endl;
        return true;
    }
#else
    return false;
#endif
}

bool GPUAccelerator::is_available() const {
    return pimpl_->initialized;
}

std::string GPUAccelerator::get_device_info() const {
    return pimpl_->device_info;
}

//===================================================================
// Demosaic Bayer Liner
//===================================================================

bool GPUAccelerator::demosaic_bayer_linear(const ImageBufferFloat& raw_buffer, ImageBufferFloat& rgb_buffer, uint32_t filters, float maximum_value) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    
    // 遅延ローディングでパイプライン取得
    id<MTLComputePipelineState> bayer_linear_pipeline = get_pipeline("demosaic_bayer_linear");
    id<MTLComputePipelineState> bayer_border_pipeline = get_pipeline("demosaic_bayer_border");
    if (!bayer_linear_pipeline || !bayer_border_pipeline) {
        shader_err() << "❌ Failed to get bayer linear pipelines" << std::endl;
        return false;
    }
    
    @autoreleasepool {
        const auto width = raw_buffer.width, height = raw_buffer.height, pixel_count = width * height;
        
        // Prepare raw data
        std::vector<float> raw_gpu_data(pixel_count);
#ifdef _OPENMP
        #pragma omp parallel for
#endif
        for (size_t i = 0; i < pixel_count; i++) {
            size_t r = i / width, c = i % width;
            uint32_t color_idx = fcol_bayer(r, c, filters);
            raw_gpu_data[i] = raw_buffer.image[i][color_idx];
        }

        // Create Metal buffers
        id<MTLBuffer> raw_metal_buffer = [pimpl_->device newBufferWithBytesNoCopy:raw_gpu_data.data() 
                                                            length:pixel_count * sizeof(float) 
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        id<MTLBuffer> rgb_metal_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_buffer.image[0][0] 
                                                            length:pixel_count * 3 * sizeof(float) 
                                                            options:MTLResourceStorageModeShared 
                                                            deallocator:nil];
        
        DemosaicBayerParams params = {
            (uint32_t)width,
            (uint32_t)height,
            1,
            maximum_value,
            filters,
        };
        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytesNoCopy:&params 
                                                            length:sizeof(params) 
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        // Execute pipeline
        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        
        MTLSize grid_size = MTLSizeMake(width, height, 1);
        MTLSize threadgroup_size = MTLSizeMake(16, 16, 1);

        [encoder setComputePipelineState:bayer_linear_pipeline];
        [encoder setBuffer:raw_metal_buffer offset:0 atIndex:0];
        [encoder setBuffer:rgb_metal_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];        
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [encoder setComputePipelineState:bayer_border_pipeline];
        [encoder setBuffer:rgb_metal_buffer offset:0 atIndex:0];
        [encoder setBuffer:params_buffer offset:0 atIndex:1];
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;
        
        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// Demosaic Bayer AMaZE
//===================================================================

bool GPUAccelerator::demosaic_bayer_amaze(const ImageBufferFloat& raw_buffer, ImageBufferFloat& rgb_buffer, uint32_t filters, const float (&cam_mul)[4], float maximum_value) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    
    // 遅延ローディングでパイプライン取得
    id<MTLComputePipelineState> bayer_amaze_pipeline = get_pipeline("demosaic_bayer_amaze");
    id<MTLComputePipelineState> bayer_border_pipeline = get_pipeline("demosaic_bayer_border");
    if (!bayer_amaze_pipeline || !bayer_border_pipeline) {
        shader_err() << "❌ Failed to get bayer amaze pipelines" << std::endl;
        return false;
    }
    
    @autoreleasepool {
        const auto width = raw_buffer.width, height = raw_buffer.height, pixel_count = width * height;

        const size_t AMAZE_TS_CONST = 160;
        const size_t TILE_PIXELS = AMAZE_TS_CONST * AMAZE_TS_CONST;
        const size_t TILE_PIXELS_HALF = AMAZE_TS_CONST * (AMAZE_TS_CONST);

        const int TS_STEP = AMAZE_TS_CONST - 32;
        int tiles_x = ((int)width + 16 + TS_STEP - 1) / TS_STEP;
        int tiles_y = ((int)height + 16 + TS_STEP - 1) / TS_STEP;
        size_t total_tiles = tiles_x * tiles_y;

        // 中間バッファを total_tiles 分のサイズで確保
        size_t total_tile_pixels = total_tiles * TILE_PIXELS;
        size_t total_tile_pixels_half = total_tiles * TILE_PIXELS_HALF;

        // Owned Metal buffers — avoids newBufferWithBytesNoCopy page-alignment
        // requirement.  Fill raw input directly into the Metal Shared buffer to
        // skip an intermediate std::vector copy.
        id<MTLBuffer> raw_metal_buffer = [pimpl_->device newBufferWithLength:pixel_count * sizeof(float4)
                                                            options:MTLResourceStorageModeShared];
        if (!raw_metal_buffer) return false;
        {
            float4* raw_ptr = (float4*)[raw_metal_buffer contents];
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < pixel_count; i++) {
                raw_ptr[i] = { raw_buffer.image[i][0], raw_buffer.image[i][1],
                               raw_buffer.image[i][2], raw_buffer.image[i][1] };
            }
        }

        id<MTLBuffer> rgb_metal_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_buffer.image[0][0]
                                                            length:pixel_count * 3 * sizeof(float)
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        if (!rgb_metal_buffer) return false;

        // Basic processing buffers
        id<MTLBuffer> rgbgreen_buf   = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> delhvsqsum_buf = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dirwts0_buf    = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dirwts1_buf    = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> vcd_buf        = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> hcd_buf        = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];  // デバッグのためSharedに変更
        id<MTLBuffer> vcdalt_buf     = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> hcdalt_buf     = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> cddiffsq_buf   = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dgintv_buf     = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dginth_buf     = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];
                
        // Note: rbm=vcd, rbp=hcd, rbint=dirwts0, pmwt=dirwts1 (buffer aliasing in Metal shader)
        
        // Existing half-size buffers
        id<MTLBuffer> hvwt_buf       = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dgrbsq1m_buf   = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dgrbsq1p_buf   = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> nyquist_buf    = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(unsigned char) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> nyquist2_buf   = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(unsigned char) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> nyqutest_buf   = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(unsigned char) options:MTLResourceStorageModePrivate];

        // CPU-equivalent processing buffers (half-size)
        id<MTLBuffer> delp_buf       = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> delm_buf       = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(float) options:MTLResourceStorageModePrivate];
        
        // CPU版完全同等: Dgrb0は専用バッファ、Dgrb1はhcdバッファを再利用
        id<MTLBuffer> Dgrb0_buf      = [pimpl_->device newBufferWithLength:total_tile_pixels_half * sizeof(float) options:MTLResourceStorageModePrivate]; // G-R difference
        // Note: Dgrb1はhcdバッファを再利用するため、専用バッファは作成しない（CPU版 Line 1450: float* Dgrb1 = hcd;）

        id<MTLBuffer> cfa            = [pimpl_->device newBufferWithLength:total_tile_pixels * sizeof(float) options:MTLResourceStorageModePrivate];

        // Calculate dynamic clipping thresholds from cam_mul (same as CPU implementation)
        float max_mul = std::max({cam_mul[0], cam_mul[2]});
        float min_mul = std::min({cam_mul[0], cam_mul[2]});
        float initialGain = (min_mul > 1e-6f) ? (max_mul / min_mul) : 1.0f;
        float clip_pt = 1.0f / initialGain;
        float clip_pt8 = 0.8f / initialGain;

        DemosaicBayerParams params = { 
            (uint32_t)width, 
            (uint32_t)height, 
            4,
            maximum_value,
            filters,
            {(uint32_t)tiles_x, (uint32_t)tiles_y},
            clip_pt,
            clip_pt8
        };        
        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytes:&params
                                                            length:sizeof(params)
                                                            options:MTLResourceStorageModeShared];
        if (!params_buffer) return false;

        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];

        MTLSize grid = MTLSizeMake(tiles_x, tiles_y, 1);
        MTLSize group = MTLSizeMake(4, 4, 1);

        [encoder setComputePipelineState:bayer_amaze_pipeline];
        [encoder setBuffer:raw_metal_buffer offset:0 atIndex:0];
        [encoder setBuffer:rgb_metal_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];
        [encoder setBuffer:rgbgreen_buf offset:0 atIndex:3];
        [encoder setBuffer:delhvsqsum_buf offset:0 atIndex:4];
        [encoder setBuffer:dirwts0_buf offset:0 atIndex:5];
        [encoder setBuffer:dirwts1_buf offset:0 atIndex:6];
        [encoder setBuffer:vcd_buf offset:0 atIndex:7];
        [encoder setBuffer:hcd_buf offset:0 atIndex:8];
        [encoder setBuffer:vcdalt_buf offset:0 atIndex:9];
        [encoder setBuffer:hcdalt_buf offset:0 atIndex:10];
        [encoder setBuffer:cddiffsq_buf offset:0 atIndex:11];
        [encoder setBuffer:hvwt_buf offset:0 atIndex:12];
        [encoder setBuffer:dgintv_buf offset:0 atIndex:13];
        [encoder setBuffer:dginth_buf offset:0 atIndex:14];
        [encoder setBuffer:dgrbsq1m_buf offset:0 atIndex:15];
        [encoder setBuffer:dgrbsq1p_buf offset:0 atIndex:16];
        [encoder setBuffer:nyquist_buf offset:0 atIndex:17];
        [encoder setBuffer:nyquist2_buf offset:0 atIndex:18];        
        [encoder setBuffer:nyqutest_buf offset:0 atIndex:19];        
        [encoder setBuffer:delp_buf offset:0 atIndex:20];
        [encoder setBuffer:delm_buf offset:0 atIndex:21];
        [encoder setBuffer:Dgrb0_buf offset:0 atIndex:22]; // G-R difference buffer
        [encoder setBuffer:cfa offset:0 atIndex:23];
        [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [encoder setComputePipelineState:bayer_border_pipeline];
        [encoder setBuffer:rgb_metal_buffer offset:0 atIndex:0];
        [encoder setBuffer:params_buffer offset:0 atIndex:1];
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;

        // GPU wrote directly into rgb_buffer.image via newBufferWithBytesNoCopy — no memcpy needed.

        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// Demosaic X-Trans 1pass
//===================================================================

bool GPUAccelerator::demosaic_xtrans_1pass(const ImageBufferFloat& raw_buffer, ImageBufferFloat& rgb_buffer, const char (&xtrans)[6][6], const float (&color_matrix)[3][4], float maximum_value) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    
    // 遅延ローディングでパイプライン取得
    id<MTLComputePipelineState> xtrans_1pass_pipeline = get_pipeline("demosaic_xtrans_1pass");
    id<MTLComputePipelineState> xtrans_border_pipeline = get_pipeline("demosaic_xtrans_border");
    if (!xtrans_1pass_pipeline || !xtrans_border_pipeline) {
        shader_err() << "❌ Failed to get X-Trans 1pass pipelines" << std::endl;
        return false;
    }
    
    @autoreleasepool {
        const auto width = raw_buffer.width, height = raw_buffer.height, pixel_count = width * height;

        // Owned Metal buffers — no page-alignment dependency.
        id<MTLBuffer> raw_metal_buffer = [pimpl_->device newBufferWithLength:pixel_count * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
        if (!raw_metal_buffer) return false;
        {
            float* raw_ptr = (float*)[raw_metal_buffer contents];
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < pixel_count; ++i) {
                size_t r = i / width, c = i % width;
                raw_ptr[i] = raw_buffer.image[i][fcol_xtrans(r, c, xtrans)];
            }
        }

        id<MTLBuffer> rgb_metal_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_buffer.image[0][0]
                                                            length:pixel_count * 3 * sizeof(float)
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        if (!rgb_metal_buffer) return false;

        // Prepare XTrans parameters
        DemosaicXTransParams params = {
            (uint32_t)width,
            (uint32_t)height,
            1u,
            maximum_value
        };
        std::memcpy(params.xtrans, xtrans, sizeof(params.xtrans));
        
        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytes:&params
                                                            length:sizeof(params)
                                                            options:MTLResourceStorageModeShared];

        // Execute pipelines
        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];

        MTLSize grid_size = MTLSizeMake(width, height, 1);
        MTLSize threadgroup_size = MTLSizeMake(16, 16, 1);

        // First do border interpolation
        [encoder setComputePipelineState:xtrans_border_pipeline];
        [encoder setBuffer:raw_metal_buffer offset:0 atIndex:0];
        [encoder setBuffer:rgb_metal_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Then do 1-pass demosaic
        [encoder setComputePipelineState:xtrans_1pass_pipeline];
        [encoder setBuffer:raw_metal_buffer offset:0 atIndex:0];
        [encoder setBuffer:rgb_metal_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];        
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;

        // GPU wrote directly into rgb_buffer.image via newBufferWithBytesNoCopy — no memcpy needed.

        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// Demosaic X-Trans 3pass
//===================================================================

bool GPUAccelerator::demosaic_xtrans_3pass(const ImageBufferFloat& raw_buffer,
                                          ImageBufferFloat& rgb_buffer,
                                          const char (&xtrans)[6][6],
                                          const float (&color_matrix)[3][4],
                                          float maximum_value) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    
    // 遅延ローディングでパイプライン取得
    id<MTLComputePipelineState> xtrans_3pass_pipeline = get_pipeline("demosaic_xtrans_3pass");
    id<MTLComputePipelineState> xtrans_border_pipeline = get_pipeline("demosaic_xtrans_border");
    if (!xtrans_3pass_pipeline || !xtrans_border_pipeline) {
        shader_err() << "❌ Failed to get X-Trans 3pass pipelines" << std::endl;
        return false;
    }
    
    @autoreleasepool {
        const auto width = raw_buffer.width, height = raw_buffer.height, pixel_count = width * height;

        constexpr int ts = XTRANS_3PASS_TS;

        // Owned Metal buffers — no page-alignment dependency.
        id<MTLBuffer> raw_metal_buffer = [pimpl_->device newBufferWithLength:pixel_count * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
        if (!raw_metal_buffer) return false;
        {
            float* raw_ptr = (float*)[raw_metal_buffer contents];
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < pixel_count; ++i) {
                size_t r = i / width, c = i % width;
                raw_ptr[i] = raw_buffer.image[i][fcol_xtrans(r, c, xtrans)];
            }
        }

        id<MTLBuffer> rgb_metal_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_buffer.image[0][0]
                                                            length:pixel_count * 3 * sizeof(float)
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        if (!rgb_metal_buffer) return false;

        // ワークスペースバッファ
        size_t tile_count_x = (width + (ts - 16) - 1) / (ts - 16);
        size_t tile_count_y = (height + (ts - 16) - 1) / (ts - 16);
        size_t tile_count = tile_count_x * tile_count_y;
                
        // allhexデータ計算
        short allhex_data[2][3][3][8];
        uint16_t sgrow = 0, sgcol = 0;
        
        auto isgreen = [&](int row, int col) -> bool {
            return (xtrans[row % 3][col % 3] & 1) != 0;
        };
        
        constexpr short orth[12] = { 1, 0, 0, 1, -1, 0, 0, -1, 1, 0, 0, 1 };
        constexpr short patt[2][16] = {
            { 0, 1, 0, -1, 2, 0, -1, 0, 1, 1, 1, -1, 0, 0, 0, 0 },
            { 0, 1, 0, -2, 1, 0, -2, 0, 1, 1, -2, -2, 1, -1, -1, 1 }
        };
        
        // NOTE: OMP removed intentionally.  This 3×3 loop (9 iterations) fills
        // sgrow/sgcol with the single matching (row,col) pair.  Parallelising it
        // would be a data race on sgrow/sgcol (multiple threads writing the same
        // shared variables without synchronisation).  The loop is tiny so there
        // is no performance benefit anyway.
        for (int row = 0; row < 3; row++) {
            for (int col = 0; col < 3; col++) {
                int gint = isgreen(row, col) ? 1 : 0;
                
                for (int ng = 0, d = 0; d < 10; d += 2) {
                    if (isgreen(row + orth[d] + 6, col + orth[d + 2] + 6)) {
                        ng = 0;
                    } else {
                        ng++;
                    }
                    
                    if (ng == 4) {
                        sgrow = row;
                        sgcol = col;
                    }
                    
                    if (ng == gint + 1) {
                        for (int c = 0; c < 8; c++) {
                            int v = orth[d] * patt[gint][c * 2] + orth[d + 1] * patt[gint][c * 2 + 1];
                            int h = orth[d + 2] * patt[gint][c * 2] + orth[d + 3] * patt[gint][c * 2 + 1];
                            allhex_data[0][row][col][c ^ (gint * 2 & d)] = h + v * width;
                            allhex_data[1][row][col][c ^ (gint * 2 & d)] = h + v * ts;
                        }
                    }
                }
            }
        }
        
        // Use newBufferWithBytes for all small/stack-allocated data — these are
        // never page-aligned so newBufferWithBytesNoCopy would always return nil.
        id<MTLBuffer> allhex_buffer = [pimpl_->device newBufferWithBytes:allhex_data
                                                            length:sizeof(allhex_data)
                                                            options:MTLResourceStorageModeShared];
        if (!allhex_buffer) return false;

        vector_uint2 sg_coords = {sgrow, sgcol};
        id<MTLBuffer> sg_coords_buffer = [pimpl_->device newBufferWithBytes:&sg_coords
                                                            length:sizeof(sg_coords)
                                                            options:MTLResourceStorageModeShared];
        if (!sg_coords_buffer) return false;

        // XYZ_CAMマトリクス準備
        float xyz_cam[3][3];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                xyz_cam[i][j] = color_matrix[i][j];
            }
        }
        id<MTLBuffer> xyz_cam_buffer = [pimpl_->device newBufferWithBytes:xyz_cam
                                                            length:sizeof(xyz_cam)
                                                            options:MTLResourceStorageModeShared];
        if (!xyz_cam_buffer) return false;

        // cbrt LUT準備 — fill owned Metal buffer directly to skip vector copy
        constexpr int table_size = 1<<16;
        id<MTLBuffer> cbrt_lut_buffer = [pimpl_->device newBufferWithLength:table_size * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
        if (!cbrt_lut_buffer) return false;
        {
            float* lut_ptr = (float*)[cbrt_lut_buffer contents];
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (int i = 0; i < table_size; i++) {
                double r = i / static_cast<double>(table_size - 1);
                lut_ptr[i] = static_cast<float>(r > (216.0/24389.0) ? std::cbrt(r) : (24389.0/27.0 * r + 16.0) / 116.0);
            }
        }

        // XTransパラメータ準備
        DemosaicXTransParams params = {
            (uint32_t)width,
            (uint32_t)height,
            8u,
            maximum_value,
            {},  // xtrans will be copied below
            0    // use_cielab = 0 (YPbPr mode by default)
        };
        std::memcpy(params.xtrans, xtrans, sizeof(params.xtrans));

        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytes:&params
                                                            length:sizeof(params)
                                                            options:MTLResourceStorageModeShared];
        if (!params_buffer) return false;

        id<MTLBuffer> tile_data_buffer = [pimpl_->device newBufferWithLength:tile_count * sizeof(XTrans3passTile)
                                                            options:MTLResourceStorageModePrivate];

        // パイプライン実行 - 新しい遅延ロード方式使用
        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];

        // スレッドグループサイズ計算
        MTLSize grid_size = MTLSizeMake(tile_count_x, tile_count_y, 1);
        MTLSize threadgroup_size = MTLSizeMake(4, 4, 1);
 
        [encoder setComputePipelineState:xtrans_3pass_pipeline];
        [encoder setBuffer:raw_metal_buffer offset:0 atIndex:0];
        [encoder setBuffer:rgb_metal_buffer offset:0 atIndex:1];
        [encoder setBuffer:cbrt_lut_buffer offset:0 atIndex:2];
        [encoder setBuffer:allhex_buffer offset:0 atIndex:3];
        [encoder setBuffer:sg_coords_buffer offset:0 atIndex:4];
        [encoder setBuffer:xyz_cam_buffer offset:0 atIndex:5];
        [encoder setBuffer:tile_data_buffer offset:0 atIndex:6];        
        [encoder setBuffer:params_buffer offset:0 atIndex:7];
        [encoder dispatchThreadgroups:grid_size threadsPerThreadgroup:threadgroup_size];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        
        [encoder setComputePipelineState:xtrans_border_pipeline];
        [encoder setBuffer:raw_metal_buffer offset:0 atIndex:0];
        [encoder setBuffer:rgb_metal_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;

        // GPU wrote directly into rgb_buffer.image via newBufferWithBytesNoCopy — no memcpy needed.

        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// Apply White Balance
//===================================================================

bool GPUAccelerator::apply_white_balance(const ImageBuffer& raw_buffer,
                        ImageBufferFloat& rgb_buffer,
                        const float wb_multipliers[4],
                        uint32_t filters,
                        const char xtrans[6][6]) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    
    // 遅延ローディングでパイプライン取得
    id<MTLComputePipelineState> apply_white_balance_pipeline = get_pipeline((filters == FILTERS_XTRANS)? "apply_white_balance_xtrans" : "apply_white_balance_bayer");
    if (!apply_white_balance_pipeline) {
        shader_err() << "❌ Failed to get apply white balance pipeline" << std::endl;
        return false;
    }
    
    @autoreleasepool {
        size_t pixel_count = raw_buffer.width * raw_buffer.height;
        
        id<MTLBuffer> input_buffer = [pimpl_->device newBufferWithBytesNoCopy:&raw_buffer.image[0][0]
                                                                length:pixel_count * 4 * sizeof(uint16_t)
                                                                options:MTLResourceStorageModeShared
                                                                deallocator:nil];
        
        id<MTLBuffer> output_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_buffer.image[0][0]
                                                                length:pixel_count * 3 * sizeof(float)
                                                                options:MTLResourceStorageModeShared
                                                                deallocator:nil];
        
        ApplyWhiteBalanceParams params = {
            static_cast<uint32_t>(rgb_buffer.width),
            static_cast<uint32_t>(rgb_buffer.height),
            {wb_multipliers[0], wb_multipliers[1], wb_multipliers[2], wb_multipliers[3]},
            filters,
        };
        memcpy(params.xtrans, xtrans, sizeof(params.xtrans));
        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytesNoCopy:&params
                                                                length:sizeof(params)
                                                                options:MTLResourceStorageModeShared
                                                                deallocator:nil];
        
        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        
        MTLSize grid_size = MTLSizeMake(rgb_buffer.width, rgb_buffer.height, 1);
        MTLSize thread_group_size = MTLSizeMake(16, 16, 1);

        [encoder setComputePipelineState:apply_white_balance_pipeline];
        [encoder setBuffer:input_buffer offset:0 atIndex:0];
        [encoder setBuffer:output_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];        
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:thread_group_size];
        [encoder endEncoding];
        
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;
        
        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// Convert Color Space
//===================================================================

bool GPUAccelerator::convert_color_space(const ImageBufferFloat& rgb_input,
                                        ImageBufferFloat& rgb_output,
                                        const float transform[3][4]) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    
    // 遅延ローディングでパイプライン取得
    id<MTLComputePipelineState> convert_color_space_pipeline = get_pipeline("convert_color_space");
    if (!convert_color_space_pipeline) {
        shader_err() << "❌ Failed to get convert color space pipeline" << std::endl;
        return false;
    }
     
    @autoreleasepool {
        size_t pixel_count = rgb_input.width * rgb_input.height;
        size_t buffer_size = pixel_count * 3 * sizeof(float);
        
        id<MTLBuffer> input_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_input.image[0][0]
                                                            length:buffer_size
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        id<MTLBuffer> output_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_output.image[0][0]
                                                            length:buffer_size
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        ConvertColorSpaceParams params = {
            static_cast<uint32_t>(rgb_input.width),
            static_cast<uint32_t>(rgb_input.height),
            {
                {transform[0][0], transform[0][1], transform[0][2], transform[0][3]},
                {transform[1][0], transform[1][1], transform[1][2], transform[1][3]},
                {transform[2][0], transform[2][1], transform[2][2], transform[2][3]},
            },
        };
        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytesNoCopy:&params
                                                            length:sizeof(params)
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        
        MTLSize grid_size = MTLSizeMake(rgb_input.width, rgb_input.height, 1);
        MTLSize thread_group_size = MTLSizeMake(16, 16, 1);

        [encoder setComputePipelineState:convert_color_space_pipeline];
        [encoder setBuffer:input_buffer offset:0 atIndex:0];
        [encoder setBuffer:output_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];        
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:thread_group_size];
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];        
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;
        
        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// Gamma Correct
//===================================================================

bool GPUAccelerator::gamma_correct(const ImageBufferFloat& rgb_input,
                                    ImageBufferFloat& rgb_output,
                                    float gamma_power,
                                    float gamma_slope,
                                    int output_color_space) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    
    // 遅延ローディングでパイプライン取得
    id<MTLComputePipelineState> gamma_correct_pipeline = get_pipeline("gamma_correct");
    if (!gamma_correct_pipeline) {
        shader_err() << "❌ Failed to get gamma correct pipeline" << std::endl;
        return false;
    }
    
    @autoreleasepool {
        size_t pixel_count = rgb_input.width * rgb_input.height;
        size_t buffer_size = pixel_count * 3 * sizeof(float);
        
        id<MTLBuffer> input_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_input.image[0][0]
                                                            length:buffer_size
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        id<MTLBuffer> output_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_output.image[0][0]
                                                            length:buffer_size
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        const GammaCurve curve = solve_gamma_curve(gamma_power, gamma_slope);
        GammaCorrectParams params = {
            static_cast<uint32_t>(rgb_input.width),
            static_cast<uint32_t>(rgb_input.height),
            gamma_power,
            gamma_slope,
            curve.x0,
            curve.a,
            static_cast<uint32_t>(output_color_space)
        };
        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytesNoCopy:&params
                                                            length:sizeof(params)
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        
        MTLSize grid_size = MTLSizeMake(rgb_input.width, rgb_input.height, 1);
        MTLSize thread_group_size = MTLSizeMake(16, 16, 1);

        [encoder setComputePipelineState:gamma_correct_pipeline];
        [encoder setBuffer:input_buffer offset:0 atIndex:0];
        [encoder setBuffer:output_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];        
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:thread_group_size];
        [encoder endEncoding];        

        [command_buffer commit];
        [command_buffer waitUntilCompleted];        
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;
        
        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// トーンマッピング
//===================================================================

bool GPUAccelerator::tone_mapping(const ImageBufferFloat& rgb_input,
                                ImageBufferFloat& rgb_output,
                                float after_scale) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    
    // 遅延ローディングでパイプライン取得
    id<MTLComputePipelineState> tone_mapping_pipeline = get_pipeline("tone_mapping");
    if (!tone_mapping_pipeline) {
        shader_err() << "❌ Failed to get tone mapping pipeline" << std::endl;
        return false;
    }
    
    @autoreleasepool {
        size_t pixel_count = rgb_input.width * rgb_input.height;
        size_t buffer_size = pixel_count * 3 * sizeof(float);
        
        id<MTLBuffer> input_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_input.image[0][0]
                                                            length:buffer_size
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        id<MTLBuffer> output_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_output.image[0][0]
                                                            length:buffer_size
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        ToneMappingParams params = {
            static_cast<uint32_t>(rgb_input.width),
            static_cast<uint32_t>(rgb_input.height),
            after_scale
        };
        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytesNoCopy:&params
                                                            length:sizeof(params)
                                                            options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        
        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        
        MTLSize grid_size = MTLSizeMake(rgb_input.width, rgb_input.height, 1);
        MTLSize thread_group_size = MTLSizeMake(16, 16, 1);

        [encoder setComputePipelineState:tone_mapping_pipeline];
        [encoder setBuffer:input_buffer offset:0 atIndex:0];
        [encoder setBuffer:output_buffer offset:0 atIndex:1];
        [encoder setBuffer:params_buffer offset:0 atIndex:2];        
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:thread_group_size];
        [encoder endEncoding];        

        [command_buffer commit];
        [command_buffer waitUntilCompleted];        
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;

        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// マイクロコントラスト
//===================================================================

bool GPUAccelerator::enhance_micro_contrast(const ImageBufferFloat& rgb_input,
                                            ImageBufferFloat& rgb_output,
                                            float threshold,
                                            float strength,
                                            float target_contrast,
                                            const float* mask) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;

    // Pipelines — separable 1D Gaussian (replaces MPSImageGaussianBlur so the
    // GPU output matches the CPU's analytical 9×9 Gaussian), plus the main
    // enhancement kernel.
    id<MTLComputePipelineState> blur_h_pipeline    = get_pipeline("enhance_micro_contrast", "emc_blur_h_from_packed3");
    id<MTLComputePipelineState> blur_h_sq_pipeline = get_pipeline("enhance_micro_contrast", "emc_blur_h_sq_from_packed3");
    id<MTLComputePipelineState> blur_v_pipeline    = get_pipeline("enhance_micro_contrast", "emc_blur_v");
    id<MTLComputePipelineState> enhance_micro_contrast_pipeline = get_pipeline("enhance_micro_contrast");
    if (!blur_h_pipeline || !blur_h_sq_pipeline || !blur_v_pipeline || !enhance_micro_contrast_pipeline) {
        shader_err() << "❌ Failed to get enhance micro contrast pipelines" << std::endl;
        return false;
    }

    @autoreleasepool {
        const size_t pixel_count = rgb_input.width * rgb_input.height;
        const size_t rgb_bytes   = pixel_count * 3 * sizeof(float);
        const size_t rgba_bytes  = pixel_count * 4 * sizeof(float);

        // Caller-owned page-aligned RGB planes — wrap without copying.
        id<MTLBuffer> input_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_input.image[0][0]
                                                                      length:rgb_bytes
                                                                     options:MTLResourceStorageModeShared
                                                                 deallocator:nil];
        if (!input_buffer) return false;

        id<MTLBuffer> output_buffer = [pimpl_->device newBufferWithBytesNoCopy:&rgb_output.image[0][0]
                                                                       length:rgb_bytes
                                                                      options:MTLResourceStorageModeShared
                                                                  deallocator:nil];
        if (!output_buffer) return false;

        // H-pass intermediate (reused for both blur(I) and blur(I²)).
        // Shared because the V-pass output (local_mean / local_var) must be
        // CPU-visible for the max_local_std reduction below.
        id<MTLBuffer> intermediate_buffer = [pimpl_->device newBufferWithLength:rgba_bytes
                                                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> local_mean_buffer   = [pimpl_->device newBufferWithLength:rgba_bytes
                                                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> local_var_buffer    = [pimpl_->device newBufferWithLength:rgba_bytes
                                                                       options:MTLResourceStorageModeShared];
        if (!intermediate_buffer || !local_mean_buffer || !local_var_buffer) return false;

        // Image dims for blur kernels.
        struct { uint32_t w, h; } dims = {
            static_cast<uint32_t>(rgb_input.width),
            static_cast<uint32_t>(rgb_input.height)
        };
        id<MTLBuffer> dims_buffer = [pimpl_->device newBufferWithBytes:&dims
                                                                length:sizeof(dims)
                                                               options:MTLResourceStorageModeShared];
        if (!dims_buffer) return false;

        // Main-kernel params (max_local_std filled in below, after blurs).
        const uint32_t use_mask_flag = (mask != nullptr) ? 1u : 0u;
        EnhanceMicroContrastParams params = {
            static_cast<uint32_t>(rgb_input.width),
            static_cast<uint32_t>(rgb_input.height),
            threshold,
            strength,
            target_contrast,
            0.f,
            use_mask_flag
        };
        id<MTLBuffer> params_buffer = [pimpl_->device newBufferWithBytes:&params
                                                                  length:sizeof(params)
                                                                 options:MTLResourceStorageModeShared];
        if (!params_buffer) return false;

        // Mask buffer — wrap caller's plane without copying when supplied,
        // else bind a 1-element dummy (params.use_mask = 0 keeps it unread).
        id<MTLBuffer> mask_buffer = nil;
        if (mask != nullptr) {
            mask_buffer = [pimpl_->device newBufferWithBytesNoCopy:const_cast<float*>(mask)
                                                          length:pixel_count * sizeof(float)
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
        } else {
            mask_buffer = [pimpl_->device newBufferWithLength:sizeof(float)
                                                     options:MTLResourceStorageModeShared];
        }
        if (!mask_buffer) return false;

        const MTLSize grid_size         = MTLSizeMake(rgb_input.width, rgb_input.height, 1);
        const MTLSize thread_group_size = MTLSizeMake(16, 16, 1);

        // Helper lambda: encode one compute dispatch on the supplied buffer.
        auto encode_dispatch = [&](id<MTLCommandBuffer> cb,
                                   id<MTLComputePipelineState> pipe,
                                   id<MTLBuffer> in_buf,
                                   id<MTLBuffer> out_buf) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:in_buf  offset:0 atIndex:0];
            [enc setBuffer:out_buf offset:0 atIndex:1];
            [enc setBuffer:dims_buffer offset:0 atIndex:2];
            [enc dispatchThreads:grid_size threadsPerThreadgroup:thread_group_size];
            [enc endEncoding];
        };

        // blur(I) — H then V — writes into local_mean_buffer.
        // blur(I²) — H (fused-square) then V — writes into local_var_buffer.
        // Both blurs share the intermediate H buffer; the two V passes only
        // read the intermediate that immediately precedes them, so a single
        // command buffer with two H→V serial pairs is safe.
        id<MTLCommandBuffer> command_buffer = [pimpl_->command_queue commandBuffer];
        encode_dispatch(command_buffer, blur_h_pipeline,    input_buffer,        intermediate_buffer);
        encode_dispatch(command_buffer, blur_v_pipeline,    intermediate_buffer, local_mean_buffer);
        encode_dispatch(command_buffer, blur_h_sq_pipeline, input_buffer,        intermediate_buffer);
        encode_dispatch(command_buffer, blur_v_pipeline,    intermediate_buffer, local_var_buffer);
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;

        // ---------------------------------------------------------------
        // CPU reduction for max_local_std.  Same logic as before; both
        // local_mean_buffer and local_var_buffer are packed_float4
        // (alpha = 0, unused).
        // ---------------------------------------------------------------
        {
            const simd_float4* mean_ptr = (const simd_float4*)[local_mean_buffer contents];
            const simd_float4* var_ptr  = (const simd_float4*)[local_var_buffer  contents];
            float max_local_std = 0.f;
#ifdef _OPENMP
#pragma omp parallel for reduction(max: max_local_std)
#endif
            for (size_t i = 0; i < pixel_count; ++i) {
                simd_float4 v  = var_ptr[i] - mean_ptr[i] * mean_ptr[i];
                simd_float4 clamped = simd_max(v, simd_make_float4(0.f));
                simd_float4 s  = simd_make_float4(std::sqrt(clamped.x), std::sqrt(clamped.y),
                                                  std::sqrt(clamped.z), 0.f);
                float m = std::max({s.x, s.y, s.z});
                if (std::isfinite(m)) {
                    max_local_std = std::max(max_local_std, m);
                }
            }
            if (!std::isfinite(max_local_std) || max_local_std <= 1e-12f ||
                !std::isfinite(target_contrast) || target_contrast <= 1e-12f ||
                !std::isfinite(strength)) {
                if (rgb_input.image != rgb_output.image) {
                    std::memcpy(&rgb_output.image[0][0], &rgb_input.image[0][0], rgb_bytes);
                }
                return true;
            }
            ((EnhanceMicroContrastParams*)[params_buffer contents])->max_local_std = max_local_std;
        }

        command_buffer = [pimpl_->command_queue commandBuffer];
        id<MTLComputeCommandEncoder> post_encoder = [command_buffer computeCommandEncoder];
        [post_encoder setComputePipelineState:enhance_micro_contrast_pipeline];
        [post_encoder setBuffer:input_buffer      offset:0 atIndex:0];
        [post_encoder setBuffer:local_mean_buffer offset:0 atIndex:1];
        [post_encoder setBuffer:local_var_buffer  offset:0 atIndex:2];
        [post_encoder setBuffer:output_buffer     offset:0 atIndex:3];
        [post_encoder setBuffer:params_buffer     offset:0 atIndex:4];
        [post_encoder setBuffer:mask_buffer       offset:0 atIndex:5];
        [post_encoder dispatchThreads:grid_size threadsPerThreadgroup:thread_group_size];
        [post_encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) return false;

        return true;
    }
#else
    return false;
#endif
}

//===================================================================
// Detail-preserving tone map (GPU port of
// LibRawWrapper::apply_detail_preserving_tonemap).  Implements the
// same 5-stage pipeline: setup → 2× box → ab → 2× box → apply.  MPS
// handles every box-filter pass; per-pixel work is in custom kernels.
//===================================================================
bool GPUAccelerator::apply_detail_preserving_tonemap(const ImageBufferFloat& rgb_input,
                                                      ImageBufferFloat& rgb_output) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    if (!rgb_input.is_valid()) return false;
    const size_t W = rgb_input.width;
    const size_t H = rgb_input.height;
    const size_t N = W * H;
    if (N == 0) return false;

    constexpr int   radius = 12;
    constexpr float eps    = 0.0025f;
    constexpr float edge0  = 0.55f;
    constexpr float edge1  = 0.90f;

    id<MTLComputePipelineState> p_setup = get_pipeline("detail_tonemap",
                                                       "detail_tonemap_setup");
    id<MTLComputePipelineState> p_ab    = get_pipeline("detail_tonemap",
                                                       "detail_tonemap_ab");
    id<MTLComputePipelineState> p_apply = get_pipeline("detail_tonemap",
                                                       "detail_tonemap_apply");
    if (!p_setup || !p_ab || !p_apply) {
        shader_err() << "❌ detail_tonemap pipeline(s) missing" << std::endl;
        return false;
    }
    // MPSImageBox は画像の外を 0 として平均するので、縁 約 2*radius px で圧縮が効かない。
    // LIBRAW_ENHANCED_DT_EDGEFIX=1 の時だけ、CPU と同じく窓内の実画素数で割る (軸上色収差と同じ補正)。
    const char* edgefix_env = std::getenv("LIBRAW_ENHANCED_DT_EDGEFIX");
    const bool edgefix = edgefix_env && std::string(edgefix_env) == "1";
    id<MTLComputePipelineState> p_box_fix = nil;
    if (edgefix) {
        p_box_fix = get_pipeline("axial_ca", "axial_ca_box_border_fix");
        if (!p_box_fix) return false;
    }

    @autoreleasepool {
        id<MTLDevice>       device = pimpl_->device;
        id<MTLCommandQueue> queue  = pimpl_->command_queue;

        // R32Float plane factory.  Linear textures require bytesPerRow
        // to be a multiple of 16 bytes; pad the row stride up so an
        // odd-W (or non-multiple-of-4-W) image doesn't trigger
        // _mtlValidateStrideTextureParameters → SIGABRT.  Pixel
        // accesses use texture coords so padding is invisible to
        // shaders.
        const size_t row_bytes   = ((W * sizeof(float)) + 15) & ~size_t(15);
        const size_t plane_bytes = row_bytes * H;
        NSMutableArray* plane_buffers = [NSMutableArray array];
        {
            std::cerr << "[GPU MEM] detail_tonemap W=" << W << " H=" << H
                      << " plane_MB=" << (plane_bytes >> 20)
                      << " bpr=" << row_bytes
                      << " aligned16=" << ((row_bytes % 16 == 0) ? 1 : 0)
                      << " (padded from " << (W * sizeof(float)) << ")"
                      << std::endl;
        }
        auto make_plane = [&]() -> id<MTLTexture> {
            id<MTLBuffer> buf = [device newBufferWithLength:plane_bytes
                                                    options:MTLResourceStorageModeShared];
            if (!buf) {
                std::cerr << "[GPU MEM] detail_tonemap newBufferWithLength FAILED"
                          << " plane_MB=" << (plane_bytes >> 20) << std::endl;
                return nil;
            }
            [plane_buffers addObject:buf];
            MTLTextureDescriptor* d = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                              width:W height:H mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            id<MTLTexture> tex = [buf newTextureWithDescriptor:d offset:0
                                                  bytesPerRow:row_bytes];
            if (!tex) {
                std::cerr << "[GPU MEM] detail_tonemap newTextureWithDescriptor"
                          << " returned nil (W=" << W << " bpr=" << row_bytes
                          << ")" << std::endl;
            }
            return tex;
        };

        id<MTLTexture> tx_guide   = make_plane();
        id<MTLTexture> tx_work    = make_plane();   // guide² then mean_sq
        id<MTLTexture> tx_mean    = make_plane();
        id<MTLTexture> tx_mean_sq = make_plane();
        id<MTLTexture> tx_a       = make_plane();
        id<MTLTexture> tx_b       = make_plane();
        id<MTLTexture> tx_a_smooth = make_plane();
        id<MTLTexture> tx_b_smooth = make_plane();
        if (!tx_guide || !tx_work || !tx_mean || !tx_mean_sq ||
            !tx_a || !tx_b || !tx_a_smooth || !tx_b_smooth) return false;

        // RGBA staging buffers (in-place I/O when rgb_input == rgb_output;
        // we need a separate dst buffer regardless since the apply kernel
        // reads from src).
        id<MTLBuffer> buf_src4 = [device newBufferWithLength:N * 4 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_dst4 = [device newBufferWithLength:N * 4 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        if (!buf_src4 || !buf_dst4) return false;
        {
            vector_float3* dstv = (vector_float3*)[buf_src4 contents];
            const float (*src)[3] = rgb_input.image;
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < N; i++) {
                dstv[i] = {src[i][0], src[i][1], src[i][2]};
            }
        }
        MTLTextureDescriptor* d4 = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                          width:W height:H mipmapped:NO];
        d4.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        const NSUInteger bpr4 = W * 4 * sizeof(float);
        id<MTLTexture> tx_src = [buf_src4 newTextureWithDescriptor:d4 offset:0
                                                        bytesPerRow:bpr4];
        id<MTLTexture> tx_dst = [buf_dst4 newTextureWithDescriptor:d4 offset:0
                                                        bytesPerRow:bpr4];
        if (!tx_src || !tx_dst) return false;

        DetailTonemapParams params;
        params.width  = (uint32_t)W;
        params.height = (uint32_t)H;
        params.eps    = eps;
        params.edge0  = edge0;
        params.edge1  = edge1;

        // MPS box filter — kernel size = 2·radius + 1 (must be odd).
        const NSUInteger ksize = 2 * radius + 1;
        MPSImageBox* box = [[MPSImageBox alloc] initWithDevice:device
                                                   kernelWidth:ksize
                                                  kernelHeight:ksize];

        const MTLSize threadgroup = MTLSizeMake(16, 16, 1);
        const MTLSize grid        = MTLSizeMake(W, H, 1);

        id<MTLCommandBuffer> cb = [queue commandBuffer];

        // Stage 1: setup.
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_setup];
            [e setTexture:tx_src   atIndex:0];
            [e setTexture:tx_guide atIndex:1];
            [e setTexture:tx_work  atIndex:2];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        vector_uint3 box_p = {static_cast<uint32_t>(W), static_cast<uint32_t>(H),
                              static_cast<uint32_t>(radius)};
        auto box_mean = [&](id<MTLTexture> srcT, id<MTLTexture> dstT) {
            [box encodeToCommandBuffer:cb sourceTexture:srcT destinationTexture:dstT];
            if (!edgefix) return;
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_box_fix];
            [e setTexture:dstT atIndex:0];
            [e setBytes:&box_p length:sizeof(box_p) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        };

        // Stage 2: box filters on guide and work.
        box_mean(tx_guide, tx_mean);
        box_mean(tx_work, tx_mean_sq);

        // Stage 3: regression a, b.
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_ab];
            [e setTexture:tx_mean    atIndex:0];
            [e setTexture:tx_mean_sq atIndex:1];
            [e setTexture:tx_a       atIndex:2];
            [e setTexture:tx_b       atIndex:3];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        // Stage 4: box filters on a, b.
        box_mean(tx_a, tx_a_smooth);
        box_mean(tx_b, tx_b_smooth);

        // Stage 5: ACES tone-mapped gain application.
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_apply];
            [e setTexture:tx_src      atIndex:0];
            [e setTexture:tx_guide    atIndex:1];
            [e setTexture:tx_a_smooth atIndex:2];
            [e setTexture:tx_b_smooth atIndex:3];
            [e setTexture:tx_dst      atIndex:4];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];

        // Copy 4-channel staging back to 3-channel output.
        {
            const vector_float3* dv = (const vector_float3*)[buf_dst4 contents];
            float (*dst)[3] = rgb_output.image;
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < N; i++) {
                dst[i][0] = dv[i].x;
                dst[i][1] = dv[i].y;
                dst[i][2] = dv[i].z;
            }
        }

        std::cout << "✅ [GPU] detail-preserving tone map (radius=" << radius
                  << " eps=" << eps << ")" << std::endl;
        return true;
    }
#else
    (void)rgb_input; (void)rgb_output;
    return false;
#endif
}

//===================================================================
// Axial chromatic-aberration cleanup (cross-channel guided filter on
// R, B with G as guide, edge-gated to bright high-gradient regions).
//
// MPS handles:
//   * MPSImageBox            — every box-filter pass (8 calls)
//   * MPSImageSobel          — single-pass gradient magnitude on G
// Custom Metal kernels handle the algorithm-specific element-wise work
// (plane prep, (a, b) regression, apply, blend).
//===================================================================
bool GPUAccelerator::ca_axial_cleanup(const ImageBufferFloat& rgb_input,
                                       ImageBufferFloat& rgb_output,
                                       int   radius,
                                       float epsilon,
                                       float strength,
                                       float reference_level) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    if (!rgb_input.is_valid()) return false;
    if (radius < 1) radius = 1;
    strength = std::clamp(strength, 0.f, 1.f);

    const NSUInteger W = rgb_input.width;
    const NSUInteger H = rgb_input.height;
    const size_t N      = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgb_bytes = N * 3 * sizeof(float);

    // ---------------------------------------------------------------
    // CPU pre-pass: compute max(G) for normalisation.  Letting the
    // GPU do this would require a CPU↔GPU sync that wipes out the
    // savings of running on the GPU at all.
    // ---------------------------------------------------------------
    float max_g = 1e-6f;
    {
        const float (*src)[3] = rgb_input.image;
#ifdef _OPENMP
        #pragma omp parallel for reduction(max : max_g)
#endif
        for (size_t i = 0; i < N; i++) {
            const float g = src[i][1];
            if (g > max_g) max_g = g;
        }
    }
    // reference_level > 0: caller-supplied fixed reference replaces max(G).
    const float norm_ref = (reference_level > 0.f) ? reference_level
                                                   : std::max(max_g, 1e-6f);
    const float inv_norm = 1.f / norm_ref;

    // ---------------------------------------------------------------
    // Pipelines (cached lazily).
    // ---------------------------------------------------------------
    id<MTLComputePipelineState> p_prepare    = get_pipeline("axial_ca", "axial_ca_prepare");
    id<MTLComputePipelineState> p_compute_ab = get_pipeline("axial_ca", "axial_ca_compute_ab");
    id<MTLComputePipelineState> p_apply      = get_pipeline("axial_ca", "axial_ca_apply");
    id<MTLComputePipelineState> p_blend      = get_pipeline("axial_ca", "axial_ca_blend");
    id<MTLComputePipelineState> p_grad_g     = get_pipeline("axial_ca", "axial_ca_grad_g");
    id<MTLComputePipelineState> p_box_fix    = get_pipeline("axial_ca", "axial_ca_box_border_fix");
    if (!p_box_fix || !p_prepare || !p_compute_ab || !p_apply || !p_blend || !p_grad_g) {
        shader_err() << "❌ axial_ca pipeline(s) missing" << std::endl;
        return false;
    }

    @autoreleasepool {
        id<MTLDevice> device = pimpl_->device;
        id<MTLCommandQueue> queue = pimpl_->command_queue;

        // Helper: allocate an R32Float texture-backed buffer big enough
        // for the image.  We use one Shared MTLBuffer per plane so we
        // can wrap it as an R32Float MTLTexture without copies.  Pad
        // bytesPerRow to a 16-byte boundary to satisfy Metal's linear
        // texture stride requirement (otherwise SIGABRT in
        // _mtlValidateStrideTextureParameters when W*4 is not 16-aligned).
        const size_t row_bytes   = ((W * sizeof(float)) + 15) & ~size_t(15);
        const size_t plane_bytes = row_bytes * H;

        // Storage for plane buffers — we keep them in an NSMutableArray so
        // they stay live throughout the GPU work (texture-backing buffers
        // can otherwise be released as locals).
        NSMutableArray* plane_buffers = [NSMutableArray array];
        {
            std::cerr << "[GPU MEM] axial_ca W=" << W << " H=" << H
                      << " planes=24 total_MB=" << ((24 * plane_bytes) >> 20)
                      << " bpr=" << row_bytes
                      << " aligned16=" << ((row_bytes % 16 == 0) ? 1 : 0)
                      << " (padded from " << (W * sizeof(float)) << ")"
                      << std::endl;
        }
        auto make_plane_texture = [&](void) -> id<MTLTexture> {
            id<MTLBuffer> buf = [device newBufferWithLength:plane_bytes
                                                    options:MTLResourceStorageModeShared];
            if (!buf) {
                std::cerr << "[GPU MEM] axial_ca newBufferWithLength FAILED"
                          << " plane_MB=" << (plane_bytes >> 20) << std::endl;
                return nil;
            }
            [plane_buffers addObject:buf];
            MTLTextureDescriptor* d = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                              width:W height:H mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            id<MTLTexture> tex = [buf newTextureWithDescriptor:d
                                                          offset:0
                                                     bytesPerRow:row_bytes];
            if (!tex) {
                std::cerr << "[GPU MEM] axial_ca newTextureWithDescriptor"
                          << " returned nil (W=" << W << " bpr=" << row_bytes
                          << ")" << std::endl;
            }
            return tex;
        };

        // Plane textures.
        id<MTLTexture> tx_R   = make_plane_texture();
        id<MTLTexture> tx_G   = make_plane_texture();
        id<MTLTexture> tx_B   = make_plane_texture();
        id<MTLTexture> tx_GG  = make_plane_texture();
        id<MTLTexture> tx_RG  = make_plane_texture();
        id<MTLTexture> tx_BG  = make_plane_texture();
        id<MTLTexture> tx_mR  = make_plane_texture();
        id<MTLTexture> tx_mG  = make_plane_texture();
        id<MTLTexture> tx_mB  = make_plane_texture();
        id<MTLTexture> tx_mGG = make_plane_texture();
        id<MTLTexture> tx_mRG = make_plane_texture();
        id<MTLTexture> tx_mBG = make_plane_texture();
        id<MTLTexture> tx_aR  = make_plane_texture();
        id<MTLTexture> tx_bR  = make_plane_texture();
        id<MTLTexture> tx_aB  = make_plane_texture();
        id<MTLTexture> tx_bB  = make_plane_texture();
        id<MTLTexture> tx_maR = make_plane_texture();
        id<MTLTexture> tx_mbR = make_plane_texture();
        id<MTLTexture> tx_maB = make_plane_texture();
        id<MTLTexture> tx_mbB = make_plane_texture();
        id<MTLTexture> tx_Rfilt        = make_plane_texture();
        id<MTLTexture> tx_Bfilt        = make_plane_texture();
        id<MTLTexture> tx_grad         = make_plane_texture();
        id<MTLTexture> tx_grad_smooth  = make_plane_texture();

        // Source + destination as RGBA32Float textures over the caller-owned
        // page-aligned RGB float[3] buffers.  Note: ImageBufferFloat stores
        // 3 floats per pixel back-to-back, so we wrap as an interleaved
        // RGB32Float buffer.  Apple Metal doesn't have RGB32Float — but we
        // store/load via vector_float4 with the .a channel ignored, which
        // requires the buffer to have 4 floats per pixel.  Our existing
        // ImageBufferFloat is 3 floats/pixel.
        //
        // Easiest path: copy to a 4-channel staging buffer for GPU work and
        // back at the end.  This is what enhance_micro_contrast already
        // does internally.
        id<MTLBuffer> buf_src4 = [device newBufferWithLength:N * 4 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        if (!buf_src4) return false;
        {
            vector_float3* dstv = (vector_float3*)[buf_src4 contents];
            const float (*src)[3] = rgb_input.image;
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < N; i++) {
                dstv[i] = {src[i][0], src[i][1], src[i][2]};
            }
        }
        id<MTLBuffer> buf_dst4 = [device newBufferWithLength:N * 4 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        if (!buf_dst4) return false;
        MTLTextureDescriptor* texDesc4 = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                          width:W height:H mipmapped:NO];
        texDesc4.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        id<MTLTexture> tx_src = [buf_src4 newTextureWithDescriptor:texDesc4
                                                              offset:0
                                                         bytesPerRow:W * 4 * sizeof(float)];
        id<MTLTexture> tx_dst = [buf_dst4 newTextureWithDescriptor:texDesc4
                                                              offset:0
                                                         bytesPerRow:W * 4 * sizeof(float)];
        if (!tx_src || !tx_dst) return false;

        // Param buffers.
        AxialCaPrepareParams prep_params = {
            static_cast<uint32_t>(W), static_cast<uint32_t>(H), inv_norm};
        AxialCaAbParams ab_params = {
            static_cast<uint32_t>(W), static_cast<uint32_t>(H), epsilon};
        vector_uint2 dims = {static_cast<uint32_t>(W),
                             static_cast<uint32_t>(H)};
        // Edge gating uses the same smoothstep range as the CPU reference
        // (0.01, 0.06) so the GPU output matches bit-for-bit modulo
        // floating-point rounding.
        AxialCaBlendParams blend_params = {
            static_cast<uint32_t>(W), static_cast<uint32_t>(H),
            strength, norm_ref, 0.01f, 0.06f};

        // MPS box filter is used for all box-mean passes (guided-filter
        // box averages and the smoothed-gradient pass).
        MPSImageBox* box = [[MPSImageBox alloc] initWithDevice:device
                                                   kernelWidth:(2 * radius + 1)
                                                  kernelHeight:(2 * radius + 1)];

        const MTLSize threadgroup = MTLSizeMake(16, 16, 1);
        const MTLSize grid        = MTLSizeMake(W, H, 1);

        id<MTLCommandBuffer> cb = [queue commandBuffer];

        // MPSImageBox + border correction so every box mean matches the CPU
        // (window truncated at the image edge, divided by the real count).
        vector_uint3 box_p = {static_cast<uint32_t>(W), static_cast<uint32_t>(H),
                              static_cast<uint32_t>(radius)};
        auto box_mean = [&](id<MTLTexture> srcT, id<MTLTexture> dstT) {
            [box encodeToCommandBuffer:cb sourceTexture:srcT destinationTexture:dstT];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_box_fix];
            [e setTexture:dstT atIndex:0];
            [e setBytes:&box_p length:sizeof(box_p) atIndex:0];
            [e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding];
        };


        // ---------------------------------------------------------------
        // 1) prepare: normalise & split into R/G/B/GG/RG/BG planes.
        // ---------------------------------------------------------------
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_prepare];
            [e setTexture:tx_src atIndex:0];
            [e setTexture:tx_R   atIndex:1];
            [e setTexture:tx_G   atIndex:2];
            [e setTexture:tx_B   atIndex:3];
            [e setTexture:tx_GG  atIndex:4];
            [e setTexture:tx_RG  atIndex:5];
            [e setTexture:tx_BG  atIndex:6];
            [e setBytes:&prep_params length:sizeof(prep_params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        // ---------------------------------------------------------------
        // 2) Six box-filter passes for the guided-filter regression
        //    inputs.  MPS encodes them directly into the same command
        //    buffer.
        // ---------------------------------------------------------------
        box_mean(tx_G, tx_mG);
        box_mean(tx_GG, tx_mGG);
        box_mean(tx_R, tx_mR);
        box_mean(tx_RG, tx_mRG);
        box_mean(tx_B, tx_mB);
        box_mean(tx_BG, tx_mBG);

        // ---------------------------------------------------------------
        // 3) Compute (a, b) regression coefficients for R and B.
        // ---------------------------------------------------------------
        auto run_compute_ab = [&](id<MTLTexture> mp, id<MTLTexture> mIp,
                                   id<MTLTexture> a_out, id<MTLTexture> b_out) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_compute_ab];
            [e setTexture:tx_mG  atIndex:0];
            [e setTexture:tx_mGG atIndex:1];
            [e setTexture:mp     atIndex:2];
            [e setTexture:mIp    atIndex:3];
            [e setTexture:a_out  atIndex:4];
            [e setTexture:b_out  atIndex:5];
            [e setBytes:&ab_params length:sizeof(ab_params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        };
        run_compute_ab(tx_mR, tx_mRG, tx_aR, tx_bR);
        run_compute_ab(tx_mB, tx_mBG, tx_aB, tx_bB);

        // ---------------------------------------------------------------
        // 4) Box-smooth the (a, b) coefficient maps.
        // ---------------------------------------------------------------
        box_mean(tx_aR, tx_maR);
        box_mean(tx_bR, tx_mbR);
        box_mean(tx_aB, tx_maB);
        box_mean(tx_bB, tx_mbB);

        // ---------------------------------------------------------------
        // 5) Apply: R_filt = mean_aR · G + mean_bR  (same for B).
        // ---------------------------------------------------------------
        auto run_apply = [&](id<MTLTexture> ma, id<MTLTexture> mb,
                              id<MTLTexture> q_out) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_apply];
            [e setTexture:tx_G atIndex:0];
            [e setTexture:ma   atIndex:1];
            [e setTexture:mb   atIndex:2];
            [e setTexture:q_out atIndex:3];
            [e setBytes:&dims length:sizeof(dims) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        };
        run_apply(tx_maR, tx_mbR, tx_Rfilt);
        run_apply(tx_maB, tx_mbB, tx_Bfilt);

        // ---------------------------------------------------------------
        // 6) Edge map: custom 2-tap finite-difference gradient on G
        //    (matches the CPU reference exactly).  Then MPS box-smooth
        //    to match the guided-filter window reach.
        // ---------------------------------------------------------------
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_grad_g];
            [e setTexture:tx_G    atIndex:0];
            [e setTexture:tx_grad atIndex:1];
            [e setBytes:&dims length:sizeof(dims) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }
        box_mean(tx_grad, tx_grad_smooth);

        // ---------------------------------------------------------------
        // 7) Final edge-gated blend.  Writes the de-normalised result
        //    straight to the destination RGBA32Float texture.
        // ---------------------------------------------------------------
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_blend];
            [e setTexture:tx_src         atIndex:0];
            [e setTexture:tx_R           atIndex:1];
            [e setTexture:tx_B           atIndex:2];
            [e setTexture:tx_Rfilt       atIndex:3];
            [e setTexture:tx_Bfilt       atIndex:4];
            [e setTexture:tx_grad_smooth atIndex:5];
            [e setTexture:tx_dst         atIndex:6];
            [e setBytes:&blend_params length:sizeof(blend_params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::cerr << "❌ axial_ca GPU command buffer failed" << std::endl;
            return false;
        }

        // Copy the 4-channel staging buffer back into the caller's 3-channel
        // ImageBufferFloat.
        {
            const vector_float3* srcv = (const vector_float3*)[buf_dst4 contents];
            float (*dst)[3] = rgb_output.image;
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < N; i++) {
                dst[i][0] = srcv[i].x;
                dst[i][1] = srcv[i].y;
                dst[i][2] = srcv[i].z;
            }
        }

        std::cout << "📷 [GPU] CA axial cleanup (radius=" << radius
                  << " eps=" << epsilon << " strength=" << strength
                  << " norm=" << norm_ref << ")" << std::endl;
        return true;
    }
#else
    (void)rgb_input; (void)rgb_output; (void)radius; (void)epsilon; (void)strength;
    (void)reference_level;
    return false;
#endif
}

//===================================================================
// Defringe — GPU port of CPUAccelerator::defringe via MPS Gaussian
// blurs and custom Metal kernels.  Mirrors the multi-stage CPU
// pipeline (setup → Sobel → normalise → 5× Gaussian → fringe_support →
// Gaussian → line linkage → solo seeds → 2× Gaussian → correction target →
// main correction → solo cleanup) one-to-one.
//===================================================================
bool GPUAccelerator::defringe(const ImageBufferFloat& rgb_input,
                               ImageBufferFloat& rgb_output,
                               float radius,
                               float edge_threshold,
                               float chroma_threshold,
                               float strength,
                               bool  defringe_green,
                               float green_strength_scale,
                               float reference_level,
                               float edge_reference) {
#ifdef __OBJC__
    if (!pimpl_->initialized) return false;
    if (!rgb_input.is_valid()) return false;
    if (radius < 1.f) radius = 1.f;
    green_strength_scale = std::clamp(green_strength_scale, 0.f, 1.f);

    const NSUInteger W = rgb_input.width;
    const NSUInteger H = rgb_input.height;
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);

    // ---------------------------------------------------------------
    // CPU pre-pass: max(G) for guide_signal normalisation, and the
    // sensitivity-driven scalar constants used by every kernel.
    // ---------------------------------------------------------------
    float max_guide = 1e-6f;
    {
        const float (*src)[3] = rgb_input.image;
#ifdef _OPENMP
        #pragma omp parallel for reduction(max : max_guide)
#endif
        for (size_t i = 0; i < N; i++) {
            const float g = std::max(src[i][1], 0.f);
            if (g > max_guide) max_guide = g;
        }
    }
    // reference_level > 0: fixed reference replaces max(G) and keeps the
    // scene highlight gate open (same as the CPU path).
    max_guide = (reference_level > 0.f) ? reference_level : std::max(max_guide, 1e-6f);
    const float sensitivity     = std::clamp(std::sqrt(std::max(strength, 1.f)),
                                             1.f, 2.5f);
    const float inv_sensitivity = 1.f / sensitivity;
    const float mask_cutoff     = 0.02f * inv_sensitivity;
    const float scene_highlight_gate = (reference_level > 0.f) ? 1.f : ({
        const float lo = 0.55f, hi = 0.75f;
        const float t = std::clamp((max_guide - lo) / (hi - lo), 0.f, 1.f);
        t * t * (3.f - 2.f * t);
    });
    const float ratio_eps = std::max(max_guide * 1e-4f, 1e-6f);

    DefringeParams params;
    params.width                 = static_cast<uint32_t>(W);
    params.height                = static_cast<uint32_t>(H);
    params.edge_threshold        = edge_threshold;
    params.chroma_threshold      = chroma_threshold;
    params.strength              = strength;
    params.green_strength_scale  = green_strength_scale;
    params.sensitivity           = sensitivity;
    params.inv_sensitivity       = inv_sensitivity;
    params.mask_cutoff           = mask_cutoff;
    params.max_guide             = max_guide;
    params.scene_highlight_gate  = scene_highlight_gate;
    params.enable_green_defringe = defringe_green ? 1u : 0u;
    params.ratio_eps             = ratio_eps;
    params.radius                = radius;

    // ---------------------------------------------------------------
    // Pipelines.
    // ---------------------------------------------------------------
    id<MTLComputePipelineState> p_setup        = get_pipeline("defringe", "defringe_setup");
    id<MTLComputePipelineState> p_sobel        = get_pipeline("defringe", "defringe_sobel");
    id<MTLComputePipelineState> p_edge_norm    = get_pipeline("defringe", "defringe_edge_normalize");
    id<MTLComputePipelineState> p_support_seed = get_pipeline("defringe", "defringe_support_seed");
    id<MTLComputePipelineState> p_line_link    = get_pipeline("defringe", "defringe_line_link");
    id<MTLComputePipelineState> p_solo_seed    = get_pipeline("defringe", "defringe_solo_seed");
    id<MTLComputePipelineState> p_main         = get_pipeline("defringe", "defringe_main");
    id<MTLComputePipelineState> p_solo         = get_pipeline("defringe", "defringe_solo");
    id<MTLComputePipelineState> p_gauss_h      = get_pipeline("defringe", "defringe_gauss_h");
    id<MTLComputePipelineState> p_gauss_v      = get_pipeline("defringe", "defringe_gauss_v");
    id<MTLComputePipelineState> p_gauss_ht     = get_pipeline("defringe", "defringe_gauss_h_tiled");
    id<MTLComputePipelineState> p_gauss_vt     = get_pipeline("defringe", "defringe_gauss_v_tiled");
    id<MTLComputePipelineState> p_tgt_box      = get_pipeline("defringe", "defringe_target_box");
    id<MTLComputePipelineState> p_tgt          = get_pipeline("defringe", "defringe_target");
    if (!p_gauss_h || !p_gauss_v || !p_gauss_ht || !p_gauss_vt || !p_tgt_box || !p_tgt) {
        shader_err() << "❌ defringe target / gaussian pipeline(s) missing" << std::endl;
        return false;
    }
    if (!p_setup || !p_sobel || !p_edge_norm || !p_support_seed ||
        !p_line_link || !p_solo_seed || !p_main || !p_solo) {
        shader_err() << "❌ defringe pipeline(s) missing" << std::endl;
        return false;
    }

    @autoreleasepool {
        id<MTLDevice> device = pimpl_->device;
        id<MTLCommandQueue> queue = pimpl_->command_queue;

        // Plane texture factory (one R32Float texture-backed Shared buffer).
        // bytesPerRow padded to a 16-byte boundary to avoid SIGABRT in
        // _mtlValidateStrideTextureParameters when W*4 isn't 16-aligned.
        const size_t row_bytes   = ((W * sizeof(float)) + 15) & ~size_t(15);
        const size_t plane_bytes = row_bytes * H;
        NSMutableArray* plane_buffers = [NSMutableArray array];
        {
            std::cerr << "[GPU MEM] defringe W=" << W << " H=" << H
                      << " planes=22 total_MB=" << ((22 * plane_bytes) >> 20)
                      << " bpr=" << row_bytes
                      << " aligned16=" << ((row_bytes % 16 == 0) ? 1 : 0)
                      << " (padded from " << (W * sizeof(float)) << ")"
                      << std::endl;
        }
        auto make_plane = [&]() -> id<MTLTexture> {
            id<MTLBuffer> buf = [device newBufferWithLength:plane_bytes
                                                    options:MTLResourceStorageModeShared];
            if (!buf) {
                std::cerr << "[GPU MEM] defringe newBufferWithLength FAILED"
                          << " plane_MB=" << (plane_bytes >> 20) << std::endl;
                return nil;
            }
            [plane_buffers addObject:buf];
            MTLTextureDescriptor* d = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                              width:W height:H mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            id<MTLTexture> tex = [buf newTextureWithDescriptor:d
                                                          offset:0
                                                     bytesPerRow:row_bytes];
            if (!tex) {
                std::cerr << "[GPU MEM] defringe newTextureWithDescriptor"
                          << " returned nil (W=" << W << " bpr=" << row_bytes
                          << ")" << std::endl;
            }
            return tex;
        };

        // Allocate every plane up front for simplicity (memory pool will
        // handle reuse internally).
        id<MTLTexture> tx_R          = make_plane();
        id<MTLTexture> tx_G          = make_plane();
        id<MTLTexture> tx_B          = make_plane();
        id<MTLTexture> tx_guide_lin  = make_plane();
        id<MTLTexture> tx_guide_sig  = make_plane();
        id<MTLTexture> tx_log_rg     = make_plane();
        id<MTLTexture> tx_log_bg     = make_plane();
        id<MTLTexture> tx_edge       = make_plane();
        id<MTLTexture> tx_edge_raw   = make_plane();
        id<MTLTexture> tx_edge_norm  = make_plane();
        id<MTLTexture> tx_b_guide    = make_plane();
        id<MTLTexture> tx_b_log_rg   = make_plane();
        id<MTLTexture> tx_b_log_bg   = make_plane();
        id<MTLTexture> tx_b_edge     = make_plane();
        id<MTLTexture> tx_b_edge_raw = make_plane();
        id<MTLTexture> tx_fringe     = make_plane();
        id<MTLTexture> tx_b_fringe   = make_plane();
        id<MTLTexture> tx_line       = make_plane();
        id<MTLTexture> tx_solo_r     = make_plane();
        id<MTLTexture> tx_solo_b     = make_plane();
        id<MTLTexture> tx_b_solo_r   = make_plane();
        id<MTLTexture> tx_b_solo_b   = make_plane();

        // Source / intermediate / destination as RGBA32Float textures
        // over 4-channel staging buffers (Metal has no RGB32Float pixel
        // format; same pattern as enhance_micro_contrast and axial_ca).
        id<MTLBuffer> buf_src4 = [device newBufferWithLength:N * 4 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_mid4 = [device newBufferWithLength:N * 4 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_dst4 = [device newBufferWithLength:N * 4 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        if (!buf_src4 || !buf_mid4 || !buf_dst4) return false;
        {
            vector_float3* d = (vector_float3*)[buf_src4 contents];
            const float (*src)[3] = rgb_input.image;
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < N; i++) {
                d[i] = {src[i][0], src[i][1], src[i][2]};
            }
        }
        MTLTextureDescriptor* texDesc4 = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                          width:W height:H mipmapped:NO];
        texDesc4.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        const NSUInteger bpr4 = W * 4 * sizeof(float);
        id<MTLTexture> tx_src = [buf_src4 newTextureWithDescriptor:texDesc4 offset:0 bytesPerRow:bpr4];
        id<MTLTexture> tx_mid = [buf_mid4 newTextureWithDescriptor:texDesc4 offset:0 bytesPerRow:bpr4];
        id<MTLTexture> tx_dst = [buf_dst4 newTextureWithDescriptor:texDesc4 offset:0 bytesPerRow:bpr4];

        // MPS instances.
        const float sigma = std::max(radius / 3.f, 0.5f);
        // Separable Gaussian with the CPU's exact kernel (taps ceil(3 sigma), normalised
        // weights, clamped border) instead of MPSImageGaussianBlur, so GPU == CPU.
        struct GaussKernel { std::vector<float> w; int ks; };
        auto make_kernel = [](float sg) {
            GaussKernel k;
            k.ks = static_cast<int>(std::ceil(3.f * sg));
            k.w.resize(2 * k.ks + 1);
            float ksum = 0.f;
            for (int i = -k.ks; i <= k.ks; i++) {
                const float v = std::exp(-0.5f * (float)(i * i) / (sg * sg));
                k.w[i + k.ks] = v;
                ksum += v;
            }
            for (auto& v : k.w) v /= ksum;
            return k;
        };
        const GaussKernel kern_main = make_kernel(sigma);
        const GaussKernel kern_dir  = make_kernel(DEFRINGE_TARGET_DIR_SIGMA);

        const MTLSize threadgroup = MTLSizeMake(16, 16, 1);
        const MTLSize grid        = MTLSizeMake(W, H, 1);
        const vector_uint2 dims2  = { static_cast<uint32_t>(W),
                                       static_cast<uint32_t>(H) };

        // tmp_tx receives the horizontal-pass result: any plane that is dead at that point
        // (no extra plane is allocated).
        auto encode_blur = [&](id<MTLCommandBuffer> cb, const GaussKernel& kn,
                               id<MTLTexture> src_tx, id<MTLTexture> dst_tx, id<MTLTexture> tmp_tx) {
            // Tiled kernels (threadgroup 16x16) while the half-width fits their tile.
            const bool tiled = kn.ks <= 16;
            for (int pass = 0; pass < 2; pass++) {
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:(tiled ? (pass == 0 ? p_gauss_ht : p_gauss_vt)
                                                  : (pass == 0 ? p_gauss_h : p_gauss_v))];
                [e setTexture:(pass == 0 ? src_tx : tmp_tx) atIndex:0];
                [e setTexture:(pass == 0 ? tmp_tx : dst_tx) atIndex:1];
                [e setBytes:kn.w.data() length:kn.w.size() * sizeof(float) atIndex:0];
                [e setBytes:&kn.ks length:sizeof(int) atIndex:1];
                [e setBytes:&dims2 length:sizeof(dims2) atIndex:2];
                [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
                [e endEncoding];
            }
        };

        // =================================================================
        // Phase 1: setup + Sobel.  Submitted as one command buffer; the
        // CPU reads the Shared-storage edge_raw buffer after completion
        // to compute max(edge), avoiding the alignment headaches of an
        // MPSImageStatisticsMinAndMax destination texture (which would
        // need a 16-byte-aligned 2x1 row stride).
        // =================================================================
        id<MTLCommandBuffer> cb1 = [queue commandBuffer];
        {
            id<MTLComputeCommandEncoder> e = [cb1 computeCommandEncoder];
            [e setComputePipelineState:p_setup];
            [e setTexture:tx_src        atIndex:0];
            [e setTexture:tx_R          atIndex:1];
            [e setTexture:tx_G          atIndex:2];
            [e setTexture:tx_B          atIndex:3];
            [e setTexture:tx_guide_lin  atIndex:4];
            [e setTexture:tx_guide_sig  atIndex:5];
            [e setTexture:tx_log_rg     atIndex:6];
            [e setTexture:tx_log_bg     atIndex:7];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> e = [cb1 computeCommandEncoder];
            [e setComputePipelineState:p_sobel];
            [e setTexture:tx_guide_sig atIndex:0];
            [e setTexture:tx_edge      atIndex:1];
            [e setTexture:tx_edge_raw  atIndex:2];
            [e setBytes:&dims2 length:sizeof(dims2) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }
        [cb1 commit];
        [cb1 waitUntilCompleted];
        if (cb1.status != MTLCommandBufferStatusCompleted) {
            std::cerr << "❌ defringe phase 1 GPU command buffer failed" << std::endl;
            return false;
        }
        // CPU max-reduce over edge_raw (Shared-storage buffer is directly
        // readable; OpenMP reduction handles the 40M float pass quickly).
        float max_edge = 1e-6f;
        if (edge_reference > 0.f) {
            // Fixed edge scale from the caller replaces the image-global max.
            max_edge = edge_reference;
        } else {
            const float* er =
                (const float*)[[plane_buffers objectAtIndex:8] contents]; // tx_edge_raw backing
#ifdef _OPENMP
            #pragma omp parallel for reduction(max : max_edge)
#endif
            for (size_t i = 0; i < N; i++) {
                if (er[i] > max_edge) max_edge = er[i];
            }
        }

        // =================================================================
        // Phase 2: edge normalise + 5 reference Gaussian blurs +
        // fringe_support seed + its Gaussian + line linkage + solo
        // seeds + their Gaussians + main correction + solo cleanup.
        // All in one command buffer.
        // =================================================================
        id<MTLCommandBuffer> cb2 = [queue commandBuffer];
        {
            id<MTLComputeCommandEncoder> e = [cb2 computeCommandEncoder];
            [e setComputePipelineState:p_edge_norm];
            [e setTexture:tx_edge      atIndex:0];
            [e setTexture:tx_edge_norm atIndex:1];
            [e setBytes:&dims2    length:sizeof(dims2)    atIndex:0];
            [e setBytes:&max_edge length:sizeof(max_edge) atIndex:1];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }
        // Five reference Gaussian blurs.
        encode_blur(cb2, kern_main, tx_guide_lin, tx_b_guide, tx_solo_r);
        encode_blur(cb2, kern_main, tx_log_rg, tx_b_log_rg, tx_solo_r);
        encode_blur(cb2, kern_main, tx_log_bg, tx_b_log_bg, tx_solo_r);
        encode_blur(cb2, kern_main, tx_edge_norm, tx_b_edge, tx_solo_r);
        encode_blur(cb2, kern_main, tx_edge_raw, tx_b_edge_raw, tx_solo_r);

        // fringe_support seed.
        {
            id<MTLComputeCommandEncoder> e = [cb2 computeCommandEncoder];
            [e setComputePipelineState:p_support_seed];
            [e setTexture:tx_R           atIndex:0];
            [e setTexture:tx_G           atIndex:1];
            [e setTexture:tx_B           atIndex:2];
            [e setTexture:tx_log_rg      atIndex:3];
            [e setTexture:tx_log_bg      atIndex:4];
            [e setTexture:tx_b_guide     atIndex:5];
            [e setTexture:tx_b_log_rg    atIndex:6];
            [e setTexture:tx_b_log_bg    atIndex:7];
            [e setTexture:tx_b_edge      atIndex:8];
            [e setTexture:tx_b_edge_raw  atIndex:9];
            [e setTexture:tx_fringe      atIndex:10];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }
        encode_blur(cb2, kern_main, tx_fringe, tx_b_fringe, tx_solo_r);

        // line_fringe_support.
        {
            id<MTLComputeCommandEncoder> e = [cb2 computeCommandEncoder];
            [e setComputePipelineState:p_line_link];
            [e setTexture:tx_fringe   atIndex:0];
            [e setTexture:tx_b_fringe atIndex:1];
            [e setTexture:tx_line     atIndex:2];
            [e setBytes:&dims2 length:sizeof(dims2) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        // solo seeds (R, B).
        {
            id<MTLComputeCommandEncoder> e = [cb2 computeCommandEncoder];
            [e setComputePipelineState:p_solo_seed];
            [e setTexture:tx_R           atIndex:0];
            [e setTexture:tx_G           atIndex:1];
            [e setTexture:tx_B           atIndex:2];
            [e setTexture:tx_b_guide     atIndex:3];
            [e setTexture:tx_b_log_rg    atIndex:4];
            [e setTexture:tx_b_log_bg    atIndex:5];
            [e setTexture:tx_b_edge      atIndex:6];
            [e setTexture:tx_b_edge_raw  atIndex:7];
            [e setTexture:tx_b_fringe    atIndex:8];
            [e setTexture:tx_line        atIndex:9];
            [e setTexture:tx_solo_r      atIndex:10];
            [e setTexture:tx_solo_b      atIndex:11];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }
        encode_blur(cb2, kern_main, tx_solo_r, tx_b_solo_r, tx_fringe);
        encode_blur(cb2, kern_main, tx_solo_b, tx_b_solo_b, tx_fringe);

        // Correction target (design 10.3, v2).  Planes that are dead by now are
        // reused (no extra memory): guide_dir -> tx_edge, box R/G/B -> tx_guide_lin /
        // tx_edge_raw / tx_solo_r, shifts d_rg / d_bg / delta -> tx_edge_norm /
        // tx_fringe / tx_solo_b.
        id<MTLTexture> tx_guide_dir = tx_edge;
        id<MTLTexture> tx_box_r     = tx_guide_lin;
        id<MTLTexture> tx_box_g     = tx_edge_raw;
        id<MTLTexture> tx_box_b     = tx_solo_r;
        id<MTLTexture> tx_d_rg      = tx_edge_norm;
        id<MTLTexture> tx_d_bg      = tx_fringe;
        id<MTLTexture> tx_d_g       = tx_solo_b;
        encode_blur(cb2, kern_dir, tx_guide_sig, tx_guide_dir, tx_fringe);
        {
            id<MTLComputeCommandEncoder> e = [cb2 computeCommandEncoder];
            [e setComputePipelineState:p_tgt_box];
            [e setTexture:tx_R     atIndex:0];
            [e setTexture:tx_G     atIndex:1];
            [e setTexture:tx_B     atIndex:2];
            [e setTexture:tx_box_r atIndex:3];
            [e setTexture:tx_box_g atIndex:4];
            [e setTexture:tx_box_b atIndex:5];
            [e setBytes:&dims2 length:sizeof(dims2) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> e = [cb2 computeCommandEncoder];
            [e setComputePipelineState:p_tgt];
            [e setTexture:tx_R          atIndex:0];
            [e setTexture:tx_G          atIndex:1];
            [e setTexture:tx_B          atIndex:2];
            [e setTexture:tx_log_rg     atIndex:3];
            [e setTexture:tx_log_bg     atIndex:4];
            [e setTexture:tx_b_log_rg   atIndex:5];
            [e setTexture:tx_b_log_bg   atIndex:6];
            [e setTexture:tx_guide_dir  atIndex:7];
            [e setTexture:tx_box_r      atIndex:8];
            [e setTexture:tx_box_g      atIndex:9];
            [e setTexture:tx_box_b      atIndex:10];
            [e setTexture:tx_d_rg       atIndex:11];
            [e setTexture:tx_d_bg       atIndex:12];
            [e setTexture:tx_d_g        atIndex:13];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        // Main correction kernel → writes to tx_mid (intermediate).
        {
            id<MTLComputeCommandEncoder> e = [cb2 computeCommandEncoder];
            [e setComputePipelineState:p_main];
            [e setTexture:tx_src         atIndex:0];
            [e setTexture:tx_R           atIndex:1];
            [e setTexture:tx_G           atIndex:2];
            [e setTexture:tx_B           atIndex:3];
            [e setTexture:tx_log_rg      atIndex:4];
            [e setTexture:tx_log_bg      atIndex:5];
            [e setTexture:tx_b_guide     atIndex:6];
            [e setTexture:tx_b_log_rg    atIndex:7];
            [e setTexture:tx_b_log_bg    atIndex:8];
            [e setTexture:tx_b_edge      atIndex:9];
            [e setTexture:tx_b_edge_raw  atIndex:10];
            [e setTexture:tx_b_fringe    atIndex:11];
            [e setTexture:tx_line        atIndex:12];
            [e setTexture:tx_mid         atIndex:13];
            [e setTexture:tx_d_rg        atIndex:14];
            [e setTexture:tx_d_bg        atIndex:15];
            [e setTexture:tx_d_g         atIndex:16];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        // Solo cleanup: reads tx_mid + solo masks, writes tx_dst.
        {
            id<MTLComputeCommandEncoder> e = [cb2 computeCommandEncoder];
            [e setComputePipelineState:p_solo];
            [e setTexture:tx_src        atIndex:0];
            [e setTexture:tx_mid        atIndex:1];
            [e setTexture:tx_G          atIndex:2];
            [e setTexture:tx_b_log_rg   atIndex:3];
            [e setTexture:tx_b_log_bg   atIndex:4];
            [e setTexture:tx_b_guide    atIndex:5];
            [e setTexture:tx_b_solo_r   atIndex:6];
            [e setTexture:tx_b_solo_b   atIndex:7];
            [e setTexture:tx_dst        atIndex:8];
            [e setTexture:tx_d_rg       atIndex:9];
            [e setTexture:tx_d_bg       atIndex:10];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:threadgroup];
            [e endEncoding];
        }

        [cb2 commit];
        [cb2 waitUntilCompleted];
        if (cb2.status != MTLCommandBufferStatusCompleted) {
            std::cerr << "❌ defringe phase 2 GPU command buffer failed" << std::endl;
            return false;
        }

        // Copy 4-channel result back to caller's 3-channel buffer.
        {
            const vector_float3* srcv = (const vector_float3*)[buf_dst4 contents];
            float (*dst)[3] = rgb_output.image;
#ifdef _OPENMP
            #pragma omp parallel for
#endif
            for (size_t i = 0; i < N; i++) {
                dst[i][0] = srcv[i].x;
                dst[i][1] = srcv[i].y;
                dst[i][2] = srcv[i].z;
            }
        }
        std::cout << "✅ [GPU] defringe (radius=" << radius
                  << " strength=" << strength
                  << " green=" << (defringe_green ? "on" : "off")
                  << " green_strength=" << green_strength_scale
                  << " max_edge=" << max_edge
                  << " max_guide=" << max_guide << ")" << std::endl;
        return true;
    }
#else
    (void)rgb_input; (void)rgb_output; (void)radius;
    (void)edge_threshold; (void)chroma_threshold;
    (void)strength; (void)defringe_green; (void)green_strength_scale;
    (void)reference_level; (void)edge_reference;
    return false;
#endif
}

//===================================================================
// 遅延ロード + キャッシュ方式の新しいシェーダー管理
//===================================================================

#ifdef __OBJC__
id<MTLComputePipelineState> GPUAccelerator::get_pipeline(const std::string& shader_name, std::string func_name) {
    @autoreleasepool {
        // パイプラインキャッシュから探して原始的に実装
        static std::unordered_map<std::string, id<MTLComputePipelineState>> pipeline_cache;

        if (func_name.empty()) {
            func_name = shader_name;
        }
        
        auto it = pipeline_cache.find(func_name);
        if (it != pipeline_cache.end() && it->second != nil) {
            std::cout << "[DEBUG] Using cached pipeline: " << shader_name << std::endl;
            return it->second;
        }
        
        std::cout << "[DEBUG] Compiling pipeline on-demand: " << shader_name << std::endl;
        
        // メモリキャッシュのみ使用、直接コンパイル実行
        id<MTLLibrary> library = compile_and_cache_shader(shader_name);
        
        if (!library) {
            shader_err() << "[ERROR] Failed to compile shader: " << shader_name << std::endl;
            return nil;
        }
        
        // 3. ライブラリから関数取得
        NSString* function_name = [NSString stringWithUTF8String:func_name.c_str()];
        id<MTLFunction> function = [library newFunctionWithName:function_name];
        
        if (!function) {
            std::cerr << "[ERROR] Function not found in shader: " << shader_name << std::endl;
            return nil;
        }
        
        // 4. パイプライン作成
        NSError* error = nil;
        const auto t_pipe0 = std::chrono::steady_clock::now();
        id<MTLComputePipelineState> pipeline = [pimpl_->device newComputePipelineStateWithFunction:function error:&error];
        const double pipe_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pipe0).count();

        if (!pipeline || error) {
            std::cerr << "[ERROR] Failed to create pipeline for: " << shader_name;
            if (error) {
                std::cerr << ", error: " << [[error localizedDescription] UTF8String];
            }
            std::cerr << std::endl;
            return nil;
        }

        // 5. キャッシュに保存
        pipeline_cache[func_name] = pipeline;
        std::cout << "[DEBUG] Pipeline compiled and cached: " << shader_name
                  << "::" << func_name
                  << " (link " << std::fixed << std::setprecision(1)
                  << pipe_ms << " ms)" << std::endl;
        
        return pipeline;
    }
}

// ファイルキャッシュ機能削除済み - メモリキャッシュのみ使用
id<MTLLibrary> GPUAccelerator::compile_and_cache_shader(const std::string& shader_name) {
    @autoreleasepool {
        // ライブラリレベルのキャッシュ：同じ .metal ファイルを複数の
        // カーネル取得時に毎回再コンパイルしないようにする。
        static std::unordered_map<std::string, id<MTLLibrary>> library_cache;
        auto lit = library_cache.find(shader_name);
        if (lit != library_cache.end() && lit->second != nil) {
            return lit->second;
        }

        if (shader_dir().empty()) return nil;   // 警告は shader_dir() が 1 回だけ出す

        // 1. シェーダーファイル読み込み
        std::string shader_source = load_shader_file(shader_name + ".metal");
        if (shader_source.empty()) {
            std::cerr << "[ERROR] Failed to load shader source: " << shader_name << std::endl;
            return nil;
        }
        
        // 2. ヘッダーファイルを結合
        std::string types_header = load_shader_file("shader_types.h");
        std::string common_header = load_shader_file("shader_common.h");
        std::string constants_header = load_shader_file("constants.h");
        
        if (types_header.empty() || common_header.empty() || constants_header.empty()) {
            std::cerr << "[ERROR] Failed to load shader headers for: " << shader_name << std::endl;
            return nil;
        }
        
        // 3. #include文を削除してヘッダー結合
        size_t pos;
        while ((pos = shader_source.find("#include \"shader_types.h\"")) != std::string::npos) {
            shader_source.erase(pos, strlen("#include \"shader_types.h\""));
        }
        while ((pos = shader_source.find("#include \"shader_common.h\"")) != std::string::npos) {
            shader_source.erase(pos, strlen("#include \"shader_common.h\""));
        }
        while ((pos = shader_source.find("#include \"constants.h\"")) != std::string::npos) {
            shader_source.erase(pos, strlen("#include \"constants.h\""));
        }
        while ((pos = shader_source.find("#include \"constants.h\"")) != std::string::npos) {
            shader_source.erase(pos, strlen("#include \"constants.h\""));
        }
        
        std::string combined_source = types_header + "\n" + common_header + "\n" + constants_header + "\n" + shader_source;
        
        // 4. Metalコンパイル（最適化オプション付き）
        NSString* ns_source = [NSString stringWithUTF8String:combined_source.c_str()];
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        
        // MTLLanguageVersionの互換性対応
        if (@available(macOS 11.0, *)) {
            options.languageVersion = MTLLanguageVersion2_3;
        } else {
            options.languageVersion = MTLLanguageVersion2_0; // macOS 10.15+対応
        }
        
        // 最適化オプション設定
        options.fastMathEnabled = YES;  // 高速数学演算
        
        // プリプロセッサ定義で最適化マクロを追加
        NSMutableDictionary* preprocessorMacros = [[NSMutableDictionary alloc] init];
        preprocessorMacros[@"METAL_OPTIMIZED"] = @"1";
        preprocessorMacros[@"FAST_MATH"] = @"1";
        preprocessorMacros[@"APPLE_M1_OPTIMIZED"] = @"1";
        options.preprocessorMacros = preprocessorMacros;
        
        NSError* error = nil;
        const auto t_compile0 = std::chrono::steady_clock::now();
        id<MTLLibrary> library = [pimpl_->device newLibraryWithSource:ns_source options:options error:&error];
        const double compile_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_compile0).count();

        if (error || !library) {
            std::cerr << "[ERROR] Failed to compile shader: " << shader_name;
            if (error) {
                std::cerr << ", error: " << [[error localizedDescription] UTF8String];
            }
            std::cerr << std::endl;
            return nil;
        }

        // Note: ファイルキャッシュは未実装、メモリキャッシュのみ使用
        std::cout << "[DEBUG] Shader compiled (memory cache only): " << shader_name
                  << " (newLibraryWithSource " << std::fixed << std::setprecision(1)
                  << compile_ms << " ms)" << std::endl;

        library_cache[shader_name] = library;
        return library;
    }
}

std::string GPUAccelerator::load_shader_file(const std::string& filename) {
    const std::string path = shader_dir() + "/" + filename;
    std::ifstream file(path);
    if (shader_dir().empty() || !file.is_open()) {
        shader_err() << "[SHADER] NOT FOUND: " << path << std::endl;
        return "";
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

#endif // __OBJC__

} // namespace libraw_enhanced
