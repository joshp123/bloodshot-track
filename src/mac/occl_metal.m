// Native Apple Silicon AVFoundation + CoreML (EdgeTAM v1.2 ANE) + Metal GPU occlusion prep.
// Compiled and linked directly by `bloodshot-track` via `package.blood` `ffi.macos`.
// Zero Python, zero ONNX Runtime, zero disk PNG intermediates.

#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreML/CoreML.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 1. Hardware-Accelerated 4K ROI Decode via AVAssetReader (VideoToolbox)
// ============================================================================

int32_t bs_occl_decode_roi_rgba8(
    const uint8_t* path_ptr, size_t path_len,
    double fps,
    uint64_t from_frame,
    uint64_t n_frames,
    int32_t roi_x, int32_t roi_y, int32_t roi_w, int32_t roi_h,
    uint8_t* out_rgba, size_t out_len)
{
    @autoreleasepool {
        if (!path_ptr || path_len == 0 || !out_rgba || n_frames == 0 || roi_w <= 0 || roi_h <= 0) {
            return -1;
        }
        size_t frame_bytes = (size_t)roi_w * (size_t)roi_h * 4;
        if (out_len < frame_bytes * (size_t)n_frames) return -2;

        NSString* path = [[NSString alloc] initWithBytes:path_ptr length:path_len encoding:NSUTF8StringEncoding];
        if (!path) return -3;
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:path] options:nil];
        __block NSArray<AVAssetTrack*>* tracks = nil;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack*>* t, NSError* e) {
            (void)e;
            tracks = t;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (!tracks || tracks.count == 0) return -4;
        AVAssetTrack* track = tracks[0];

        NSError* err = nil;
        AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&err];
        if (!reader || err) return -5;

        // Pre-roll 1.0 s before target frame for exact HEVC GOP keyframe decode
        double t_start = ((double)from_frame / fps) - 1.0;
        if (t_start < 0.0) t_start = 0.0;
        double dur = ((double)n_frames / fps) + 2.5;
        reader.timeRange = CMTimeRangeMake(
            CMTimeMakeWithSeconds(t_start, 60000),
            CMTimeMakeWithSeconds(dur, 60000));

        NSDictionary* outSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
        };
        AVAssetReaderTrackOutput* output =
            [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:outSettings];
        output.alwaysCopiesSampleData = NO;
        if (![reader canAddOutput:output]) return -6;
        [reader addOutput:output];
        if (![reader startReading]) return -7;

        uint64_t got = 0;
        while (got < n_frames) {
            @autoreleasepool {
                CMSampleBufferRef sb = [output copyNextSampleBuffer];
                if (!sb) break;
                CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
                double pts_s = CMTimeGetSeconds(pts);
                int64_t frame_idx = (int64_t)llround(pts_s * fps);
                if (frame_idx < (int64_t)from_frame) {
                    CFRelease(sb);
                    continue;
                }
                CVImageBufferRef img = CMSampleBufferGetImageBuffer(sb);
                if (!img) {
                    CFRelease(sb);
                    continue;
                }
                CVPixelBufferLockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
                int32_t bw = (int32_t)CVPixelBufferGetWidth(img);
                int32_t bh = (int32_t)CVPixelBufferGetHeight(img);
                size_t bpr = CVPixelBufferGetBytesPerRow(img);
                const uint8_t* base = (const uint8_t*)CVPixelBufferGetBaseAddress(img);

                uint8_t* dst_frame = out_rgba + (size_t)got * frame_bytes;
                for (int32_t y = 0; y < roi_h; y++) {
                    int32_t sy = roi_y + y;
                    if (sy < 0) sy = 0;
                    if (sy >= bh) sy = bh - 1;
                    const uint8_t* src_row = base + (size_t)sy * bpr;
                    uint8_t* dst_row = dst_frame + (size_t)y * (size_t)roi_w * 4;
                    int32_t x0 = roi_x < 0 ? 0 : (roi_x >= bw ? bw - 1 : roi_x);
                    int32_t copy_w = roi_w;
                    if (x0 + copy_w > bw) copy_w = bw - x0;
                    const uint8_t* sp = src_row + (size_t)x0 * 4;
                    // BGRA8 -> RGBA8 swap
                    for (int32_t x = 0; x < copy_w; x++) {
                        dst_row[x * 4 + 0] = sp[x * 4 + 2];
                        dst_row[x * 4 + 1] = sp[x * 4 + 1];
                        dst_row[x * 4 + 2] = sp[x * 4 + 0];
                        dst_row[x * 4 + 3] = 255;
                    }
                    for (int32_t x = copy_w; x < roi_w; x++) {
                        dst_row[x * 4 + 0] = 0;
                        dst_row[x * 4 + 1] = 0;
                        dst_row[x * 4 + 2] = 0;
                        dst_row[x * 4 + 3] = 255;
                    }
                }
                CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
                CFRelease(sb);
                got++;
            }
        }
        [reader cancelReading];
        return (got == n_frames) ? 0 : -8;
    }
}

// ============================================================================
// 2. Native CoreML EdgeTAM v1.2 ANE Surface-Seeded Video Visibility Runner
//    - Binary 0/1 mask_input (per jutsuhq/edgetam-coreml v1.2 convert.py)
//    - object_score > 0 memory gating, masked-empty-slots propagator
//    - Zero disk PNGs: feeds CVPixelBuffer straight from in-RAM RGBA8 frames!
// ============================================================================

static MLModel* load_mlmodel(NSString* dir, NSString* name, MLComputeUnits units, NSError** err) {
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = units;
    NSString* full = [NSString stringWithFormat:@"%@/%@.mlmodelc", dir, name];
    return [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:full] configuration:cfg error:err];
}

static MLMultiArray* make_zero_fp16(NSArray<NSNumber*>* shape, NSError** err) {
    MLMultiArray* arr = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:err];
    if (arr) memset(arr.dataPointer, 0, (size_t)arr.count * sizeof(_Float16));
    return arr;
}

static void ml_to_f32(MLMultiArray* arr, float* dst, size_t n) {
    if (arr.dataType == MLMultiArrayDataTypeFloat16) {
        const _Float16* p = (const _Float16*)arr.dataPointer;
        for (size_t i = 0; i < n; i++) dst[i] = (float)p[i];
    } else {
        const float* p = (const float*)arr.dataPointer;
        memcpy(dst, p, n * sizeof(float));
    }
}

static void f32_to_fp16(const float* src, _Float16* dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = (_Float16)src[i];
}

static CVPixelBufferRef make_bgra1024_from_rgba_sub(
    const uint8_t* rgba, int32_t stride_w, int32_t total_h,
    int32_t sub_x, int32_t sub_y, int32_t sub_w, int32_t sub_h)
{
    if (sub_x < 0) sub_x = 0;
    if (sub_y < 0) sub_y = 0;
    if (sub_w <= 0 || sub_x + sub_w > stride_w) sub_w = stride_w - sub_x;
    if (sub_h <= 0 || sub_y + sub_h > total_h) sub_h = total_h - sub_y;
    if (sub_w <= 0 || sub_h <= 0) return NULL;
    NSDictionary* attrs = @{
        (id)kCVPixelBufferCGImageCompatibilityKey: @YES,
        (id)kCVPixelBufferCGBitmapContextCompatibilityKey: @YES,
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
    };
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, 1024, 1024, kCVPixelFormatType_32BGRA,
                            (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess || !pb) {
        return NULL;
    }
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t* dst_base = (uint8_t*)CVPixelBufferGetBaseAddress(pb);
    size_t dst_bpr = CVPixelBufferGetBytesPerRow(pb);

    const uint8_t* sub_ptr = rgba + ((size_t)sub_y * (size_t)stride_w + (size_t)sub_x) * 4;
    vImage_Buffer srcBuf = { (void*)sub_ptr, (vImagePixelCount)sub_h, (vImagePixelCount)sub_w, (size_t)stride_w * 4 };
    vImage_Buffer dstBuf = { dst_base, 1024, 1024, dst_bpr };
    vImageScale_ARGB8888(&srcBuf, &dstBuf, NULL, kvImageNoFlags);
    const uint8_t permMap[4] = { 2, 1, 0, 3 };
    vImagePermuteChannels_ARGB8888(&dstBuf, &dstBuf, permMap, kvImageNoFlags);

    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

static CVPixelBufferRef make_bgra1024_from_rgba(const uint8_t* rgba, int32_t w, int32_t h) {
    return make_bgra1024_from_rgba_sub(rgba, w, h, 0, 0, w, h);
}

static void rasterize_quad_mask_1024(const float* q, int32_t roi_w, int32_t roi_h, _Float16* dst) {
    memset(dst, 0, 1024 * 1024 * sizeof(_Float16));
    float sx = 1024.0f / (float)roi_w;
    float sy = 1024.0f / (float)roi_h;
    float px[4], py[4];
    float minx = 1024.0f, maxx = 0.0f, miny = 1024.0f, maxy = 0.0f;
    for (int k = 0; k < 4; k++) {
        px[k] = q[k * 2 + 0] * sx;
        py[k] = q[k * 2 + 1] * sy;
        if (px[k] < minx) minx = px[k];
        if (px[k] > maxx) maxx = px[k];
        if (py[k] < miny) miny = py[k];
        if (py[k] > maxy) maxy = py[k];
    }
    int x0 = (int)floorf(minx); if (x0 < 0) x0 = 0;
    int x1 = (int)ceilf(maxx);  if (x1 > 1023) x1 = 1023;
    int y0 = (int)floorf(miny); if (y0 < 0) y0 = 0;
    int y1 = (int)ceilf(maxy);  if (y1 > 1023) y1 = 1023;

    // Signed cross-product test for convex quad (both CW and CCW windings)
    float area = 0.0f;
    for (int k = 0; k < 4; k++) {
        int nk = (k + 1) & 3;
        area += px[k] * py[nk] - px[nk] * py[k];
    }
    float sign = (area >= 0.0f) ? 1.0f : -1.0f;
    for (int y = y0; y <= y1; y++) {
        float fy = (float)y + 0.5f;
        for (int x = x0; x <= x1; x++) {
            float fx = (float)x + 0.5f;
            int inside = 1;
            for (int k = 0; k < 4; k++) {
                int nk = (k + 1) & 3;
                float cross = (px[nk] - px[k]) * (fy - py[k]) - (py[nk] - py[k]) * (fx - px[k]);
                if (cross * sign < 0.0f) { inside = 0; break; }
            }
            if (inside) dst[y * 1024 + x] = (_Float16)1.0f;
        }
    }
}

static void resize_mask_1024_to_roi_opt(MLMultiArray* hi_mask, uint8_t* dst, int32_t roi_w, int32_t roi_h, bool invert) {
    uint8_t* tmp1024 = (uint8_t*)malloc(1024 * 1024);
    if (!tmp1024) return;
    if (hi_mask.dataType == MLMultiArrayDataTypeFloat16) {
        const _Float16* p = (const _Float16*)hi_mask.dataPointer;
        for (size_t i = 0; i < 1024 * 1024; i++) {
            float v = (float)p[i];
            if (v > 12.0f) v = 12.0f;
            if (v < -12.0f) v = -12.0f;
            float prob = 1.0f / (1.0f + expf(-v));
            uint8_t u = (uint8_t)(prob * 255.0f + 0.5f);
            tmp1024[i] = invert ? (uint8_t)(255 - u) : u;
        }
    } else {
        const float* p = (const float*)hi_mask.dataPointer;
        for (size_t i = 0; i < 1024 * 1024; i++) {
            float v = p[i];
            if (v > 12.0f) v = 12.0f;
            if (v < -12.0f) v = -12.0f;
            float prob = 1.0f / (1.0f + expf(-v));
            uint8_t u = (uint8_t)(prob * 255.0f + 0.5f);
            tmp1024[i] = invert ? (uint8_t)(255 - u) : u;
        }
    }
    vImage_Buffer srcBuf = { tmp1024, 1024, 1024, 1024 };
    vImage_Buffer dstBuf = { dst, (vImagePixelCount)roi_h, (vImagePixelCount)roi_w, (size_t)roi_w };
    vImageScale_Planar8(&srcBuf, &dstBuf, NULL, kvImageNoFlags);
    free(tmp1024);
}

static void resize_mask_1024_to_roi(MLMultiArray* hi_mask, uint8_t* dst, int32_t roi_w, int32_t roi_h) {
    resize_mask_1024_to_roi_opt(hi_mask, dst, roi_w, roi_h, false);
}

typedef struct {
    float feat[512 * 64];
    float pos[512 * 64];
    float ptr[256];
} EtamMemEntry;

typedef struct {
    MLModel* encoder;
    MLModel* initializer;
    MLModel* memEncoder;
    MLModel* propagator;
} EtamBundle;

static EtamBundle g_etam = { nil, nil, nil, nil };
static NSString* g_etam_dir = nil;

static void scatter_mask_1024_to_roi_sub_min(
    MLMultiArray* hi_mask, uint8_t* dst,
    int32_t mask_w, int32_t mask_h,
    int32_t roi_w, int32_t roi_h,
    int32_t sub_x, int32_t sub_y, int32_t sub_w, int32_t sub_h,
    bool invert)
{
    int32_t mx0 = (int32_t)floorf((float)sub_x * (float)mask_w / (float)roi_w);
    int32_t my0 = (int32_t)floorf((float)sub_y * (float)mask_h / (float)roi_h);
    int32_t mx1 = (int32_t)ceilf((float)(sub_x + sub_w) * (float)mask_w / (float)roi_w);
    int32_t my1 = (int32_t)ceilf((float)(sub_y + sub_h) * (float)mask_h / (float)roi_h);
    if (mx0 < 0) mx0 = 0; if (my0 < 0) my0 = 0;
    if (mx1 > mask_w) mx1 = mask_w; if (my1 > mask_h) my1 = mask_h;
    int32_t mw = mx1 - mx0, mh = my1 - my0;
    if (mw <= 0 || mh <= 0) return;
    uint8_t* sub_lr = (uint8_t*)malloc((size_t)mw * (size_t)mh);
    if (!sub_lr) return;
    resize_mask_1024_to_roi_opt(hi_mask, sub_lr, mw, mh, invert);
    for (int32_t y = 0; y < mh; y++) {
        uint8_t* drow = dst + (size_t)(my0 + y) * (size_t)mask_w + (size_t)mx0;
        const uint8_t* srow = sub_lr + (size_t)y * (size_t)mw;
        for (int32_t x = 0; x < mw; x++) {
            if (srow[x] < drow[x]) drow[x] = srow[x];
        }
    }
    free(sub_lr);
}

static int ensure_etam_loaded(NSString* dir) {
    if (g_etam.encoder && g_etam_dir && [g_etam_dir isEqualToString:dir]) return 0;
    NSFileManager* fm = [NSFileManager defaultManager];
    NSString* names[4] = {
        @"EdgeTAMVideoImageEncoder",
        @"EdgeTAMVideoInitializer",
        @"EdgeTAMVideoMemoryEncoder",
        @"EdgeTAMVideoPropagator",
    };
    for (int i = 0; i < 4; i++) {
        NSString* full = [NSString stringWithFormat:@"%@/%@.mlmodelc", dir, names[i]];
        if (![fm fileExistsAtPath:full]) {
            fprintf(stderr, "bloodshot-track: missing CoreML model '%s' (pass --models-dir or set BLOODSHOT_TRACK_MODELS_DIR)\n", full.UTF8String);
            return -11 - i;
        }
    }
    NSError* err = nil;
    g_etam.encoder     = load_mlmodel(dir, @"EdgeTAMVideoImageEncoder",  MLComputeUnitsCPUAndNeuralEngine, &err);
    if (!g_etam.encoder) { fprintf(stderr, "bloodshot-track: failed loading EdgeTAMVideoImageEncoder: %s\n", err ? err.localizedDescription.UTF8String : "unknown"); return -11; }
    g_etam.initializer = load_mlmodel(dir, @"EdgeTAMVideoInitializer",   MLComputeUnitsAll, &err);
    if (!g_etam.initializer) { fprintf(stderr, "bloodshot-track: failed loading EdgeTAMVideoInitializer: %s\n", err ? err.localizedDescription.UTF8String : "unknown"); return -12; }
    g_etam.memEncoder  = load_mlmodel(dir, @"EdgeTAMVideoMemoryEncoder", MLComputeUnitsCPUAndNeuralEngine, &err);
    if (!g_etam.memEncoder) { fprintf(stderr, "bloodshot-track: failed loading EdgeTAMVideoMemoryEncoder: %s\n", err ? err.localizedDescription.UTF8String : "unknown"); return -13; }
    g_etam.propagator  = load_mlmodel(dir, @"EdgeTAMVideoPropagator",    MLComputeUnitsCPUAndNeuralEngine, &err);
    if (!g_etam.propagator) { fprintf(stderr, "bloodshot-track: failed loading EdgeTAMVideoPropagator: %s\n", err ? err.localizedDescription.UTF8String : "unknown"); return -14; }
    g_etam_dir = [dir copy];
    return 0;
}

static void place_mem_slot(
    const EtamMemEntry* e, int slot, int row,
    const float* temporal, _Float16* spatial_bank, _Float16* spatial_pos)
{
    size_t off = (size_t)slot * 512 * 64;
    f32_to_fp16(e->feat, spatial_bank + off, 512 * 64);
    const float* t_row = temporal + (size_t)row * 64;
    _Float16* p_dst = spatial_pos + off;
    for (int t = 0; t < 512; t++) {
        const float* p_src = e->pos + (size_t)t * 64;
        _Float16* p_out = p_dst + (size_t)t * 64;
        for (int c = 0; c < 64; c++) {
            p_out[c] = (_Float16)(p_src[c] + t_row[c]);
        }
    }
}

static void record_sample_if_needed(
    uint64_t cur,
    const uint64_t* sample_indices, uint64_t n_samples,
    const uint8_t* frame_rgba, MLMultiArray* hi_mask,
    int32_t roi_w, int32_t roi_h,
    uint8_t* out_clean_rgba, uint8_t* out_clean_masks)
{
    size_t f_rgba_bytes = (size_t)roi_w * (size_t)roi_h * 4;
    size_t f_mask_bytes = (size_t)roi_w * (size_t)roi_h;
    for (uint64_t s = 0; s < n_samples; s++) {
        if (sample_indices[s] == cur) {
            memcpy(out_clean_rgba + (size_t)s * f_rgba_bytes, frame_rgba, f_rgba_bytes);
            resize_mask_1024_to_roi(hi_mask, out_clean_masks + (size_t)s * f_mask_bytes, roi_w, roi_h);
        }
    }
}

int32_t bs_occl_stream_edgetam(
    const uint8_t* path_ptr, size_t path_len,
    double fps,
    uint64_t from_frame,
    uint64_t n_frames,
    int32_t roi_x, int32_t roi_y, int32_t roi_w, int32_t roi_h,
    const uint8_t* models_dir_ptr, size_t models_dir_len,
    uint64_t seed_idx,
    const float* seed_quad, size_t seed_quad_len,
    int32_t mask_w, int32_t mask_h,
    const uint64_t* sample_indices, size_t n_samples,
    uint8_t* out_lowres_masks, size_t out_lowres_len,
    uint8_t* out_clean_rgba, size_t out_clean_rgba_len,
    uint8_t* out_clean_masks, size_t out_clean_masks_len)
{
    @autoreleasepool {
        if (!path_ptr || !models_dir_ptr || !out_lowres_masks) return -1;
        if (!seed_quad || seed_quad_len < 8 || !out_clean_rgba || !out_clean_masks) return -1;
        if (seed_idx >= n_frames || n_frames == 0 || mask_w <= 0 || mask_h <= 0) return -2;
        size_t f_rgba_bytes = (size_t)roi_w * (size_t)roi_h * 4;
        size_t f_mask_bytes = (size_t)roi_w * (size_t)roi_h;
        size_t lr_mask_bytes = (size_t)mask_w * (size_t)mask_h;
        if (out_lowres_len < lr_mask_bytes * (size_t)n_frames) return -3;
        if (n_samples > 0 && out_clean_rgba_len < f_rgba_bytes * (size_t)n_samples) return -4;
        if (n_samples > 0 && out_clean_masks_len < f_mask_bytes * (size_t)n_samples) return -5;

        NSString* dir = [[NSString alloc] initWithBytes:models_dir_ptr length:models_dir_len encoding:NSUTF8StringEncoding];
        int rc = ensure_etam_loaded(dir);
        if (rc != 0) return rc;

        const uint64_t CHUNK = 24;
        uint8_t* chunk_buf = (uint8_t*)malloc(f_rgba_bytes * (size_t)CHUNK);
        if (!chunk_buf) return -15;

        NSError* err = nil;
        float sx = 1024.0f / (float)roi_w;
        float sy = 1024.0f / (float)roi_h;

        MLMultiArray* maskIn = make_zero_fp16(@[@1, @1, @1024, @1024], &err);
        float cx = 0.25f * (seed_quad[0] + seed_quad[2] + seed_quad[4] + seed_quad[6]);
        float cy = 0.25f * (seed_quad[1] + seed_quad[3] + seed_quad[5] + seed_quad[7]);
        MLMultiArray* ptCoords = [[MLMultiArray alloc] initWithShape:@[@1, @9, @2] dataType:MLMultiArrayDataTypeFloat16 error:&err];
        MLMultiArray* ptLabels = [[MLMultiArray alloc] initWithShape:@[@1, @9] dataType:MLMultiArrayDataTypeInt32 error:&err];
        _Float16* pPtr = (_Float16*)ptCoords.dataPointer;
        int32_t* lPtr = (int32_t*)ptLabels.dataPointer;

        pPtr[0] = (_Float16)(cx * sx); pPtr[1] = (_Float16)(cy * sy); lPtr[0] = 1;
        for (int k = 0; k < 4; k++) {
            float px = cx + 0.55f * (seed_quad[k * 2 + 0] - cx);
            float py = cy + 0.55f * (seed_quad[k * 2 + 1] - cy);
            pPtr[(1 + k) * 2 + 0] = (_Float16)(px * sx);
            pPtr[(1 + k) * 2 + 1] = (_Float16)(py * sy);
            lPtr[1 + k] = 1;
        }
        for (int k = 0; k < 4; k++) {
            int nk = (k + 1) & 3;
            float mx = 0.5f * (seed_quad[k * 2 + 0] + seed_quad[nk * 2 + 0]);
            float my = 0.5f * (seed_quad[k * 2 + 1] + seed_quad[nk * 2 + 1]);
            float ox = mx + 0.25f * (mx - cx);
            float oy = my + 0.25f * (my - cy);
            if (ox < 2.0f) ox = 2.0f;
            if (ox > (float)(roi_w - 3)) ox = (float)(roi_w - 3);
            if (oy < 2.0f) oy = 2.0f;
            if (oy > (float)(roi_h - 3)) oy = (float)(roi_h - 3);
            pPtr[(5 + k) * 2 + 0] = (_Float16)(ox * sx);
            pPtr[(5 + k) * 2 + 1] = (_Float16)(oy * sy);
            lPtr[5 + k] = 0;
        }
        rasterize_quad_mask_1024(seed_quad, roi_w, roi_h, (_Float16*)maskIn.dataPointer);

        if (bs_occl_decode_roi_rgba8(path_ptr, path_len, fps, from_frame + seed_idx, 1,
                                     roi_x, roi_y, roi_w, roi_h, chunk_buf, f_rgba_bytes) != 0) {
            free(chunk_buf);
            return -19;
        }
        CVPixelBufferRef pbSeed = make_bgra1024_from_rgba(chunk_buf, roi_w, roi_h);
        if (!pbSeed) { free(chunk_buf); return -20; }
        id<MLFeatureProvider> encSeed = [g_etam.encoder predictionFromFeatures:
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:pbSeed]} error:&err]
            error:&err];
        CVPixelBufferRelease(pbSeed);
        if (!encSeed || err) { free(chunk_buf); return -21; }

        NSDictionary* initDict = @{
            @"initial_vision_features": [encSeed featureValueForName:@"initial_vision_features"],
            @"high_res_feature_0": [encSeed featureValueForName:@"high_res_feature_0"],
            @"high_res_feature_1": [encSeed featureValueForName:@"high_res_feature_1"],
            @"point_coords": [MLFeatureValue featureValueWithMultiArray:ptCoords],
            @"point_labels": [MLFeatureValue featureValueWithMultiArray:ptLabels],
            @"mask_input": [MLFeatureValue featureValueWithMultiArray:maskIn],
        };
        id<MLFeatureProvider> initOut = [g_etam.initializer predictionFromFeatures:
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:initDict error:&err] error:&err];
        if (!initOut || err) { free(chunk_buf); return -22; }

        MLMultiArray* seedMask = [initOut featureValueForName:@"high_res_mask"].multiArrayValue;
        resize_mask_1024_to_roi_opt(seedMask, out_lowres_masks + (size_t)seed_idx * lr_mask_bytes, mask_w, mask_h, false);
        if (n_samples > 0) {
            record_sample_if_needed(seed_idx, sample_indices, n_samples, chunk_buf, seedMask,
                                    roi_w, roi_h, out_clean_rgba, out_clean_masks);
        }

        MLMultiArray* seedBin = make_zero_fp16(@[@1, @1, @1024, @1024], &err);
        {
            _Float16* dst = (_Float16*)seedBin.dataPointer;
            if (seedMask.dataType == MLMultiArrayDataTypeFloat16) {
                const _Float16* src = (const _Float16*)seedMask.dataPointer;
                for (size_t i = 0; i < 1024 * 1024; i++) dst[i] = ((float)src[i] > 0.0f) ? (_Float16)30.0f : (_Float16)(-30.0f);
            } else {
                const float* src = (const float*)seedMask.dataPointer;
                for (size_t i = 0; i < 1024 * 1024; i++) dst[i] = (src[i] > 0.0f) ? (_Float16)30.0f : (_Float16)(-30.0f);
            }
        }

        id<MLFeatureProvider> memSeed = [g_etam.memEncoder predictionFromFeatures:
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"raw_vision_features": [encSeed featureValueForName:@"raw_vision_features"],
                @"high_res_mask": [MLFeatureValue featureValueWithMultiArray:seedBin],
                @"object_score": [initOut featureValueForName:@"object_score"],
            } error:&err] error:&err];
        if (!memSeed || err) { free(chunk_buf); return -23; }

        EtamMemEntry* seedEntry = (EtamMemEntry*)calloc(1, sizeof(EtamMemEntry));
        float* temporal = (float*)calloc(7 * 64, sizeof(float));
        ml_to_f32([memSeed featureValueForName:@"memory_features"].multiArrayValue, seedEntry->feat, 512 * 64);
        ml_to_f32([memSeed featureValueForName:@"memory_positions"].multiArrayValue, seedEntry->pos, 512 * 64);
        ml_to_f32([initOut featureValueForName:@"object_pointer"].multiArrayValue, seedEntry->ptr, 256);
        ml_to_f32([memSeed featureValueForName:@"temporal_positions"].multiArrayValue, temporal, 7 * 64);

        MLMultiArray* spatialBank = make_zero_fp16(@[@1, @7, @512, @64], &err);
        MLMultiArray* spatialPos  = make_zero_fp16(@[@1, @7, @512, @64], &err);
        MLMultiArray* ptrBank     = make_zero_fp16(@[@1, @16, @256], &err);
        MLMultiArray* attnBias    = make_zero_fp16(@[@1, @1, @1, @3648], &err);
        EtamMemEntry* ring = (EtamMemEntry*)calloc(16, sizeof(EtamMemEntry));

        int (^run_one_frame)(uint64_t, const uint8_t*, int*) = ^int(uint64_t cur, const uint8_t* rgba, int* p_ring_len) {
            @autoreleasepool {
                NSError* lerr = nil;
                CVPixelBufferRef pb = make_bgra1024_from_rgba(rgba, roi_w, roi_h);
                if (!pb) return -29;
                id<MLFeatureProvider> enc = [g_etam.encoder predictionFromFeatures:
                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:pb]} error:&lerr]
                    error:&lerr];
                CVPixelBufferRelease(pb);
                if (!enc || lerr) return -30;

                memset(spatialBank.dataPointer, 0, (size_t)spatialBank.count * sizeof(_Float16));
                memset(spatialPos.dataPointer,  0, (size_t)spatialPos.count  * sizeof(_Float16));
                memset(ptrBank.dataPointer,     0, (size_t)ptrBank.count     * sizeof(_Float16));

                _Float16* sb = (_Float16*)spatialBank.dataPointer;
                _Float16* sp = (_Float16*)spatialPos.dataPointer;
                _Float16* pb_ptr = (_Float16*)ptrBank.dataPointer;

                place_mem_slot(seedEntry, 6, 6, temporal, sb, sp);
                f32_to_fp16(seedEntry->ptr, pb_ptr, 256);

                int ring_len = *p_ring_len;
                int n_sp = ring_len < 6 ? ring_len : 6;
                for (int back = 0; back < n_sp; back++) {
                    int r_idx = ring_len - 1 - back;
                    place_mem_slot(&ring[r_idx], back, back, temporal, sb, sp);
                }
                int n_pt = ring_len < 15 ? ring_len : 15;
                for (int k = 0; k < n_pt; k++) {
                    int r_idx = ring_len - 1 - k;
                    f32_to_fp16(ring[r_idx].ptr, pb_ptr + (size_t)(k + 1) * 256, 256);
                }
                _Float16* ab = (_Float16*)attnBias.dataPointer;
                for (int slot = 0; slot < 7; slot++) {
                    BOOL valid = (slot == 6) || (slot < n_sp);
                    _Float16 val = valid ? (_Float16)0.0f : (_Float16)(-10000.0f);
                    _Float16* row = ab + (size_t)slot * 512;
                    for (int t = 0; t < 512; t++) row[t] = val;
                }
                for (int p = 0; p < 16; p++) {
                    BOOL valid = (p == 0) || (p <= n_pt);
                    _Float16 val = valid ? (_Float16)0.0f : (_Float16)(-10000.0f);
                    ab[3584 + p * 4 + 0] = val; ab[3584 + p * 4 + 1] = val;
                    ab[3584 + p * 4 + 2] = val; ab[3584 + p * 4 + 3] = val;
                }

                id<MLFeatureProvider> prop = [g_etam.propagator predictionFromFeatures:
                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                        @"raw_vision_features": [enc featureValueForName:@"raw_vision_features"],
                        @"high_res_feature_0":  [enc featureValueForName:@"high_res_feature_0"],
                        @"high_res_feature_1":  [enc featureValueForName:@"high_res_feature_1"],
                        @"spatial_bank":        [MLFeatureValue featureValueWithMultiArray:spatialBank],
                        @"spatial_positions":   [MLFeatureValue featureValueWithMultiArray:spatialPos],
                        @"pointer_bank":        [MLFeatureValue featureValueWithMultiArray:ptrBank],
                        @"attention_bias":      [MLFeatureValue featureValueWithMultiArray:attnBias],
                    } error:&lerr] error:&lerr];
                if (!prop || lerr) return -31;

                MLMultiArray* hiMask = [prop featureValueForName:@"high_res_mask"].multiArrayValue;
                resize_mask_1024_to_roi_opt(hiMask, out_lowres_masks + (size_t)cur * lr_mask_bytes, mask_w, mask_h, false);
                if (n_samples > 0) {
                    record_sample_if_needed(cur, sample_indices, n_samples, rgba, hiMask,
                                            roi_w, roi_h, out_clean_rgba, out_clean_masks);
                }

                float obj_score = 1.0f;
                ml_to_f32([prop featureValueForName:@"object_score"].multiArrayValue, &obj_score, 1);
                if (obj_score > 0.0f) {
                    if (ring_len == 15) {
                        memmove(&ring[0], &ring[1], 14 * sizeof(EtamMemEntry));
                        ring_len = 14;
                    }
                    ml_to_f32([prop featureValueForName:@"memory_features"].multiArrayValue, ring[ring_len].feat, 512 * 64);
                    ml_to_f32([prop featureValueForName:@"memory_positions"].multiArrayValue, ring[ring_len].pos, 512 * 64);
                    ml_to_f32([prop featureValueForName:@"object_pointer"].multiArrayValue, ring[ring_len].ptr, 256);
                    ring_len++;
                }
                *p_ring_len = ring_len;
                return 0;
            }
        };

        // Pass A: Forward from seed_idx+1 .. n_frames-1 in bounded CHUNK-frame slices
        {
            int ring_len = 0;
            uint64_t pos = seed_idx + 1;
            while (pos < n_frames) {
                uint64_t cnt = (n_frames - pos < CHUNK) ? (n_frames - pos) : CHUNK;
                int drc = bs_occl_decode_roi_rgba8(path_ptr, path_len, fps, from_frame + pos, cnt,
                                                   roi_x, roi_y, roi_w, roi_h, chunk_buf, f_rgba_bytes * (size_t)cnt);
                if (drc != 0) { free(chunk_buf); free(seedEntry); free(temporal); free(ring); return -32; }
                for (uint64_t k = 0; k < cnt; k++) {
                    int r = run_one_frame(pos + k, chunk_buf + (size_t)k * f_rgba_bytes, &ring_len);
                    if (r != 0) { free(chunk_buf); free(seedEntry); free(temporal); free(ring); return r; }
                }
                pos += cnt;
            }
        }

        // Pass B: Backward from seed_idx-1 .. 0 in bounded CHUNK-frame slices
        if (seed_idx > 0) {
            int ring_len = 0;
            uint64_t end_excl = seed_idx;
            while (end_excl > 0) {
                uint64_t start = (end_excl > CHUNK) ? (end_excl - CHUNK) : 0;
                uint64_t cnt = end_excl - start;
                int drc = bs_occl_decode_roi_rgba8(path_ptr, path_len, fps, from_frame + start, cnt,
                                                   roi_x, roi_y, roi_w, roi_h, chunk_buf, f_rgba_bytes * (size_t)cnt);
                if (drc != 0) { free(chunk_buf); free(seedEntry); free(temporal); free(ring); return -33; }
                for (int64_t k = (int64_t)cnt - 1; k >= 0; k--) {
                    int r = run_one_frame(start + (uint64_t)k, chunk_buf + (size_t)k * f_rgba_bytes, &ring_len);
                    if (r != 0) { free(chunk_buf); free(seedEntry); free(temporal); free(ring); return r; }
                }
                end_excl = start;
            }
        }

        free(chunk_buf);
        free(seedEntry);
        free(temporal);
        free(ring);
        return 0;
    }
}

// Single-pass shared-encoder multi-object foreground tracker: decodes video & runs
// EdgeTAMVideoImageEncoder ONCE per frame across all G foreground objects (3-5x faster, O(1) RAM).
int32_t bs_occl_stream_edgetam_fg_multi(
    const uint8_t* path_ptr, size_t path_len,
    double fps,
    uint64_t from_frame,
    uint64_t n_frames,
    int32_t roi_x, int32_t roi_y, int32_t roi_w, int32_t roi_h,
    const int32_t* crop_xy, size_t crop_xy_len,
    int32_t crop_w, int32_t crop_h,
    const uint8_t* models_dir_ptr, size_t models_dir_len,
    const uint64_t* group_seeds, size_t n_groups,
    const uint64_t* group_pt_offs, size_t group_pt_offs_len,
    const uint64_t* group_pt_cnts, size_t group_pt_cnts_len,
    const float* fg_pts, size_t fg_pts_len,
    const int32_t* fg_labels, size_t fg_labels_len,
    int32_t mask_w, int32_t mask_h,
    uint8_t* out_lowres_masks, size_t out_lowres_len)
{
    @autoreleasepool {
        if (!path_ptr || !models_dir_ptr || !group_seeds || !group_pt_offs || !group_pt_cnts ||
            !fg_pts || !fg_labels || !out_lowres_masks) return -1;
        if (n_groups == 0 || n_groups > 32 || group_pt_offs_len < n_groups || group_pt_cnts_len < n_groups ||
            n_frames == 0 || mask_w <= 0 || mask_h <= 0) return -2;
        size_t f_rgba_bytes = (size_t)roi_w * (size_t)roi_h * 4;
        size_t lr_mask_bytes = (size_t)mask_w * (size_t)mask_h;
        if (out_lowres_len < lr_mask_bytes * (size_t)n_frames) return -3;
        bool use_sub = (crop_xy != NULL && crop_xy_len >= n_frames * 2 && crop_w > 0 && crop_h > 0 &&
                        (crop_w < roi_w || crop_h < roi_h));
        int32_t eff_w = use_sub ? crop_w : roi_w;
        int32_t eff_h = use_sub ? crop_h : roi_h;

        NSString* dir = [[NSString alloc] initWithBytes:models_dir_ptr length:models_dir_len encoding:NSUTF8StringEncoding];
        int rc = ensure_etam_loaded(dir);
        if (rc != 0) return rc;

        memset(out_lowres_masks, 255, lr_mask_bytes * (size_t)n_frames);
        const uint64_t CHUNK = 24;
        uint8_t* chunk_buf = (uint8_t*)malloc(f_rgba_bytes * (size_t)CHUNK);
        uint8_t* tmp_lr = (uint8_t*)malloc(lr_mask_bytes);
        EtamMemEntry* seedEntries = (EtamMemEntry*)calloc(n_groups, sizeof(EtamMemEntry));
        float* temporals = (float*)calloc(n_groups * 7 * 64, sizeof(float));
        EtamMemEntry* rings = (EtamMemEntry*)calloc(n_groups * 16, sizeof(EtamMemEntry));
        int* ring_lens = (int*)calloc(n_groups, sizeof(int));
        int32_t ret = 0;
        if (!chunk_buf || !tmp_lr || !seedEntries || !temporals || !rings || !ring_lens) {
            ret = -16;
            goto cleanup;
        }

        {
            NSError* err = nil;
            float sx = 1024.0f / (float)eff_w;
            float sy = 1024.0f / (float)eff_h;

            // 1. Initialize every group at its seed frame (reusing encSeed across groups sharing a seed frame)
            uint64_t last_seed = UINT64_MAX;
            id<MLFeatureProvider> cachedEncSeed = nil;
            for (size_t g = 0; g < n_groups; g++) {
                uint64_t sidx = group_seeds[g];
                uint64_t poff = group_pt_offs[g];
                uint64_t pcnt = group_pt_cnts[g];
                if (sidx >= n_frames || pcnt == 0 || pcnt > 16 || poff + pcnt > fg_labels_len || (poff + pcnt) * 2 > fg_pts_len) {
                    ret = -18;
                    goto cleanup;
                }
                int32_t scx = use_sub ? crop_xy[sidx * 2 + 0] : 0;
                int32_t scy = use_sub ? crop_xy[sidx * 2 + 1] : 0;
                if (sidx != last_seed || !cachedEncSeed) {
                    if (bs_occl_decode_roi_rgba8(path_ptr, path_len, fps, from_frame + sidx, 1,
                                                 roi_x, roi_y, roi_w, roi_h, chunk_buf, f_rgba_bytes) != 0) {
                        ret = -19;
                        goto cleanup;
                    }
                    CVPixelBufferRef pbSeed = make_bgra1024_from_rgba_sub(chunk_buf, roi_w, roi_h, scx, scy, eff_w, eff_h);
                    if (!pbSeed) { ret = -20; goto cleanup; }
                    cachedEncSeed = [g_etam.encoder predictionFromFeatures:
                        [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:pbSeed]} error:&err]
                        error:&err];
                    CVPixelBufferRelease(pbSeed);
                    if (!cachedEncSeed || err) { ret = -21; goto cleanup; }
                    last_seed = sidx;
                }

                MLMultiArray* ptCoords = [[MLMultiArray alloc] initWithShape:@[@1, @(pcnt), @2] dataType:MLMultiArrayDataTypeFloat16 error:&err];
                MLMultiArray* ptLabels = [[MLMultiArray alloc] initWithShape:@[@1, @(pcnt)] dataType:MLMultiArrayDataTypeInt32 error:&err];
                _Float16* pPtr = (_Float16*)ptCoords.dataPointer;
                int32_t* lPtr = (int32_t*)ptLabels.dataPointer;
                for (uint64_t k = 0; k < pcnt; k++) {
                    float px = fg_pts[(poff + k) * 2 + 0] - (float)scx;
                    float py = fg_pts[(poff + k) * 2 + 1] - (float)scy;
                    if (px < 1.0f) px = 1.0f; if (px > (float)(eff_w - 2)) px = (float)(eff_w - 2);
                    if (py < 1.0f) py = 1.0f; if (py > (float)(eff_h - 2)) py = (float)(eff_h - 2);
                    pPtr[k * 2 + 0] = (_Float16)(px * sx);
                    pPtr[k * 2 + 1] = (_Float16)(py * sy);
                    lPtr[k] = fg_labels[poff + k];
                }

                id<MLFeatureProvider> initOut = [g_etam.initializer predictionFromFeatures:
                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                        @"initial_vision_features": [cachedEncSeed featureValueForName:@"initial_vision_features"],
                        @"high_res_feature_0": [cachedEncSeed featureValueForName:@"high_res_feature_0"],
                        @"high_res_feature_1": [cachedEncSeed featureValueForName:@"high_res_feature_1"],
                        @"point_coords": [MLFeatureValue featureValueWithMultiArray:ptCoords],
                        @"point_labels": [MLFeatureValue featureValueWithMultiArray:ptLabels],
                    } error:&err] error:&err];
                if (!initOut || err) { ret = -22; goto cleanup; }

                MLMultiArray* seedMask = [initOut featureValueForName:@"high_res_mask"].multiArrayValue;

                MLMultiArray* seedBin = make_zero_fp16(@[@1, @1, @1024, @1024], &err);
                {
                    _Float16* dst = (_Float16*)seedBin.dataPointer;
                    if (seedMask.dataType == MLMultiArrayDataTypeFloat16) {
                        const _Float16* src = (const _Float16*)seedMask.dataPointer;
                        for (size_t i = 0; i < 1024 * 1024; i++) dst[i] = ((float)src[i] > 0.0f) ? (_Float16)30.0f : (_Float16)(-30.0f);
                    } else {
                        const float* src = (const float*)seedMask.dataPointer;
                        for (size_t i = 0; i < 1024 * 1024; i++) dst[i] = (src[i] > 0.0f) ? (_Float16)30.0f : (_Float16)(-30.0f);
                    }
                }
                id<MLFeatureProvider> memSeed = [g_etam.memEncoder predictionFromFeatures:
                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                        @"raw_vision_features": [cachedEncSeed featureValueForName:@"raw_vision_features"],
                        @"high_res_mask": [MLFeatureValue featureValueWithMultiArray:seedBin],
                        @"object_score": [initOut featureValueForName:@"object_score"],
                    } error:&err] error:&err];
                if (!memSeed || err) { ret = -23; goto cleanup; }
                ml_to_f32([memSeed featureValueForName:@"memory_features"].multiArrayValue, seedEntries[g].feat, 512 * 64);
                ml_to_f32([memSeed featureValueForName:@"memory_positions"].multiArrayValue, seedEntries[g].pos, 512 * 64);
                ml_to_f32([initOut featureValueForName:@"object_pointer"].multiArrayValue, seedEntries[g].ptr, 256);
                ml_to_f32([memSeed featureValueForName:@"temporal_positions"].multiArrayValue, temporals + g * 7 * 64, 7 * 64);
            }

            MLMultiArray* spatialBank = make_zero_fp16(@[@1, @7, @512, @64], &err);
            MLMultiArray* spatialPos  = make_zero_fp16(@[@1, @7, @512, @64], &err);
            MLMultiArray* ptrBank     = make_zero_fp16(@[@1, @16, @256], &err);
            MLMultiArray* attnBias    = make_zero_fp16(@[@1, @1, @1, @3648], &err);

            int (^step_group)(size_t, uint64_t, id<MLFeatureProvider>, BOOL) = ^int(size_t g, uint64_t cur, id<MLFeatureProvider> enc, BOOL update_ring) {
                NSError* lerr = nil;
                memset(spatialBank.dataPointer, 0, (size_t)spatialBank.count * sizeof(_Float16));
                memset(spatialPos.dataPointer,  0, (size_t)spatialPos.count  * sizeof(_Float16));
                memset(ptrBank.dataPointer,     0, (size_t)ptrBank.count     * sizeof(_Float16));
                _Float16* sb = (_Float16*)spatialBank.dataPointer;
                _Float16* sp = (_Float16*)spatialPos.dataPointer;
                _Float16* pb_ptr = (_Float16*)ptrBank.dataPointer;
                const float* temporal = temporals + g * 7 * 64;
                EtamMemEntry* ring = rings + g * 16;
                int ring_len = update_ring ? ring_lens[g] : 0;

                place_mem_slot(&seedEntries[g], 6, 6, temporal, sb, sp);
                f32_to_fp16(seedEntries[g].ptr, pb_ptr, 256);
                int n_sp = ring_len < 6 ? ring_len : 6;
                for (int back = 0; back < n_sp; back++) {
                    place_mem_slot(&ring[ring_len - 1 - back], back, back, temporal, sb, sp);
                }
                int n_pt = ring_len < 15 ? ring_len : 15;
                for (int k = 0; k < n_pt; k++) {
                    f32_to_fp16(ring[ring_len - 1 - k].ptr, pb_ptr + (size_t)(k + 1) * 256, 256);
                }
                _Float16* ab = (_Float16*)attnBias.dataPointer;
                for (int slot = 0; slot < 7; slot++) {
                    BOOL valid = (slot == 6) || (slot < n_sp);
                    _Float16 val = valid ? (_Float16)0.0f : (_Float16)(-10000.0f);
                    _Float16* row = ab + (size_t)slot * 512;
                    for (int t = 0; t < 512; t++) row[t] = val;
                }
                for (int p = 0; p < 16; p++) {
                    BOOL valid = (p == 0) || (p <= n_pt);
                    _Float16 val = valid ? (_Float16)0.0f : (_Float16)(-10000.0f);
                    ab[3584 + p * 4 + 0] = val; ab[3584 + p * 4 + 1] = val;
                    ab[3584 + p * 4 + 2] = val; ab[3584 + p * 4 + 3] = val;
                }
                id<MLFeatureProvider> prop = [g_etam.propagator predictionFromFeatures:
                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                        @"raw_vision_features": [enc featureValueForName:@"raw_vision_features"],
                        @"high_res_feature_0":  [enc featureValueForName:@"high_res_feature_0"],
                        @"high_res_feature_1":  [enc featureValueForName:@"high_res_feature_1"],
                        @"spatial_bank":        [MLFeatureValue featureValueWithMultiArray:spatialBank],
                        @"spatial_positions":   [MLFeatureValue featureValueWithMultiArray:spatialPos],
                        @"pointer_bank":        [MLFeatureValue featureValueWithMultiArray:ptrBank],
                        @"attention_bias":      [MLFeatureValue featureValueWithMultiArray:attnBias],
                    } error:&lerr] error:&lerr];
                if (!prop || lerr) return -31;

                MLMultiArray* hiMask = [prop featureValueForName:@"high_res_mask"].multiArrayValue;
                uint8_t* dst_f = out_lowres_masks + (size_t)cur * lr_mask_bytes;
                if (use_sub) {
                    int32_t ccx = crop_xy[cur * 2 + 0];
                    int32_t ccy = crop_xy[cur * 2 + 1];
                    scatter_mask_1024_to_roi_sub_min(hiMask, dst_f, mask_w, mask_h, roi_w, roi_h, ccx, ccy, eff_w, eff_h, true);
                } else {
                    resize_mask_1024_to_roi_opt(hiMask, tmp_lr, mask_w, mask_h, true);
                    for (size_t j = 0; j < lr_mask_bytes; j++) { if (tmp_lr[j] < dst_f[j]) dst_f[j] = tmp_lr[j]; }
                }

                if (update_ring) {
                    float obj_score = 1.0f;
                    ml_to_f32([prop featureValueForName:@"object_score"].multiArrayValue, &obj_score, 1);
                    if (obj_score > 0.0f) {
                        if (ring_len == 15) {
                            memmove(&ring[0], &ring[1], 14 * sizeof(EtamMemEntry));
                            ring_len = 14;
                        }
                        ml_to_f32([prop featureValueForName:@"memory_features"].multiArrayValue, ring[ring_len].feat, 512 * 64);
                        ml_to_f32([prop featureValueForName:@"memory_positions"].multiArrayValue, ring[ring_len].pos, 512 * 64);
                        ml_to_f32([prop featureValueForName:@"object_pointer"].multiArrayValue, ring[ring_len].ptr, 256);
                        ring_len++;
                    }
                    ring_lens[g] = ring_len;
                }
                return 0;
            };

            // 1b. Calibrate each seed frame's mask through the propagator conditioned on its encoded
            // binary seed memory (ring_len=0) so the initializer frame has the exact same logit dynamic
            // range as propagated neighbours (eliminates single-frame soft-logit flash on seed frames!).
            {
                uint64_t lastSeedEnc = UINT64_MAX;
                id<MLFeatureProvider> encS = nil;
                for (size_t g = 0; g < n_groups; g++) {
                    uint64_t sidx = group_seeds[g];
                    if (sidx != lastSeedEnc) {
                        if (bs_occl_decode_roi_rgba8(path_ptr, path_len, fps, from_frame + sidx, 1,
                                                     roi_x, roi_y, roi_w, roi_h, chunk_buf, f_rgba_bytes) != 0) {
                            ret = -24; goto cleanup;
                        }
                        int32_t scx = use_sub ? crop_xy[sidx * 2 + 0] : 0;
                        int32_t scy = use_sub ? crop_xy[sidx * 2 + 1] : 0;
                        CVPixelBufferRef pbS = make_bgra1024_from_rgba_sub(chunk_buf, roi_w, roi_h, scx, scy, eff_w, eff_h);
                        if (!pbS) { ret = -25; goto cleanup; }
                        encS = [g_etam.encoder predictionFromFeatures:
                            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:pbS]} error:&err]
                            error:&err];
                        CVPixelBufferRelease(pbS);
                        if (!encS || err) { ret = -26; goto cleanup; }
                        lastSeedEnc = sidx;
                    }
                    int rc_s = step_group(g, sidx, encS, NO);
                    if (rc_s != 0) { ret = rc_s; goto cleanup; }
                }
            }

            // 2. Single Forward Sweep: decode & encode each frame ONCE across all groups with seed < cur
            uint64_t min_seed = n_frames, max_seed = 0;
            for (size_t g = 0; g < n_groups; g++) {
                if (group_seeds[g] < min_seed) min_seed = group_seeds[g];
                if (group_seeds[g] > max_seed) max_seed = group_seeds[g];
            }
            if (min_seed + 1 < n_frames) {
                memset(ring_lens, 0, n_groups * sizeof(int));
                uint64_t pos = min_seed + 1;
                while (pos < n_frames) {
                    uint64_t cnt = (n_frames - pos < CHUNK) ? (n_frames - pos) : CHUNK;
                    if (bs_occl_decode_roi_rgba8(path_ptr, path_len, fps, from_frame + pos, cnt,
                                                 roi_x, roi_y, roi_w, roi_h, chunk_buf, f_rgba_bytes * (size_t)cnt) != 0) {
                        ret = -32;
                        goto cleanup;
                    }
                    for (uint64_t k = 0; k < cnt; k++) {
                        int step_rc = 0;
                        @autoreleasepool {
                            uint64_t cur = pos + k;
                            NSError* lerr = nil;
                            int32_t ccx = use_sub ? crop_xy[cur * 2 + 0] : 0;
                            int32_t ccy = use_sub ? crop_xy[cur * 2 + 1] : 0;
                            CVPixelBufferRef pb = make_bgra1024_from_rgba_sub(chunk_buf + (size_t)k * f_rgba_bytes, roi_w, roi_h, ccx, ccy, eff_w, eff_h);
                            if (!pb) { step_rc = -29; }
                            else {
                                id<MLFeatureProvider> enc = [g_etam.encoder predictionFromFeatures:
                                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:pb]} error:&lerr]
                                    error:&lerr];
                                CVPixelBufferRelease(pb);
                                if (!enc || lerr) { step_rc = -30; }
                                else {
                                    for (size_t g = 0; g < n_groups; g++) {
                                        if (cur > group_seeds[g]) {
                                            int r = step_group(g, cur, enc, YES);
                                            if (r != 0) { step_rc = r; break; }
                                        }
                                    }
                                }
                            }
                        }
                        if (step_rc != 0) { ret = step_rc; goto cleanup; }
                    }
                    pos += cnt;
                }
            }

            // 3. Single Backward Sweep: decode & encode each frame ONCE across all groups with seed > cur
            if (max_seed > 0) {
                memset(ring_lens, 0, n_groups * sizeof(int));
                uint64_t end_excl = max_seed;
                while (end_excl > 0) {
                    uint64_t start = (end_excl > CHUNK) ? (end_excl - CHUNK) : 0;
                    uint64_t cnt = end_excl - start;
                    if (bs_occl_decode_roi_rgba8(path_ptr, path_len, fps, from_frame + start, cnt,
                                                 roi_x, roi_y, roi_w, roi_h, chunk_buf, f_rgba_bytes * (size_t)cnt) != 0) {
                        ret = -33;
                        goto cleanup;
                    }
                    for (int64_t k = (int64_t)cnt - 1; k >= 0; k--) {
                        int step_rc = 0;
                        @autoreleasepool {
                            uint64_t cur = start + (uint64_t)k;
                            NSError* lerr = nil;
                            int32_t ccx = use_sub ? crop_xy[cur * 2 + 0] : 0;
                            int32_t ccy = use_sub ? crop_xy[cur * 2 + 1] : 0;
                            CVPixelBufferRef pb = make_bgra1024_from_rgba_sub(chunk_buf + (size_t)k * f_rgba_bytes, roi_w, roi_h, ccx, ccy, eff_w, eff_h);
                            if (!pb) { step_rc = -29; }
                            else {
                                id<MLFeatureProvider> enc = [g_etam.encoder predictionFromFeatures:
                                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:pb]} error:&lerr]
                                    error:&lerr];
                                CVPixelBufferRelease(pb);
                                if (!enc || lerr) { step_rc = -30; }
                                else {
                                    for (size_t g = 0; g < n_groups; g++) {
                                        if (cur < group_seeds[g]) {
                                            int r = step_group(g, cur, enc, YES);
                                            if (r != 0) { step_rc = r; break; }
                                        }
                                    }
                                }
                            }
                        }
                        if (step_rc != 0) { ret = step_rc; goto cleanup; }
                    }
                    end_excl = start;
                }
            }
        }

    cleanup:
        free(chunk_buf); free(tmp_lr); free(seedEntries); free(temporals); free(rings); free(ring_lens);
        return ret;
    }
}

// ============================================================================
// 3. Native Metal GPU Edge Refiner + Shift-Tolerant 7x7 Bright-Glyph Guard
//    Replaces 74s Python ONNX BGMv2 CPU with <0.5s Apple Silicon Metal compute!
//    Outputs planar tile:
//      - Plane 0: full-res W (tw * th bytes u8)
//      - Plane 1: half-res F_local (((tw+1)/2) * ((th+1)/2) * 3 bytes RGB8)
// ============================================================================

static const char* kOcclMetalSource =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"inline float bt709_to_lin(float e) {\n"
"    e = clamp(e, 0.0f, 1.0f);\n"
"    return (e < 0.081f) ? (e / 4.5f) : pow((e + 0.099f) / 1.099f, 1.0f / 0.45f);\n"
"}\n"
"\n"
"inline float lin_to_bt709(float l) {\n"
"    l = clamp(l, 0.0f, 1.0f);\n"
"    return (l < 0.018f) ? (4.5f * l) : (1.099f * pow(l, 0.45f) - 0.099f);\n"
"}\n"
"\n"
"inline float3 rgba8_to_lin(uchar4 c) {\n"
"    return float3(bt709_to_lin(float(c.x) / 255.0f),\n"
"                  bt709_to_lin(float(c.y) / 255.0f),\n"
"                  bt709_to_lin(float(c.z) / 255.0f));\n"
"}\n"
"\n"
"struct CleanPlateUniform {\n"
"    int roiW, roiH;\n"
"    int canW, canH;\n"
"    int numSamples;\n"
"};\n"
"\n"
"struct SampleXform {\n"
"    float h0, h1, h2;\n"
"    float h3, h4, h5;\n"
"    float h6, h7, h8;\n"
"    int frameIdx;\n"
"    int pad0, pad1;\n"
"};\n"
"\n"
"inline float median_arr_24(thread float* a, int n) {\n"
"    if (n <= 0) return 0.0f;\n"
"    for (int i = 1; i < n; i++) {\n"
"        float v = a[i];\n"
"        int j = i - 1;\n"
"        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }\n"
"        a[j + 1] = v;\n"
"    }\n"
"    return (n & 1) ? a[n >> 1] : 0.5f * (a[(n >> 1) - 1] + a[n >> 1]);\n"
"}\n"
"\n"
"kernel void k_build_clean_plate(\n"
"    constant CleanPlateUniform& u          [[buffer(0)]],\n"
"    const device SampleXform* samples      [[buffer(1)]],\n"
"    const device uchar4* framesRgba        [[buffer(2)]],\n"
"    const device uchar* masksU8            [[buffer(3)]],\n"
"    device float4* outBcan                 [[buffer(4)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    if (int(gid.x) >= u.canW || int(gid.y) >= u.canH) return;\n"
"    float cu = (float(gid.x) + 0.5f) / float(u.canW);\n"
"    float cv = (float(gid.y) + 0.5f) / float(u.canH);\n"
"\n"
"    float rs[24], gs[24], bs[24], ws[24];\n"
"    float fallR[24], fallG[24], fallB[24];\n"
"    int nClear = 0;\n"
"    int nAll = 0;\n"
"    int ns = min(u.numSamples, 24);\n"
"    size_t fStride = size_t(u.roiW) * size_t(u.roiH);\n"
"\n"
"    for (int i = 0; i < ns; i++) {\n"
"        SampleXform s = samples[i];\n"
"        float d = s.h6 * cu + s.h7 * cv + s.h8;\n"
"        if (fabs(d) < 1e-6f) continue;\n"
"        float sx = (s.h0 * cu + s.h1 * cv + s.h2) / d;\n"
"        float sy = (s.h3 * cu + s.h4 * cv + s.h5) / d;\n"
"        int ix = clamp(int(round(sx)), 0, u.roiW - 1);\n"
"        int iy = clamp(int(round(sy)), 0, u.roiH - 1);\n"
"        size_t off = size_t(s.frameIdx) * fStride + size_t(iy) * size_t(u.roiW) + size_t(ix);\n"
"        float3 lin = rgba8_to_lin(framesRgba[off]);\n"
"        float w = float(masksU8[off]) / 255.0f;\n"
"        fallR[nAll] = lin.x; fallG[nAll] = lin.y; fallB[nAll] = lin.z; ws[nAll] = w;\n"
"        nAll++;\n"
"        if (w > 0.92f) {\n"
"            rs[nClear] = lin.x; gs[nClear] = lin.y; bs[nClear] = lin.z;\n"
"            nClear++;\n"
"        }\n"
"    }\n"
"\n"
"    float3 med;\n"
"    if (nClear >= 3) {\n"
"        med = float3(median_arr_24(rs, nClear), median_arr_24(gs, nClear), median_arr_24(bs, nClear));\n"
"    } else if (nAll > 0) {\n"
"        med = float3(median_arr_24(fallR, nAll), median_arr_24(fallG, nAll), median_arr_24(fallB, nAll));\n"
"    } else {\n"
"        med = float3(0.0f);\n"
"    }\n"
"    float cleanVis = (nAll > 0) ? median_arr_24(ws, nAll) : 1.0f;\n"
"    outBcan[size_t(gid.y) * size_t(u.canW) + size_t(gid.x)] = float4(med, cleanVis);\n"
"}\n"
"\n"
"struct TileUniform {\n"
"    int roiW, roiH;\n"
"    int maskW, maskH;\n"
"    int tx0, ty0, tw, th;\n"
"    int canW, canH;\n"
"    float h0, h1, h2;\n"
"    float h3, h4, h5;\n"
"    float h6, h7, h8;\n"
"    float sigma;\n"
"    int radius;\n"
"    int radiusBg;\n"
"    int dir;\n"
"    int fgMode;\n"
"};\n"
"\n"
"inline float sample_mask_bilinear(const device uchar* maskU8, int mw, int mh, float fx, float fy) {\n"
"    float x = clamp(fx, 0.0f, float(mw - 1));\n"
"    float y = clamp(fy, 0.0f, float(mh - 1));\n"
"    int x0 = int(floor(x)), y0 = int(floor(y));\n"
"    int x1 = min(x0 + 1, mw - 1), y1 = min(y0 + 1, mh - 1);\n"
"    float tx = x - float(x0), ty = y - float(y0);\n"
"    float v00 = float(maskU8[size_t(y0) * size_t(mw) + size_t(x0)]) * (1.0f / 255.0f);\n"
"    float v10 = float(maskU8[size_t(y0) * size_t(mw) + size_t(x1)]) * (1.0f / 255.0f);\n"
"    float v01 = float(maskU8[size_t(y1) * size_t(mw) + size_t(x0)]) * (1.0f / 255.0f);\n"
"    float v11 = float(maskU8[size_t(y1) * size_t(mw) + size_t(x1)]) * (1.0f / 255.0f);\n"
"    return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);\n"
"}\n"
"\n"
"kernel void k_prep_tile(\n"
"    constant TileUniform& u                [[buffer(0)]],\n"
"    const device uchar4* frameRgba         [[buffer(1)]],\n"
"    const device uchar* maskU8             [[buffer(2)]],\n"
"    const device float4* bCan              [[buffer(3)]],\n"
"    device float4* outPlin                 [[buffer(4)]],\n"
"    device float4* outBlin                 [[buffer(5)]],\n"
"    device atomic_uint* fgCounter          [[buffer(6)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    if (int(gid.x) >= u.tw || int(gid.y) >= u.th) return;\n"
"    int rx = u.tx0 + int(gid.x);\n"
"    int ry = u.ty0 + int(gid.y);\n"
"    size_t idx = size_t(gid.y) * size_t(u.tw) + size_t(gid.x);\n"
"\n"
"    uchar4 p_u8 = frameRgba[size_t(ry) * size_t(u.roiW) + size_t(rx)];\n"
"    float3 P_lin = rgba8_to_lin(p_u8);\n"
"\n"
"    float sxScale = float(u.maskW) / float(u.roiW);\n"
"    float syScale = float(u.maskH) / float(u.roiH);\n"
"    float wSum = 0.0f, kSum = 0.0f;\n"
"    for (int dy = -2; dy <= 2; dy++) {\n"
"        float my = (float(ry + dy * 2) + 0.5f) * syScale - 0.5f;\n"
"        for (int dx = -2; dx <= 2; dx++) {\n"
"            float mx = (float(rx + dx * 2) + 0.5f) * sxScale - 0.5f;\n"
"            float kw = exp(-float(dx * dx + dy * dy) / (2.0f * 1.4f * 1.4f));\n"
"            wSum += kw * sample_mask_bilinear(maskU8, u.maskW, u.maskH, mx, my);\n"
"            kSum += kw;\n"
"        }\n"
"    }\n"
"    float wRaw = wSum / kSum;\n"
"    float wBase = (u.fgMode != 0)\n"
"        ? smoothstep(0.35f, 0.65f, wRaw)\n"
"        : clamp((wRaw - 0.10f) / 0.80f, 0.0f, 1.0f);\n"
"\n"
    // Fill tiny isolated interior EdgeTAM glitches symmetrically (surface-seeded mode only):
"    if (u.fgMode == 0 && wBase < 0.85f) {\n"
"        const int dirs[8][2] = {{48,0},{-48,0},{0,48},{0,-48},{34,34},{-34,34},{34,-34},{-34,-34}};\n"
"        bool surrounded = true;\n"
"        for (int di = 0; di < 8; di++) {\n"
"            float mx = (float(clamp(rx + dirs[di][0], 0, u.roiW - 1)) + 0.5f) * sxScale - 0.5f;\n"
"            float my = (float(clamp(ry + dirs[di][1], 0, u.roiH - 1)) + 0.5f) * syScale - 0.5f;\n"
"            if (sample_mask_bilinear(maskU8, u.maskW, u.maskH, mx, my) < 0.85f) {\n"
"                surrounded = false;\n"
"                break;\n"
"            }\n"
"        }\n"
"        if (surrounded) wBase = 1.0f;\n"
"    } else if (u.fgMode == 0 && wBase > 0.20f) {\n"
"        const int dirs[8][2] = {{20,0},{-20,0},{0,20},{0,-20},{14,14},{-14,14},{14,-14},{-14,-14}};\n"
"        bool surroundedFg = true;\n"
"        for (int di = 0; di < 8; di++) {\n"
"            float mx = (float(clamp(rx + dirs[di][0], 0, u.roiW - 1)) + 0.5f) * sxScale - 0.5f;\n"
"            float my = (float(clamp(ry + dirs[di][1], 0, u.roiH - 1)) + 0.5f) * syScale - 0.5f;\n"
"            if (sample_mask_bilinear(maskU8, u.maskW, u.maskH, mx, my) > 0.15f) {\n"
"                surroundedFg = false;\n"
"                break;\n"
"            }\n"
"        }\n"
"        if (surroundedFg) wBase = 0.0f;\n"
"    }\n"
"\n"
"    float fx = float(rx), fy = float(ry);\n"
"    float d = u.h6 * fx + u.h7 * fy + u.h8;\n"
"    float cu = (fabs(d) > 1e-6f) ? ((u.h0 * fx + u.h1 * fy + u.h2) / d) : -1.0f;\n"
"    float cv = (fabs(d) > 1e-6f) ? ((u.h3 * fx + u.h4 * fy + u.h5) / d) : -1.0f;\n"
"    float inQuad = (cu >= 0.0f && cu <= 1.0f && cv >= 0.0f && cv <= 1.0f) ? 1.0f : 0.0f;\n"
"    bool inInner = (cu >= 0.08f && cu <= 0.92f && cv >= 0.12f && cv <= 0.88f);\n"
"\n"
"    float3 B_lin = P_lin;\n"
"    float cleanVis = 1.0f;\n"
"    if (inQuad > 0.5f) {\n"
"        float bx = clamp(cu * float(u.canW - 1), 0.0f, float(u.canW - 1));\n"
"        float by = clamp(cv * float(u.canH - 1), 0.0f, float(u.canH - 1));\n"
"        int x0 = int(floor(bx)), y0 = int(floor(by));\n"
"        int x1 = min(x0 + 1, u.canW - 1), y1 = min(y0 + 1, u.canH - 1);\n"
"        float tx = bx - float(x0), ty = by - float(y0);\n"
"        float4 c00 = bCan[size_t(y0) * size_t(u.canW) + size_t(x0)];\n"
"        float4 c10 = bCan[size_t(y0) * size_t(u.canW) + size_t(x1)];\n"
"        float4 c01 = bCan[size_t(y1) * size_t(u.canW) + size_t(x0)];\n"
"        float4 c11 = bCan[size_t(y1) * size_t(u.canW) + size_t(x1)];\n"
"        float4 bSample = mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);\n"
"        B_lin = bSample.xyz;\n"
"        cleanVis = bSample.w;\n"
"    }\n"
"    // Static non-sign architecture guard (e.g. ceiling slats inside an expanded open-air sign quad):\n"
"    // if EdgeTAM consistently excluded this canonical pixel across the clean reservoir (cleanVis < 0.5)\n"
"    // AND the current frame matches the clean plate closely, it is static background, NOT a foreground crossing!\n"
"    if (u.fgMode == 0 && inQuad > 0.5f && cleanVis < 0.50f && wBase < 0.90f) {\n"
"        float3 dStatic = P_lin - B_lin;\n"
"        if (dot(dStatic, dStatic) < 0.008f) {\n"
"            wBase = 1.0f;\n"
"        }\n"
"    }\n"
"    bool countMask = (u.fgMode != 0) ? (inQuad > 0.5f) : inInner;\n"
"    if (countMask && wBase < 0.50f) {\n"
"        atomic_fetch_add_explicit(fgCounter, 1u, memory_order_relaxed);\n"
"    }\n"
"\n"
"    outPlin[idx] = float4(P_lin, inQuad);\n"
"    outBlin[idx] = float4(B_lin, wBase);\n"
"}\n"
"\n"
"kernel void k_erode_fg_core(\n"
"    constant TileUniform& u                [[buffer(0)]],\n"
"    const device float4* pLin              [[buffer(1)]],\n"
"    const device float4* bLin              [[buffer(2)]],\n"
"    device float4* outFgPremul             [[buffer(3)]],\n"
"    device float2* outBandFlags            [[buffer(4)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    if (int(gid.x) >= u.tw || int(gid.y) >= u.th) return;\n"
"    int x = int(gid.x), y = int(gid.y);\n"
"    size_t idx = size_t(y) * size_t(u.tw) + size_t(x);\n"
"    float wBase = bLin[idx].w;\n"
"    float fgRaw = (wBase < 0.04f) ? 1.0f : 0.0f;\n"
"    float bgRaw = (wBase > 0.96f) ? 1.0f : 0.0f;\n"
"    outBandFlags[idx] = float2(fgRaw, bgRaw);\n"
"\n"
"    float core = fgRaw;\n"
"    int erR = (u.fgMode != 0) ? 3 : 5;\n"
"    int erR2 = erR * erR;\n"
"    if (core > 0.5f) {\n"
"        for (int dy = -erR; dy <= erR && core > 0.5f; dy++) {\n"
"            int yy = clamp(y + dy, 0, u.th - 1);\n"
"            for (int dx = -erR; dx <= erR; dx++) {\n"
"                if (dx * dx + dy * dy > erR2) continue;\n"
"                int xx = clamp(x + dx, 0, u.tw - 1);\n"
"                if (bLin[size_t(yy) * size_t(u.tw) + size_t(xx)].w >= 0.04f) {\n"
"                    core = 0.0f;\n"
"                    break;\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    float3 P = pLin[idx].xyz;\n"
"    outFgPremul[idx] = float4(P * core, core);\n"
"}\n"
"\n"
"kernel void k_gauss_sep_f4(\n"
"    constant TileUniform& u                [[buffer(0)]],\n"
"    const device float4* src               [[buffer(1)]],\n"
"    device float4* dst                     [[buffer(2)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    if (int(gid.x) >= u.tw || int(gid.y) >= u.th) return;\n"
"    int x = int(gid.x), y = int(gid.y);\n"
"    float inv2s2 = 1.0f / (2.0f * u.sigma * u.sigma);\n"
"    float4 acc = float4(0.0f);\n"
"    float wSum = 0.0f;\n"
"    int r = u.radius;\n"
"    if (u.dir == 0) {\n"
"        for (int k = -r; k <= r; k++) {\n"
"            int xx = clamp(x + k, 0, u.tw - 1);\n"
"            float w = exp(-float(k * k) * inv2s2);\n"
"            acc += src[size_t(y) * size_t(u.tw) + size_t(xx)] * w;\n"
"            wSum += w;\n"
"        }\n"
"    } else {\n"
"        for (int k = -r; k <= r; k++) {\n"
"            int yy = clamp(y + k, 0, u.th - 1);\n"
"            float w = exp(-float(k * k) * inv2s2);\n"
"            acc += src[size_t(yy) * size_t(u.tw) + size_t(x)] * w;\n"
"            wSum += w;\n"
"        }\n"
"    }\n"
"    dst[size_t(y) * size_t(u.tw) + size_t(x)] = acc / max(wSum, 1e-6f);\n"
"}\n"
"\n"
"kernel void k_dilate_sep_f2(\n"
"    constant TileUniform& u                [[buffer(0)]],\n"
"    const device float2* src               [[buffer(1)]],\n"
"    device float2* dst                     [[buffer(2)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    if (int(gid.x) >= u.tw || int(gid.y) >= u.th) return;\n"
"    int x = int(gid.x), y = int(gid.y);\n"
"    float mFg = 0.0f, mBg = 0.0f;\n"
"    int rFg = u.radius;\n"
"    int rBg = u.radiusBg;\n"
"    int rMax = max(rFg, rBg);\n"
"    if (u.dir == 0) {\n"
"        for (int k = -rMax; k <= rMax; k++) {\n"
"            int xx = clamp(x + k, 0, u.tw - 1);\n"
"            float2 v = src[size_t(y) * size_t(u.tw) + size_t(xx)];\n"
"            if (abs(k) <= rFg) mFg = max(mFg, v.x);\n"
"            if (abs(k) <= rBg) mBg = max(mBg, v.y);\n"
"        }\n"
"    } else {\n"
"        for (int k = -rMax; k <= rMax; k++) {\n"
"            int yy = clamp(y + k, 0, u.th - 1);\n"
"            float2 v = src[size_t(yy) * size_t(u.tw) + size_t(x)];\n"
"            if (abs(k) <= rFg) mFg = max(mFg, v.x);\n"
"            if (abs(k) <= rBg) mBg = max(mBg, v.y);\n"
"        }\n"
"    }\n"
"    dst[size_t(y) * size_t(u.tw) + size_t(x)] = float2(mFg, mBg);\n"
"}\n"
"\n"
"kernel void k_solve_w_and_f(\n"
"    constant TileUniform& u                [[buffer(0)]],\n"
"    const device float4* pLin              [[buffer(1)]],\n"
"    const device float4* bLin              [[buffer(2)]],\n"
"    const device float4* fgNear            [[buffer(3)]],\n"
"    const device float4* fgFar             [[buffer(4)]],\n"
"    const device float2* bandDil           [[buffer(5)]],\n"
"    device float4* outFlinW                [[buffer(6)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    if (int(gid.x) >= u.tw || int(gid.y) >= u.th) return;\n"
"    int x = int(gid.x), y = int(gid.y);\n"
"    size_t idx = size_t(y) * size_t(u.tw) + size_t(x);\n"
"\n"
"    float4 p4 = pLin[idx];\n"
"    float4 b4 = bLin[idx];\n"
"    float3 P = p4.xyz;\n"
"    float inQuad = p4.w;\n"
"    float wBase = b4.w;\n"
"\n"
"    float4 n1 = fgNear[idx];\n"
"    float4 n2 = fgFar[idx];\n"
"    float3 F_near = (n1.w > 1e-4f) ? (n1.xyz / max(n1.w, 1e-4f)) : P;\n"
"    float3 F_far  = (n2.w > 1e-4f) ? (n2.xyz / max(n2.w, 1e-4f)) : P;\n"
"    float wNear = clamp(n1.w / 0.08f, 0.0f, 1.0f);\n"
"    float3 F_pure = mix(F_far, F_near, wNear);\n"
"\n"
"    if (u.fgMode != 0) {\n"
"        float3 fOut = (n1.w > 0.04f) ? (n1.xyz / max(n1.w, 1e-4f)) : float3(0.0f);\n"
"        outFlinW[idx] = float4(fOut, wBase);\n"
"        return;\n"
"    }\n"
"\n"
"    // Asymmetric transition band (+22px into sign for fast motion blur, +8px into fg to protect scalp/head!)\n"
"    float2 bd = bandDil[idx];\n"
"    float bandW = inQuad * clamp(max(4.0f * wBase * (1.0f - wBase), bd.x * bd.y), 0.0f, 1.0f);\n"
"    // Reject tiny isolated EdgeTAM false-negative specks on clean sign pixels (where P matches B closely\n"
"    // and there is no large surrounding foreground body in the wide sigma=24px fgFar support).\n"
"    float3 dPB0 = P - b4.xyz;\n"
"    float dPB0_2 = dot(dPB0, dPB0);\n"
"    if (inQuad > 0.5f && dPB0_2 < 0.0045f && n2.w < 0.40f && wBase < 0.85f) {\n"
"        outFlinW[idx] = float4(F_pure, 1.0f);\n"
"        return;\n"
"    }\n"
"    // Solid foreground core lock: any pixel >8px inside EdgeTAM's foreground silhouette stays opaque W=0!\n"
"    float coreLock = (wBase < 0.04f && bd.y < 0.5f)\n"
"        ? 1.0f\n"
"        : smoothstep(0.75f, 0.95f, n1.w) * (1.0f - smoothstep(0.01f, 0.08f, wBase));\n"
"    bandW *= (1.0f - coreLock);\n"
"    if (bandW <= 1e-3f) {\n"
"        outFlinW[idx] = float4(F_pure, wBase * (1.0f - coreLock));\n"
"        return;\n"
"    }\n"
"\n"
"    // Tight 3x3 (+/-1px) shift-tolerant background match B_best (prevents cherry-picking distant sign strokes)\n"
"    float3 B_best = b4.xyz;\n"
"    float minPB2 = dPB0_2;\n"
"    for (int dy = -1; dy <= 1; dy++) {\n"
"        int yy = clamp(y + dy, 0, u.th - 1);\n"
"        for (int dx = -1; dx <= 1; dx++) {\n"
"            int xx = clamp(x + dx, 0, u.tw - 1);\n"
"            float3 Bn = bLin[size_t(yy) * size_t(u.tw) + size_t(xx)].xyz;\n"
"            float3 diff = P - Bn;\n"
"            float d2 = dot(diff, diff);\n"
"            if (d2 < minPB2) {\n"
"                minPB2 = d2;\n"
"                B_best = Bn;\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    float3 dBF = B_best - F_pure;\n"
"    float denom = dot(dBF, dBF);\n"
"    float W_cf = clamp(dot(P - F_pure, dBF) / (denom + 1e-4f), 0.0f, 1.0f);\n"
"\n"
"    float conf = smoothstep(0.008f, 0.040f, denom);\n"
"    // One-sided safety: allow full downward pull (W_cf < wBase) to capture fast motion-blur edges\n"
"    // extending into the sign, while strictly capping upward lifts (W_cf > wBase) so warm skin/hair\n"
"    // highlights over bright original sign strokes can NEVER punch notches into heads or hands!\n"
"    if (W_cf > wBase) {\n"
"        conf *= 0.25f * smoothstep(0.45f, 0.85f, wBase);\n"
"    } else if (wBase < 0.12f) {\n"
"        conf *= 0.35f;\n"
"    }\n"
"    float W_band = mix(wBase, W_cf, conf);\n"
"    if (W_band > wBase) {\n"
"        W_band = min(W_band, wBase + 0.08f * smoothstep(0.45f, 0.85f, wBase));\n"
"    }\n"
"\n"
"    // Foreground guard: P disagrees with ALL nearby B and matches F -> cap W <= W_cf + 0.04\n"
"    if (denom > 0.045f && minPB2 > 0.030f && W_cf < 0.65f) {\n"
"        W_band = min(W_band, W_cf + 0.04f);\n"
"    }\n"
"\n"
"    float W_est = mix(wBase, W_band, bandW);\n"
"    W_est = mix(W_est, 0.0f, coreLock);\n"
"\n"
"    outFlinW[idx] = float4(F_pure, clamp(W_est, 0.0f, 1.0f));\n"
"}\n"
"\n"
"inline float3 lin3_to_bt709(float3 c) {\n"
"    return float3(lin_to_bt709(c.x), lin_to_bt709(c.y), lin_to_bt709(c.z));\n"
"}\n"
"\n"
"// Pass 1 of Full-4K 3-Channel Perceptual BT.709 RGB Guided Filter (He et al.):\n"
"// Snaps coarse EdgeTAM masks & clean-plate mattes onto exact subpixel 4K foreground edges\n"
"// (tree bark, fast motion-blurred scalps, fruit, metal poles, foliage) in perceptual colour space.\n"
"kernel void k_guided_ab(\n"
"    constant TileUniform& u                [[buffer(0)]],\n"
"    const device float4* pLin              [[buffer(1)]],\n"
"    const device float4* flinW             [[buffer(2)]],\n"
"    device float4* outAB                   [[buffer(3)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    if (int(gid.x) >= u.tw || int(gid.y) >= u.th) return;\n"
"    int x = int(gid.x), y = int(gid.y);\n"
"    size_t idx = size_t(y) * size_t(u.tw) + size_t(x);\n"
"    float Wc = flinW[idx].w;\n"
"    const int R = (u.fgMode != 0) ? 5 : 6;\n"
"\n"
"    // Fast early-out for flat solid foreground or flat clear background interiors (>85% of tile)\n"
"    float mn = Wc, mx = Wc;\n"
"    const int probes[8][2] = {{R,0},{-R,0},{0,R},{0,-R},{R,R},{-R,R},{R,-R},{-R,-R}};\n"
"    for (int i = 0; i < 8; i++) {\n"
"        int xx = clamp(x + probes[i][0], 0, u.tw - 1);\n"
"        int yy = clamp(y + probes[i][1], 0, u.th - 1);\n"
"        float wn = flinW[size_t(yy) * size_t(u.tw) + size_t(xx)].w;\n"
"        mn = min(mn, wn); mx = max(mx, wn);\n"
"    }\n"
"    if (mx - mn < 0.015f) {\n"
"        outAB[idx] = float4(0.0f, 0.0f, 0.0f, Wc);\n"
"        return;\n"
"    }\n"
"\n"
"    float3 sumI = float3(0.0f);\n"
"    float sumP = 0.0f;\n"
"    float3 sumIP = float3(0.0f);\n"
"    float sRR = 0.0f, sRG = 0.0f, sRB = 0.0f, sGG = 0.0f, sGB = 0.0f, sBB = 0.0f;\n"
"    float count = 0.0f;\n"
"    for (int dy = -R; dy <= R; dy++) {\n"
"        int yy = clamp(y + dy, 0, u.th - 1);\n"
"        size_t row = size_t(yy) * size_t(u.tw);\n"
"        for (int dx = -R; dx <= R; dx++) {\n"
"            int xx = clamp(x + dx, 0, u.tw - 1);\n"
"            size_t ni = row + size_t(xx);\n"
"            float3 I = lin3_to_bt709(pLin[ni].xyz);\n"
"            float P = flinW[ni].w;\n"
"            sumI += I;\n"
"            sumP += P;\n"
"            sumIP += I * P;\n"
"            sRR += I.x * I.x; sRG += I.x * I.y; sRB += I.x * I.z;\n"
"            sGG += I.y * I.y; sGB += I.y * I.z; sBB += I.z * I.z;\n"
"            count += 1.0f;\n"
"        }\n"
"    }\n"
"    float invN = 1.0f / count;\n"
"    float3 muI = sumI * invN;\n"
"    float muP = sumP * invN;\n"
"    float3 covIP = sumIP * invN - muI * muP;\n"
"\n"
"    const float eps = (u.fgMode != 0) ? 0.0004f : 0.0008f;\n"
"    float c00 = sRR * invN - muI.x * muI.x + eps;\n"
"    float c01 = sRG * invN - muI.x * muI.y;\n"
"    float c02 = sRB * invN - muI.x * muI.z;\n"
"    float c11 = sGG * invN - muI.y * muI.y + eps;\n"
"    float c12 = sGB * invN - muI.y * muI.z;\n"
"    float c22 = sBB * invN - muI.z * muI.z + eps;\n"
"\n"
"    // Closed-form 3x3 symmetric SPD inverse via cofactors\n"
"    float m00 = c11 * c22 - c12 * c12;\n"
"    float m01 = c02 * c12 - c01 * c22;\n"
"    float m02 = c01 * c12 - c02 * c11;\n"
"    float m11 = c00 * c22 - c02 * c02;\n"
"    float m12 = c01 * c02 - c00 * c12;\n"
"    float m22 = c00 * c11 - c01 * c01;\n"
"    float det = c00 * m00 + c01 * m01 + c02 * m02;\n"
"    float3 a = float3(0.0f);\n"
"    if (det > 1e-10f) {\n"
"        float invD = 1.0f / det;\n"
"        a.x = (m00 * covIP.x + m01 * covIP.y + m02 * covIP.z) * invD;\n"
"        a.y = (m01 * covIP.x + m11 * covIP.y + m12 * covIP.z) * invD;\n"
"        a.z = (m02 * covIP.x + m12 * covIP.y + m22 * covIP.z) * invD;\n"
"    }\n"
"    float b = muP - dot(a, muI);\n"
"    outAB[idx] = float4(a, b);\n"
"}\n"
"\n"
"// Pass 2 of Guided Filter: average (a, b) locally, apply to exact 4K pixel I_c, update flinW.w & pack W.\n"
"kernel void k_polish_and_pack_w(\n"
"    constant TileUniform& u                [[buffer(0)]],\n"
"    const device float4* pLin              [[buffer(1)]],\n"
"    device float4* flinW                   [[buffer(2)]],\n"
"    const device float4* guidedAB          [[buffer(3)]],\n"
"    device uchar* outW                     [[buffer(4)]],\n"
"    device atomic_uint* postFgCounter      [[buffer(5)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    if (int(gid.x) >= u.tw || int(gid.y) >= u.th) return;\n"
"    int x = int(gid.x), y = int(gid.y);\n"
"    size_t idx = size_t(y) * size_t(u.tw) + size_t(x);\n"
"    float inQuad = pLin[idx].w;\n"
"    float4 abC = guidedAB[idx];\n"
"\n"
"    const int R = (u.fgMode != 0) ? 3 : 4;\n"
"    bool flat = (fabs(abC.x) + fabs(abC.y) + fabs(abC.z) < 1e-5f);\n"
"    if (flat) {\n"
"        const int probes[4][2] = {{R,0},{-R,0},{0,R},{0,-R}};\n"
"        for (int i = 0; i < 4; i++) {\n"
"            int xx = clamp(x + probes[i][0], 0, u.tw - 1);\n"
"            int yy = clamp(y + probes[i][1], 0, u.th - 1);\n"
"            float4 abN = guidedAB[size_t(yy) * size_t(u.tw) + size_t(xx)];\n"
"            if (fabs(abN.x) + fabs(abN.y) + fabs(abN.z) > 1e-5f || fabs(abN.w - abC.w) > 0.015f) {\n"
"                flat = false; break;\n"
"            }\n"
"        }\n"
"    }\n"
"    float Wout;\n"
"    if (flat) {\n"
"        Wout = clamp(abC.w, 0.0f, 1.0f);\n"
"    } else {\n"
"        float4 sumAB = float4(0.0f);\n"
"        float count = 0.0f;\n"
"        for (int dy = -R; dy <= R; dy++) {\n"
"            int yy = clamp(y + dy, 0, u.th - 1);\n"
"            size_t row = size_t(yy) * size_t(u.tw);\n"
"            for (int dx = -R; dx <= R; dx++) {\n"
"                int xx = clamp(x + dx, 0, u.tw - 1);\n"
"                sumAB += guidedAB[row + size_t(xx)];\n"
"                count += 1.0f;\n"
"            }\n"
"        }\n"
"        float4 meanAB = sumAB / count;\n"
"        float3 Ic = lin3_to_bt709(pLin[idx].xyz);\n"
"        Wout = clamp(dot(meanAB.xyz, Ic) + meanAB.w, 0.0f, 1.0f);\n"
"        // Gentle 3% tail clamp: keeps flat fg=0 / bg=1 and crisp static edges while preserving natural motion blur!\n"
"        Wout = clamp((Wout - 0.03f) / 0.94f, 0.0f, 1.0f);\n"
"    }\n"
"    flinW[idx].w = Wout;\n"
"    outW[idx] = uchar(clamp(Wout * 255.0f + 0.5f, 0.0f, 255.0f));\n"
"    if (inQuad > 0.5f && Wout < 0.50f) atomic_fetch_add_explicit(postFgCounter, 1u, memory_order_relaxed);\n"
"}\n"
"\n"
"kernel void k_pack_half_f(\n"
"    constant TileUniform& u                [[buffer(0)]],\n"
"    const device float4* flinW             [[buffer(1)]],\n"
"    device uchar* outFhalf                 [[buffer(2)]],\n"
"    uint2 gid                              [[thread_position_in_grid]])\n"
"{\n"
"    int hw = (u.tw + 1) / 2;\n"
"    int hh = (u.th + 1) / 2;\n"
"    if (int(gid.x) >= hw || int(gid.y) >= hh) return;\n"
"    int x0 = int(gid.x) * 2;\n"
"    int y0 = int(gid.y) * 2;\n"
"    int x1 = min(x0 + 1, u.tw - 1);\n"
"    int y1 = min(y0 + 1, u.th - 1);\n"
"\n"
"    size_t off = (size_t(gid.y) * size_t(hw) + size_t(gid.x)) * 3;\n"
"    // Zero unused F_local outside the active soft-edge band (+4px margin for bilinear sampling!)\n"
"    // Compositor only uses F_local when 0 < W < 1; zeroing flat interiors boosts LZ4 compression >10x!\n"
"    bool nearEdge = false;\n"
"    int sy0 = max(0, y0 - 4), sy1 = min(u.th - 1, y1 + 4);\n"
"    int sx0 = max(0, x0 - 4), sx1 = min(u.tw - 1, x1 + 4);\n"
"    for (int yy = sy0; yy <= sy1 && !nearEdge; yy += 2) {\n"
"        for (int xx = sx0; xx <= sx1; xx += 2) {\n"
"            float wv = flinW[size_t(yy) * size_t(u.tw) + size_t(xx)].w;\n"
"            if (wv > 0.06f && wv < 0.94f) { nearEdge = true; break; }\n"
"        }\n"
"    }\n"
"    if (!nearEdge) {\n"
"        outFhalf[off + 0] = 0;\n"
"        outFhalf[off + 1] = 0;\n"
"        outFhalf[off + 2] = 0;\n"
"        return;\n"
"    }\n"
"    float3 f = 0.25f * (\n"
"        flinW[size_t(y0) * size_t(u.tw) + size_t(x0)].xyz +\n"
"        flinW[size_t(y0) * size_t(u.tw) + size_t(x1)].xyz +\n"
"        flinW[size_t(y1) * size_t(u.tw) + size_t(x0)].xyz +\n"
"        flinW[size_t(y1) * size_t(u.tw) + size_t(x1)].xyz\n"
"    );\n"
"    if (f.x + f.y + f.z <= 1e-5f) {\n"
"        outFhalf[off + 0] = 0;\n"
"        outFhalf[off + 1] = 0;\n"
"        outFhalf[off + 2] = 0;\n"
"        return;\n"
"    }\n"
"    outFhalf[off + 0] = uchar(clamp(lin_to_bt709(f.x) * 255.0f + 0.5f, 0.0f, 255.0f));\n"
"    outFhalf[off + 1] = uchar(clamp(lin_to_bt709(f.y) * 255.0f + 0.5f, 0.0f, 255.0f));\n"
"    outFhalf[off + 2] = uchar(clamp(lin_to_bt709(f.z) * 255.0f + 0.5f, 0.0f, 255.0f));\n"
"}\n";

typedef struct {
    int32_t roiW, roiH;
    int32_t canW, canH;
    int32_t numSamples;
} CleanPlateUniform;

typedef struct {
    float h0, h1, h2;
    float h3, h4, h5;
    float h6, h7, h8;
    int32_t frameIdx;
    int32_t pad0, pad1;
} SampleXform;

typedef struct {
    int32_t roiW, roiH;
    int32_t maskW, maskH;
    int32_t tx0, ty0, tw, th;
    int32_t canW, canH;
    float h0, h1, h2;
    float h3, h4, h5;
    float h6, h7, h8;
    float sigma;
    int32_t radius;
    int32_t radiusBg;
    int32_t dir;
    int32_t fgMode;
} TileUniform;

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_psoClean = nil;
static id<MTLComputePipelineState> g_psoPrep = nil;
static id<MTLComputePipelineState> g_psoErode = nil;
static id<MTLComputePipelineState> g_psoGauss = nil;
static id<MTLComputePipelineState> g_psoDilate = nil;
static id<MTLComputePipelineState> g_psoSolve = nil;
static id<MTLComputePipelineState> g_psoGuidedAB = nil;
static id<MTLComputePipelineState> g_psoPolish = nil;
static id<MTLComputePipelineState> g_psoPackF = nil;

static int ensure_metal_init(void) {
    if (g_psoPackF) return 0;
    g_dev = MTLCreateSystemDefaultDevice();
    if (!g_dev) return -40;
    g_queue = [g_dev newCommandQueue];
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeFast;
    }
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:@(kOcclMetalSource) options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "occl_metal compile error: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
        return -41;
    }
    g_psoClean    = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_build_clean_plate"] error:&err];
    g_psoPrep     = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_prep_tile"] error:&err];
    g_psoErode    = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_erode_fg_core"] error:&err];
    g_psoGauss    = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_gauss_sep_f4"] error:&err];
    g_psoDilate   = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_dilate_sep_f2"] error:&err];
    g_psoSolve    = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_solve_w_and_f"] error:&err];
    g_psoGuidedAB = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_guided_ab"] error:&err];
    g_psoPolish   = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_polish_and_pack_w"] error:&err];
    g_psoPackF    = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_pack_half_f"] error:&err];
    if (!g_psoClean || !g_psoPrep || !g_psoErode || !g_psoGauss || !g_psoDilate || !g_psoSolve || !g_psoGuidedAB || !g_psoPolish || !g_psoPackF) {
        return -42;
    }
    return 0;
}

// Invert 3x3 row-major homography H (ROI -> canonical) to canonical -> ROI
static void invert_3x3(const float* m, float* inv) {
    double a00 = m[0], a01 = m[1], a02 = m[2];
    double a10 = m[3], a11 = m[4], a12 = m[5];
    double a20 = m[6], a21 = m[7], a22 = m[8];
    double c00 =  (a11 * a22 - a12 * a21);
    double c01 = -(a10 * a22 - a12 * a20);
    double c02 =  (a10 * a21 - a11 * a20);
    double c10 = -(a01 * a22 - a02 * a21);
    double c11 =  (a00 * a22 - a02 * a20);
    double c12 = -(a00 * a21 - a01 * a20);
    double c20 =  (a01 * a12 - a02 * a11);
    double c21 = -(a00 * a12 - a02 * a10);
    double c22 =  (a00 * a11 - a01 * a10);
    double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (fabs(det) < 1e-12) det = 1.0;
    double id = 1.0 / det;
    inv[0] = (float)(c00 * id); inv[1] = (float)(c10 * id); inv[2] = (float)(c20 * id);
    inv[3] = (float)(c01 * id); inv[4] = (float)(c11 * id); inv[5] = (float)(c21 * id);
    inv[6] = (float)(c02 * id); inv[7] = (float)(c12 * id); inv[8] = (float)(c22 * id);
}

@interface BSRefineStreamCtx : NSObject
@property (nonatomic, strong) AVAssetReader *reader;
@property (nonatomic, strong) AVAssetReaderTrackOutput *output;
@property (nonatomic, assign) double fps;
@property (nonatomic, assign) uint64_t fromFrame;
@property (nonatomic, assign) int32_t roiX, roiY, roiW, roiH;
@property (nonatomic, assign) int32_t maskW, maskH;
@property (nonatomic, assign) int32_t canW, canH;
@property (nonatomic, assign) int32_t fgMode;
@property (nonatomic, strong) id<MTLBuffer> bufFrame;
@property (nonatomic, strong) id<MTLBuffer> bufMask;
@property (nonatomic, strong) id<MTLBuffer> bufBcan;
@property (nonatomic, strong) id<MTLBuffer> bPlin;
@property (nonatomic, strong) id<MTLBuffer> bBlin;
@property (nonatomic, strong) id<MTLBuffer> bFgPre;
@property (nonatomic, strong) id<MTLBuffer> bTmpF4;
@property (nonatomic, strong) id<MTLBuffer> bFgNear;
@property (nonatomic, strong) id<MTLBuffer> bFgFar;
@property (nonatomic, strong) id<MTLBuffer> bBand0;
@property (nonatomic, strong) id<MTLBuffer> bBand1;
@property (nonatomic, strong) id<MTLBuffer> bFlinW;
@property (nonatomic, strong) id<MTLBuffer> bFgCnt;
@property (nonatomic, strong) id<MTLBuffer> bOutW;
@property (nonatomic, strong) id<MTLBuffer> bOutF;
@end
@implementation BSRefineStreamCtx
@end

uint64_t bs_occl_refine_stream_open(
    const uint8_t* path_ptr, size_t path_len,
    double fps,
    uint64_t from_frame,
    uint64_t n_frames,
    int32_t roi_x, int32_t roi_y, int32_t roi_w, int32_t roi_h,
    int32_t mask_w, int32_t mask_h,
    uint64_t max_tile_px,
    const uint8_t* clean_rgba, size_t clean_rgba_len,
    const uint8_t* clean_masks, size_t clean_masks_len,
    const float* clean_h_inv, size_t clean_h_inv_len,
    uint64_t n_clean,
    int32_t fg_mode)
{
    @autoreleasepool {
        if (ensure_metal_init() != 0) return 0;
        if (!path_ptr || path_len == 0 || n_frames == 0 || n_clean > 24) return 0;
        if (fg_mode == 0 && n_clean == 0) return 0;
        size_t f_rgba_bytes = (size_t)roi_w * (size_t)roi_h * 4;
        size_t f_mask_bytes = (size_t)roi_w * (size_t)roi_h;
        if (n_clean > 0 && (clean_rgba_len < f_rgba_bytes * (size_t)n_clean ||
            clean_masks_len < f_mask_bytes * (size_t)n_clean ||
            clean_h_inv_len < (size_t)n_clean * 9)) return 0;

        NSString* path = [[NSString alloc] initWithBytes:path_ptr length:path_len encoding:NSUTF8StringEncoding];
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:path] options:nil];
        __block NSArray<AVAssetTrack*>* tracks = nil;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack*>* t, NSError* e) {
            (void)e; tracks = t; dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (!tracks || tracks.count == 0) return 0;

        NSError* err = nil;
        AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&err];
        if (!reader || err) return 0;
        double t_start = ((double)from_frame / fps) - 1.0;
        if (t_start < 0.0) t_start = 0.0;
        double dur = ((double)n_frames / fps) + 2.5;
        reader.timeRange = CMTimeRangeMake(CMTimeMakeWithSeconds(t_start, 60000), CMTimeMakeWithSeconds(dur, 60000));
        AVAssetReaderTrackOutput* output = [[AVAssetReaderTrackOutput alloc]
            initWithTrack:tracks[0]
            outputSettings:@{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)}];
        output.alwaysCopiesSampleData = NO;
        if (![reader canAddOutput:output]) return 0;
        [reader addOutput:output];
        if (![reader startReading]) return 0;

        const int32_t canW = 1024, canH = 512;
        id<MTLBuffer> bufBcan = [g_dev newBufferWithLength:(size_t)canW * (size_t)canH * sizeof(float) * 4
                                                   options:MTLResourceStorageModeShared];
        if (n_clean > 0 && fg_mode == 0) {
            id<MTLBuffer> bResFrames = [g_dev newBufferWithBytes:clean_rgba length:f_rgba_bytes * (size_t)n_clean options:MTLResourceStorageModeShared];
            id<MTLBuffer> bResMasks  = [g_dev newBufferWithBytes:clean_masks length:f_mask_bytes * (size_t)n_clean options:MTLResourceStorageModeShared];
            SampleXform samples[24];
            for (uint64_t s = 0; s < n_clean; s++) {
                float fwd[9];
                invert_3x3(clean_h_inv + (size_t)s * 9, fwd);
                samples[s].h0 = fwd[0]; samples[s].h1 = fwd[1]; samples[s].h2 = fwd[2];
                samples[s].h3 = fwd[3]; samples[s].h4 = fwd[4]; samples[s].h5 = fwd[5];
                samples[s].h6 = fwd[6]; samples[s].h7 = fwd[7]; samples[s].h8 = fwd[8];
                samples[s].frameIdx = (int32_t)s;
                samples[s].pad0 = 0; samples[s].pad1 = 0;
            }
            id<MTLBuffer> bSamps = [g_dev newBufferWithBytes:samples length:sizeof(samples) options:MTLResourceStorageModeShared];
            CleanPlateUniform cu = { roi_w, roi_h, canW, canH, (int32_t)n_clean };
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_psoClean];
            [enc setBytes:&cu length:sizeof(cu) atIndex:0];
            [enc setBuffer:bSamps offset:0 atIndex:1];
            [enc setBuffer:bResFrames offset:0 atIndex:2];
            [enc setBuffer:bResMasks offset:0 atIndex:3];
            [enc setBuffer:bufBcan offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((canW + 15) / 16, (canH + 15) / 16, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        size_t maxPx = (max_tile_px > 0) ? (size_t)max_tile_px : 1;
        BSRefineStreamCtx* ctx = [BSRefineStreamCtx new];
        ctx.reader = reader;
        ctx.output = output;
        ctx.fps = fps;
        ctx.fromFrame = from_frame;
        ctx.roiX = roi_x; ctx.roiY = roi_y; ctx.roiW = roi_w; ctx.roiH = roi_h;
        ctx.maskW = mask_w; ctx.maskH = mask_h;
        ctx.canW = canW; ctx.canH = canH;
        ctx.fgMode = fg_mode;
        ctx.bufBcan = bufBcan;
        ctx.bufFrame = [g_dev newBufferWithLength:f_rgba_bytes options:MTLResourceStorageModeShared];
        ctx.bufMask  = [g_dev newBufferWithLength:(size_t)mask_w * (size_t)mask_h options:MTLResourceStorageModeShared];
        ctx.bPlin    = [g_dev newBufferWithLength:maxPx * 16 options:MTLResourceStorageModePrivate];
        ctx.bBlin    = [g_dev newBufferWithLength:maxPx * 16 options:MTLResourceStorageModePrivate];
        ctx.bFgPre   = [g_dev newBufferWithLength:maxPx * 16 options:MTLResourceStorageModePrivate];
        ctx.bTmpF4   = [g_dev newBufferWithLength:maxPx * 16 options:MTLResourceStorageModePrivate];
        ctx.bFgNear  = [g_dev newBufferWithLength:maxPx * 16 options:MTLResourceStorageModePrivate];
        ctx.bFgFar   = [g_dev newBufferWithLength:maxPx * 16 options:MTLResourceStorageModePrivate];
        ctx.bBand0   = [g_dev newBufferWithLength:maxPx * 8  options:MTLResourceStorageModePrivate];
        ctx.bBand1   = [g_dev newBufferWithLength:maxPx * 8  options:MTLResourceStorageModePrivate];
        ctx.bFlinW   = [g_dev newBufferWithLength:maxPx * 16 options:MTLResourceStorageModePrivate];
        ctx.bFgCnt   = [g_dev newBufferWithLength:16         options:MTLResourceStorageModeShared];
        ctx.bOutW    = [g_dev newBufferWithLength:maxPx      options:MTLResourceStorageModeShared];
        ctx.bOutF    = [g_dev newBufferWithLength:maxPx * 3  options:MTLResourceStorageModeShared];
        return (uint64_t)(uintptr_t)CFBridgingRetain(ctx);
    }
}

int32_t bs_occl_refine_stream_frame(
    uint64_t ctx_ptr,
    const uint8_t* mask_lowres, size_t mask_lowres_len,
    const float* hi, size_t hi_len,
    int32_t tx0, int32_t ty0, int32_t tw, int32_t th,
    uint8_t* out_planar, size_t out_planar_len)
{
    @autoreleasepool {
        if (!ctx_ptr || !mask_lowres || !hi || hi_len < 9) return -1;
        BSRefineStreamCtx* ctx = (__bridge BSRefineStreamCtx*)(void*)(uintptr_t)ctx_ptr;
        size_t lr_bytes = (size_t)ctx.maskW * (size_t)ctx.maskH;
        if (mask_lowres_len < lr_bytes) return -2;

        bool got_frame = false;
        while (!got_frame) {
            CMSampleBufferRef sb = [ctx.output copyNextSampleBuffer];
            if (!sb) return -3;
            CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
            int64_t fidx = (int64_t)llround(CMTimeGetSeconds(pts) * ctx.fps);
            if (fidx < (int64_t)ctx.fromFrame) {
                CFRelease(sb);
                continue;
            }
            CVImageBufferRef img = CMSampleBufferGetImageBuffer(sb);
            if (!img) { CFRelease(sb); continue; }
            CVPixelBufferLockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
            int32_t bw = (int32_t)CVPixelBufferGetWidth(img);
            int32_t bh = (int32_t)CVPixelBufferGetHeight(img);
            size_t bpr = CVPixelBufferGetBytesPerRow(img);
            const uint8_t* base = (const uint8_t*)CVPixelBufferGetBaseAddress(img);
            uint8_t* dst = (uint8_t*)ctx.bufFrame.contents;
            for (int32_t y = 0; y < ctx.roiH; y++) {
                int32_t sy = ctx.roiY + y;
                if (sy < 0) sy = 0;
                if (sy >= bh) sy = bh - 1;
                const uint8_t* srow = base + (size_t)sy * bpr;
                uint8_t* drow = dst + (size_t)y * (size_t)ctx.roiW * 4;
                int32_t x0 = ctx.roiX < 0 ? 0 : (ctx.roiX >= bw ? bw - 1 : ctx.roiX);
                int32_t cw = ctx.roiW;
                if (x0 + cw > bw) cw = bw - x0;
                const uint8_t* sp = srow + (size_t)x0 * 4;
                for (int32_t x = 0; x < cw; x++) {
                    drow[x * 4 + 0] = sp[x * 4 + 2];
                    drow[x * 4 + 1] = sp[x * 4 + 1];
                    drow[x * 4 + 2] = sp[x * 4 + 0];
                    drow[x * 4 + 3] = 255;
                }
                for (int32_t x = cw; x < ctx.roiW; x++) {
                    drow[x * 4 + 0] = 0; drow[x * 4 + 1] = 0; drow[x * 4 + 2] = 0; drow[x * 4 + 3] = 255;
                }
            }
            CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
            CFRelease(sb);
            got_frame = true;
        }

        if (tw <= 0 || th <= 0) return 0;
        memcpy(ctx.bufMask.contents, mask_lowres, lr_bytes);

        TileUniform u = {
            ctx.roiW, ctx.roiH, ctx.maskW, ctx.maskH,
            tx0, ty0, tw, th, ctx.canW, ctx.canH,
            hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7], hi[8],
            12.0f, 22, 8, 0, ctx.fgMode
        };
        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize grid = MTLSizeMake(((NSUInteger)tw + 15) / 16, ((NSUInteger)th + 15) / 16, 1);

        *(uint32_t*)ctx.bFgCnt.contents = 0u;
        {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_psoPrep];
            [enc setBytes:&u length:sizeof(u) atIndex:0];
            [enc setBuffer:ctx.bufFrame offset:0 atIndex:1];
            [enc setBuffer:ctx.bufMask  offset:0 atIndex:2];
            [enc setBuffer:ctx.bufBcan  offset:0 atIndex:3];
            [enc setBuffer:ctx.bPlin    offset:0 atIndex:4];
            [enc setBuffer:ctx.bBlin    offset:0 atIndex:5];
            [enc setBuffer:ctx.bFgCnt   offset:0 atIndex:6];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        uint32_t preMin = (ctx.fgMode != 0) ? 12u : 40u;
        if (*(uint32_t*)ctx.bFgCnt.contents < preMin) return 0;

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        NSUInteger hw = ((NSUInteger)tw + 1) / 2;
        NSUInteger hh = ((NSUInteger)th + 1) / 2;

        // Always compute eroded foreground core + local foreground colour F_near (in fgMode use tight r=16/sigma=6
        // so thin edges like pork/wires get clean decontaminated colour without 72px far fog!)
        [enc setComputePipelineState:g_psoErode];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc setBuffer:ctx.bPlin  offset:0 atIndex:1];
        [enc setBuffer:ctx.bBlin  offset:0 atIndex:2];
        [enc setBuffer:ctx.bFgPre offset:0 atIndex:3];
        [enc setBuffer:ctx.bBand0 offset:0 atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        u.sigma = (ctx.fgMode != 0) ? 6.0f : 12.0f;
        u.radius = (ctx.fgMode != 0) ? 16 : 32;
        u.dir = 0;
        [enc setComputePipelineState:g_psoGauss];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc setBuffer:ctx.bFgPre offset:0 atIndex:1];
        [enc setBuffer:ctx.bTmpF4 offset:0 atIndex:2];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        u.dir = 1;
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc setBuffer:ctx.bTmpF4  offset:0 atIndex:1];
        [enc setBuffer:ctx.bFgNear offset:0 atIndex:2];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        if (ctx.fgMode == 0) {
            u.sigma = 40.0f; u.radius = 72; u.dir = 0;
            [enc setBytes:&u length:sizeof(u) atIndex:0];
            [enc setBuffer:ctx.bFgPre offset:0 atIndex:1];
            [enc setBuffer:ctx.bTmpF4 offset:0 atIndex:2];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            u.dir = 1;
            [enc setBytes:&u length:sizeof(u) atIndex:0];
            [enc setBuffer:ctx.bTmpF4 offset:0 atIndex:1];
            [enc setBuffer:ctx.bFgFar offset:0 atIndex:2];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

            // Asymmetric boundary dilation: +22px outward into sign (fast limbs), +8px inward into fg (protects scalp!)
            u.radius = 22; u.radiusBg = 8; u.dir = 0;
            [enc setComputePipelineState:g_psoDilate];
            [enc setBytes:&u length:sizeof(u) atIndex:0];
            [enc setBuffer:ctx.bBand0 offset:0 atIndex:1];
            [enc setBuffer:ctx.bBand1 offset:0 atIndex:2];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            u.dir = 1;
            [enc setBytes:&u length:sizeof(u) atIndex:0];
            [enc setBuffer:ctx.bBand1 offset:0 atIndex:1];
            [enc setBuffer:ctx.bBand0 offset:0 atIndex:2];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }

        [enc setComputePipelineState:g_psoSolve];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc setBuffer:ctx.bPlin   offset:0 atIndex:1];
        [enc setBuffer:ctx.bBlin   offset:0 atIndex:2];
        [enc setBuffer:ctx.bFgNear offset:0 atIndex:3];
        [enc setBuffer:ctx.bFgFar  offset:0 atIndex:4];
        [enc setBuffer:ctx.bBand0  offset:0 atIndex:5];
        [enc setBuffer:ctx.bFlinW  offset:0 atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        // Full-4K 2-pass perceptual RGB Guided Filter
        [enc setComputePipelineState:g_psoGuidedAB];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc setBuffer:ctx.bPlin  offset:0 atIndex:1];
        [enc setBuffer:ctx.bFlinW offset:0 atIndex:2];
        [enc setBuffer:ctx.bTmpF4 offset:0 atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        *(uint32_t*)ctx.bFgCnt.contents = 0u;
        [enc setComputePipelineState:g_psoPolish];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc setBuffer:ctx.bPlin  offset:0 atIndex:1];
        [enc setBuffer:ctx.bFlinW offset:0 atIndex:2];
        [enc setBuffer:ctx.bTmpF4 offset:0 atIndex:3];
        [enc setBuffer:ctx.bOutW  offset:0 atIndex:4];
        [enc setBuffer:ctx.bFgCnt offset:0 atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [enc setComputePipelineState:g_psoPackF];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc setBuffer:ctx.bFlinW offset:0 atIndex:1];
        [enc setBuffer:ctx.bOutF  offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((hw + 15) / 16, (hh + 15) / 16, 1)
            threadsPerThreadgroup:tg];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        uint32_t postMin = (ctx.fgMode != 0) ? 16u : 80u;
        if (*(uint32_t*)ctx.bFgCnt.contents < postMin) return 0;

        size_t wBytes = (size_t)tw * (size_t)th;
        size_t fBytes = (size_t)hw * (size_t)hh * 3;
        if (wBytes + fBytes > out_planar_len) return -4;
        memcpy(out_planar, ctx.bOutW.contents, wBytes);
        memcpy(out_planar + wBytes, ctx.bOutF.contents, fBytes);
        return 1;
    }
}

int32_t bs_occl_refine_stream_close(uint64_t ctx_ptr) {
    if (!ctx_ptr) return 0;
    @autoreleasepool {
        BSRefineStreamCtx* ctx = (BSRefineStreamCtx*)CFBridgingRelease((void*)(uintptr_t)ctx_ptr);
        if (ctx.reader) [ctx.reader cancelReading];
    }
    return 0;
}

// ============================================================================
// 4. Native Apple Silicon CoreML Big-LaMa Inpainting (`bloodshot-track inpaint`)
//    Zero Python, zero PyTorch: runs Apache-2.0 Big-LaMa 1024x1024 .mlmodelc
//    directly on Apple Silicon GPU/CPU with aspect-preserving edge-replicated
//    letterboxing so vertical slats, tiles, and fascia gradients stay true!
// ============================================================================

static MLModel* g_lama_model = nil;
static NSString* g_lama_path = nil;

int32_t bs_inpaint_lama(
    const uint8_t* model_ptr, uint64_t model_len,
    const uint8_t* rgba_in, uint64_t rgba_len,
    const uint8_t* mask_in, uint64_t mask_len,
    int32_t w, int32_t h,
    uint8_t* rgba_out, uint64_t out_len)
{
    if (!model_ptr || model_len == 0 || !rgba_in || !mask_in || !rgba_out || w <= 0 || h <= 0) return -1;
    size_t n_px = (size_t)w * (size_t)h;
    if (rgba_len < n_px * 4 || mask_len < n_px || out_len < n_px * 4) return -2;

    @autoreleasepool {
        NSString* mpath = [[NSString alloc] initWithBytes:model_ptr length:(NSUInteger)model_len encoding:NSUTF8StringEncoding];
        if (!mpath || ![[NSFileManager defaultManager] fileExistsAtPath:mpath]) {
            fprintf(stderr, "bloodshot-track: missing CoreML LaMa model '%s' (pass --model or set BLOODSHOT_LAMA_MODEL)\n",
                    mpath ? mpath.UTF8String : "(null)");
            return -3;
        }
        NSError* err = nil;
        if (!g_lama_model || !g_lama_path || ![g_lama_path isEqualToString:mpath]) {
            MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
            // CPU+GPU avoids FP16 ANE overflow on LaMa's Fast Fourier Convolutions while staying ~1s at 1024x1024.
            cfg.computeUnits = MLComputeUnitsCPUAndGPU;
            g_lama_model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:mpath] configuration:cfg error:&err];
            if (!g_lama_model || err) {
                fprintf(stderr, "bloodshot-track: failed loading CoreML LaMa model '%s': %s\n",
                        mpath.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
                return -4;
            }
            g_lama_path = [mpath copy];
        }

        MLFeatureDescription* imgDesc = g_lama_model.modelDescription.inputDescriptionsByName[@"image"];
        if (!imgDesc) return -5;

        int32_t S = 800;
        BOOL isImageIO = (imgDesc.type == MLFeatureTypeImage);
        if (isImageIO && imgDesc.imageConstraint) {
            S = (int32_t)imgDesc.imageConstraint.pixelsWide;
        } else if (imgDesc.multiArrayConstraint && imgDesc.multiArrayConstraint.shape.count >= 4) {
            S = [imgDesc.multiArrayConstraint.shape[3] intValue];
        }
        if (S <= 0 || S > 2048) S = 800;
        const size_t SS = (size_t)S * (size_t)S;

        float scale = (float)S / (float)(w > h ? w : h);
        int32_t nw = (int32_t)lroundf((float)w * scale);
        int32_t nh = (int32_t)lroundf((float)h * scale);
        if (nw < 1) nw = 1; if (nw > S) nw = S;
        if (nh < 1) nh = 1; if (nh > S) nh = S;
        int32_t ox = (S - nw) / 2;
        int32_t oy = (S - nh) / 2;
        float inv_scale = 1.0f / scale;

        uint8_t* resRgb8 = (uint8_t*)malloc(SS * 3);
        if (!resRgb8) return -8;

        if (isImageIO) {
            CVPixelBufferRef imgPB = NULL, mskPB = NULL;
            NSDictionary* pbAttrs = @{ (id)kCVPixelBufferCGImageCompatibilityKey: @YES, (id)kCVPixelBufferCGBitmapContextCompatibilityKey: @YES };
            if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)S, (size_t)S, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)pbAttrs, &imgPB) != kCVReturnSuccess ||
                CVPixelBufferCreate(kCFAllocatorDefault, (size_t)S, (size_t)S, kCVPixelFormatType_OneComponent8, (__bridge CFDictionaryRef)pbAttrs, &mskPB) != kCVReturnSuccess) {
                if (imgPB) CVPixelBufferRelease(imgPB);
                if (mskPB) CVPixelBufferRelease(mskPB);
                free(resRgb8);
                return -5;
            }
            CVPixelBufferLockBaseAddress(imgPB, 0);
            CVPixelBufferLockBaseAddress(mskPB, 0);
            uint8_t* iBase = (uint8_t*)CVPixelBufferGetBaseAddress(imgPB);
            size_t iBpr = CVPixelBufferGetBytesPerRow(imgPB);
            uint8_t* mBase = (uint8_t*)CVPixelBufferGetBaseAddress(mskPB);
            size_t mBpr = CVPixelBufferGetBytesPerRow(mskPB);

            for (int32_t y = 0; y < S; y++) {
                float sy = ((float)(y - oy) + 0.5f) * inv_scale - 0.5f;
                float syc = (sy < 0.0f) ? 0.0f : (sy > (float)(h - 1) ? (float)(h - 1) : sy);
                int32_t y0 = (int32_t)floorf(syc);
                int32_t y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
                float ty = syc - (float)y0;
                int32_t yn = (int32_t)lroundf(syc);
                BOOL inY = (y >= oy && y < oy + nh);
                uint8_t* iRow = iBase + (size_t)y * iBpr;
                uint8_t* mRow = mBase + (size_t)y * mBpr;
                for (int32_t x = 0; x < S; x++) {
                    float sx = ((float)(x - ox) + 0.5f) * inv_scale - 0.5f;
                    float sxc = (sx < 0.0f) ? 0.0f : (sx > (float)(w - 1) ? (float)(w - 1) : sx);
                    int32_t x0 = (int32_t)floorf(sxc);
                    int32_t x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
                    float tx = sxc - (float)x0;
                    const uint8_t* p00 = rgba_in + ((size_t)y0 * (size_t)w + (size_t)x0) * 4;
                    const uint8_t* p10 = rgba_in + ((size_t)y0 * (size_t)w + (size_t)x1) * 4;
                    const uint8_t* p01 = rgba_in + ((size_t)y1 * (size_t)w + (size_t)x0) * 4;
                    const uint8_t* p11 = rgba_in + ((size_t)y1 * (size_t)w + (size_t)x1) * 4;
                    float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty), w01 = (1.0f - tx) * ty, w11 = tx * ty;
                    iRow[x * 4 + 2] = (uint8_t)lroundf(w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]);
                    iRow[x * 4 + 1] = (uint8_t)lroundf(w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]);
                    iRow[x * 4 + 0] = (uint8_t)lroundf(w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]);
                    iRow[x * 4 + 3] = 255u;
                    BOOL inX = (x >= ox && x < ox + nw);
                    if (inX && inY) {
                        int32_t xn = (int32_t)lroundf(sxc);
                        uint8_t mv = mask_in[(size_t)yn * (size_t)w + (size_t)xn];
                        uint8_t av = rgba_in[((size_t)yn * (size_t)w + (size_t)xn) * 4 + 3];
                        mRow[x] = (mv >= 128u && av >= 128u) ? 255u : 0u;
                    } else {
                        mRow[x] = 0u;
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(imgPB, 0);
            CVPixelBufferUnlockBaseAddress(mskPB, 0);

            id<MLFeatureProvider> outFeat = [g_lama_model predictionFromFeatures:
                [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                    @"image": [MLFeatureValue featureValueWithPixelBuffer:imgPB],
                    @"mask":  [MLFeatureValue featureValueWithPixelBuffer:mskPB],
                } error:&err] error:&err];
            CVPixelBufferRelease(imgPB);
            CVPixelBufferRelease(mskPB);
            if (!outFeat || err) {
                fprintf(stderr, "bloodshot-track: CoreML LaMa image prediction failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
                free(resRgb8);
                return -6;
            }
            MLFeatureValue* outVal = [outFeat featureValueForName:@"output"] ?: [outFeat featureValueForName:@"result"];
            CVPixelBufferRef outPB = outVal ? outVal.imageBufferValue : NULL;
            if (!outPB) { free(resRgb8); return -7; }
            CVPixelBufferLockBaseAddress(outPB, kCVPixelBufferLock_ReadOnly);
            const uint8_t* oBase = (const uint8_t*)CVPixelBufferGetBaseAddress(outPB);
            size_t oBpr = CVPixelBufferGetBytesPerRow(outPB);
            OSType fmt = CVPixelBufferGetPixelFormatType(outPB);
            BOOL isBgra = (fmt == kCVPixelFormatType_32BGRA);
            for (int32_t y = 0; y < S; y++) {
                const uint8_t* oRow = oBase + (size_t)y * oBpr;
                uint8_t* dRow = resRgb8 + (size_t)y * (size_t)S * 3;
                for (int32_t x = 0; x < S; x++) {
                    if (isBgra) {
                        dRow[x * 3 + 0] = oRow[x * 4 + 2];
                        dRow[x * 3 + 1] = oRow[x * 4 + 1];
                        dRow[x * 3 + 2] = oRow[x * 4 + 0];
                    } else {
                        // kCVPixelFormatType_32ARGB
                        dRow[x * 3 + 0] = oRow[x * 4 + 1];
                        dRow[x * 3 + 1] = oRow[x * 4 + 2];
                        dRow[x * 3 + 2] = oRow[x * 4 + 3];
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(outPB, kCVPixelBufferLock_ReadOnly);
        } else {
            MLMultiArray* imgArr = [[MLMultiArray alloc] initWithShape:@[@1, @3, @(S), @(S)] dataType:MLMultiArrayDataTypeFloat32 error:&err];
            MLMultiArray* mskArr = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(S), @(S)] dataType:MLMultiArrayDataTypeFloat32 error:&err];
            if (!imgArr || !mskArr || err) { free(resRgb8); return -5; }
            float* iPtr = (float*)imgArr.dataPointer;
            float* mPtr = (float*)mskArr.dataPointer;
            float* rPlane = iPtr; float* gPlane = iPtr + SS; float* bPlane = iPtr + 2 * SS;
            for (int32_t y = 0; y < S; y++) {
                float sy = ((float)(y - oy) + 0.5f) * inv_scale - 0.5f;
                float syc = (sy < 0.0f) ? 0.0f : (sy > (float)(h - 1) ? (float)(h - 1) : sy);
                int32_t y0 = (int32_t)floorf(syc), y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
                float ty = syc - (float)y0;
                int32_t yn = (int32_t)lroundf(syc);
                BOOL inY = (y >= oy && y < oy + nh);
                for (int32_t x = 0; x < S; x++) {
                    float sx = ((float)(x - ox) + 0.5f) * inv_scale - 0.5f;
                    float sxc = (sx < 0.0f) ? 0.0f : (sx > (float)(w - 1) ? (float)(w - 1) : sx);
                    int32_t x0 = (int32_t)floorf(sxc), x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
                    float tx = sxc - (float)x0;
                    const uint8_t* p00 = rgba_in + ((size_t)y0 * (size_t)w + (size_t)x0) * 4;
                    const uint8_t* p10 = rgba_in + ((size_t)y0 * (size_t)w + (size_t)x1) * 4;
                    const uint8_t* p01 = rgba_in + ((size_t)y1 * (size_t)w + (size_t)x0) * 4;
                    const uint8_t* p11 = rgba_in + ((size_t)y1 * (size_t)w + (size_t)x1) * 4;
                    float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty), w01 = (1.0f - tx) * ty, w11 = tx * ty;
                    size_t d = (size_t)y * (size_t)S + (size_t)x;
                    rPlane[d] = (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) / 255.0f;
                    gPlane[d] = (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) / 255.0f;
                    bPlane[d] = (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) / 255.0f;
                    BOOL inX = (x >= ox && x < ox + nw);
                    if (inX && inY) {
                        int32_t xn = (int32_t)lroundf(sxc);
                        uint8_t mv = mask_in[(size_t)yn * (size_t)w + (size_t)xn];
                        uint8_t av = rgba_in[((size_t)yn * (size_t)w + (size_t)xn) * 4 + 3];
                        mPtr[d] = (mv >= 128u && av >= 128u) ? 1.0f : 0.0f;
                    } else { mPtr[d] = 0.0f; }
                }
            }
            id<MLFeatureProvider> outFeat = [g_lama_model predictionFromFeatures:
                [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                    @"image": [MLFeatureValue featureValueWithMultiArray:imgArr],
                    @"mask":  [MLFeatureValue featureValueWithMultiArray:mskArr],
                } error:&err] error:&err];
            if (!outFeat || err) { free(resRgb8); return -6; }
            MLMultiArray* resArr = ([outFeat featureValueForName:@"result"] ?: [outFeat featureValueForName:@"output"]).multiArrayValue;
            if (!resArr) { free(resRgb8); return -7; }
            float* resF32 = (float*)malloc(3 * SS * sizeof(float));
            if (!resF32) { free(resRgb8); return -8; }
            ml_to_f32(resArr, resF32, 3 * SS);
            float maxV = 0.0f;
            for (size_t i = 0; i < 3 * SS; i += 97) { if (resF32[i] > maxV) maxV = resF32[i]; }
            float outScale = (maxV > 2.0f) ? 1.0f : 255.0f;
            for (size_t i = 0; i < SS; i++) {
                float rr = resF32[i] * outScale, gg = resF32[SS + i] * outScale, bb = resF32[2 * SS + i] * outScale;
                resRgb8[i * 3 + 0] = (uint8_t)lroundf(rr < 0.0f ? 0.0f : (rr > 255.0f ? 255.0f : rr));
                resRgb8[i * 3 + 1] = (uint8_t)lroundf(gg < 0.0f ? 0.0f : (gg > 255.0f ? 255.0f : gg));
                resRgb8[i * 3 + 2] = (uint8_t)lroundf(bb < 0.0f ? 0.0f : (bb > 255.0f ? 255.0f : bb));
            }
            free(resF32);
        }

        for (int32_t py = 0; py < h; py++) {
            float ly = (float)oy + ((float)py + 0.5f) * scale - 0.5f;
            if (ly < 0.0f) ly = 0.0f; if (ly > (float)(S - 1)) ly = (float)(S - 1);
            int32_t y0 = (int32_t)floorf(ly);
            int32_t y1 = (y0 + 1 < S) ? (y0 + 1) : (S - 1);
            float ty = ly - (float)y0;
            for (int32_t px = 0; px < w; px++) {
                float lx = (float)ox + ((float)px + 0.5f) * scale - 0.5f;
                if (lx < 0.0f) lx = 0.0f; if (lx > (float)(S - 1)) lx = (float)(S - 1);
                int32_t x0 = (int32_t)floorf(lx);
                int32_t x1 = (x0 + 1 < S) ? (x0 + 1) : (S - 1);
                float tx = lx - (float)x0;
                float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty), w01 = (1.0f - tx) * ty, w11 = tx * ty;
                const uint8_t* p00 = resRgb8 + ((size_t)y0 * (size_t)S + (size_t)x0) * 3;
                const uint8_t* p10 = resRgb8 + ((size_t)y0 * (size_t)S + (size_t)x1) * 3;
                const uint8_t* p01 = resRgb8 + ((size_t)y1 * (size_t)S + (size_t)x0) * 3;
                const uint8_t* p11 = resRgb8 + ((size_t)y1 * (size_t)S + (size_t)x1) * 3;
                float rr = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
                float gg = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
                float bb = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];

                size_t pidx = (size_t)py * (size_t)w + (size_t)px;
                float ma = (float)mask_in[pidx] / 255.0f;
                const uint8_t* src = rgba_in + pidx * 4;
                uint8_t* dst = rgba_out + pidx * 4;
                dst[0] = (uint8_t)lroundf(src[0] * (1.0f - ma) + rr * ma);
                dst[1] = (uint8_t)lroundf(src[1] * (1.0f - ma) + gg * ma);
                dst[2] = (uint8_t)lroundf(src[2] * (1.0f - ma) + bb * ma);
                dst[3] = src[3];
            }
        }
        free(resRgb8);
        return 0;
    }
}
