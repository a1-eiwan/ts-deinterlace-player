#include <metal_stdlib>
using namespace metal;

// nnedi3 single-plane kernels. Functionally follows FFmpeg vf_nnedi.c
// (process_new prescreener -> cubic, else predictor + wae5).
// Two variants, switchable in the app for comparison:
//  - nnediDeinterlace: naive one thread per missing-line pixel.
//    SIMD groups diverge when only some pixels need the predictor,
//    so its GPU time is an upper bound (v0.1.1: 25.04 ms at 1080i).
//  - nnediPrescreenCompact + nnediPredictList: two-pass compaction
//    (v0.2.0), predictor work only for prescreener-passed pixels.
//
// Convention: kept field rows are frame lines y=2r (top field).
// Missing line y=2r+1 is between kept rows r and r+1.
// Patch rows (kept-field indices): ydim=4 -> r-1..r+2, ydim=6 -> r-2..r+3.
// Patch cols: x-(xdim/2-1) .. x+xdim/2.
// Edge handling: clamp (FFmpeg mirrors horizontally, clips vertically).

struct NNEDIParams {
    uint width;
    uint fieldHeight;   // kept rows; output height = fieldHeight*2
                        // (last missing line extrapolated with clamped rows)
    uint xdim;
    uint ydim;
    uint nns;
    uint pscrnEnabled;  // 0/1
};

static inline float sampleField(device const float *field, uint width,
                                uint fieldHeight, int x, int r) {
    int cx = clamp(x, 0, int(width) - 1);
    int cr = clamp(r, 0, int(fieldHeight) - 1);
    return field[uint(cr) * width + uint(cx)];
}

static inline float elliott(float x) { return x / (1.0f + fabs(x)); }

// prescreenerPacked: kernel_l0[4][64], bias_l0[4], kernel_l1[4][4], bias_l1[4]
// Returns true when cubic interpolation is sufficient.
static bool prescreenCubic(device const float *field, constant NNEDIParams &p,
                           device const float *w, int x, int r) {
    int j = x & ~3; // FFmpeg processes groups of 4 sharing one 4x16 window
    float state[4];
    for (uint n = 0; n < 4; n++) {
        float sum = 0.0f;
        uint k = 0;
        for (int dr = -1; dr <= 2; dr++) {
            for (int dx = -6; dx < 10; dx++, k++) {
                sum += w[n * 64 + k] *
                       sampleField(field, p.width, p.fieldHeight, j + dx, r + dr);
            }
        }
        state[n] = elliott(sum + w[256 + n] + 1e-20f);
    }
    uint lane = uint(x - j);
    float out = 0.0f;
    for (uint i = 0; i < 4; i++) {
        out += w[260 + lane * 4 + i] * state[i];
    }
    out += w[276 + lane] + 1e-20f;
    return out > 0.0f;
}

static float cubicInterp(device const float *field, constant NNEDIParams &p,
                         int x, int r) {
    float a = sampleField(field, p.width, p.fieldHeight, x, r - 1);
    float b = sampleField(field, p.width, p.fieldHeight, x, r);
    float c = sampleField(field, p.width, p.fieldHeight, x, r + 1);
    float d = sampleField(field, p.width, p.fieldHeight, x, r + 2);
    return (-3.0f * a + 19.0f * b + 19.0f * c - 3.0f * d) / 32.0f;
}

// predictorPacked: softmax[nns*fs], elliott[nns*fs],
//                  softmaxBias[nns], elliottBias[nns]   (qual=1 only)
static float predict(device const float *field, constant NNEDIParams &p,
                     device const float *w, int x, int r) {
    const uint fs = p.xdim * p.ydim;
    const int r0 = r - (int(p.ydim) / 2 - 1);
    const int x0 = x - (int(p.xdim) / 2 - 1);

    // Patch mean / std (gather_input in FFmpeg).
    float sum = 0.0f, sumSq = 0.0f;
    for (uint i = 0; i < p.ydim; i++) {
        for (uint j = 0; j < p.xdim; j++) {
            float v = sampleField(field, p.width, p.fieldHeight,
                                  x0 + int(j), r0 + int(i));
            sum += v; sumSq += v * v;
        }
    }
    float mean = sum / float(fs);
    float var = sumSq / float(fs) - mean * mean;
    float stdDev = 0.0f, scale = 0.0f;
    if (var >= 1.1920929e-7f) { // FLT_EPSILON
        stdDev = sqrt(var);
        scale = 1.0f / stdDev;
    }

    device const float *softmaxW = w;
    device const float *elliottW = w + p.nns * fs;
    device const float *softmaxBias = elliottW + p.nns * fs;
    device const float *elliottBias = softmaxBias + p.nns;

    float vsum = 0.0f, wsum = 0.0f;
    for (uint nn = 0; nn < p.nns; nn++) {
        float sm = 0.0f, el = 0.0f;
        uint k = 0;
        for (uint i = 0; i < p.ydim; i++) {
            for (uint j = 0; j < p.xdim; j++, k++) {
                float v = sampleField(field, p.width, p.fieldHeight,
                                      x0 + int(j), r0 + int(i));
                sm += softmaxW[nn * fs + k] * v;
                el += elliottW[nn * fs + k] * v;
            }
        }
        sm = exp(clamp(sm * scale + softmaxBias[nn] + 1e-20f, -80.0f, 80.0f));
        el = elliott(el * scale + elliottBias[nn] + 1e-20f);
        vsum += sm * el;
        wsum += sm;
    }
    // wae5
    if (wsum > 1e-10f) return 5.0f * vsum / wsum * stdDev + mean;
    return mean;
}

kernel void nnediDeinterlace(device const float *field   [[buffer(0)]],
                             device float *output        [[buffer(1)]],
                             device const float *prescreenerW [[buffer(2)]],
                             device const float *predictorW   [[buffer(3)]],
                             constant NNEDIParams &p     [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint x = gid.x;
    uint r = gid.y; // missing line between kept rows r and r+1
    if (x >= p.width || r >= p.fieldHeight) return;

    float v;
    if (p.pscrnEnabled != 0 &&
        prescreenCubic(field, p, prescreenerW, int(x), int(r))) {
        v = cubicInterp(field, p, int(x), int(r));
    } else {
        v = predict(field, p, predictorW, int(x), int(r));
    }
    output[(2 * r + 1) * p.width + x] = v;
}

// ---------------------------------------------------------------------
// Two-pass compaction version (v0.2.0).
//
// Pass 1 (nnediPrescreenCompact): one thread per missing-line pixel.
// Cubic pixels are written immediately; predictor pixels append their
// packed coordinate (x | r << 16) to a list. Appends are reserved per
// threadgroup (256 threads): threads count locally in threadgroup
// memory, thread 0 reserves one contiguous block from the global
// atomic counter, so global atomic contention is 1 per threadgroup.
// Pass 2 (nnediPredictList): one thread per list entry, launched with
// indirect dispatch sized by nnediMakeIndirectArgs from the counter.
// This removes the SIMD divergence of the naive kernel: predictor
// work is paid only for pixels the prescreener actually passes.

kernel void nnediPrescreenCompact(device const float *field [[buffer(0)]],
                                  device float *output      [[buffer(1)]],
                                  device const float *prescreenerW [[buffer(2)]],
                                  device uint *predictList  [[buffer(5)]],
                                  device atomic_uint *counter [[buffer(6)]],
                                  constant NNEDIParams &p   [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint total = p.width * p.fieldHeight;
    bool inRange = gid < total;
    uint x = inRange ? (gid % p.width) : 0;
    uint r = inRange ? (gid / p.width) : 0;

    bool needPredict = false;
    if (inRange) {
        if (p.pscrnEnabled != 0 &&
            prescreenCubic(field, p, prescreenerW, int(x), int(r))) {
            output[(2 * r + 1) * p.width + x] =
                cubicInterp(field, p, int(x), int(r));
        } else {
            needPredict = true;
        }
    }

    threadgroup atomic_uint localCounter;
    threadgroup uint blockBase;
    if (tid == 0) {
        atomic_store_explicit(&localCounter, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint localIndex = 0;
    if (needPredict) {
        localIndex = atomic_fetch_add_explicit(&localCounter, 1u,
                                               memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint count = atomic_load_explicit(&localCounter,
                                          memory_order_relaxed);
        blockBase = atomic_fetch_add_explicit(counter, count,
                                              memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (needPredict) {
        predictList[blockBase + localIndex] = x | (r << 16);
    }
}

// Writes MTLDispatchThreadgroupsIndirectArguments {x, y, z} for a
// 256-thread threadgroup covering the predictor list (at least 1 group;
// nnediPredictList bounds-checks against the counter).
kernel void nnediMakeIndirectArgs(device const uint *counter [[buffer(6)]],
                                  device uint *indirectArgs  [[buffer(7)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    uint count = counter[0];
    uint groups = (count + 255) / 256;
    indirectArgs[0] = max(groups, 1u);
    indirectArgs[1] = 1;
    indirectArgs[2] = 1;
}

kernel void nnediPredictList(device const float *field   [[buffer(0)]],
                             device float *output        [[buffer(1)]],
                             device const float *predictorW [[buffer(3)]],
                             constant NNEDIParams &p     [[buffer(4)]],
                             device const uint *predictList [[buffer(5)]],
                             device const uint *counter  [[buffer(6)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= counter[0]) return;
    uint packed = predictList[gid];
    uint x = packed & 0xffffu;
    uint r = packed >> 16;
    output[(2 * r + 1) * p.width + x] =
        predict(field, p, predictorW, int(x), int(r));
}


// ---------------------------------------------------------------------
// Optimized compaction path (v0.4.0). Same algorithm, cheaper execution:
//  - Pass 1': one thread per 4-pixel group. The prescreener state is
//    shared by the 4 lanes (FFmpeg's grouping), so the 64x4 prescreener
//    dot products run once per group instead of 4x redundantly.
//    Prescreener stays float, so cubic/predictor decisions are
//    bit-identical to v0.3.0. Cubic uses float4 row loads.
//  - Pass 2': predictor with compile-time patch 32x4 / nns 32,
//    patch loaded once per pass (mean/var, then streamed again from
//    cache), normalized patch values q = (v-mean)/std (valid because
//    subtract_mean makes every weight row sum to exactly 0), weights
//    transposed to [k][neuron] half layout streamed as half4, float
//    accumulators for all 32 neurons. Half weights + float accumulation
//    was simulated offline against the real weights: max output error
//    about 0.15 gray levels, mean about 0.01 (half accumulation was
//    rejected: max error up to 1.8). Interior pixels skip clamping.

kernel void nnediPrescreenCompact4(device const float *field [[buffer(0)]],
                                   device float *output      [[buffer(1)]],
                                   device const float *prescreenerW [[buffer(2)]],
                                   device uint *predictList  [[buffer(5)]],
                                   device atomic_uint *counter [[buffer(6)]],
                                   constant NNEDIParams &p   [[buffer(4)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint groupsX = p.width / 4; // caller guarantees width % 4 == 0
    uint total = groupsX * p.fieldHeight;
    bool inRange = gid < total;
    uint j = inRange ? (gid % groupsX) * 4 : 0;
    uint r = inRange ? (gid / groupsX) : 0;

    uint needMask = 0;
    if (inRange) {
        if (p.pscrnEnabled != 0) {
            float state[4];
            bool interior = int(j) >= 6 && j + 10 <= p.width
                && r >= 1 && r + 2 < p.fieldHeight;
            for (uint n = 0; n < 4; n++) {
                float sum = 0.0f;
                if (interior) {
                    device const packed_float4 *wp =
                        (device const packed_float4 *)(prescreenerW + n * 64);
                    uint k4 = 0;
                    for (int dr = -1; dr <= 2; dr++) {
                        device const float *row =
                            field + uint(int(r) + dr) * p.width + j - 6;
                        device const packed_float4 *vp =
                            (device const packed_float4 *)row;
                        #pragma unroll
                        for (uint c = 0; c < 4; c++, k4++) {
                            float4 prod = float4(wp[k4]) * float4(vp[c]);
                            sum += prod.x + prod.y + prod.z + prod.w;
                        }
                    }
                } else {
                    uint k = 0;
                    for (int dr = -1; dr <= 2; dr++) {
                        for (int dx = -6; dx < 10; dx++, k++) {
                            sum += prescreenerW[n * 64 + k] *
                                sampleField(field, p.width, p.fieldHeight,
                                            int(j) + dx, int(r) + dr);
                        }
                    }
                }
                state[n] = elliott(sum + prescreenerW[256 + n] + 1e-20f);
            }
            // Cubic values for all 4 lanes at once (float4 rows).
            uint rA = r >= 1 ? r - 1 : 0;
            uint rC = min(r + 1, p.fieldHeight - 1);
            uint rD = min(r + 2, p.fieldHeight - 1);
            float4 a = float4(((device const packed_float4 *)
                               (field + rA * p.width + j))[0]);
            float4 b = float4(((device const packed_float4 *)
                               (field + r * p.width + j))[0]);
            float4 c = float4(((device const packed_float4 *)
                               (field + rC * p.width + j))[0]);
            float4 d = float4(((device const packed_float4 *)
                               (field + rD * p.width + j))[0]);
            float4 cubic = (-3.0f * a + 19.0f * b + 19.0f * c - 3.0f * d)
                * (1.0f / 32.0f);
            float cubicLane[4] = {cubic.x, cubic.y, cubic.z, cubic.w};
            #pragma unroll
            for (uint lane = 0; lane < 4; lane++) {
                float out = prescreenerW[276 + lane] + 1e-20f;
                #pragma unroll
                for (uint i = 0; i < 4; i++) {
                    out += prescreenerW[260 + lane * 4 + i] * state[i];
                }
                if (out > 0.0f) {
                    output[(2 * r + 1) * p.width + j + lane] =
                        cubicLane[lane];
                } else {
                    needMask |= (1u << lane);
                }
            }
        } else {
            needMask = 0xfu;
        }
    }

    threadgroup atomic_uint localCounter;
    threadgroup uint blockBase;
    if (tid == 0) {
        atomic_store_explicit(&localCounter, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint myCount = popcount(needMask);
    uint localIndex = 0;
    if (myCount > 0) {
        localIndex = atomic_fetch_add_explicit(&localCounter, myCount,
                                               memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint count = atomic_load_explicit(&localCounter,
                                          memory_order_relaxed);
        blockBase = atomic_fetch_add_explicit(counter, count,
                                              memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot = 0;
    #pragma unroll
    for (uint lane = 0; lane < 4; lane++) {
        if ((needMask & (1u << lane)) != 0) {
            predictList[blockBase + localIndex + slot] =
                (j + lane) | (r << 16);
            slot++;
        }
    }
}

// Optimized predictor for the default config only (xdim 32, ydim 4,
// nns 32). predictorHalf: [softmaxT 128x32 half][elliottT 128x32 half]
// transposed so weights stream sequentially per patch element k.
// predictorBias: [softmaxBias 32 float][elliottBias 32 float].
static float predictOpt(device const float *field, constant NNEDIParams &p,
                        device const half *wHalf,
                        device const float *bias, int x, int r) {
    const int x0 = x - 15;
    const int r0 = r - 1;
    bool interior = x0 >= 0 && x0 + 32 <= int(p.width)
        && r0 >= 0 && r0 + 4 <= int(p.fieldHeight);

    float sum = 0.0f, sumSq = 0.0f;
    for (int i = 0; i < 4; i++) {
        if (interior) {
            device const packed_float4 *row =
                (device const packed_float4 *)
                (field + uint(r0 + i) * p.width + uint(x0));
            #pragma unroll
            for (uint c = 0; c < 8; c++) {
                float4 v = float4(row[c]);
                sum += v.x + v.y + v.z + v.w;
                sumSq += dot(v, v);
            }
        } else {
            for (int j = 0; j < 32; j++) {
                float v = sampleField(field, p.width, p.fieldHeight,
                                      x0 + j, r0 + i);
                sum += v; sumSq += v * v;
            }
        }
    }
    float mean = sum * (1.0f / 128.0f);
    float var = sumSq * (1.0f / 128.0f) - mean * mean;
    float stdDev = 0.0f, scale = 0.0f;
    if (var >= 1.1920929e-7f) {
        stdDev = sqrt(var);
        scale = 1.0f / stdDev;
    }

    float sm[32];
    float el[32];
    #pragma unroll
    for (uint nn = 0; nn < 32; nn++) { sm[nn] = 0.0f; el[nn] = 0.0f; }

    device const half *smW = wHalf;
    device const half *elW = wHalf + 128 * 32;
    uint k = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 32; j++, k++) {
            float v = interior
                ? field[uint(r0 + i) * p.width + uint(x0 + j)]
                : sampleField(field, p.width, p.fieldHeight,
                              x0 + j, r0 + i);
            float q = (v - mean) * scale;
            device const half4 *smRow =
                (device const half4 *)(smW + k * 32);
            device const half4 *elRow =
                (device const half4 *)(elW + k * 32);
            #pragma unroll
            for (uint c = 0; c < 8; c++) {
                float4 sw = float4(smRow[c]);
                float4 ew = float4(elRow[c]);
                sm[c * 4 + 0] += q * sw.x;
                sm[c * 4 + 1] += q * sw.y;
                sm[c * 4 + 2] += q * sw.z;
                sm[c * 4 + 3] += q * sw.w;
                el[c * 4 + 0] += q * ew.x;
                el[c * 4 + 1] += q * ew.y;
                el[c * 4 + 2] += q * ew.z;
                el[c * 4 + 3] += q * ew.w;
            }
        }
    }

    float vsum = 0.0f, wsum = 0.0f;
    #pragma unroll
    for (uint nn = 0; nn < 32; nn++) {
        float s = exp(clamp(sm[nn] + bias[nn] + 1e-20f, -80.0f, 80.0f));
        float e = elliott(el[nn] + bias[32 + nn] + 1e-20f);
        vsum += s * e;
        wsum += s;
    }
    if (wsum > 1e-10f) return 5.0f * vsum / wsum * stdDev + mean;
    return mean;
}

kernel void nnediPredictListOpt(device const float *field   [[buffer(0)]],
                                device float *output        [[buffer(1)]],
                                device const half *predictorHalf [[buffer(3)]],
                                constant NNEDIParams &p     [[buffer(4)]],
                                device const uint *predictList [[buffer(5)]],
                                device const uint *counter  [[buffer(6)]],
                                device const float *predictorBias [[buffer(7)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= counter[0]) return;
    uint packed = predictList[gid];
    uint x = packed & 0xffffu;
    uint r = packed >> 16;
    output[(2 * r + 1) * p.width + x] =
        predictOpt(field, p, predictorHalf, predictorBias, int(x), int(r));
}

// float4 version of copyKeptLines (caller guarantees width % 4 == 0).
kernel void copyKeptLines4(device const float *field [[buffer(0)]],
                           device float *output      [[buffer(1)]],
                           constant NNEDIParams &p   [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.width / 4 || gid.y >= p.fieldHeight) return;
    uint srcIndex = gid.y * p.width + gid.x * 4;
    uint dstIndex = (2 * gid.y) * p.width + gid.x * 4;
    device packed_float4 *dst = (device packed_float4 *)(output + dstIndex);
    dst[0] = ((device const packed_float4 *)(field + srcIndex))[0];
}

// Copy kept lines into the output frame (even lines).
kernel void copyKeptLines(device const float *field [[buffer(0)]],
                          device float *output      [[buffer(1)]],
                          constant NNEDIParams &p   [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.width || gid.y >= p.fieldHeight) return;
    output[(2 * gid.y) * p.width + gid.x] = field[gid.y * p.width + gid.x];
}

// ---------------------------------------------------------------------
// Motion estimation prototype (v0.3.0), QTGMC-lite component test.
//
// Hierarchical block matching in the spirit of MVTools:
//   block 16x16, pyramid levels 2 (1/4) -> 1 (1/2) -> 0 (full),
//   coarse search radius 8 at level 2 (= +/-32 px at full res),
//   refinement radius 2 at levels 1 and 0, integer-pixel vectors.
// Cost = SAD + lambda * Manhattan distance from the predictor
// (zero at the coarse level, parent vector x2 when refining),
// a small coherence penalty like MVTools' lambda.
// Candidate blocks are sampled with edge clamping (no candidate is
// rejected for crossing the frame border).
// Frame size is 1920x1088 internally (1080 padded to a multiple of
// 16 at every pyramid level: 1920x1088 -> 960x544 -> 480x272).
//
// motionWarpAverage is the minimal temporal smoothing demo:
// prev/next warped to the current frame position by the estimated
// vectors, averaged with binomial weights [1,2,1]/4, with a
// per-block confidence weight from the final SAD
// (w = clamp(1 - meanAbsDiff/25, 0, 1)) so occluded or mismatched
// blocks contribute less. It also writes the uncompensated
// [1,2,1]/4 average for comparison.

struct MotionParams {
    uint width;     // current level frame width
    uint height;    // current level frame height
    uint blocksX;
    uint blocksY;
    uint radius;    // search radius in this level's pixels
    uint step;      // SAD sampling step (2 at coarse levels, 1 at full)
    uint useParent; // 0/1: predictor from parentVectors
    float lambda;   // coherence penalty per pixel of predictor distance
};

static inline float sampleClamped(device const float *img, uint width,
                                  uint height, int x, int y) {
    int cx = clamp(x, 0, int(width) - 1);
    int cy = clamp(y, 0, int(height) - 1);
    return img[uint(cy) * width + uint(cx)];
}

static inline uint packVector(int dx, int dy) {
    return (uint(dx) & 0xffffu) | ((uint(dy) & 0xffffu) << 16);
}

static inline int unpackComponent(uint packed, uint shift) {
    int v = int((packed >> shift) & 0xffffu);
    if (v >= 32768) v -= 65536;
    return v;
}

// Optimized motion kernels (v0.4.0). Same search geometry as v0.3.0
// (block 16x16, radius 8 at 1/4, radius 2 refinement, SAD + lambda
// penalty, integer vectors), cheaper execution:
//  - Frames are stored as half (values 0...255, exact for integers);
//    SAD accumulation stays float. Upload conversion happens outside
//    the measured GPU time, as frame upload already did in v0.3.0.
//  - Candidates are visited center-out (Manhattan rings) and SAD
//    accumulation terminates early once the partial SAD plus penalty
//    reaches the best cost. Early termination is exact: it cannot
//    change the winning vector (verified in offline simulation,
//    identical vectors, about 55% of the samples evaluated).
//    Full-resolution step stays 1: step 2 subsampling was simulated
//    and dropped exact-match rate from 98% to about 65%, rejected.
//  - Interior candidate windows use packed_half4 row loads with no
//    per-sample clamping; only border windows take the clamped path.

static inline float sampleClampedHalf(device const half *img, uint width,
                                      uint height, int x, int y) {
    int cx = clamp(x, 0, int(width) - 1);
    int cy = clamp(y, 0, int(height) - 1);
    return float(img[uint(cy) * width + uint(cx)]);
}

// 2x2 box downsample. Params width/height describe the SOURCE.
kernel void motionDownsample2x(device const half *src [[buffer(0)]],
                               device half *dst       [[buffer(1)]],
                               constant MotionParams &p [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint dstW = p.width / 2;
    uint dstH = p.height / 2;
    if (gid.x >= dstW || gid.y >= dstH) return;
    uint sx = gid.x * 2;
    uint sy = gid.y * 2;
    float sum = float(src[sy * p.width + sx])
              + float(src[sy * p.width + sx + 1])
              + float(src[(sy + 1) * p.width + sx])
              + float(src[(sy + 1) * p.width + sx + 1]);
    dst[gid.y * dstW + gid.x] = half(sum * 0.25f);
}

// One thread per 16x16 block. Writes packed vector + best SAD
// (SAD without the coherence penalty, summed over sampled pixels).
kernel void motionEstimate(device const half *cur  [[buffer(0)]],
                           device const half *ref  [[buffer(1)]],
                           device const uint *parentVectors [[buffer(2)]],
                           device uint *outVectors  [[buffer(3)]],
                           device float *outSad     [[buffer(4)]],
                           constant MotionParams &p [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint bx = gid.x;
    uint by = gid.y;
    if (bx >= p.blocksX || by >= p.blocksY) return;

    int centerX = 0;
    int centerY = 0;
    if (p.useParent != 0) {
        uint parentBlocksX = p.blocksX / 2;
        uint packed = parentVectors[(by / 2) * parentBlocksX + (bx / 2)];
        centerX = unpackComponent(packed, 0) * 2;
        centerY = unpackComponent(packed, 16) * 2;
    }

    int originX = int(bx) * 16;
    int originY = int(by) * 16;
    int radius = int(p.radius);
    float bestCost = 1e30f;
    float bestSad = 0.0f;
    int bestX = centerX;
    int bestY = centerY;

    // Center-out candidate order: Manhattan rings around the predictor.
    for (int dist = 0; dist <= 2 * radius; dist++) {
        for (int dx = -radius; dx <= radius; dx++) {
            int rem = dist - abs(dx);
            if (rem < 0 || rem > radius) continue;
            for (int sgn = 0; sgn < 2; sgn++) {
                int dy = (sgn == 0) ? rem : -rem;
                if (sgn == 1 && rem == 0) continue;
                int vx = centerX + dx;
                int vy = centerY + dy;
                float penalty = p.lambda * float(dist);
                if (penalty >= bestCost) continue;
                int refX = originX + vx;
                int refY = originY + vy;
                bool interior = refX >= 0 && refY >= 0
                    && refX + 16 <= int(p.width)
                    && refY + 16 <= int(p.height);
                float sad = 0.0f;
                bool pruned = false;
                if (p.step == 1 && interior) {
                    for (uint py = 0; py < 16; py++) {
                        device const packed_half4 *curRow =
                            (device const packed_half4 *)
                            (cur + uint(originY + int(py)) * p.width
                             + uint(originX));
                        device const packed_half4 *refRow =
                            (device const packed_half4 *)
                            (ref + uint(refY + int(py)) * p.width
                             + uint(refX));
                        #pragma unroll
                        for (uint c = 0; c < 4; c++) {
                            float4 diff = fabs(float4(half4(curRow[c]))
                                               - float4(half4(refRow[c])));
                            sad += diff.x + diff.y + diff.z + diff.w;
                        }
                        if (sad + penalty >= bestCost) {
                            pruned = true;
                            break;
                        }
                    }
                } else {
                    for (uint py = 0; py < 16; py += p.step) {
                        for (uint px = 0; px < 16; px += p.step) {
                            float a = float(cur[(uint(originY) + py) * p.width
                                                + uint(originX) + px]);
                            float b = interior
                                ? float(ref[uint(refY + int(py)) * p.width
                                            + uint(refX + int(px))])
                                : sampleClampedHalf(ref, p.width, p.height,
                                                    refX + int(px),
                                                    refY + int(py));
                            sad += fabs(a - b);
                        }
                        if (sad + penalty >= bestCost) {
                            pruned = true;
                            break;
                        }
                    }
                }
                if (!pruned && sad + penalty < bestCost) {
                    bestCost = sad + penalty;
                    bestSad = sad;
                    bestX = vx;
                    bestY = vy;
                }
            }
        }
    }

    uint index = by * p.blocksX + bx;
    outVectors[index] = packVector(bestX, bestY);
    outSad[index] = bestSad;
}

// Per-pixel motion-compensated temporal average + plain average.
// Params width/height are the full frame size, blocksX the block grid.
kernel void motionWarpAverage(device const half *cur  [[buffer(0)]],
                              device const half *prev [[buffer(1)]],
                              device const half *next [[buffer(2)]],
                              device const uint *vecPrev [[buffer(3)]],
                              device const uint *vecNext [[buffer(4)]],
                              device const float *sadPrev [[buffer(5)]],
                              device const float *sadNext [[buffer(6)]],
                              device float *outMC      [[buffer(7)]],
                              device float *outSimple  [[buffer(8)]],
                              constant MotionParams &p [[buffer(9)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint x = gid.x;
    uint y = gid.y;
    if (x >= p.width || y >= p.height) return;
    uint blockIndex = (y / 16) * p.blocksX + (x / 16);

    uint packedPrev = vecPrev[blockIndex];
    uint packedNext = vecNext[blockIndex];
    int dxPrev = unpackComponent(packedPrev, 0);
    int dyPrev = unpackComponent(packedPrev, 16);
    int dxNext = unpackComponent(packedNext, 0);
    int dyNext = unpackComponent(packedNext, 16);

    uint index = y * p.width + x;
    float c = float(cur[index]);
    float warpedPrev = sampleClampedHalf(prev, p.width, p.height,
                                         int(x) + dxPrev, int(y) + dyPrev);
    float warpedNext = sampleClampedHalf(next, p.width, p.height,
                                         int(x) + dxNext, int(y) + dyNext);

    // Confidence from final-level SAD (256 sampled pixels at step 1).
    float madPrev = sadPrev[blockIndex] / 256.0f;
    float madNext = sadNext[blockIndex] / 256.0f;
    float wPrev = clamp(1.0f - madPrev / 25.0f, 0.0f, 1.0f);
    float wNext = clamp(1.0f - madNext / 25.0f, 0.0f, 1.0f);

    outMC[index] = (wPrev * warpedPrev + 2.0f * c + wNext * warpedNext)
                 / (wPrev + 2.0f + wNext);
    float plainPrev = float(prev[index]);
    float plainNext = float(next[index]);
    outSimple[index] = (plainPrev + 2.0f * c + plainNext) * 0.25f;
}
