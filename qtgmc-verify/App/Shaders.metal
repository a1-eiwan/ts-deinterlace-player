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

// Copy kept lines into the output frame (even lines).
kernel void copyKeptLines(device const float *field [[buffer(0)]],
                          device float *output      [[buffer(1)]],
                          constant NNEDIParams &p   [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.width || gid.y >= p.fieldHeight) return;
    output[(2 * gid.y) * p.width + gid.x] = field[gid.y * p.width + gid.x];
}
