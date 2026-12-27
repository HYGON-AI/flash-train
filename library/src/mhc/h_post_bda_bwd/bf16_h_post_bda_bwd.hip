// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/mmac_device.hpp"
#include "flash_train/mhc/h_post_bda_bwd/bf16_h_post_bda_bwd.hpp"

template<typename T>
__device__ __forceinline__ float to_float(T v);
template<>
__device__ __forceinline__ float to_float(float v) {
    return v;
}

template<>
__device__ __forceinline__ float to_float(hip_bfloat16 v) {
    return float(v);
}

template<typename T>
__device__ __forceinline__ T from_float(float v);
template<>
__device__ __forceinline__ float from_float(float v) {
    return v;
}

template<>
__device__ __forceinline__ hip_bfloat16 from_float<hip_bfloat16>(float v) {
    return hip_bfloat16(v);
}

// Adapted from fused_mHC/csrc/h_post_bda.hip.

template<typename T, typename H>
__device__ __forceinline__ static void hpb_bwd_gxorig_generic_body(int sb, int ct, int tid, int nt, float* smem,
                                                                   const T* __restrict__ go,
                                                                   const H* __restrict__ h_res,
                                                                   const H* __restrict__ h_post, T* __restrict__ g_orig,
                                                                   T* __restrict__ g_x, int N, int C) {
    int c      = ct * nt + tid;
    bool valid = (c < C);

    float* hr = smem;          // N*N
    float* hp = smem + N * N;  // N
    for (int i = tid; i < N * N; i += nt) hr[i] = to_float(h_res[(size_t)sb * N * N + i]);
    for (int i = tid; i < N; i += nt) hp[i] = to_float(h_post[(size_t)sb * N + i]);
    __syncthreads();

    constexpr int MAX_N = 32;
    float go_n[MAX_N];
    for (int n = 0; n < N && n < MAX_N; n++) go_n[n] = valid ? to_float(go[(int64_t)sb * N * C + n * C + c]) : 0.0f;

    float gx = 0.0f;
    for (int n = 0; n < N && n < MAX_N; n++) gx += hp[n] * go_n[n];
    if (valid) g_x[(size_t)sb * C + c] = from_float<T>(gx);

    for (int i = 0; i < N; i++) {
        float gi = 0.0f;
        for (int j = 0; j < N && j < MAX_N; j++) gi += hr[i * N + j] * go_n[j];
        if (valid) g_orig[(int64_t)sb * N * C + i * C + c] = from_float<T>(gi);
    }
}

template<typename T, typename H>
__device__ __forceinline__ static void hpb_bwd_ghphr_fallback_body(int sb, int tid, int tile, float* buf,
                                                                   const T* __restrict__ go, const T* __restrict__ orig,
                                                                   const T* __restrict__ x,
                                                                   const float* __restrict__ bias, H* __restrict__ g_hr,
                                                                   H* __restrict__ g_hp, int N, int C, int has_bias) {
    // Shared memory layout:
    //   ghp_buf[tid*N + n]    — partial g_hp per thread
    //   ghr_buf[tid*N*N + ij] — partial g_hr per thread
    float* ghp_buf = buf;             // tile * N
    float* ghr_buf = buf + tile * N;  // tile * N * N

    for (int i = tid; i < tile * (N + N * N); i += tile) buf[i] = 0.0f;
    __syncthreads();

    for (int c_start = 0; c_start < C; c_start += tile) {
        int c = c_start + tid;
        if (c >= C) continue;

        float xb = to_float(x[(size_t)sb * C + c]) + (has_bias ? to_float(bias[c]) : 0.0f);

        for (int n = 0; n < N; n++) {
            float gon             = to_float(go[(size_t)sb * N * C + n * C + c]);
            ghp_buf[tid * N + n] += gon * xb;

            for (int i = 0; i < N; i++) {
                float orig_i                      = to_float(orig[(size_t)sb * N * C + i * C + c]);
                ghr_buf[tid * N * N + i * N + n] += orig_i * gon;
            }
        }
    }
    __syncthreads();

    // Reduce g_hp
    for (int n = 0; n < N; n++) {
        for (int stride = tile / 2; stride > 0; stride /= 2) {
            if (tid < stride) ghp_buf[tid * N + n] += ghp_buf[(tid + stride) * N + n];
            __syncthreads();
        }
        if (tid == 0) g_hp[(size_t)sb * N + n] = from_float<H>(ghp_buf[n]);
    }

    // Reduce g_hr
    for (int ij = 0; ij < N * N; ij++) {
        for (int stride = tile / 2; stride > 0; stride /= 2) {
            if (tid < stride) ghr_buf[tid * N * N + ij] += ghr_buf[(tid + stride) * N * N + ij];
            __syncthreads();
        }
        if (tid == 0) g_hr[(size_t)sb * N * N + ij] = from_float<H>(ghr_buf[ij]);
    }
}

template<typename T, typename H>
static __global__ void __launch_bounds__(256)
    h_post_bda_bwd_fused_generic_kernel(const T* __restrict__ go, const T* __restrict__ orig, const T* __restrict__ x,
                                        const float* __restrict__ bias, const H* __restrict__ h_res,
                                        const H* __restrict__ h_post, T* __restrict__ g_orig, T* __restrict__ g_x,
                                        H* __restrict__ g_hr, H* __restrict__ g_hp, int SB, int N, int C, int has_bias,
                                        int CTILES, int TILE_B) {
    int bx  = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    int nA = SB * CTILES;
    if (bx < nA) {
        int sb = bx / CTILES;
        int ct = bx % CTILES;
        hpb_bwd_gxorig_generic_body<T, H>(sb, ct, tid, blockDim.x, smem, go, h_res, h_post, g_orig, g_x, N, C);
    } else {
        int sb = bx - nA;
        if (tid < TILE_B)
            hpb_bwd_ghphr_fallback_body<T, H>(sb, tid, TILE_B, smem, go, orig, x, bias, g_hr, g_hp, N, C, has_bias);
    }
}

constexpr int HPB_BIAS_ROW_TILE = ftrain::mhc::HPostBdaBwdProblem::kBiasTileRows;

// Each CTA writes a tile of FP32 partials. FP32 dX already contains
// the unrounded per-row sum. Low-precision dX requires recomputing that sum.
template<typename T, typename H, int FIXED_STREAMS, bool FROM_GX, int ROW_TILE = HPB_BIAS_ROW_TILE, bool FINAL = false>
static __global__ void __launch_bounds__(256)
    h_post_bda_bias_tile_kernel(const T* __restrict__ go, const H* __restrict__ hp,
                                std::conditional_t<FINAL, T, float>* __restrict__ partial, int rows, int streams,
                                int channels) {
    constexpr int V = FROM_GX && !FINAL && ROW_TILE == ftrain::mhc::HPostBdaBwdProblem::kLowpStoredBiasTileRows ? 8 : 4;
    constexpr int COLS = 8 * V;
    using Packed       = std::conditional_t<sizeof(T) * V == 16, uint4, uint2>;
    const int tid      = threadIdx.x;
    const int col      = blockIdx.x * COLS + (tid & 7) * V;
    const int first    = blockIdx.y * ROW_TILE;
    const int limit    = gridDim.y == 1 ? rows : first + min(ROW_TILE, rows - first);
    float sums[4][V]   = {};
    for (int row = first + (tid >> 3); row < limit; row += 128) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row + j * 32;
            if (r >= limit || col >= channels) continue;
            const int count    = FROM_GX ? 1 : (FIXED_STREAMS ? FIXED_STREAMS : streams);
            const size_t start = static_cast<size_t>(r) * count;
            float values[V]    = {};
#pragma unroll 4
            for (int n = 0; n < count; ++n) {
                const auto* input       = go + (start + n) * channels + col;
                const float coefficient = FROM_GX ? 1.f : to_float(hp[start + n]);
                if (FIXED_STREAMS ||
                    (col + V <= channels && (reinterpret_cast<uintptr_t>(input) & (sizeof(Packed) - 1)) == 0)) {
                    const Packed raw         = *reinterpret_cast<const Packed*>(input);
                    const auto* input_values = reinterpret_cast<const T*>(&raw);
#pragma unroll
                    for (int v = 0; v < V; ++v) values[v] += to_float(input_values[v]) * coefficient;
                } else {
#pragma unroll
                    for (int v = 0; v < V; ++v)
                        if (col + v < channels) values[v] += to_float(input[v]) * coefficient;
                }
            }
#pragma unroll
            for (int v = 0; v < V; ++v) sums[j][v] += values[v];
        }
    }
    float accum[V];
#pragma unroll
    for (int v = 0; v < V; ++v) accum[v] = (sums[0][v] + sums[1][v]) + (sums[2][v] + sums[3][v]);
#pragma unroll
    for (int off = 32; off >= 8; off >>= 1) {
#pragma unroll
        for (int v = 0; v < V; ++v) accum[v] += __shfl_down(accum[v], off, 64);
    }
    __shared__ float waves[4][COLS];
    if ((tid & 63) < 8) {
#pragma unroll
        for (int v = 0; v < V; ++v) waves[tid >> 6][(tid & 7) * V + v] = accum[v];
    }
    __syncthreads();
    if (tid < 8) {
#pragma unroll
        for (int v = 0; v < V; ++v) {
            if (col + v < channels) {
                const int i       = tid * V + v;
                const float total = ((waves[0][i] + waves[1][i]) + waves[2][i]) + waves[3][i];
                if constexpr (FINAL)
                    partial[col + v] = from_float<T>(total);
                else
                    partial[static_cast<size_t>(blockIdx.y) * channels + col + v] = total;
            }
        }
    }
}

template<typename T>
static __global__ void __launch_bounds__(256)
    h_post_bda_bias_merge_kernel(const float* __restrict__ partial, T* __restrict__ grad_bias, int tiles,
                                 int channels) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= channels) return;
    float sum = 0.f;
    int tile  = 0;
#if defined(__gfx936__)
    constexpr bool kAiccCompiler = std::string_view(__clang_version__).find("/dcu-aicc/") != std::string_view::npos;
    if constexpr (kAiccCompiler && std::is_same_v<T, float>) {
        // Load four rows together and preserve the sequential summation order.
        for (; tile + 3 < tiles; tile += 4) {
            const float* row = partial + static_cast<size_t>(tile) * channels + col;
            float values[4];
#    pragma unroll
            for (int lane = 0; lane < 4; ++lane) { values[lane] = row[static_cast<size_t>(lane) * channels]; }
            asm volatile("" ::"v"(values[0]), "v"(values[1]), "v"(values[2]), "v"(values[3]));
#    pragma unroll
            for (int lane = 0; lane < 4; ++lane) sum += values[lane];
        }
    }
#endif
    for (; tile < tiles; ++tile) sum += partial[static_cast<size_t>(tile) * channels + col];
    grad_bias[col] = from_float<T>(sum);
}

template<typename T, typename H, int COLUMNS>
static __global__ void __launch_bounds__(256)
    h_post_bda_bias_grad_kernel(const T* __restrict__ go, const H* __restrict__ hp, float* __restrict__ g_bias, int SB,
                                int N, int C) {
    if constexpr (COLUMNS == 16) {
        // Adjacent lanes read adjacent columns.  Four independent sums
        // expose load parallelism through the long batch reduction.
        const int col = blockIdx.x * 16 + (threadIdx.x & 15);
        const int row = threadIdx.x >> 4;
        float sums[4] = {0.f, 0.f, 0.f, 0.f};
        for (int r = row; r < SB; r += 64) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (col < C && r + j * 16 < SB) {
                    const size_t base = (size_t)(r + j * 16) * N;
                    for (int n = 0; n < N; ++n) sums[j] += to_float(go[(base + n) * C + col]) * to_float(hp[base + n]);
                }
            }
        }
        __shared__ float partial[256];
        partial[threadIdx.x] = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        __syncthreads();
        if (threadIdx.x < 16 && col < C) {
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < 16; j++) v += partial[threadIdx.x + j * 16];
            g_bias[col] = v;
        }
        return;
    }

    // One block reduces the SB dimension for one bias column in fp32.
    const int c = blockIdx.x;
    if (c >= C) return;
    float sum = 0.0f;
    // Reduce the unrounded go * h_post products, not the low-precision g_x output.
    for (int sb = threadIdx.x; sb < SB; sb += blockDim.x)
        for (int n = 0; n < N; ++n) {
            const size_t row  = (size_t)sb * N + n;
            sum              += to_float(go[row * C + c]) * to_float(hp[row]);
        }
    __shared__ float red[256];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) g_bias[c] = red[0];
}

template<typename T, int VEC>
__device__ __forceinline__ void mhc_load16(float* out, const T* src) {
    static_assert(sizeof(T) * VEC == 16, "16-byte vector width required");
    if constexpr (sizeof(T) == 4) {
        float4 v = *(const float4*)src;
        out[0]   = v.x;
        out[1]   = v.y;
        out[2]   = v.z;
        out[3]   = v.w;
    } else {
        float4 v   = *(const float4*)src;
        const T* p = (const T*)&v;
#pragma unroll
        for (int i = 0; i < 8; i++) out[i] = to_float(p[i]);
    }
}

template<typename T, int VEC>
__device__ __forceinline__ void mhc_store16(T* dst, const float* src) {
    static_assert(sizeof(T) * VEC == 16, "16-byte vector width required");
    if constexpr (sizeof(T) == 4) {
        *(float4*)dst = make_float4(src[0], src[1], src[2], src[3]);
    } else {
        float4 r;
        T* p = (T*)&r;
#pragma unroll
        for (int i = 0; i < 8; i++) p[i] = from_float<T>(src[i]);
        *(float4*)dst = r;
    }
}

template<typename T, typename H, int N, int VEC>
__device__ __forceinline__ void hpb_bwd_gxorig_v2_body(int sb, int tid, int nt, float* smem, const T* __restrict__ go,
                                                       const H* __restrict__ h_res, const H* __restrict__ h_post,
                                                       T* __restrict__ g_orig, T* __restrict__ g_x, int C) {
    float* hr    = smem;          // N*N
    float* hp    = smem + N * N;  // N
    const int NN = N * N;
    for (int i = tid; i < NN; i += nt) hr[i] = to_float(h_res[(size_t)sb * NN + i]);
    for (int i = tid; i < N; i += nt) hp[i] = to_float(h_post[(size_t)sb * N + i]);
    __syncthreads();

    const int stride = nt * VEC;
    const T* go_base = go + (size_t)sb * N * C;
    T* g_orig_base   = g_orig + (size_t)sb * N * C;
    T* g_x_row       = g_x + (size_t)sb * C;
    // Vectorize the last partial CTA iteration; only a partial vector
    // needs scalar handling (launchers guarantee C % VEC == 0).
    const int tail0 = (C / VEC) * VEC;

    for (int c0 = tid * VEC; c0 < tail0; c0 += stride) {
        float go_n[N][VEC];
#pragma unroll
        for (int n = 0; n < N; n++) mhc_load16<T, VEC>(go_n[n], go_base + (size_t)n * C + c0);

        float gx[VEC];
#pragma unroll
        for (int v = 0; v < VEC; v++) gx[v] = 0.0f;
#pragma unroll
        for (int n = 0; n < N; n++) {
            const float h = hp[n];
#pragma unroll
            for (int v = 0; v < VEC; v++) gx[v] += h * go_n[n][v];
        }
        mhc_store16<T, VEC>(g_x_row + c0, gx);

#pragma unroll
        for (int i = 0; i < N; i++) {
            float gi[VEC];
#pragma unroll
            for (int v = 0; v < VEC; v++) gi[v] = 0.0f;
#pragma unroll
            for (int j = 0; j < N; j++) {
                const float h = hr[i * N + j];
#pragma unroll
                for (int v = 0; v < VEC; v++) gi[v] += h * go_n[j][v];
            }
            mhc_store16<T, VEC>(g_orig_base + (size_t)i * C + c0, gi);
        }
    }
    // Scalar tail.
    for (int c = tail0 + tid; c < C; c += nt) {
        float gon[N];
#pragma unroll
        for (int n = 0; n < N; n++) gon[n] = to_float(go_base[(size_t)n * C + c]);
        float gx = 0.0f;
#pragma unroll
        for (int n = 0; n < N; n++) gx += hp[n] * gon[n];
        g_x_row[c] = from_float<T>(gx);
#pragma unroll
        for (int i = 0; i < N; i++) {
            float gi = 0.0f;
#pragma unroll
            for (int j = 0; j < N; j++) gi += hr[i * N + j] * gon[j];
            g_orig_base[(size_t)i * C + c] = from_float<T>(gi);
        }
    }
}

template<typename T, typename H, int N>
__device__ __forceinline__ void hpb_bwd_gxorig_tile_body(int sb, int ct, int tid, int nt, float* smem,
                                                         const T* __restrict__ go, const H* __restrict__ h_res,
                                                         const H* __restrict__ h_post, T* __restrict__ g_orig,
                                                         T* __restrict__ g_x, int C) {
    int c      = ct * nt + tid;
    bool valid = (c < C);

    float* hr    = smem;          // N*N
    float* hp    = smem + N * N;  // N
    const int NN = N * N;
    for (int i = tid; i < NN; i += nt) hr[i] = to_float(h_res[(size_t)sb * NN + i]);
    for (int i = tid; i < N; i += nt) hp[i] = to_float(h_post[(size_t)sb * N + i]);
    __syncthreads();

    float go_n[N];
#pragma unroll
    for (int n = 0; n < N; n++) go_n[n] = valid ? to_float(go[(int64_t)sb * N * C + n * C + c]) : 0.0f;

    // g_x
    float gx = 0.0f;
#pragma unroll
    for (int n = 0; n < N; n++) gx += hp[n] * go_n[n];
    if (valid) g_x[(size_t)sb * C + c] = from_float<T>(gx);

// g_orig
#pragma unroll
    for (int i = 0; i < N; i++) {
        float gi = 0.0f;
#pragma unroll
        for (int j = 0; j < N; j++) gi += hr[i * N + j] * go_n[j];
        if (valid) g_orig[(int64_t)sb * N * C + i * C + c] = from_float<T>(gi);
    }
}

template<typename T, typename H, int N, int JCHUNK>
__device__ __forceinline__ void hpb_bwd_ghphr_v6_body(int sb, int jc, int lane, const T* __restrict__ go,
                                                      const T* __restrict__ orig, const T* __restrict__ x,
                                                      const float* __restrict__ bias, H* __restrict__ g_hr,
                                                      H* __restrict__ g_hp, int C, int has_bias) {
    constexpr int CH = 64;
    int j0           = jc * JCHUNK;
    int ncc          = (C + CH - 1) / CH;

    const T* go_sb   = go + (int64_t)sb * N * C;
    const T* orig_sb = orig + (int64_t)sb * N * C;
    const T* x_sb    = x + (int64_t)sb * C;

    float ghr[N * JCHUNK];
    float ghp[JCHUNK];
#pragma unroll
    for (int m = 0; m < N * JCHUNK; m++) ghr[m] = 0.0f;
#pragma unroll
    for (int k = 0; k < JCHUNK; k++) ghp[k] = 0.0f;

    for (int cc = 0; cc < ncc; cc++) {
        int c      = cc * CH + lane;
        bool valid = (c < C);
        float xb   = valid ? to_float(x_sb[c]) + (has_bias ? to_float(bias[c]) : 0.0f) : 0.0f;

        float goj[JCHUNK];
#pragma unroll
        for (int k = 0; k < JCHUNK; k++) goj[k] = valid ? to_float(go_sb[(j0 + k) * C + c]) : 0.0f;

#pragma unroll
        for (int k = 0; k < JCHUNK; k++) ghp[k] += goj[k] * xb;

#pragma unroll
        for (int i = 0; i < N; i++) {
            float oi = valid ? to_float(orig_sb[i * C + c]) : 0.0f;
#pragma unroll
            for (int k = 0; k < JCHUNK; k++) ghr[i * JCHUNK + k] += oi * goj[k];
        }
    }

#pragma unroll
    for (int k = 0; k < JCHUNK; k++) {
        float v = ghp[k];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
        if (lane == 0) g_hp[(int64_t)sb * N + (j0 + k)] = from_float<H>(v);
    }
#pragma unroll
    for (int m = 0; m < N * JCHUNK; m++) {
        float v = ghr[m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
        if (lane == 0) {
            int i                                        = m / JCHUNK;
            int k                                        = m % JCHUNK;
            g_hr[(int64_t)sb * N * N + i * N + (j0 + k)] = from_float<H>(v);
        }
    }
}

template<typename T, typename H, int N, int VEC, int JCHUNK>
__global__ void __launch_bounds__(256)
    h_post_bda_bwd_fused_v2_kernel(const T* __restrict__ go, const T* __restrict__ orig, const T* __restrict__ x,
                                   const float* __restrict__ bias, const H* __restrict__ h_res,
                                   const H* __restrict__ h_post, T* __restrict__ g_orig, T* __restrict__ g_x,
                                   H* __restrict__ g_hr, H* __restrict__ g_hp, int SB, int C, int has_bias, int JCHUNKS,
                                   int wave_count) {
    int bx  = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    if (bx < SB) {
        hpb_bwd_gxorig_v2_body<T, H, N, VEC>(bx, tid, blockDim.x, smem, go, h_res, h_post, g_orig, g_x, C);
    } else {
        const int waves = wave_count;
        int off         = (bx - SB) * waves + (tid >> 6);
        int sb          = off / JCHUNKS;
        int jc          = off % JCHUNKS;
        if ((tid >> 6) < waves && sb < SB)
            hpb_bwd_ghphr_v6_body<T, H, N, JCHUNK>(sb, jc, tid & 63, go, orig, x, bias, g_hr, g_hp, C, has_bias);
    }
}

template<typename T, typename H, int N, int JCHUNK>
__global__ void __launch_bounds__(256)
    h_post_bda_bwd_fused_tile_kernel(const T* __restrict__ go, const T* __restrict__ orig, const T* __restrict__ x,
                                     const float* __restrict__ bias, const H* __restrict__ h_res,
                                     const H* __restrict__ h_post, T* __restrict__ g_orig, T* __restrict__ g_x,
                                     H* __restrict__ g_hr, H* __restrict__ g_hp, int SB, int C, int has_bias,
                                     int JCHUNKS, int CTILES, int wave_count) {
    int bx  = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    int nA = SB * CTILES;
    if (bx < nA) {
        int sb = bx / CTILES;
        int ct = bx % CTILES;
        hpb_bwd_gxorig_tile_body<T, H, N>(sb, ct, tid, blockDim.x, smem, go, h_res, h_post, g_orig, g_x, C);
    } else {
        const int waves = wave_count;
        int off         = (bx - nA) * waves + (tid >> 6);
        int sb          = off / JCHUNKS;
        int jc          = off % JCHUNKS;
        if ((tid >> 6) < waves && sb < SB)
            hpb_bwd_ghphr_v6_body<T, H, N, JCHUNK>(sb, jc, tid & 63, go, orig, x, bias, g_hr, g_hp, C, has_bias);
    }
}

// Adapted from fused_mHC/csrc/h_post_bda_bwd.cu.

// Included after common post-BDA device helpers.
template<typename T, int V>
__device__ __forceinline__ void hpb_load_vector(float* values, const T* source) {
    mhc_load16<T, V>(values, source);
}

template<typename T, typename H, int N, int JCHUNK, int V>
__device__ __forceinline__ void hpb_bwd_ghphr_vector_body(int sb, int jc, int lane, const T* __restrict__ go,
                                                          const T* __restrict__ orig, const T* __restrict__ x,
                                                          const float* __restrict__ bias, H* __restrict__ g_hr,
                                                          H* __restrict__ g_hp, int C, int has_bias) {
    const int j0          = jc * JCHUNK;
    const T* go_row       = go + (int64_t)sb * N * C;
    const T* orig_row     = orig + (int64_t)sb * N * C;
    const T* x_row        = x + (int64_t)sb * C;
    float ghr[N * JCHUNK] = {}, ghp[JCHUNK] = {};
    for (int c0 = lane * V; c0 < C; c0 += 64 * V) {
        float xv[V], gv[JCHUNK][V];
        hpb_load_vector<T, V>(xv, x_row + c0);
        if (has_bias) {
#pragma unroll
            for (int e = 0; e < V; ++e) xv[e] += bias[c0 + e];
        }
#pragma unroll
        for (int j = 0; j < JCHUNK; ++j) hpb_load_vector<T, V>(gv[j], go_row + (j0 + j) * C + c0);
#pragma unroll
        for (int j = 0; j < JCHUNK; ++j) {
#pragma unroll
            for (int e = 0; e < V; ++e) ghp[j] += gv[j][e] * xv[e];
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            float ov[V];
            hpb_load_vector<T, V>(ov, orig_row + i * C + c0);
#pragma unroll
            for (int j = 0; j < JCHUNK; ++j) {
#pragma unroll
                for (int e = 0; e < V; ++e) ghr[i * JCHUNK + j] += ov[e] * gv[j][e];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < JCHUNK; ++j) {
        float value = ghp[j];
#pragma unroll
        for (int d = 32; d; d >>= 1) value += __shfl_down(value, d, 64);
        if (lane == 0) g_hp[(int64_t)sb * N + j0 + j] = from_float<H>(value);
    }
#pragma unroll
    for (int i = 0; i < N * JCHUNK; ++i) {
        float value = ghr[i];
#pragma unroll
        for (int d = 32; d; d >>= 1) value += __shfl_down(value, d, 64);
        if (lane == 0) g_hr[(int64_t)sb * N * N + (i / JCHUNK) * N + j0 + i % JCHUNK] = from_float<H>(value);
    }
}

template<typename T, typename H, int N, int VEC, int JCHUNK>
__global__ void __launch_bounds__(256)
    h_post_bda_bwd_fused_vec_kernel(const T* __restrict__ go, const T* __restrict__ orig, const T* __restrict__ x,
                                    const float* __restrict__ bias, const H* __restrict__ h_res,
                                    const H* __restrict__ h_post, T* __restrict__ g_orig, T* __restrict__ g_x,
                                    H* __restrict__ g_hr, H* __restrict__ g_hp, int SB, int C, int has_bias,
                                    int JCHUNKS, int wave_count) {
    int bx  = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    if (bx < SB) {
        hpb_bwd_gxorig_v2_body<T, H, N, VEC>(bx, tid, blockDim.x, smem, go, h_res, h_post, g_orig, g_x, C);
    } else {
        const int waves = wave_count;
        int off         = (bx - SB) * waves + (tid >> 6);
        int sb          = off / JCHUNKS;
        int jc          = off % JCHUNKS;
        if ((tid >> 6) < waves && sb < SB)
#if FTRAIN_MHC_SUPPORTED_DEVICE
            hpb_bwd_ghphr_vector_body<T, H, N, JCHUNK, VEC>(
                sb, jc, tid & 63, go, orig, x, bias, g_hr, g_hp, C, has_bias);
#else
            hpb_bwd_ghphr_v6_body<T, H, N, JCHUNK>(sb, jc, tid & 63, go, orig, x, bias, g_hr, g_hp, C, has_bias);
#endif
    }
}

template<typename T, typename H, bool GROUPED = false>
static __global__ void __launch_bounds__(256)
    h_post_bda_bwd_row_reuse_kernel(const T* __restrict__ go, const T* __restrict__ orig, const T* __restrict__ x,
                                    const float* __restrict__ bias, const H* __restrict__ h_res,
                                    const H* __restrict__ h_post, T* __restrict__ g_orig, T* __restrict__ g_x,
                                    H* __restrict__ g_hr, H* __restrict__ g_hp, int SB, int C, int has_bias) {
    constexpr int N = 4, VEC = 16 / sizeof(T), NT = 256, RED = 20;
    const int sb  = blockIdx.x;
    const int tid = threadIdx.x;
    if (sb >= SB) return;  // Uniform across the CTA; never skip inactive columns.
    extern __shared__ float smem[];
    float* hr      = smem;
    float* hp      = smem + N * N;
    float* partial = smem + RED;
    if (tid < N * N) hr[tid] = to_float(h_res[(size_t)sb * N * N + tid]);
    if (tid < N) hp[tid] = to_float(h_post[(size_t)sb * N + tid]);
    __syncthreads();

    const T* go_sb   = go + (size_t)sb * N * C;
    const T* orig_sb = orig + (size_t)sb * N * C;
    const T* x_sb    = x + (size_t)sb * C;
    float ghp[N]     = {};
    float ghr[N * N] = {};
    for (int c = tid * VEC; c < C; c += NT * VEC) {
        uint4 x_raw, orig0_raw;
        if constexpr (GROUPED) {
            x_raw     = *reinterpret_cast<const uint4*>(x_sb + c);
            orig0_raw = *reinterpret_cast<const uint4*>(orig_sb + c);
        }
        float goj[N][VEC];
        if constexpr (GROUPED) {
            uint4 go_raw[N];
#pragma unroll
            for (int j = 0; j < N; ++j) go_raw[j] = *reinterpret_cast<const uint4*>(go_sb + (size_t)j * C + c);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const auto* values = reinterpret_cast<const T*>(&go_raw[j]);
#pragma unroll
                for (int v = 0; v < VEC; ++v) goj[j][v] = to_float(values[v]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < N; ++j) mhc_load16<T, VEC>(goj[j], go_sb + (size_t)j * C + c);
        }

        // Finish elementwise outputs before expanding the staged input values.
        {
            float gx[VEC] = {};
#pragma unroll
            for (int j = 0; j < N; j++) {
                const float h = hp[j];
#pragma unroll
                for (int v = 0; v < VEC; v++) gx[v] += h * goj[j][v];
            }
            mhc_store16<T, VEC>(g_x + (size_t)sb * C + c, gx);
        }
#pragma unroll
        for (int i = 0; i < N; i++) {
            float gi[VEC] = {};
#pragma unroll
            for (int j = 0; j < N; j++) {
                const float h = hr[i * N + j];
#pragma unroll
                for (int v = 0; v < VEC; v++) gi[v] += h * goj[j][v];
            }
            mhc_store16<T, VEC>(g_orig + ((size_t)sb * N + i) * C + c, gi);
        }
        {
            float xb[VEC];
            if constexpr (GROUPED) {
                const auto* values = reinterpret_cast<const T*>(&x_raw);
#pragma unroll
                for (int v = 0; v < VEC; ++v) xb[v] = to_float(values[v]);
            } else {
                mhc_load16<T, VEC>(xb, x_sb + c);
            }
            if (has_bias) {
#pragma unroll
                for (int v = 0; v < VEC; ++v) xb[v] += bias[c + v];
            }
#pragma unroll
            for (int j = 0; j < N; j++) {
#pragma unroll
                for (int v = 0; v < VEC; v++) ghp[j] += goj[j][v] * xb[v];
            }
        }
#pragma unroll
        for (int i = 0; i < N; i++) {
            float oi[VEC];
            if (GROUPED && i == 0) {
                const auto* values = reinterpret_cast<const T*>(&orig0_raw);
#pragma unroll
                for (int v = 0; v < VEC; ++v) oi[v] = to_float(values[v]);
            } else {
                mhc_load16<T, VEC>(oi, orig_sb + (size_t)i * C + c);
            }
#pragma unroll
            for (int j = 0; j < N; j++) {
#pragma unroll
                for (int v = 0; v < VEC; v++) ghr[i * N + j] += oi[v] * goj[j][v];
            }
        }
    }

    // All 256 threads participate, including columns outside C. Their zero
    // accumulators are necessary for partial waves and the cross-wave barrier.
    if constexpr (GROUPED) {
        float values[RED];
#pragma unroll
        for (int m = 0; m < RED; ++m) values[m] = m < N ? ghp[m] : ghr[m - N];
#pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            float peers[RED];
#pragma unroll
            for (int m = 0; m < RED; ++m) peers[m] = __shfl_down(values[m], offset, 64);
#pragma unroll
            for (int m = 0; m < RED; ++m) values[m] += peers[m];
        }
        if ((tid & 63) == 0) {
#pragma unroll
            for (int m = 0; m < RED; ++m) partial[(tid >> 6) * RED + m] = values[m];
        }
    } else {
#pragma unroll
        for (int m = 0; m < RED; m++) {
            float v = m < N ? ghp[m] : ghr[m - N];
#if FTRAIN_MHC_SUPPORTED_DEVICE
            if constexpr (std::is_same_v<T, hip_bfloat16> && std::is_same_v<H, hip_bfloat16>) {
                // The wave leader uses the same descending tree. Offsets below
                // 16 for its subtree stay within the first DPP row.
                v += __shfl_down(v, 32, 64);
                v += __shfl_down(v, 16, 64);
                v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x108, 0xf, 0xf, true));
                v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x104, 0xf, 0xf, true));
                v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x102, 0xf, 0xf, true));
                v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x101, 0xf, 0xf, true));
            } else
#endif
            {
#pragma unroll
                for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
            }
            if ((tid & 63) == 0) partial[(tid >> 6) * RED + m] = v;
        }
    }
    __syncthreads();
    if (tid < RED) {
        float v = partial[tid];
#pragma unroll
        for (int wave = 1; wave < 4; wave++) v += partial[wave * RED + tid];
        if (tid < N)
            g_hp[(size_t)sb * N + tid] = from_float<H>(v);
        else
            g_hr[(size_t)sb * N * N + tid - N] = from_float<H>(v);
    }
}

namespace ftrain {
namespace mhc {
namespace {

static bool checkLaunch(const char* what) {
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "%s launch failed: %s", what, hipGetErrorString(status));
    }
    return true;
}

template<class Implementation, typename T, typename H, int STREAMS, int JCHUNK>
static void launch_hpb_bwd_fused(hipStream_t stream, const T* go, const T* orig, const T* x, const float* bias,
                                 const H* hr, const H* hp, T* g_orig, T* g_x, H* g_hr, H* g_hp, int SB, int N, int C,
                                 int has_bias) {
    constexpr int VEC = (sizeof(T) == 4) ? 4 : 8;
    if constexpr (STREAMS == 4 && (Implementation::kCoalesced4 || Implementation::kVectorized4)) {
        const uintptr_t addresses =
            reinterpret_cast<uintptr_t>(go) | reinterpret_cast<uintptr_t>(orig) | reinterpret_cast<uintptr_t>(x);
        const bool reuse_gradient =
            std::is_same<T, hip_bfloat16>::value || (SB <= 512 && C >= 512) || C >= (sizeof(T) == 4 ? 1024 : 2048);
        if (SB >= 256 && reuse_gradient && C % VEC == 0 && (addresses & 15) == 0) {
            if (SB <= 512 && (sizeof(T) != 4 || C < 4096)) {
                hipLaunchKernelGGL((h_post_bda_bwd_row_reuse_kernel<T, H, true>),
                                   dim3(SB),
                                   256,
                                   100 * sizeof(float),
                                   stream,
                                   go,
                                   orig,
                                   x,
                                   bias,
                                   hr,
                                   hp,
                                   g_orig,
                                   g_x,
                                   g_hr,
                                   g_hp,
                                   SB,
                                   C,
                                   has_bias);
            } else {
                hipLaunchKernelGGL((h_post_bda_bwd_row_reuse_kernel<T, H>),
                                   dim3(SB),
                                   256,
                                   100 * sizeof(float),
                                   stream,
                                   go,
                                   orig,
                                   x,
                                   bias,
                                   hr,
                                   hp,
                                   g_orig,
                                   g_x,
                                   g_hr,
                                   g_hp,
                                   SB,
                                   C,
                                   has_bias);
            }
            return;
        }
    }
    if constexpr (!Implementation::kGeneric) {
        constexpr int JCHUNKS = STREAMS / JCHUNK;
        const int smem        = (N * N + N) * (int)sizeof(float);
        if constexpr ((Implementation::kVectorized1) || (Implementation::kVectorized4) ||
                      (Implementation::kCoalesced1) || (Implementation::kCoalesced4)) {
            const int waves =
                ((Implementation::kTiled4) || (Implementation::kVectorized4) || (Implementation::kCoalesced4)) ? 4 : 1;
            dim3 grid(SB + (SB * JCHUNKS + waves - 1) / waves);
            if constexpr (Implementation::kCoalesced1 || Implementation::kCoalesced4) {
                hipLaunchKernelGGL((h_post_bda_bwd_fused_vec_kernel<T, H, STREAMS, VEC, JCHUNK>),
                                   grid,
                                   256,
                                   smem,
                                   stream,
                                   go,
                                   orig,
                                   x,
                                   bias,
                                   hr,
                                   hp,
                                   g_orig,
                                   g_x,
                                   g_hr,
                                   g_hp,
                                   SB,
                                   C,
                                   has_bias,
                                   JCHUNKS,
                                   waves);
            } else {
                hipLaunchKernelGGL((h_post_bda_bwd_fused_v2_kernel<T, H, STREAMS, VEC, JCHUNK>),
                                   grid,
                                   256,
                                   smem,
                                   stream,
                                   go,
                                   orig,
                                   x,
                                   bias,
                                   hr,
                                   hp,
                                   g_orig,
                                   g_x,
                                   g_hr,
                                   g_hp,
                                   SB,
                                   C,
                                   has_bias,
                                   JCHUNKS,
                                   waves);
            }
            return;
        }
        const int CTILES = (C + 255) / 256;
        const int waves =
            ((Implementation::kTiled4) || (Implementation::kVectorized4) || (Implementation::kCoalesced4)) ? 4 : 1;
        dim3 grid(SB * CTILES + (SB * JCHUNKS + waves - 1) / waves);
        hipLaunchKernelGGL((h_post_bda_bwd_fused_tile_kernel<T, H, STREAMS, JCHUNK>),
                           grid,
                           256,
                           smem,
                           stream,
                           go,
                           orig,
                           x,
                           bias,
                           hr,
                           hp,
                           g_orig,
                           g_x,
                           g_hr,
                           g_hp,
                           SB,
                           C,
                           has_bias,
                           JCHUNKS,
                           CTILES,
                           waves);
        return;
    }
    // Portable single launch for N not in {2,4,8,16}.
    const int CTILES     = (C + 255) / 256;
    constexpr int TILE_B = Implementation::kTileB;
    const int s1         = (N * N + N) * (int)sizeof(float);
    const int s2         = TILE_B * (N + N * N) * (int)sizeof(float);
    const int smem       = s1 > s2 ? s1 : s2;
    dim3 grid(SB * CTILES + SB);
    hipLaunchKernelGGL((h_post_bda_bwd_fused_generic_kernel<T, H>),
                       grid,
                       256,
                       smem,
                       stream,
                       go,
                       orig,
                       x,
                       bias,
                       hr,
                       hp,
                       g_orig,
                       g_x,
                       g_hr,
                       g_hp,
                       SB,
                       N,
                       C,
                       has_bias,
                       CTILES,
                       TILE_B);
}

template<class Implementation, typename T, typename H, int STREAMS, int JCHUNK, bool REDUCE_BIAS>
static bool launchHPostBdaBwdTyped(hipStream_t stream, const void* grad_output, const void* residual, const void* x,
                                   const float* bias, const void* h_res, const void* h_post, void* grad_residual,
                                   void* grad_x, void* grad_h_res, void* grad_h_post, void* grad_bias, int batch,
                                   int num_streams, int channels, bool has_bias, float* bias_partials,
                                   bool stored_bias) {
    launch_hpb_bwd_fused<Implementation, T, H, STREAMS, JCHUNK>(stream,
                                                                static_cast<const T*>(grad_output),
                                                                static_cast<const T*>(residual),
                                                                static_cast<const T*>(x),
                                                                bias,
                                                                static_cast<const H*>(h_res),
                                                                static_cast<const H*>(h_post),
                                                                static_cast<T*>(grad_residual),
                                                                static_cast<T*>(grad_x),
                                                                static_cast<H*>(grad_h_res),
                                                                static_cast<H*>(grad_h_post),
                                                                batch,
                                                                num_streams,
                                                                channels,
                                                                int(has_bias));
    if (!checkLaunch("HPostBdaBwd")) { return false; }

    // dBias depends only on grad_output and h_post, including when the omitted bias is zero.
    if constexpr (!REDUCE_BIAS) { return true; }
    if (stored_bias) {
        constexpr int tile_rows = HPostBdaBwdProblem::kLowpStoredBiasTileRows;
        const int tiles         = (batch - 1) / tile_rows + 1;
        const auto* stored_x    = static_cast<const T*>(grad_x);
        auto* result            = static_cast<T*>(grad_bias);
        const int columns       = bias_partials ? 64 : 32;
        const dim3 grid((channels - 1) / columns + 1, bias_partials ? tiles : 1);
        if (!bias_partials) {
            hipLaunchKernelGGL((h_post_bda_bias_tile_kernel<T, H, 0, true, tile_rows, true>),
                               grid,
                               256,
                               0,
                               stream,
                               stored_x,
                               nullptr,
                               result,
                               batch,
                               num_streams,
                               channels);
            return checkLaunch("HPostBdaStoredBias");
        }
        hipLaunchKernelGGL((h_post_bda_bias_tile_kernel<T, H, 0, true, tile_rows>),
                           grid,
                           256,
                           0,
                           stream,
                           stored_x,
                           nullptr,
                           bias_partials,
                           batch,
                           num_streams,
                           channels);
        checkLaunch("HPostBdaStoredBiasTile");
        hipLaunchKernelGGL((h_post_bda_bias_merge_kernel<T>),
                           dim3((channels - 1) / 256 + 1),
                           256,
                           0,
                           stream,
                           bias_partials,
                           result,
                           tiles,
                           channels);
        return checkLaunch("HPostBdaStoredBiasMerge");
    }
    auto* full_bias = static_cast<float*>(grad_bias);
    if constexpr (Implementation::kBiasColumns == 16) {
        if (bias_partials != nullptr) {
            const int tiles        = (batch - 1) / HPB_BIAS_ROW_TILE + 1;
            constexpr bool from_gx = std::is_same<T, float>::value;
            const auto* input      = static_cast<const T*>(from_gx ? grad_x : grad_output);
            const auto* mapping    = static_cast<const H*>(h_post);
            const dim3 grid((channels - 1) / 32 + 1, tiles);
            const bool vector_input =
                channels % 4 == 0 && (reinterpret_cast<uintptr_t>(input) & (4 * sizeof(T) - 1)) == 0;
            if (num_streams == 4 && vector_input) {
                hipLaunchKernelGGL((h_post_bda_bias_tile_kernel<T, H, 4, from_gx>),
                                   grid,
                                   256,
                                   0,
                                   stream,
                                   input,
                                   mapping,
                                   bias_partials,
                                   batch,
                                   num_streams,
                                   channels);
            } else if (num_streams == 8 && batch <= 512 && vector_input) {
                hipLaunchKernelGGL((h_post_bda_bias_tile_kernel<T, H, 8, from_gx>),
                                   grid,
                                   256,
                                   0,
                                   stream,
                                   input,
                                   mapping,
                                   bias_partials,
                                   batch,
                                   num_streams,
                                   channels);
            } else {
                hipLaunchKernelGGL((h_post_bda_bias_tile_kernel<T, H, 0, from_gx>),
                                   grid,
                                   256,
                                   0,
                                   stream,
                                   input,
                                   mapping,
                                   bias_partials,
                                   batch,
                                   num_streams,
                                   channels);
            }
            checkLaunch("HPostBdaBiasTile");
            hipLaunchKernelGGL((h_post_bda_bias_merge_kernel<float>),
                               dim3((channels - 1) / 256 + 1),
                               dim3(256),
                               0,
                               stream,
                               bias_partials,
                               full_bias,
                               tiles,
                               channels);
            return checkLaunch("HPostBdaBiasMerge");
        }
    }
    const int bias_blocks = (channels + Implementation::kBiasColumns - 1) / Implementation::kBiasColumns;
    hipLaunchKernelGGL((h_post_bda_bias_grad_kernel<T, H, Implementation::kBiasColumns>),
                       dim3(bias_blocks),
                       dim3(256),
                       0,
                       stream,
                       reinterpret_cast<const T*>(grad_output),
                       reinterpret_cast<const H*>(h_post),
                       full_bias,
                       batch,
                       num_streams,
                       channels);
    return checkLaunch("HPostBdaBiasGrad");
}
}  // namespace

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {

template<class Implementation, int STREAMS, int JCHUNK, bool REDUCE_BIAS, bool FP32_MAPPING>
bool launchBf16HPostBdaBwd(hipStream_t stream, const void* grad_output, const void* residual, const void* x,
                           const float* bias, const void* h_res, const void* h_post, void* grad_residual, void* grad_x,
                           void* grad_h_res, void* grad_h_post, void* grad_bias, int batch_stride, int num_streams,
                           int channels, bool has_bias, float* bias_partials, bool stored_bias) {
    using H = std::conditional_t<FP32_MAPPING, float, hip_bfloat16>;
    return launchHPostBdaBwdTyped<Implementation, hip_bfloat16, H, STREAMS, JCHUNK, REDUCE_BIAS>(stream,
                                                                                                 grad_output,
                                                                                                 residual,
                                                                                                 x,
                                                                                                 bias,
                                                                                                 h_res,
                                                                                                 h_post,
                                                                                                 grad_residual,
                                                                                                 grad_x,
                                                                                                 grad_h_res,
                                                                                                 grad_h_post,
                                                                                                 grad_bias,
                                                                                                 batch_stride,
                                                                                                 num_streams,
                                                                                                 channels,
                                                                                                 has_bias,
                                                                                                 bias_partials,
                                                                                                 stored_bias);
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_MAPPING(Implementation, STREAMS, JCHUNK, REDUCE_BIAS, FP32_MAPPING)       \
    template bool launchBf16HPostBdaBwd<Implementation, STREAMS, JCHUNK, REDUCE_BIAS, FP32_MAPPING>( \
        hipStream_t stream,                                                                          \
        const void* grad_output,                                                                     \
        const void* residual,                                                                        \
        const void* x,                                                                               \
        const float* bias,                                                                           \
        const void* h_res,                                                                           \
        const void* h_post,                                                                          \
        void* grad_residual,                                                                         \
        void* grad_x,                                                                                \
        void* grad_h_res,                                                                            \
        void* grad_h_post,                                                                           \
        void* grad_bias,                                                                             \
        int batch_stride,                                                                            \
        int num_streams,                                                                             \
        int channels,                                                                                \
        bool has_bias,                                                                               \
        float* bias_partials,                                                                        \
        bool stored_bias);
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, STREAMS, JCHUNK, REDUCE_BIAS)      \
    FTRAIN_INSTANTIATE_MAPPING(Implementation, STREAMS, JCHUNK, REDUCE_BIAS, false); \
    FTRAIN_INSTANTIATE_MAPPING(Implementation, STREAMS, JCHUNK, REDUCE_BIAS, true);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_0(Implementation, JCHUNK, REDUCE_BIAS) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 2, JCHUNK, REDUCE_BIAS);       \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 4, JCHUNK, REDUCE_BIAS);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_2(Implementation, JCHUNK, REDUCE_BIAS) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 16, JCHUNK, REDUCE_BIAS);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 2, JCHUNK, REDUCE_BIAS);       \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 4, JCHUNK, REDUCE_BIAS);       \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 8, JCHUNK, REDUCE_BIAS);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_3(Implementation, JCHUNK, REDUCE_BIAS) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 16, JCHUNK, REDUCE_BIAS);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 4, JCHUNK, REDUCE_BIAS);       \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 8, JCHUNK, REDUCE_BIAS);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_4(Implementation, JCHUNK, REDUCE_BIAS) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 16, JCHUNK, REDUCE_BIAS);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 8, JCHUNK, REDUCE_BIAS);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwd, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwd, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdBias16, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdBias16, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced1Bias16, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced1Bias16, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced1Chunk2, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced1Chunk2, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced1Chunk2Bias16, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced1Chunk2Bias16, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdCoalesced1Chunk4, 4, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdCoalesced1Chunk4, 4, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdCoalesced1Chunk4Bias16, 4, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdCoalesced1Chunk4Bias16, 4, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced4, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced4, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced4Bias16, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced4Bias16, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced4Chunk2, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced4Chunk2, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced4Chunk2Bias16, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16HPostBdaBwdCoalesced4Chunk2Bias16, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdCoalesced4Chunk4, 4, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdCoalesced4Chunk4, 4, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdCoalesced4Chunk4Bias16, 4, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdCoalesced4Chunk4Bias16, 4, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB1, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB1, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB16, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB16, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB16Bias16, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB16Bias16, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB1Bias16, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB1Bias16, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB2, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB2, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB2Bias16, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB2Bias16, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB32, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB32, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB32Bias16, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB32Bias16, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB4, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB4, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB4Bias16, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB4Bias16, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB8, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB8, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB8Bias16, 1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16HPostBdaBwdTileB8Bias16, 1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled1Bias16, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled1Bias16, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled1Chunk2, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled1Chunk2, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled1Chunk2Bias16, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled1Chunk2Bias16, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdTiled1Chunk4, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdTiled1Chunk4, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdTiled1Chunk4Bias16, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdTiled1Chunk4Bias16, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdTiled1Chunk8, 8, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdTiled1Chunk8, 8, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdTiled1Chunk8Bias16, 8, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdTiled1Chunk8Bias16, 8, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled4, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled4, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled4Bias16, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled4Bias16, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled4Chunk2, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled4Chunk2, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled4Chunk2Bias16, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdTiled4Chunk2Bias16, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdTiled4Chunk4, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdTiled4Chunk4, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdTiled4Chunk4Bias16, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdTiled4Chunk4Bias16, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdTiled4Chunk8, 8, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdTiled4Chunk8, 8, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdTiled4Chunk8Bias16, 8, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdTiled4Chunk8Bias16, 8, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized1, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized1, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized1Bias16, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized1Bias16, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized1Chunk2, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized1Chunk2, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized1Chunk2Bias16, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized1Chunk2Bias16, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdVectorized1Chunk4, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdVectorized1Chunk4, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdVectorized1Chunk4Bias16, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdVectorized1Chunk4Bias16, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdVectorized1Chunk8, 8, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdVectorized1Chunk8, 8, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdVectorized1Chunk8Bias16, 8, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdVectorized1Chunk8Bias16, 8, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized4, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized4, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized4Bias16, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized4Bias16, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized4Chunk2, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized4Chunk2, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized4Chunk2Bias16, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16HPostBdaBwdVectorized4Chunk2Bias16, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdVectorized4Chunk4, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdVectorized4Chunk4, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdVectorized4Chunk4Bias16, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_3(Bf16HPostBdaBwdVectorized4Chunk4Bias16, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdVectorized4Chunk8, 8, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdVectorized4Chunk8, 8, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdVectorized4Chunk8Bias16, 8, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_4(Bf16HPostBdaBwdVectorized4Chunk8Bias16, 8, true);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_4
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_3
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_2
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_0
#undef FTRAIN_INSTANTIATE_LAUNCH
#undef FTRAIN_INSTANTIATE_MAPPING

}  // namespace mhc
}  // namespace ftrain
