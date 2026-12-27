// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_aggregate_bwd/fp32_h_aggregate_bwd.hpp"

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

// Adapted from fused_mHC/csrc/h_aggregate.hip.

template<typename T>
static __global__ void h_aggregate_bwd_kernel(const T* __restrict__ grad_out, const T* __restrict__ x,
                                              const float* __restrict__ h_pre, T* __restrict__ grad_x,
                                              float* __restrict__ grad_h, int SB, int N, int C) {
    int sb = blockIdx.x;
    if (sb >= SB) return;
    int tid    = threadIdx.x;
    int TILE_C = blockDim.x;

    extern __shared__ float buf[];
    float* h_shared = buf;  // N floats
    // Use TILE_C * N floats for reduction workspace
    float* reduce_buf = buf + N;  // TILE_C * N

    // Pre-load h_pre
    for (int n = tid; n < N; n += TILE_C) h_shared[n] = to_float(h_pre[(size_t)sb * N + n]);
    __syncthreads();

    // Each thread accumulates partial grad_h for each n across C
    // Store partials in reduce_buf
    for (int n = 0; n < N; n++) reduce_buf[tid * N + n] = 0.0f;
    __syncthreads();

    for (int c_start = 0; c_start < C; c_start += TILE_C) {
        int c = c_start + tid;
        if (c >= C) continue;

        float go = to_float(grad_out[(size_t)sb * C + c]);
        for (int n = 0; n < N; n++) {
            float xv                                = to_float(x[(size_t)sb * N * C + n * C + c]);
            grad_x[(size_t)sb * N * C + n * C + c]  = from_float<T>(go * h_shared[n]);
            reduce_buf[tid * N + n]                += go * xv;
        }
    }
    __syncthreads();

    // Parallel reduction for each n
    for (int n = 0; n < N; n++) {
        for (int stride = TILE_C / 2; stride > 0; stride /= 2) {
            if (tid < stride) { reduce_buf[tid * N + n] += reduce_buf[(tid + stride) * N + n]; }
            __syncthreads();
        }
        if (tid == 0) grad_h[(size_t)sb * N + n] = reduce_buf[n];
    }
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

template<typename T, int VEC>
__global__ void __launch_bounds__(256)
    h_aggregate_bwd_v3_kernel(const T* __restrict__ grad_out, const T* __restrict__ x, const float* __restrict__ h_pre,
                              T* __restrict__ grad_x, float* __restrict__ grad_h, int SB, int N, int C) {
    int sb = blockIdx.x;
    if (sb >= SB) return;
    int tid = threadIdx.x;

    extern __shared__ float buf[];
    float* h_shared   = buf;
    float* reduce_buf = buf + N;  // [blockDim.x * N]

    for (int n = tid; n < N; n += blockDim.x) h_shared[n] = to_float(h_pre[(size_t)sb * N + n]);
    for (int i = tid; i < blockDim.x * N; i += blockDim.x) reduce_buf[i] = 0.0f;
    __syncthreads();

    const int stride = blockDim.x * VEC;
    const T* x_base  = x + (size_t)sb * N * C;
    const T* go_row  = grad_out + (size_t)sb * C;
    T* gx_base       = grad_x + (size_t)sb * N * C;
    // Vectorize the last partial CTA iteration; only a partial vector
    // needs scalar handling (launchers guarantee C % VEC == 0).
    const int tail0 = (C / VEC) * VEC;

    for (int c0 = tid * VEC; c0 < tail0; c0 += stride) {
        float gov[VEC];
        mhc_load16<T, VEC>(gov, go_row + c0);
#pragma unroll
        for (int n = 0; n < N; n++) {
            float xv[VEC];
            mhc_load16<T, VEC>(xv, x_base + (size_t)n * C + c0);
            const float h = h_shared[n];
            float gv[VEC];
            float part = 0.0f;
#pragma unroll
            for (int v = 0; v < VEC; v++) {
                gv[v]  = gov[v] * h;
                part  += gov[v] * xv[v];
            }
            mhc_store16<T, VEC>(gx_base + (size_t)n * C + c0, gv);
            reduce_buf[tid * N + n] += part;
        }
    }
    for (int c = tail0 + tid; c < C; c += blockDim.x) {
        const float go = to_float(go_row[c]);
#pragma unroll
        for (int n = 0; n < N; n++) {
            const float xv              = to_float(x_base[(size_t)n * C + c]);
            gx_base[(size_t)n * C + c]  = from_float<T>(go * h_shared[n]);
            reduce_buf[tid * N + n]    += go * xv;
        }
    }
    __syncthreads();

// Tree reduction over threads for each n.
#pragma unroll
    for (int n = 0; n < N; n++) {
        for (int stride2 = blockDim.x / 2; stride2 > 0; stride2 >>= 1) {
            if (tid < stride2) reduce_buf[tid * N + n] += reduce_buf[(tid + stride2) * N + n];
            __syncthreads();
        }
        if (tid == 0) grad_h[(size_t)sb * N + n] = reduce_buf[n];
    }
}

static __global__ void __launch_bounds__(128)
    h_aggregate_bwd_vector_tile_kernel(const float* __restrict__ grad_out, const float* __restrict__ x,
                                       const float* __restrict__ h_pre, float* __restrict__ grad_x,
                                       float* __restrict__ grad_h_partials, int SB, int C, int tiles) {
    constexpr int N       = 4;
    constexpr int VEC     = 4;
    constexpr int THREADS = 128;
    constexpr int WAVE    = 64;
    constexpr int WAVES   = THREADS / WAVE;
    const int sb          = blockIdx.y;
    const int tile        = blockIdx.x;
    if (sb >= SB || tile >= tiles) return;
    const int tid  = threadIdx.x;
    const int lane = tid % WAVE;
    const int wave = tid / WAVE;
    const int c0   = tile * (THREADS * VEC) + tid * VEC;

    using packed_t = unsigned __attribute__((ext_vector_type(4)));
    float h_register[N];
#pragma unroll
    for (int n = 0; n < N; ++n) h_register[n] = h_pre[(size_t)sb * N + n];
    __shared__ float wave_partials[N][WAVES];
    const float* x_base = x + (size_t)sb * N * C;
    const float* go_row = grad_out + (size_t)sb * C;
    float* gx_base      = grad_x + (size_t)sb * N * C;
    packed_t go_raw;
    packed_t x_raw[N];
    // Keep X packed until grad_x has been written; inactive tail lanes still
    // participate in the wave reduction and the final block synchronization.
    if (c0 < C) {
        go_raw = *reinterpret_cast<const packed_t*>(go_row + c0);
#pragma unroll
        for (int n = 0; n < N; ++n) x_raw[n] = *reinterpret_cast<const packed_t*>(x_base + (size_t)n * C + c0);
    }

    float partial[N] = {};
    // The launcher guarantees a full 16B vector for every active lane. Inactive
    // lanes contribute zero and still participate in the collective reduction.
    if (c0 < C) {
        float gov[VEC];
#pragma unroll
        for (int v = 0; v < VEC; ++v) gov[v] = reinterpret_cast<const float*>(&go_raw)[v];
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float gv[VEC];
#pragma unroll
            for (int v = 0; v < VEC; ++v) gv[v] = gov[v] * h_register[n];
            mhc_store16<float, VEC>(gx_base + (size_t)n * C + c0, gv);
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float xv[VEC];
#pragma unroll
            for (int v = 0; v < VEC; ++v) xv[v] = reinterpret_cast<const float*>(&x_raw[n])[v];
            float part = 0.0f;
#pragma unroll
            for (int v = 0; v < VEC; ++v) part += gov[v] * xv[v];
            partial[n] = part;
        }
    }

#pragma unroll
    for (int n = 0; n < N; ++n) {
        float sum = partial[n];
#pragma unroll
        for (int offset = WAVE / 2; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset, WAVE);
        if (lane == 0) wave_partials[n][wave] = sum;
    }
    __syncthreads();
    if (tid < N) {
        // Both wave sums remain FP32 until the ordered merge.
        grad_h_partials[((size_t)sb * tiles + tile) * N + tid] = wave_partials[tid][0] + wave_partials[tid][1];
    }
}

// Sum channel-tile grad_h partials for the FP32 output.
static __global__ void h_aggregate_bwd_vector_merge_kernel(const float* __restrict__ grad_h_partials,
                                                           float* __restrict__ grad_h, int SB, int tiles) {
    constexpr int N    = 4;
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (size_t)SB * N) return;
    const size_t sb = index / N;
    const int n     = index % N;
    float sum       = 0.0f;
    // One thread owns each output; the partials stay FP32.
    for (int tile = 0; tile < tiles; ++tile) sum += grad_h_partials[(sb * tiles + tile) * N + n];
    grad_h[index] = sum;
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

template<typename T, int VEC, int N>
__global__ void __launch_bounds__(256)
    h_aggregate_bwd_wave_reduce_kernel(const T* __restrict__ grad_out, const T* __restrict__ x,
                                       const float* __restrict__ h_pre, T* __restrict__ grad_x,
                                       float* __restrict__ grad_h, int SB, int C) {
    static_assert(sizeof(T) * VEC == 16);
    const int sb = blockIdx.x;
    if (sb >= SB) return;
    constexpr int THREADS = 256;
    constexpr int WAVE    = 64;
    constexpr int WAVES   = THREADS / WAVE;
    const int tid         = threadIdx.x;
    const int lane        = tid % WAVE;
    const int wave        = tid / WAVE;

    __shared__ float h_shared[N];
    __shared__ float wave_partials[N][WAVES];
    if (tid < N) h_shared[tid] = h_pre[(size_t)sb * N + tid];
    __syncthreads();

    float partial[N] = {};
    const T* x_base  = x + (size_t)sb * N * C;
    const T* go_row  = grad_out + (size_t)sb * C;
    T* gx_base       = grad_x + (size_t)sb * N * C;
    for (int c0 = tid * VEC; c0 < C; c0 += THREADS * VEC) {
        float gov[VEC];
        mhc_load16<T, VEC>(gov, go_row + c0);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float xv[VEC];
            mhc_load16<T, VEC>(xv, x_base + (size_t)n * C + c0);
            const float h = h_shared[n];
            float gv[VEC];
            float part = 0.0f;
#pragma unroll
            for (int v = 0; v < VEC; ++v) {
                gv[v]  = gov[v] * h;
                part  += gov[v] * xv[v];
            }
            mhc_store16<T, VEC>(gx_base + (size_t)n * C + c0, gv);
            partial[n] += part;
        }
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float sum = partial[n];
#pragma unroll
        for (int offset = WAVE / 2; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset, WAVE);
        if (lane == 0) wave_partials[n][wave] = sum;
    }
    __syncthreads();
    if (tid < N) {
        const float even             = wave_partials[tid][0] + wave_partials[tid][2];
        const float odd              = wave_partials[tid][1] + wave_partials[tid][3];
        grad_h[(size_t)sb * N + tid] = even + odd;
    }
}

template<class Implementation, typename T>
static bool launchHAggregateBwdTyped(hipStream_t stream, const void* grad_aggregated, const void* x, const float* h_pre,
                                     void* grad_x, float* grad_h_pre, int batch, int num_streams, int channels,
                                     float* partials) {
    if constexpr (Implementation::kVectorized) {
        if (partials != nullptr) {
            const int tiles = (channels - 1) / 512 + 1;
            hipLaunchKernelGGL(h_aggregate_bwd_vector_tile_kernel,
                               dim3(tiles, batch),
                               128,
                               0,
                               stream,
                               static_cast<const float*>(grad_aggregated),
                               static_cast<const float*>(x),
                               h_pre,
                               static_cast<float*>(grad_x),
                               partials,
                               batch,
                               channels,
                               tiles);
            checkLaunch("HAggregateBwd channel tile");
            hipLaunchKernelGGL(h_aggregate_bwd_vector_merge_kernel,
                               dim3((batch * 4 + 255) / 256),
                               256,
                               0,
                               stream,
                               partials,
                               grad_h_pre,
                               batch,
                               tiles);
            return checkLaunch("HAggregateBwd merge");
        }

        constexpr int VEC = 16 / sizeof(T);
        if (num_streams == 2 || num_streams == 4 || num_streams == 8) {
            auto launch_wave = [&](auto stream_count) {
                constexpr int streams = decltype(stream_count)::value;
                hipLaunchKernelGGL((h_aggregate_bwd_wave_reduce_kernel<T, VEC, streams>),
                                   dim3(batch),
                                   256,
                                   0,
                                   stream,
                                   static_cast<const T*>(grad_aggregated),
                                   static_cast<const T*>(x),
                                   h_pre,
                                   static_cast<T*>(grad_x),
                                   grad_h_pre,
                                   batch,
                                   channels);
            };
            if (num_streams == 2)
                launch_wave(std::integral_constant<int, 2>{});
            else if (num_streams == 4)
                launch_wave(std::integral_constant<int, 4>{});
            else
                launch_wave(std::integral_constant<int, 8>{});
            return checkLaunch("HAggregateBwd wave reduction");
        }
        const int shared = (256 * num_streams + num_streams) * sizeof(float);
        hipLaunchKernelGGL((h_aggregate_bwd_v3_kernel<T, VEC>),
                           dim3(batch),
                           dim3(256),
                           shared,
                           stream,
                           static_cast<const T*>(grad_aggregated),
                           static_cast<const T*>(x),
                           h_pre,
                           static_cast<T*>(grad_x),
                           grad_h_pre,
                           batch,
                           num_streams,
                           channels);
        return checkLaunch("HAggregateBwd");
    }

    constexpr int kTileChannels = 64;
    const int shared            = (kTileChannels * num_streams + num_streams) * static_cast<int>(sizeof(float));
    hipLaunchKernelGGL((h_aggregate_bwd_kernel<T>),
                       dim3(batch),
                       dim3(kTileChannels),
                       shared,
                       stream,
                       reinterpret_cast<const T*>(grad_aggregated),
                       reinterpret_cast<const T*>(x),
                       h_pre,
                       reinterpret_cast<T*>(grad_x),
                       grad_h_pre,
                       batch,
                       num_streams,
                       channels);
    return checkLaunch("HAggregateBwd");
}
}  // namespace

template<class Implementation>
bool launchFp32HAggregateBwd(hipStream_t stream, const void* grad_aggregated, const void* x, const float* h_pre,
                             void* grad_x, float* grad_h_pre, int batch_stride, int num_streams, int channels,
                             float* partials) {
    return launchHAggregateBwdTyped<Implementation, float>(
        stream, grad_aggregated, x, h_pre, grad_x, grad_h_pre, batch_stride, num_streams, channels, partials);
}

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template bool launchFp32HAggregateBwd<Fp32HAggregateBwd>(hipStream_t stream, const void* grad_aggregated, const void* x,
                                                         const float* h_pre, void* grad_x, float* grad_h_pre,
                                                         int batch_stride, int num_streams, int channels,
                                                         float* partials);
template bool launchFp32HAggregateBwd<Fp32HAggregateBwdVectorized>(hipStream_t stream, const void* grad_aggregated,
                                                                   const void* x, const float* h_pre, void* grad_x,
                                                                   float* grad_h_pre, int batch_stride, int num_streams,
                                                                   int channels, float* partials);
}  // namespace mhc
}  // namespace ftrain
