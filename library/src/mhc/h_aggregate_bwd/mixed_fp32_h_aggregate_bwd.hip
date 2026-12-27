// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_aggregate_bwd/mixed_fp32_h_aggregate_bwd.hpp"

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

template<>
__device__ __forceinline__ float to_float(__half v) {
    return __half2float(v);
}
template<>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}
// Adapted from fused_mHC/csrc/h_aggregate.hip.

template<typename T, typename H>
static __global__ void h_aggregate_bwd_kernel(const T* __restrict__ grad_out, const T* __restrict__ x,
                                              const H* __restrict__ h_pre, T* __restrict__ grad_x,
                                              H* __restrict__ grad_h, int SB, int N, int C) {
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
        if (tid == 0) grad_h[(size_t)sb * N + n] = from_float<H>(reduce_buf[n]);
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

template<typename T, int VEC, typename H>
__global__ void __launch_bounds__(256)
    h_aggregate_bwd_v3_kernel(const T* __restrict__ grad_out, const T* __restrict__ x, const H* __restrict__ h_pre,
                              T* __restrict__ grad_x, H* __restrict__ grad_h, int SB, int N, int C) {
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
        if (tid == 0) grad_h[(size_t)sb * N + n] = from_float<H>(reduce_buf[n]);
    }
}

using hagg_packed_t = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void hagg_bwd_unpack_packed(float* out, hagg_packed_t raw) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        hip_bfloat16 lo, hi;
        lo.data        = static_cast<unsigned short>(raw[i]);
        hi.data        = static_cast<unsigned short>(raw[i] >> 16);
        out[2 * i]     = to_float(lo);
        out[2 * i + 1] = to_float(hi);
    }
}

__device__ __forceinline__ hagg_packed_t hagg_bwd_pack(const float* input) {
    hagg_packed_t raw;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        raw[i] = unsigned(from_float<hip_bfloat16>(input[2 * i]).data) |
                 (unsigned(from_float<hip_bfloat16>(input[2 * i + 1]).data) << 16);
    return raw;
}

template<typename H>
static __global__ void __launch_bounds__(128)
    h_aggregate_bwd_channel_tile_kernel(const hip_bfloat16* __restrict__ grad_out, const hip_bfloat16* __restrict__ x,
                                        const H* __restrict__ h_pre, hip_bfloat16* __restrict__ grad_x,
                                        float* __restrict__ grad_h_partials, int SB, int C, int tiles) {
    constexpr int N       = 4;
    constexpr int VEC     = 8;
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
    const H* h_row = h_pre + (size_t)sb * N;
    if constexpr (std::is_same_v<H, hip_bfloat16>) {
        if ((reinterpret_cast<uintptr_t>(h_row) & 7) == 0) {
            const auto packed = *reinterpret_cast<const unsigned long long*>(h_row);
#pragma unroll
            for (int n = 0; n < N; ++n) {
                hip_bfloat16 h;
                h.data        = static_cast<unsigned short>(packed >> (16 * n));
                h_register[n] = to_float(h);
            }
        } else {
#pragma unroll
            for (int n = 0; n < N; ++n) h_register[n] = to_float(h_row[n]);
        }
    } else {
#pragma unroll
        for (int n = 0; n < N; ++n) h_register[n] = h_row[n];
    }
    __shared__ float wave_partials[N][WAVES];
    const hip_bfloat16* x_base = x + (size_t)sb * N * C;
    const hip_bfloat16* go_row = grad_out + (size_t)sb * C;
    hip_bfloat16* gx_base      = grad_x + (size_t)sb * N * C;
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
    // C%8==0 guarantees a full 16B vector for every active lane. Inactive
    // lanes contribute zero and still participate in the collective reduction.
    if (c0 < C) {
        float gov[VEC];
        hagg_bwd_unpack_packed(gov, go_raw);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float gv[VEC];
#pragma unroll
            for (int v = 0; v < VEC; ++v) gv[v] = gov[v] * h_register[n];
            *reinterpret_cast<packed_t*>(gx_base + (size_t)n * C + c0) = hagg_bwd_pack(gv);
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float xv[VEC];
            hagg_bwd_unpack_packed(xv, x_raw[n]);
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
        // Both wave sums remain FP32; only the binding casts to the mapping dtype.
        grad_h_partials[((size_t)sb * tiles + tile) * N + tid] = wave_partials[tid][0] + wave_partials[tid][1];
    }
}

// Sum channel-tile grad_h partials in order.
template<typename H>
static __global__ void h_aggregate_bwd_merge_kernel(const float* __restrict__ grad_h_partials, H* __restrict__ grad_h,
                                                    int SB, int tiles) {
    constexpr int N    = 4;
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (size_t)SB * N) return;
    const size_t sb = index / N;
    const int n     = index % N;
    float sum       = 0.0f;
    // No atomics or intermediate BF16 rounding; one thread owns each output.
    for (int tile = 0; tile < tiles; ++tile) sum += grad_h_partials[(sb * tiles + tile) * N + n];
    grad_h[index] = from_float<H>(sum);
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

template<typename T, int VEC, int N, typename H>
__global__ void __launch_bounds__(256)
    h_aggregate_bwd_wave_reduce_kernel(const T* __restrict__ grad_out, const T* __restrict__ x,
                                       const H* __restrict__ h_pre, T* __restrict__ grad_x, H* __restrict__ grad_h,
                                       int SB, int C) {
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
    if (tid < N) h_shared[tid] = to_float(h_pre[(size_t)sb * N + tid]);
    __syncthreads();

    float partial[N] = {};
    const T* x_base  = x + (size_t)sb * N * C;
    const T* go_row  = grad_out + (size_t)sb * C;
    T* gx_base       = grad_x + (size_t)sb * N * C;
    for (int c0 = tid * VEC; c0 < C; c0 += THREADS * VEC) {
        float gov[VEC];
        // Preserve the packed four-stream schedule without expanding FP32
        // temporaries. Other instances retain their existing load schedule.
        constexpr bool packed_streams = std::is_same<T, hip_bfloat16>::value && N == 4;
        hagg_packed_t x_raw[packed_streams ? N : 1];
        if constexpr (packed_streams) {
            const hagg_packed_t go_raw = *reinterpret_cast<const hagg_packed_t*>(go_row + c0);
#pragma unroll
            for (int n = 0; n < N; ++n) x_raw[n] = *reinterpret_cast<const hagg_packed_t*>(x_base + (size_t)n * C + c0);
            hagg_bwd_unpack_packed(gov, go_raw);
        } else {
            mhc_load16<T, VEC>(gov, go_row + c0);
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float xv[VEC];
            if constexpr (packed_streams)
                hagg_bwd_unpack_packed(xv, x_raw[n]);
            else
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
        grad_h[(size_t)sb * N + tid] = from_float<H>(even + odd);
    }
}

template<class Implementation, typename T, typename H>
static bool launchHAggregateBwdTyped(hipStream_t stream, const void* grad_aggregated, const void* x, const H* h_pre,
                                     void* grad_x, H* grad_h_pre, int batch, int num_streams, int channels) {
    if constexpr ((Implementation::kVectorized)) {
        constexpr int VEC = 16 / sizeof(T);
        if (num_streams == 2 || num_streams == 4 || num_streams == 8) {
            auto launch_wave = [&](auto stream_count) {
                constexpr int streams = decltype(stream_count)::value;
                hipLaunchKernelGGL((h_aggregate_bwd_wave_reduce_kernel<T, VEC, streams, H>),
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
        hipLaunchKernelGGL((h_aggregate_bwd_v3_kernel<T, VEC, H>),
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
    hipLaunchKernelGGL((h_aggregate_bwd_kernel<T, H>),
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

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {

template<class Implementation, FTrainDataType X_TYPE>
bool launchMixedFp32HAggregateBwd(hipStream_t stream, const void* grad_aggregated, const void* x, const void* h_pre,
                                  void* grad_x, void* grad_h_pre, int batch_stride, int num_streams, int channels,
                                  FTrainDataType h_type, float* partials) {
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_BF16) {
        const auto launch = [&](auto mapping) {
            using H       = decltype(mapping);
            const auto* h = static_cast<const H*>(h_pre);
            auto* gh      = static_cast<H*>(grad_h_pre);
            if (partials) {
                const int tiles = (channels - 1) / 1024 + 1;
                hipLaunchKernelGGL((h_aggregate_bwd_channel_tile_kernel<H>),
                                   dim3(tiles, batch_stride),
                                   128,
                                   0,
                                   stream,
                                   static_cast<const hip_bfloat16*>(grad_aggregated),
                                   static_cast<const hip_bfloat16*>(x),
                                   h,
                                   static_cast<hip_bfloat16*>(grad_x),
                                   partials,
                                   batch_stride,
                                   channels,
                                   tiles);
                checkLaunch("HAggregateBwd tile");
                hipLaunchKernelGGL((h_aggregate_bwd_merge_kernel<H>),
                                   dim3((batch_stride * 4 + 255) / 256),
                                   256,
                                   0,
                                   stream,
                                   partials,
                                   gh,
                                   batch_stride,
                                   tiles);
                return checkLaunch("HAggregateBwd merge");
            }
            return launchHAggregateBwdTyped<Implementation, hip_bfloat16, H>(
                stream, grad_aggregated, x, h, grad_x, gh, batch_stride, num_streams, channels);
        };
        return h_type == FTRAIN_DATA_TYPE_BF16 ? launch(hip_bfloat16{}) : launch(float{});
    }
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_FP16) {
        if (h_type == FTRAIN_DATA_TYPE_FP16) {
            return launchHAggregateBwdTyped<Implementation, __half, __half>(stream,
                                                                            grad_aggregated,
                                                                            x,
                                                                            static_cast<const __half*>(h_pre),
                                                                            grad_x,
                                                                            static_cast<__half*>(grad_h_pre),
                                                                            batch_stride,
                                                                            num_streams,
                                                                            channels);
        }
        return launchHAggregateBwdTyped<Implementation, __half, float>(stream,
                                                                       grad_aggregated,
                                                                       x,
                                                                       static_cast<const float*>(h_pre),
                                                                       grad_x,
                                                                       static_cast<float*>(grad_h_pre),
                                                                       batch_stride,
                                                                       num_streams,
                                                                       channels);
    }
    return false;
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, X_TYPE)                                           \
    template bool launchMixedFp32HAggregateBwd<Implementation, X_TYPE>(hipStream_t stream,          \
                                                                       const void* grad_aggregated, \
                                                                       const void* x,               \
                                                                       const void* h_pre,           \
                                                                       void* grad_x,                \
                                                                       void* grad_h_pre,            \
                                                                       int batch_stride,            \
                                                                       int num_streams,             \
                                                                       int channels,                \
                                                                       FTrainDataType h_type,       \
                                                                       float* partials);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_0(Implementation)               \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_FP16); \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_BF16);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(MixedFp32HAggregateBwd);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(MixedFp32HAggregateBwdVectorized);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_0
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace mhc
}  // namespace ftrain
