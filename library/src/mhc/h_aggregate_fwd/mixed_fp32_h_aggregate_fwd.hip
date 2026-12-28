// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <type_traits>

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_aggregate_fwd/mixed_fp32_h_aggregate_fwd.hpp"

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
static __global__ void h_aggregate_fwd_v2_kernel(const T* __restrict__ x, const H* __restrict__ h_pre,
                                                 T* __restrict__ out, int SB, int N, int C) {
    int sb = blockIdx.x;
    if (sb >= SB) return;
    int tid    = threadIdx.x;
    int TILE_C = blockDim.x;
    int c_tile = blockIdx.y;
    int c      = c_tile * TILE_C + tid;

    extern __shared__ float h_shared[];
    for (int n = tid; n < N; n += TILE_C) h_shared[n] = to_float(h_pre[(size_t)sb * N + n]);
    __syncthreads();
    if (c >= C) return;

    float acc = 0.0f;
    for (int n = 0; n < N; n++) acc += h_shared[n] * to_float(x[(size_t)sb * N * C + n * C + c]);

    out[(size_t)sb * C + c] = from_float<T>(acc);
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

// Four independent wave64s stream four rows. Each lane owns one 16-byte
// channel vector and reads exactly the four mapping coefficients.
template<typename T, typename H>
__global__ void __launch_bounds__(256) h_aggregate_fwd_wave_tile(const T* __restrict__ x, const H* __restrict__ h_pre,
                                                                 T* __restrict__ out, int rows, int channels) {
    constexpr int VEC = 16 / sizeof(T);
    const int row     = blockIdx.y * 4 + threadIdx.x / 64;
    const int column  = (blockIdx.x * 64 + threadIdx.x % 64) * VEC;
    if (row >= rows || column >= channels) return;
    const auto* coeff = h_pre + size_t(row) * 4;
    using Fp32Weights = float __attribute__((ext_vector_type(4)));
    Fp32Weights weights;
    if constexpr (std::is_same_v<H, float>) {
        weights = *reinterpret_cast<const Fp32Weights*>(coeff);
    } else {
        const auto packed = *reinterpret_cast<const unsigned long long*>(coeff);
#pragma unroll
        for (int n = 0; n < 4; ++n) weights[n] = __uint_as_float(static_cast<unsigned>(packed >> (16 * n)) << 16);
    }
    const T* streams = x + size_t(row) * 4 * channels + column;
    float acc[VEC]   = {};
#if defined(__gfx938__)
    constexpr bool kAiccCompiler = std::string_view(__clang_version__).find("/dcu-aicc/") != std::string_view::npos;
    if constexpr (kAiccCompiler && std::is_same_v<T, hip_bfloat16> && std::is_same_v<H, float>) {
        // Issue the four independent 16-byte loads before consuming their values.
        using Packet = float __attribute__((ext_vector_type(4)));
        Packet packets[4];
#    pragma unroll
        for (int n = 0; n < 4; ++n) { packets[n] = *reinterpret_cast<const Packet*>(streams + size_t(n) * channels); }
        asm volatile("" ::"v"(packets[0]), "v"(packets[1]), "v"(packets[2]), "v"(packets[3]));
#    pragma unroll
        for (int n = 0; n < 4; ++n) {
            const T* values = reinterpret_cast<const T*>(&packets[n]);
#    pragma unroll
            for (int i = 0; i < VEC; ++i) acc[i] += weights[n] * to_float(values[i]);
        }
        mhc_store16<T, VEC>(out + size_t(row) * channels + column, acc);
        return;
    }
#endif
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        float values[VEC];
        mhc_load16<T, VEC>(values, streams + size_t(n) * channels);
#pragma unroll
        for (int i = 0; i < VEC; ++i) acc[i] += weights[n] * values[i];
    }
    mhc_store16<T, VEC>(out + size_t(row) * channels + column, acc);
}

template<typename T, typename H, int VEC, int FIXED_N = 0>
__global__ void __launch_bounds__(256) h_aggregate_fwd_v3_kernel(const T* __restrict__ x, const H* __restrict__ h_pre,
                                                                 T* __restrict__ out, int SB, int runtime_N, int C) {
    const int N = FIXED_N ? FIXED_N : runtime_N;
    int sb      = blockIdx.x;
    if (sb >= SB) return;
    int tid = threadIdx.x;

    extern __shared__ float h_shared[];
    for (int n = tid; n < N; n += blockDim.x) h_shared[n] = to_float(h_pre[(size_t)sb * N + n]);
    __syncthreads();

    const int stride = blockDim.x * VEC;
    const T* x_base  = x + (size_t)sb * N * C;
    T* out_row       = out + (size_t)sb * C;
    // Vectorize the last partial CTA iteration; only a partial vector
    // needs scalar handling (launchers guarantee C % VEC == 0).
    const int tail0 = (C / VEC) * VEC;

    for (int c0 = tid * VEC; c0 < tail0; c0 += stride) {
        float acc[VEC];
#pragma unroll
        for (int v = 0; v < VEC; v++) acc[v] = 0.0f;
#pragma unroll
        for (int n = 0; n < N; n++) {
            float xv[VEC];
            mhc_load16<T, VEC>(xv, x_base + (size_t)n * C + c0);
            const float h = h_shared[n];
#pragma unroll
            for (int v = 0; v < VEC; v++) acc[v] += h * xv[v];
        }
        mhc_store16<T, VEC>(out_row + c0, acc);
    }
    // Scalar tail (C not a multiple of VEC).
    for (int c = tail0 + tid; c < C; c += blockDim.x) {
        float acc = 0.0f;
#pragma unroll
        for (int n = 0; n < N; n++) acc += h_shared[n] * to_float(x_base[(size_t)n * C + c]);
        out_row[c] = from_float<T>(acc);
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

template<class Implementation, typename T, typename H>
static bool launchHAggregateFwdTyped(hipStream_t stream, const void* x, const H* h_pre, void* aggregated, int batch,
                                     int num_streams, int channels) {
    if constexpr ((Implementation::kVectorized)) {
        constexpr int tile_width = 64 * (16 / sizeof(T));
        const bool aligned       = (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(aggregated)) % 16 == 0;
        if (num_streams == 4 && batch >= 1024 && batch <= 4 * 65535 && aligned &&
            reinterpret_cast<uintptr_t>(h_pre) % (4 * sizeof(H)) == 0) {
            hipLaunchKernelGGL((h_aggregate_fwd_wave_tile<T, H>),
                               dim3((channels - 1) / tile_width + 1, (batch + 3) / 4),
                               256,
                               0,
                               stream,
                               static_cast<const T*>(x),
                               h_pre,
                               static_cast<T*>(aggregated),
                               batch,
                               channels);
            return checkLaunch("HAggregateFwd");
        }
        constexpr int VEC = 16 / sizeof(T);
        if constexpr (std::is_same<T, hip_bfloat16>::value) {
            if (num_streams == 4) {
                hipLaunchKernelGGL((h_aggregate_fwd_v3_kernel<T, H, VEC, 4>),
                                   dim3(batch),
                                   256,
                                   4 * sizeof(float),
                                   stream,
                                   static_cast<const T*>(x),
                                   h_pre,
                                   static_cast<T*>(aggregated),
                                   batch,
                                   num_streams,
                                   channels);
                return checkLaunch("HAggregateFwd");
            }
        }
        hipLaunchKernelGGL((h_aggregate_fwd_v3_kernel<T, H, VEC>),
                           dim3(batch),
                           dim3(256),
                           num_streams * sizeof(float),
                           stream,
                           static_cast<const T*>(x),
                           h_pre,
                           static_cast<T*>(aggregated),
                           batch,
                           num_streams,
                           channels);
        return checkLaunch("HAggregateFwd");
    }

    constexpr int kTileChannels = 256;
    const dim3 grid(batch, (channels + kTileChannels - 1) / kTileChannels);
    hipLaunchKernelGGL((h_aggregate_fwd_v2_kernel<T, H>),
                       grid,
                       dim3(kTileChannels),
                       num_streams * static_cast<int>(sizeof(float)),
                       stream,
                       reinterpret_cast<const T*>(x),
                       h_pre,
                       reinterpret_cast<T*>(aggregated),
                       batch,
                       num_streams,
                       channels);
    return checkLaunch("HAggregateFwd");
}
}  // namespace

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {

template<class Implementation, FTrainDataType X_TYPE>
bool launchMixedFp32HAggregateFwd(hipStream_t stream, const void* x, const void* h_pre, void* aggregated,
                                  int batch_stride, int num_streams, int channels, FTrainDataType h_type) {
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_BF16) {
        if (h_type == FTRAIN_DATA_TYPE_BF16) {
            return launchHAggregateFwdTyped<Implementation, hip_bfloat16>(
                stream, x, static_cast<const hip_bfloat16*>(h_pre), aggregated, batch_stride, num_streams, channels);
        }
        return launchHAggregateFwdTyped<Implementation, hip_bfloat16>(
            stream, x, static_cast<const float*>(h_pre), aggregated, batch_stride, num_streams, channels);
    }
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_FP16) {
        return launchHAggregateFwdTyped<Implementation, __half>(
            stream, x, static_cast<const float*>(h_pre), aggregated, batch_stride, num_streams, channels);
    }
    return false;
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, X_TYPE)                                  \
    template bool launchMixedFp32HAggregateFwd<Implementation, X_TYPE>(hipStream_t stream, \
                                                                       const void* x,      \
                                                                       const void* h_pre,  \
                                                                       void* aggregated,   \
                                                                       int batch_stride,   \
                                                                       int num_streams,    \
                                                                       int channels,       \
                                                                       FTrainDataType h_type);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_0(Implementation)               \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_FP16); \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_BF16);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(MixedFp32HAggregateFwd);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(MixedFp32HAggregateFwdVectorized);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_0
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace mhc
}  // namespace ftrain
