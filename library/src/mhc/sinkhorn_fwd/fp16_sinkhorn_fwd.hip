// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/sinkhorn_fwd/fp16_sinkhorn_fwd.hpp"

template<typename T>
__device__ __forceinline__ float to_float(T v);
template<>
__device__ __forceinline__ float to_float(float v) {
    return v;
}
template<>
__device__ __forceinline__ float to_float(__half v) {
    return __half2float(v);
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
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}
template<>
__device__ __forceinline__ hip_bfloat16 from_float<hip_bfloat16>(float v) {
    return hip_bfloat16(v);
}

// Adapted from fused_mHC/csrc/sinkhorn.cu.

// A matrix occupies HC*HC lanes. The exchange masks preserve the FP32
// XOR reduction order and stay within each matrix.
template<int HC, int Delta>
__device__ __forceinline__ float sk_exchange(float value) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Delta < 4) {
        constexpr int quad = Delta == 1 ? 0xb1 : 0x4e;
        return __uint_as_float(static_cast<unsigned>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(__float_as_uint(value)), quad, 0xf, 0xf, false)));
    } else if constexpr (Delta < 32) {
        return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(value), 0x1f | (Delta << 10)));
    }
#endif
    return __shfl_xor(value, Delta, HC * HC);
}
template<int HC>
__device__ __forceinline__ float sk_row_sum(float value) {
    value += sk_exchange<HC, 1>(value);
    value += sk_exchange<HC, 2>(value);
    if constexpr (HC == 8) value += sk_exchange<HC, 4>(value);
    return value;
}
template<int HC>
__device__ __forceinline__ float sk_col_sum(float value) {
    value += sk_exchange<HC, HC>(value);
    value += sk_exchange<HC, 2 * HC>(value);
    if constexpr (HC == 8) value += sk_exchange<HC, 4 * HC>(value);
    return value;
}

// Bounded nonnegative states at the training epsilon keep all divisors
// normal. A Newton correction follows the hardware reciprocal.
template<bool Fast>
__device__ __forceinline__ float sk_inverse(float divisor) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Fast) {
        float inverse, residual;
        asm volatile("s_nop 0\nv_rcp_f32 %0, %2\n"
                     "v_fma_f32 %1, -%2, %0, 1.0\n"
                     "v_fmac_f32 %0, %1, %0\n"
                     : "=&v"(inverse), "=&v"(residual) : "v"(divisor));
        return inverse;
    }
#endif
    return 1.f / divisor;
}

template<bool Fast>
__device__ __forceinline__ float sk_normalize(float value, float sum) {
    if constexpr (Fast) return value * sk_inverse<true>(sum);
    return value / sum;
}

template<int HC, int ITERATIONS, bool Fast>
__device__ __forceinline__ float sk_wave_forward(float value, int iters, float eps) {
    const int count = ITERATIONS < 0 ? iters : ITERATIONS;
    // The first row normalization is the initial softmax.
    if (count > 0) value = sk_normalize<Fast>(value, sk_col_sum<HC>(value) + eps);
#pragma unroll 4
    for (int t = 1; t < count; ++t) {
        value = sk_normalize<Fast>(value, sk_row_sum<HC>(value) + eps);
        value = sk_normalize<Fast>(value, sk_col_sum<HC>(value) + eps);
    }
    return value;
}

template<typename T, int HC, int ITERATIONS>
__global__ void sinkhorn_wave_fwd(const T* input, T* output, float* init, int N, int iters, float eps) {
    constexpr int NE  = HC * HC;
    const int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int e       = threadIdx.x % NE;
    const int64_t b   = pos / NE;
    float v           = b < N ? to_float(input[pos]) : 0.f;
    float mx          = -INFINITY;
#pragma unroll
    for (int j = 0; j < HC; ++j) mx = fmaxf(mx, __shfl(v, (e / HC) * HC + j, NE));
    v = expf(v - mx);
    v = v / sk_row_sum<HC>(v) + eps;
    if (b < N) init[pos] = v;
    const bool safe = __all(eps == 1e-6f && v >= 0.f && v <= 1.f + eps);
    if (safe)
        v = sk_wave_forward<HC, ITERATIONS, true>(v, iters, eps);
    else
        v = sk_wave_forward<HC, ITERATIONS, false>(v, iters, eps);
    if (b < N) output[pos] = from_float<T>(v);
}

template<typename T>
static __global__ void sinkhorn_fwd_kernel(const T* __restrict__ input, T* __restrict__ output,
                                           float* __restrict__ M_init_out, int N_batch, int HC, int num_iters,
                                           float eps) {
    int bid = blockIdx.x;
    if (bid >= N_batch) return;

    int tid    = threadIdx.x;
    int ne     = HC * HC;
    int stride = ((ne + blockDim.x - 1) / blockDim.x) * blockDim.x;  // padded ne

    extern __shared__ float smem[];
    float* M   = smem;           // [stride]
    float* aux = smem + stride;  // [HC*3]: row_max, row_sum, col_sum

    float* row_max_buf = aux;
    float* row_sum_buf = aux + HC;
    float* col_sum_buf = aux + 2 * HC;

    // Load input into shared memory
    for (int i = tid; i < ne; i += blockDim.x) M[i] = to_float(input[(size_t)bid * ne + i]);
    __syncthreads();

    // --- softmax along rows ---
    if (tid < HC) {
        float mx = -INFINITY;
        for (int c = 0; c < HC; c++) {
            float v = M[tid * HC + c];
            if (v > mx) mx = v;
        }
        row_max_buf[tid] = mx;
    }
    __syncthreads();
    for (int i = tid; i < ne; i += blockDim.x) {
        int r = i / HC;
        M[i]  = expf(M[i] - row_max_buf[r]);
    }
    __syncthreads();
    if (tid < HC) {
        float s = 0.0f;
        for (int c = 0; c < HC; c++) s += M[tid * HC + c];
        row_sum_buf[tid] = s;
    }
    __syncthreads();
    // M = softmax_output + eps  (store as M_init)
    for (int i = tid; i < ne; i += blockDim.x) {
        int r = i / HC;
        M[i]  = M[i] / row_sum_buf[r] + eps;
    }
    __syncthreads();
    // Save M_init
    for (int i = tid; i < ne; i += blockDim.x) M_init_out[(size_t)bid * ne + i] = M[i];

    // --- Iterative row/col normalization ---
    for (int it = 0; it < num_iters; it++) {
        // Row normalization
        if (tid < HC) {
            float s = 0.0f;
            for (int c = 0; c < HC; c++) s += M[tid * HC + c];
            row_sum_buf[tid] = s;
        }
        __syncthreads();
        for (int i = tid; i < ne; i += blockDim.x) {
            int r = i / HC;
            if (it > 0) M[i] = M[i] / (row_sum_buf[r] + eps);
        }
        __syncthreads();

        // Column normalization
        if (tid < HC) {
            float s = 0.0f;
            for (int r = 0; r < HC; r++) s += M[r * HC + tid];
            col_sum_buf[tid] = s;
        }
        __syncthreads();
        for (int i = tid; i < ne; i += blockDim.x) {
            int c = i % HC;
            M[i]  = M[i] / (col_sum_buf[c] + eps);
        }
        __syncthreads();
    }

    // Store output
    for (int i = tid; i < ne; i += blockDim.x) output[(size_t)bid * ne + i] = from_float<T>(M[i]);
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

static int sinkhornSharedFwd(int size) {
    const int elements = size * size;
    const int stride   = ((elements + 255) / 256) * 256;
    return (stride + size * 3) * static_cast<int>(sizeof(float));
}

template<class Implementation, typename T, int SIZE, int ITERATIONS>
static bool launchSinkhornFwdTyped(hipStream_t stream, const void* logits, void* output, float* m_init, int batch,
                                   int size, int num_iterations, float eps) {
    // Preserve the original wave dispatch; short HC=4 batches use the CTA fallback.
    if constexpr (Implementation::kWave) {
        const int threads = size == 4 && batch < 1024 && num_iterations < 10 ? 16 : 256;
        const dim3 grid((static_cast<uint64_t>(batch) * size * size + threads - 1) / threads);
        constexpr int iterations = ITERATIONS > 0 ? ITERATIONS : -1;
        if constexpr (SIZE == 4) {
            hipLaunchKernelGGL((sinkhorn_wave_fwd<T, 4, iterations>),
                               grid,
                               dim3(threads),
                               0,
                               stream,
                               static_cast<const T*>(logits),
                               static_cast<T*>(output),
                               m_init,
                               batch,
                               num_iterations,
                               eps);
        } else {
            hipLaunchKernelGGL((sinkhorn_wave_fwd<T, 8, iterations>),
                               grid,
                               dim3(threads),
                               0,
                               stream,
                               static_cast<const T*>(logits),
                               static_cast<T*>(output),
                               m_init,
                               batch,
                               num_iterations,
                               eps);
        }
        return checkLaunch("SinkhornFwd");
    }
    int block_dim = std::min(256, size * size);
    if (block_dim < 1) { block_dim = 1; }
    hipLaunchKernelGGL((sinkhorn_fwd_kernel<T>),
                       dim3(batch),
                       dim3(block_dim),
                       sinkhornSharedFwd(size),
                       stream,
                       reinterpret_cast<const T*>(logits),
                       reinterpret_cast<T*>(output),
                       m_init,
                       batch,
                       size,
                       num_iterations,
                       eps);
    return checkLaunch("SinkhornFwd");
}
}  // namespace

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {

template<class Implementation, int SIZE, int ITERATIONS>
bool launchFp16SinkhornFwd(hipStream_t stream, const void* logits, void* output, float* m_init, int batch, int size,
                           int num_iterations, float eps) {
    return launchSinkhornFwdTyped<Implementation, __half, SIZE, ITERATIONS>(
        stream, logits, output, m_init, batch, size, num_iterations, eps);
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, SIZE, ITERATIONS)                           \
    template bool launchFp16SinkhornFwd<Implementation, SIZE, ITERATIONS>(hipStream_t stream, \
                                                                          const void* logits, \
                                                                          void* output,       \
                                                                          float* m_init,      \
                                                                          int batch,          \
                                                                          int size,           \
                                                                          int num_iterations, \
                                                                          float eps);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwd, 0, 0);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 4, 0);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 8, 0);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 4, 3);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 4, 5);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 4, 7);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 4, 10);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 4, 15);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 4, 20);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 8, 3);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 8, 5);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 8, 7);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 8, 10);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 8, 15);
FTRAIN_INSTANTIATE_LAUNCH(Fp16SinkhornFwdWave, 8, 20);
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace mhc
}  // namespace ftrain
