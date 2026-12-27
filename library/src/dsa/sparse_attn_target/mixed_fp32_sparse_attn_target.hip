// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>
#include <stdint.h>

#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/sparse_attn_target/mixed_fp32_sparse_attn_target.hpp"

#if FTRAIN_DSA_SUPPORTED_DEVICE
#    include <du_mma.h>
#endif

// DTK du_mma.h defines a non-inline host function; keep vendor fragments local.
namespace {
#include <du_mma.h>
}

namespace hip_dsa_numeric {
// Private mixed-storage conversion. Eight adjacent elements per thread avoid
// launching one CTA per 256 scalar elements. Alignment and tail handling
// stay inside this fixed kernel, so execution never selects a cast by shape.
template<typename Source, typename Destination>
static __global__ void storage_cast_vector(const Source* source, Destination* destination, uint64_t elements) {
    const uint64_t index = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (index + 8 <= elements &&
        ((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination)) & 15) == 0) {
        alignas(16) Source input[8];
        alignas(16) Destination output[8];
#pragma unroll
        for (int offset = 0; offset < sizeof(input); offset += 16) {
            *reinterpret_cast<uint4*>(reinterpret_cast<char*>(input) + offset) =
                *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(source + index) + offset);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) output[i] = static_cast<Destination>(static_cast<float>(input[i]));
#pragma unroll
        for (int offset = 0; offset < sizeof(output); offset += 16) {
            *reinterpret_cast<uint4*>(reinterpret_cast<char*>(destination + index) + offset) =
                *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(output) + offset);
        }
    } else {
        for (int i = 0; i < 8 && index + i < elements; ++i)
            destination[index + i] = static_cast<Destination>(static_cast<float>(source[index + i]));
    }
}

template<typename Source, typename Destination>
static inline void launch_vector_cast(const void* source, void* destination, uint64_t elements, hipStream_t stream) {
    hipLaunchKernelGGL((storage_cast_vector<Source, Destination>),
                       dim3((elements + 2047) / 2048),
                       dim3(256),
                       0,
                       stream,
                       static_cast<const Source*>(source),
                       static_cast<Destination*>(destination),
                       elements);
}

// Small counter/accumulator resets are cheaper as a stream-ordered kernel
// than a graph memcpy/memset node. Large or byte-aligned regions keep HIP's memset.
static __global__ void zero_workspace_words(uint32_t* memory, uint64_t words) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words) memory[i] = 0;
}
static inline hipError_t zero_workspace(void* memory, uint64_t bytes, hipStream_t stream) {
    if (bytes == 0) return hipSuccess;
    if (bytes <= 65536 && bytes % 4 == 0 && (reinterpret_cast<uintptr_t>(memory) & 3) == 0) {
        hipLaunchKernelGGL(zero_workspace_words,
                           dim3((bytes + 1023) / 1024),
                           dim3(256),
                           0,
                           stream,
                           static_cast<uint32_t*>(memory),
                           bytes / 4);
        return hipGetLastError();
    }
    return hipMemsetAsync(memory, 0, bytes, stream);
}

}  // namespace hip_dsa_numeric

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

template<typename T>
__device__ __forceinline__ static float dsa_to_float(T value) {
    return static_cast<float>(value);
}

template<>
__device__ __forceinline__ float dsa_to_float<float>(float value) {
    return value;
}

template<>
__device__ __forceinline__ float dsa_to_float<__half>(__half value) {
    return __half2float(value);
}

template<>
__device__ __forceinline__ float dsa_to_float<__hip_bfloat16>(__hip_bfloat16 value) {
    return __bfloat162float(value);
}

template<typename T>
__device__ __forceinline__ static T dsa_from_float(float value) {
    return static_cast<T>(value);
}

template<>
__device__ __forceinline__ float dsa_from_float<float>(float value) {
    return value;
}

template<>
__device__ __forceinline__ __half dsa_from_float<__half>(float value) {
    return __float2half(value);
}

template<>
__device__ __forceinline__ __hip_bfloat16 dsa_from_float<__hip_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template<typename Compute>
struct DsaMmacTraits {
    static constexpr int k = sizeof(Compute) == 4 ? 8 : 16;
#if defined(__gfx92a__) || defined(__gfx946__) || defined(__gfx948__)
    // The launched tile dimensions use k on every architecture.
    static constexpr int device_k = sizeof(Compute) == sizeof(float) ? 4 : k;
#else
    static constexpr int device_k = k;
#endif
    static constexpr int vector_elements = 16 / sizeof(Compute);
    static constexpr int dense_dchunk    = sizeof(Compute) == 4 ? 64 : 128;
    static constexpr int sparse_chunk    = sizeof(Compute) == 4 ? 16 : 32;
};

template<typename Compute>
__device__ __forceinline__ static Compute dsa_load_as(const void* data, size_t index) {
    return reinterpret_cast<const Compute*>(data)[index];
}

template<typename Compute>
__device__ __forceinline__ static float dsa_load_compute_float(const void* data, size_t index) {
    return dsa_to_float(dsa_load_as<Compute>(data, index));
}

template<typename Compute, int Count>
__device__ __forceinline__ static void dsa_copy_as(Compute* dst, const void* src, size_t index) {
    constexpr int bytes = Count * sizeof(Compute);
    if constexpr (bytes == 16) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(reinterpret_cast<const Compute*>(src) + index);
    } else if constexpr (bytes == 8) {
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(reinterpret_cast<const Compute*>(src) + index);
    } else {
#pragma unroll
        for (int i = 0; i < Count; ++i) { dst[i] = reinterpret_cast<const Compute*>(src)[index + i]; }
    }
}

#define SPARSE_NWARPS 4
#define SPARSE_CHUNK 16
#define SPARSE_CSLICE 256

namespace hip_dsa_mla64 {
using bf = __hip_bfloat16;
#if FTRAIN_DSA_SUPPORTED_DEVICE
using namespace du::dumma;

using Desc = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ static void ld(Desc desc, int off, bf* dst) {
    asm volatile(
        "s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 " "offen lds" ::"v"(off),
        "s"((unsigned)(size_t)dst),
        "s"(desc)
        : "m0", "memory");
}
#endif
}  // namespace hip_dsa_mla64

namespace {}  // namespace

namespace {
using KernelStorage = float;
}  // namespace

// Adapted from fused_dsa/hip_dsa/kernels/sparse_attn_target.hip.

namespace hip_dsa_target64 {
using namespace hip_dsa_mla64;
#if FTRAIN_DSA_SUPPORTED_DEVICE

#else

#endif
}  // namespace hip_dsa_target64

// Adapted from fused_dsa/hip_dsa/kernels/sparse_mmac.hip.

#if FTRAIN_DSA_SUPPORTED_DEVICE

using namespace du::dumma;

template<int MODE>
static __global__ void __launch_bounds__(256)
    mixed_fp32_sparse_attn_target_kernel(const void* __restrict__ q, const void* __restrict__ k,
                                         const void* __restrict__ w, const float* __restrict__ lse,
                                         const int* __restrict__ idxs, float* __restrict__ raw,
                                         int* __restrict__ row_count, int n_slices, int B, int Sq, int Sk, int Hq,
                                         int D, int topk, float scale, bool topk_indices_global) {
    constexpr int KFRAG  = DsaMmacTraits<KernelStorage>::device_k;
    constexpr int DCHUNK = DsaMmacTraits<KernelStorage>::dense_dchunk;
    constexpr int VEC    = DsaMmacTraits<KernelStorage>::vector_elements;
    constexpr int PAD    = sizeof(KernelStorage) == 4 ? 10 : 2;
    constexpr int LD     = DCHUNK + PAD;

    const int row     = blockIdx.x;
    const int slice   = blockIdx.y;
    const int b       = row / Sq;
    const int lane    = threadIdx.x & 63;
    const int warp    = threadIdx.x >> 6;
    const int local_h = warp * 16 + (lane & 15);
    const int t0      = slice * SPARSE_CSLICE;
    const int ck_all  = min(SPARSE_CSLICE, topk - t0);

    extern __shared__ char smem_raw[];
    KernelStorage* q_lds = reinterpret_cast<KernelStorage*>(smem_raw);  // [64][LD]
    KernelStorage* k_lds = q_lds + (size_t)64 * LD;                     // [32][LD]
    int* idx_lds         = reinterpret_cast<int*>(k_lds + (size_t)SPARSE_CHUNK * LD);
    float* score         = reinterpret_cast<float*>(idx_lds + SPARSE_CSLICE);

    for (int t = threadIdx.x; t < ck_all; t += 256) {
        idx_lds[t] = idxs[(size_t)row * topk + t0 + t];
        score[t]   = 0.0f;
    }
    __syncthreads();

    const int n_hpass = (Hq + 63) / 64;
    for (int hp = 0; hp < n_hpass; ++hp) {
        const int head = hp * 64 + local_h;
        float head_a;
        if constexpr (MODE == 1) {
            head_a = head < Hq ? lse[(size_t)row * Hq + head] : INFINITY;
        } else {
            head_a = head < Hq ? dsa_load_compute_float<KernelStorage>(w, (size_t)row * Hq + head) : 0.0f;
        }

        for (int chunk = 0; chunk < ck_all; chunk += SPARSE_CHUNK) {
            int ck = ck_all - chunk;
            if (ck > SPARSE_CHUNK) ck = SPARSE_CHUNK;
            const int ntiles = (ck + 15) >> 4;
            DUFragment<accumulator, 16, 16, KFRAG, float> acc[2];
#    pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                if (nt < ntiles) du_fill_fragment(acc[nt], 0.0f);

            for (int d0 = 0; d0 < D; d0 += DCHUNK) {
                int dc = D - d0;
                if (dc > DCHUNK) dc = DCHUNK;
                for (int i = threadIdx.x; i < (64 + SPARSE_CHUNK) * LD; i += 256) {
                    if (i < 64 * LD)
                        q_lds[i] = dsa_from_float<KernelStorage>(0.0f);
                    else
                        k_lds[i - 64 * LD] = dsa_from_float<KernelStorage>(0.0f);
                }
                __syncthreads();

                const int qv = CEIL_DIV(dc, VEC);
                for (int u = threadIdx.x; u < 64 * qv; u += 256) {
                    const int lh     = u / qv;
                    const int dv     = (u % qv) * VEC;
                    const int gh     = hp * 64 + lh;
                    const size_t src = ((size_t)row * Hq + gh) * D + d0 + dv;
                    if (gh < Hq && dv + VEC <= dc) {
                        dsa_copy_as<KernelStorage, VEC>(q_lds + (size_t)lh * LD + dv, q, src);
                    } else if (gh < Hq && dv < dc) {
                        for (int e = 0; e < VEC && dv + e < dc; ++e)
                            q_lds[(size_t)lh * LD + dv + e] = dsa_load_as<KernelStorage>(q, src + e);
                    }
                }

                const int kv = CEIL_DIV(dc, VEC);
                for (int u = threadIdx.x; u < ck * kv; u += 256) {
                    const int kr = u / kv;
                    const int dv = (u % kv) * VEC;
                    int idx      = idx_lds[chunk + kr];
                    if (idx < 0 || idx >= (topk_indices_global ? B * Sk : Sk)) idx = 0;
                    const size_t src = ((size_t)(topk_indices_global ? 0 : b) * Sk + idx) * D + d0 + dv;
                    if (dv + VEC <= dc) {
                        dsa_copy_as<KernelStorage, VEC>(k_lds + (size_t)kr * LD + dv, k, src);
                    } else if (dv < dc) {
                        for (int e = 0; e < VEC && dv + e < dc; ++e)
                            k_lds[(size_t)kr * LD + dv + e] = dsa_load_as<KernelStorage>(k, src + e);
                    }
                }
                __syncthreads();

                for (int kk = 0; kk < dc; kk += KFRAG) {
                    DUFragment<matrix_a, 16, 16, KFRAG, KernelStorage, row_major> afr;
                    du_load_matrix_sync(afr, q_lds + (size_t)(warp * 16) * LD + kk, LD);
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        if (nt < ntiles) {
                            DUFragment<matrix_b, 16, 16, KFRAG, KernelStorage, col_major> bfr;
                            du_load_matrix_sync(bfr, k_lds + (size_t)(nt * 16) * LD + kk, LD);
                            du_mma_sync(acc[nt], afr, bfr, acc[nt]);
                        }
                    }
                }
                __syncthreads();
            }

#    pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                if (nt < ntiles) {
                    float v0, v1, v2, v3;
                    if constexpr (MODE == 1) {
                        v0 = expf(acc[nt].x[0] * scale - head_a);
                        v1 = expf(acc[nt].x[1] * scale - head_a);
                        v2 = expf(acc[nt].x[2] * scale - head_a);
                        v3 = expf(acc[nt].x[3] * scale - head_a);
                    } else {
                        const float d0 = acc[nt].x[0] * scale;
                        const float d1 = acc[nt].x[1] * scale;
                        const float d2 = acc[nt].x[2] * scale;
                        const float d3 = acc[nt].x[3] * scale;
                        v0             = (d0 > 0.0f ? d0 : 0.0f) * head_a;
                        v1             = (d1 > 0.0f ? d1 : 0.0f) * head_a;
                        v2             = (d2 > 0.0f ? d2 : 0.0f) * head_a;
                        v3             = (d3 > 0.0f ? d3 : 0.0f) * head_a;
                    }
#    pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        v0 += __shfl_xor(v0, off);
                        v1 += __shfl_xor(v1, off);
                        v2 += __shfl_xor(v2, off);
                        v3 += __shfl_xor(v3, off);
                    }
                    if ((lane & 15) == 0) {
                        const int g   = lane >> 4;
                        const int col = chunk + nt * 16 + g;
                        if (col < chunk + ck) atomicAdd(score + col, v0);
                        if (col + 4 < chunk + ck) atomicAdd(score + col + 4, v1);
                        if (col + 8 < chunk + ck) atomicAdd(score + col + 8, v2);
                        if (col + 12 < chunk + ck) atomicAdd(score + col + 12, v3);
                    }
                }
            __syncthreads();
        }
    }

    for (int t = threadIdx.x; t < ck_all; t += 256) {
        const int idx = idx_lds[t];
        float v       = score[t];
        if (idx < 0 || idx >= (topk_indices_global ? B * Sk : Sk)) v = MODE == 0 ? -INFINITY : 0.0f;
        raw[(size_t)row * topk + t0 + t] = v;
    }

    __threadfence();
    __syncthreads();
    __shared__ int last_block;
    if (threadIdx.x == 0) last_block = atomicAdd(row_count + row, 1) == n_slices - 1;
    __syncthreads();
    if (last_block) {
        float* rrow = raw + (size_t)row * topk;
        __shared__ float norm_red[256];
        if constexpr (MODE == 1) {
            float sum = 0.0f;
            for (int t = threadIdx.x; t < topk; t += 256) sum += rrow[t];
            norm_red[threadIdx.x] = sum;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (threadIdx.x < st) norm_red[threadIdx.x] += norm_red[threadIdx.x + st];
                __syncthreads();
            }
            {
                const float denom = isnan(norm_red[0]) ? norm_red[0] : fmaxf(norm_red[0], 1e-12f);
                const float inv   = 1.0f / denom;
                for (int t = threadIdx.x; t < topk; t += 256) rrow[t] *= inv;
            }
        } else {
            float mx = -INFINITY;
            for (int t = threadIdx.x; t < topk; t += 256) mx = fmaxf(mx, rrow[t]);
            norm_red[threadIdx.x] = mx;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (threadIdx.x < st) norm_red[threadIdx.x] = fmaxf(norm_red[threadIdx.x], norm_red[threadIdx.x + st]);
                __syncthreads();
            }
            mx = norm_red[0];
            // Every wave must consume the maximum before the buffer is reused for the sum.
            __syncthreads();
            float sum = 0.0f;
            for (int t = threadIdx.x; t < topk; t += 256) {
                const float e  = (mx == -INFINITY ? 0.0f : expf(rrow[t] - mx));
                rrow[t]        = e;
                sum           += e;
            }
            norm_red[threadIdx.x] = sum;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (threadIdx.x < st) norm_red[threadIdx.x] += norm_red[threadIdx.x + st];
                __syncthreads();
            }
            const float inv = 1.0f / (norm_red[0] + 1e-30f);
            for (int t = threadIdx.x; t < topk; t += 256) rrow[t] *= inv;
        }
    }
}

#else  // gfx906 / gfx926: no MMAC intrinsics — never launched at runtime.

template<int MODE>
static __global__ void __launch_bounds__(256)
    mixed_fp32_sparse_attn_target_kernel(const void*, const void*, const void*, const float*, const int*, float*, int*,
                                         int, int, int, int, int, int, int, float, bool) {}

#endif  // supported gfx archs

static inline size_t sparse_mmac_dtype_shm() {
    constexpr int dchunk = DsaMmacTraits<KernelStorage>::dense_dchunk;
    constexpr int pad    = sizeof(KernelStorage) == 4 ? 10 : 2;
    constexpr int ld     = dchunk + pad;
    return (size_t)(64 + SPARSE_CHUNK) * ld * sizeof(KernelStorage) +
           (size_t)SPARSE_CSLICE * (sizeof(int) + sizeof(float));
}

namespace ftrain {
namespace dsa {
namespace {
template<int MODE>
static inline bool launch_sparse_gather_mmac_dtype(hipStream_t stream, const void* q, const void* k, const void* w,
                                                   const float* lse, const int* topk_idxs, float* raw, int* row_count,
                                                   int B, int Sq, int Sk, int Hq, int D, int topk, float scale,
                                                   bool topk_indices_global);
template<int MODE>
static bool launch_sparse_gather_mmac(hipStream_t stream, const void* q, const void* k, const void* w, const float* lse,
                                      const int* topk_idxs, float* raw, int* row_count, int B, int Sq, int Sk, int Hq,
                                      int D, int topk, float scale, bool topk_indices_global);

template<int MODE>
static inline bool launch_sparse_gather_mmac_dtype(hipStream_t stream, const void* q, const void* k, const void* w,
                                                   const float* lse, const int* topk_idxs, float* raw, int* row_count,
                                                   int B, int Sq, int Sk, int Hq, int D, int topk, float scale,
                                                   bool topk_indices_global) {
    const int n_rows   = B * Sq;
    const int n_slices = CEIL_DIV(topk, SPARSE_CSLICE);
    hipLaunchKernelGGL((mixed_fp32_sparse_attn_target_kernel<MODE>),
                       dim3(n_rows, n_slices),
                       256,
                       sparse_mmac_dtype_shm(),
                       stream,
                       q,
                       k,
                       w,
                       lse,
                       topk_idxs,
                       raw,
                       row_count,
                       n_slices,
                       B,
                       Sq,
                       Sk,
                       Hq,
                       D,
                       topk,
                       scale,
                       topk_indices_global);
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "mixed_fp32_sparse_attn_target HIP call failed: %s",
                         hipGetErrorString(status));
        }
    }
    return true;
}

template<int MODE>
static bool launch_sparse_gather_mmac(hipStream_t stream, const void* q, const void* k, const void* w, const float* lse,
                                      const int* topk_idxs, float* raw, int* row_count, int B, int Sq, int Sk, int Hq,
                                      int D, int topk, float scale, bool topk_indices_global) {
    int n_rows   = B * Sq;
    int n_slices = (topk + SPARSE_CSLICE - 1) / SPARSE_CSLICE;
    {
        {
            return launch_sparse_gather_mmac_dtype<MODE>(
                stream, q, k, w, lse, topk_idxs, raw, row_count, B, Sq, Sk, Hq, D, topk, scale, topk_indices_global);
        }
    }
}

static bool launch_sparse_attn_target_mmac(hipStream_t stream, const void* q, const void* k, const float* lse,
                                           const int* topk_idxs, float* raw, int* row_count, int B, int Sq, int Sk,
                                           int Hq, int D, int topk, float softmax_scale, bool topk_indices_global) {
    // The binding owns a fresh, zeroed counter for this in-flight call.
    return launch_sparse_gather_mmac<1>(stream,
                                        q,
                                        k,
                                        nullptr,
                                        lse,
                                        topk_idxs,
                                        raw,
                                        row_count,
                                        B,
                                        Sq,
                                        Sk,
                                        Hq,
                                        D,
                                        topk,
                                        softmax_scale,
                                        topk_indices_global);
}

static bool launch_sparse_attn_target(hipStream_t stream, const void* q, const void* k, const float* lse,
                                      const int* topk_idxs, float* target, int* row_count, int B, int Sq, int Sk,
                                      int Hq, int D, int topk, float softmax_scale, bool topk_indices_global) {
    // Fused MMAC gather-GEMM path (tensor core) only; no non-fused fallback.
    // Hq may exceed 64 and D may be 512 (DSv4-flash/pro): the dispatcher picks
    // the LDS-Q kernel or the global-A kernel variant as the shape requires.

    if (!launch_sparse_attn_target_mmac(stream,
                                        q,
                                        k,
                                        lse,
                                        topk_idxs,
                                        target,
                                        row_count,
                                        B,
                                        Sq,
                                        Sk,
                                        Hq,
                                        D,
                                        topk,
                                        softmax_scale,
                                        topk_indices_global)) {
        return false;
    }
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "mixed_fp32_sparse_attn_target HIP call failed: %s",
                         hipGetErrorString(status));
        }
    }
    return true;
}
}  // namespace

bool launchMixedFp32SparseAttnTarget(hipStream_t stream, const void* q, const void* k, const float* lse,
                                     const int* topk_indices, float* target, int* row_count, int batch,
                                     int query_length, int key_length, int query_heads, int head_dim,
                                     int selection_width, float softmax_scale, bool topk_indices_global) {
    return launch_sparse_attn_target(stream,
                                     q,
                                     k,
                                     lse,
                                     topk_indices,
                                     target,
                                     row_count,
                                     batch,
                                     query_length,
                                     key_length,
                                     query_heads,
                                     head_dim,
                                     selection_width,
                                     softmax_scale,
                                     topk_indices_global);
}

void mixedFp32SparseAttnTargetZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes) {
    if (bytes == 0) { return; }
    const hipError_t status = hip_dsa_numeric::zero_workspace(memory, bytes, stream);
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "Workspace zero-fill failed: %s", hipGetErrorString(status));
    }
}

}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {

void launchMixedFp32SparseAttnTargetCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                   hipStream_t stream) {
    hip_dsa_numeric::launch_vector_cast<hip_bfloat16, float>(source, destination, elements, stream);
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "storage conversion launch failed: %s", hipGetErrorString(status));
    }
}

void launchMixedFp32SparseAttnTargetCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                   hipStream_t stream) {
    hip_dsa_numeric::launch_vector_cast<__half, float>(source, destination, elements, stream);
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "storage conversion launch failed: %s", hipGetErrorString(status));
    }
}

void launchMixedFp32SparseAttnTargetCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                                   hipStream_t stream) {
    hip_dsa_numeric::launch_vector_cast<float, hip_bfloat16>(source, destination, elements, stream);
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "storage conversion launch failed: %s", hipGetErrorString(status));
    }
}

void launchMixedFp32SparseAttnTargetCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                                   hipStream_t stream) {
    hip_dsa_numeric::launch_vector_cast<float, __half>(source, destination, elements, stream);
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "storage conversion launch failed: %s", hipGetErrorString(status));
    }
}

}  // namespace dsa
}  // namespace ftrain
