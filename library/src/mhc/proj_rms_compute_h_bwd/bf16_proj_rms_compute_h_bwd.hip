// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/mmac_device.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/bf16_proj_rms_compute_h_bwd.hpp"

#if defined(__gfx936__) || defined(__gfx938__)
#    include <du_mma.h>
#endif

// One wave owns an output and uses a fixed tree for every launch.
static __global__ void proj_rms_ch_finish_scalars(const float* bias_partials, const float* alpha_partials,
                                                  float* grad_bias, float* grad_alpha, int tiles, int N, int n) {
    const int out         = blockIdx.x;
    const int lane        = threadIdx.x;
    const bool bias       = out < N;
    const int group       = out - N;
    const int first       = bias ? out : group * n;
    const int width       = bias ? 1 : (group == 2 ? N - first : n);
    const float* partials = bias ? bias_partials : alpha_partials;
    float sum             = 0.0f;
    if (N == 24 && n == 4) {
        // The GLM mapping has fixed group widths. Compile each integer
        // quotient/remainder into a shift and mask, keeping the summation
        // and wave reduction in exactly the same order.
        const auto reduce = [&](auto width_tag) {
            constexpr unsigned W = decltype(width_tag)::value;
            float partial        = 0.0f;
            for (unsigned i = lane; i < unsigned(tiles) * W; i += 64)
                partial += partials[size_t(i / W) * 24 + first + i % W];
            return partial;
        };
        if (bias)
            sum = reduce(std::integral_constant<unsigned, 1>{});
        else if (group < 2)
            sum = reduce(std::integral_constant<unsigned, 4>{});
        else
            sum = reduce(std::integral_constant<unsigned, 16>{});
    } else {
        for (size_t i = lane; i < (size_t)tiles * width; i += 64) sum += partials[(i / width) * N + first + i % width];
    }

#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset, 64);

    if (lane == 0) {
        if (bias)
            grad_bias[out] = sum;
        else
            grad_alpha[group] = sum;
    }
}

namespace hip_dsa_numeric {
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

static inline bool proj_rms_mma_supported() {
    const std::string& arch = ftrain::currentDevice().arch;
    return arch == "gfx936" || arch == "gfx938";
}

// Adapted from the fused_dsa/fused_mHC kernel implementations.

// Adapted from fused_mHC/csrc/fused_mhc_proj_rms_mma.cu.

#define PRMS_THREADS 256
#define PRMS_MTILE 64  // M rows per block (4 warps x 16 rows)
#define PRMS_NPAD 32   // N padded to a 16-multiple, capped at 32

// Per-dtype config: fp16/bf16 use 16x16x16 MMAC, fp32 uses 16x16x8.
template<typename T>
struct PrmsCfg {
    static constexpr int kfrag  = (sizeof(T) == 2) ? 16 : 8;
    static constexpr int kchunk = (sizeof(T) == 2) ? 128 : 64;  // fwd K chunk
    static constexpr int kld    = kchunk + 8;
    static constexpr int veclen = (sizeof(T) == 2) ? 8 : 4;  // vector copy width
};

// ---------------------------------------------------------------------------
// Device helpers (dtype conversion / vectorized staging)
// ---------------------------------------------------------------------------
template<typename T>
__device__ __forceinline__ float prms_to_float(T v);
template<>
__device__ __forceinline__ float prms_to_float(float v) {
    return v;
}
template<>
__device__ __forceinline__ float prms_to_float(__half v) {
    return __half2float(v);
}
template<>
__device__ __forceinline__ float prms_to_float(__hip_bfloat16 v) {
    return __bfloat162float(v);
}

template<typename T>
__device__ __forceinline__ T prms_from_float(float v);
template<>
__device__ __forceinline__ float prms_from_float(float v) {
    return v;
}
template<>
__device__ __forceinline__ __half prms_from_float<__half>(float v) {
    return __float2half(v);
}
template<>
__device__ __forceinline__ __hip_bfloat16 prms_from_float<__hip_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template<typename T>
__device__ __forceinline__ T prms_zero();
template<>
__device__ __forceinline__ float prms_zero<float>() {
    return 0.0f;
}
template<>
__device__ __forceinline__ __half prms_zero<__half>() {
    return __float2half(0.0f);
}
template<>
__device__ __forceinline__ __hip_bfloat16 prms_zero<__hip_bfloat16>() {
    return __float2bfloat16(0.0f);
}

// Coalesced 16-byte copy of VECLEN elements (8x fp16/bf16 or 4x fp32).
template<typename T>
__device__ __forceinline__ void prms_copy_vec(T* dst, const T* src) {
    if constexpr (sizeof(T) == 4) {
        *(float4*)dst = *(const float4*)src;
    } else {
        ((float2*)dst)[0] = ((const float2*)src)[0];
        ((float2*)dst)[1] = ((const float2*)src)[1];
    }
}

template<typename Dst, typename Src>
__device__ __forceinline__ Dst prms_convert(Src v) {
    if constexpr (std::is_same<Dst, Src>::value) {
        return v;
    } else {
        return prms_from_float<Dst>(prms_to_float(v));
    }
}

template<typename Compute, typename Src>
__device__ __forceinline__ float prms_to_compute_float(Src v) {
    return prms_to_float(prms_convert<Compute>(v));
}

template<typename Dst, typename Src, int VEC>
__device__ __forceinline__ void prms_copy_convert_vec(Dst* dst, const Src* src) {
    if constexpr (std::is_same<Dst, Src>::value) {
        prms_copy_vec<Dst>(dst, src);
    } else {
#pragma unroll
        for (int i = 0; i < VEC; i++) dst[i] = prms_convert<Dst>(src[i]);
    }
}

template<typename T, int VEC>
__device__ __forceinline__ void prms_load_vec(float* out, const T* src) {
    if constexpr (sizeof(T) == 4 && VEC == 4) {
        float4 v = *(const float4*)src;
        out[0]   = v.x;
        out[1]   = v.y;
        out[2]   = v.z;
        out[3]   = v.w;
    } else if constexpr (sizeof(T) == 2 && VEC == 8) {
        float4 v   = *(const float4*)src;
        const T* p = (const T*)&v;
#pragma unroll
        for (int i = 0; i < 8; i++) out[i] = prms_to_float(p[i]);
    } else {
#pragma unroll
        for (int i = 0; i < VEC; i++) out[i] = prms_to_float(src[i]);
    }
}

template<typename T, int VEC>
__device__ __forceinline__ void prms_store_vec(T* dst, const float* src) {
    if constexpr (sizeof(T) == 4 && VEC == 4) {
        *(float4*)dst = make_float4(src[0], src[1], src[2], src[3]);
    } else if constexpr (sizeof(T) == 2 && VEC == 8) {
        float4 r;
        T* p = (T*)&r;
#pragma unroll
        for (int i = 0; i < 8; i++) p[i] = prms_from_float<T>(src[i]);
        *(float4*)dst = r;
    } else {
#pragma unroll
        for (int i = 0; i < VEC; i++) dst[i] = prms_from_float<T>(src[i]);
    }
}

// ===========================================================================
// Backward portable fallback (MODE 1, any N/K, 16x16 block semantics).
// The fast path is proj_rms_bwd_fused_mma_kernel below (MMAC grad_w + FMA
// grad_x in one launch).  This kernel keeps MODE == 1 for unsupported
// shapes only.
// ===========================================================================

// ===========================================================================
// Fused Proj_RMS + compute_h  (mHC HyperConnection::compute_mappings)
//
//   r      = |x|_2 / sqrt(K)            (raw norm: no eps, NOT reciprocal)
//   h      = proj * alpha / (r + eps) + bias
//   h_pre  = sigmoid(h[:, :n]) + compute_h_eps
//   h_post = sigmoid(h[:, n:2n]) * 2
//   h_res  = h[:, 2n:]
// alpha = concat(alpha_pre.expand(n), alpha_post.expand(n),
//                alpha_res.expand(N - 2n)).
//
// Mirrors Megatron's ``_torch_proj_rms_compute_h`` / ``CutileProjRmsComputeH``
// exactly, including the ``r`` convention (which differs from ``proj_rms``).
//
// Forward fuses the mapping epilogue into the projection pass. Backward
// prepares FP32 score gradients and reductions, then computes grad_x/grad_w
// on the current stream without cross-CTA spinning.
// ===========================================================================

// dh for compute_h column c of row ``row`` — the chain of the activation:
//   h_pre  = sigmoid(h) + compute_h_eps  -> dh = g_h_pre * sig*(1-sig), sig = h_pre - compute_h_eps
//   h_post = 2*sigmoid(h)                -> dh = g_h_post * 2*sig*(1-sig), sig = h_post/2
//   h_res  = h                           -> dh = g_h_res
template<typename T>
__device__ __forceinline__ float prms_ch_dh(int c, int row, int n, int nres, const T* __restrict__ grad_h_pre,
                                            const T* __restrict__ grad_h_post, const T* __restrict__ grad_h_res,
                                            const T* __restrict__ h_pre, const T* __restrict__ h_post,
                                            float compute_h_eps) {
    if (c < n) {
        const float sig = prms_to_float(h_pre[(size_t)row * n + c]) - compute_h_eps;
        return prms_to_float(grad_h_pre[(size_t)row * n + c]) * sig * (1.0f - sig);
    } else if (c < 2 * n) {
        const int cn    = c - n;
        const float sig = prms_to_float(h_post[(size_t)row * n + cn]) * 0.5f;
        return prms_to_float(grad_h_post[(size_t)row * n + cn]) * 2.0f * sig * (1.0f - sig);
    } else {
        return prms_to_float(grad_h_res[(size_t)row * nres + (c - 2 * n)]);
    }
}

#if defined(__gfx936__) || defined(__gfx938__)

#    include <du_mma.h>
using namespace du::dumma;

// ===========================================================================
// Forward v2 (compute_h): one block per 64-row M tile with ALL n-tiles fused
// into the same block (N <= 32 -> at most 2 tiles of 16).  Grid is 1D
// (M/64,).  Compared with proj_rms_fwd_mma_kernel_impl:
//   * the A (x) tile is loaded once per kk and shared by every n-tile, and
//     the per-row norm (frag_sq) is accumulated once per block instead of
//     once per n-tile -> ~2x less LDS traffic + norm work for N in (16,32];
//   * the LDS K-stride is padded to a conflict-free value for the 8B MMA
//     fragment loads (KLD % 32 == 10 for fp32 / == 2 for fp16/bf16), so the
//     matrix_a/matrix_b loads have no bank conflicts;
//   * LDS tiles are written with 8B vector stores (KLD no longer forces a
//     16B row stride), keeping the staging fully vectorized.
// The epilogue (r = norm/sqrt(K), sigmoid h_pre/h_post, h_res) is fused in
// the same single launch.  Only used when ksplit == 1 (no split-K).
// ===========================================================================

// ===========================================================================
// Forward: SINGLE fused kernel — proj = x @ w^T and r = 1/(|x|_2/sqrt(K)+eps).
// Grid: (ceil(M/64), n_tiles), block: 256 threads; warp w owns M rows
// [w*16, w*16+16); block y owns n-tile [nt*16, nt*16+16).
// LDS: x tile [64][KLD] + weight tile [16][KLD]; K streamed in chunks.
// Loop optimization: global staging is software-pipelined (loads for the
// next K chunk are issued into registers before the current chunk's MMAs,
// hiding LDS/global latency even with few blocks), the kk MMAC loop is fully
// unrolled, and the n-tile grid split gives 2x more blocks for N > 16 while
// halving the weight LDS tile.
// ===========================================================================

// ===========================================================================
// Backward FAST path — SINGLE fused kernel: grad_w + grad_x in ONE launch.
// Grid (1D): [0, nbw) = grad_w MMAC blocks, [nbw, nbw+nbx) = grad_x blocks.
//
// grad_w[n,k] = sum_m grad_proj[m,n] * x[m,k]:
//   one block owns 16 n-rows x 64 k-cols (4 warps, one 16k slice each);
//   M is streamed as the MMA contraction dim in 64/32-row steps.  Four
//   independent MMA accumulators (one per m sub-tile) keep the MFMA chains
//   short and are summed once at the end — the full-M reduction lives inside
//   the accumulators, so there are no partials, no atomics, no second kernel.
//   gp^T is staged once per step (shared by all warps); x^T is staged per
//   warp with 16B vectorized, fully-coalesced global reads (transposed in
//   LDS).  The LDS tiles are double-buffered so the next step's global
//   latency overlaps the current step's MMAs (1 barrier per step).
//
// grad_x[m,k] = sum_n grad_proj[m,n] * w[n,k] + grad_r*dr/dx:
//   blocks cover MB_X=32 rows x KS_X cols; the w[n][KS_X] tile and the
//   grad_proj tile [32][N] are staged in LDS.  Loop optimization: each
//   thread registers 8 rows at once (acc[8][VEC]), so the w tile is read
//   from LDS once per n and reused across all 8 rows (8x less LDS traffic
//   than a 1-row-per-thread layout), and the RMS epilogue is fused per row.
// ===========================================================================

// compute_h backward has separate producer and consumer launches on the same
// stream. A launch boundary publishes scratch without cross-CTA spinning.
template<typename T, typename W, typename C, typename O, bool PREPARE, bool ORDERED = false, typename P = O,
         bool MaskK = false>
__global__ void __launch_bounds__(PRMS_THREADS) proj_rms_ch_bwd_fused_mma_kernel(
    const O* __restrict__ grad_h_pre, const O* __restrict__ grad_h_post, const O* __restrict__ grad_h_res,
    const O* __restrict__ h_pre, const O* __restrict__ h_post, const P* __restrict__ proj, const O* __restrict__ r_ch,
    const O* __restrict__ grad_r_ch, const T* __restrict__ x, const W* __restrict__ weight,
    const float* __restrict__ alpha_pre, const float* __restrict__ alpha_post, const float* __restrict__ alpha_res,
    T* __restrict__ grad_x, W* __restrict__ grad_w, float* __restrict__ grad_bias, float* __restrict__ grad_alpha,
    float* __restrict__ gpv_scr, float* __restrict__ rpr_scr, float* __restrict__ gr_scr, int M, int N, int n, int nres,
    int K, float eps, float compute_h_eps) {
    constexpr int VEC      = (sizeof(C) == 4) ? 4 : 8;
    constexpr int KS_X     = 64 * VEC;  // grad_x k-width per block
    constexpr int MB_X     = 32;        // grad_x rows per block
    constexpr int GW_KT    = 16;        // grad_w k-cols per warp
    constexpr int MK       = PrmsCfg<C>::kfrag;
    constexpr int GW_MS    = (sizeof(C) == 2) ? 96 : 32;  // grad_w M step per staging
    constexpr int GW_K     = 4 * GW_KT;                   // grad_w k-cols per block (64)
    constexpr int GW_NF    = GW_MS / MK;                  // m-fragments per buffer
    constexpr int GW_NT    = 16;                          // grad_w n-rows per warp
    constexpr int GW_NTILE = 16;                          // grad_w n-rows per block
    // Conflict-free LDS K... M stride for the MMA fragment loads:
    //   fp32 : bank(r) = (S*r + c) mod 32; S%32 == 10 -> 16 distinct row banks
    //   fp16/bf16: bank(r) = (S*r + c)/2 mod 32; S%32 == 2 -> 16 distinct rows
    constexpr int GW_PAD = (sizeof(C) == 4) ? 10 : 2;
    constexpr int GW_S   = GW_MS + GW_PAD;  // padded M stride
    const int bid        = blockIdx.x;
    const int tid        = threadIdx.x;

    extern __shared__ char smem_raw[];

    const int nkx     = K / KS_X;
    const int nbx     = nkx * ((M + MB_X - 1) / MB_X);
    const int nbt     = (N + GW_NTILE - 1) / GW_NTILE;
    const int kkblock = K / GW_K + (MaskK && K % GW_K != 0);
    const int nbw     = nbt * kkblock;

    const float ap  = alpha_pre[0];
    const float apo = alpha_post[0];
    const float ar  = alpha_res[0];

    if constexpr (PREPARE && ORDERED) {
        constexpr int PH_MB = 32;
        const int row0      = bid * PH_MB;
        // Each lane owns one (row, channel) contribution. Reduce only after
        // all lanes publish, in a fixed order independent of wave scheduling.
        float* ph_gr    = reinterpret_cast<float*>(smem_raw);
        float* ph_bias  = ph_gr + PH_MB * N;
        float* ph_alpha = ph_bias + PH_MB * N;
        for (int u = tid; u < PH_MB * N; u += PRMS_THREADS) {
            const int rr  = u / N;
            const int cc  = u - rr * N;
            const int row = row0 + rr;
            if (row >= M) continue;
            const float rpr = 1.0f / (prms_to_float(r_ch[row]) + eps);
            const float dh =
                prms_ch_dh(cc, row, n, nres, grad_h_pre, grad_h_post, grad_h_res, h_pre, h_post, compute_h_eps);
            const float alpha             = (cc < n) ? ap : ((cc < 2 * n) ? apo : ar);
            const float pv                = prms_to_float(proj[(size_t)row * N + cc]);
            gpv_scr[(size_t)row * N + cc] = dh * alpha * rpr;
            if (cc == 0) rpr_scr[row] = rpr;
            ph_gr[u]    = dh * alpha * pv;
            ph_bias[u]  = dh;
            ph_alpha[u] = dh * pv * rpr;
        }
        __syncthreads();
        if (tid < PH_MB && row0 + tid < M) {
            float sum = 0.0f;
            for (int c = 0; c < N; ++c) sum += ph_gr[tid * N + c];
            gr_scr[row0 + tid] = sum;
        }
        if (tid < N) {
            float db = 0.0f, da = 0.0f;
            for (int r = 0; r < PH_MB && row0 + r < M; ++r) {
                db += ph_bias[r * N + tid];
                da += ph_alpha[r * N + tid];
            }
            grad_bias[(size_t)bid * N + tid]  = db;
            grad_alpha[(size_t)bid * N + tid] = da;
        }
        return;
    }
    if constexpr (PREPARE) {
        constexpr int PH_MB = 32;
        const int row0      = bid * PH_MB;
        float* ph_gr        = (float*)smem_raw;  // [PH_MB]
        float* ph_bias      = ph_gr + PH_MB;     // [N]
        float* ph_alpha     = ph_bias + N;       // [3]
        for (int u = tid; u < PH_MB + N + 3; u += PRMS_THREADS) {
            if (u < PH_MB)
                ph_gr[u] = 0.0f;
            else if (u < PH_MB + N)
                ph_bias[u - PH_MB] = 0.0f;
            else
                ph_alpha[u - PH_MB - N] = 0.0f;
        }
        __syncthreads();
        for (int u = tid; u < PH_MB * N; u += PRMS_THREADS) {
            const int rr  = u / N;
            const int cc  = u - rr * N;
            const int row = row0 + rr;
            if (row >= M) continue;
            const float rpr = 1.0f / (prms_to_float(r_ch[row]) + eps);
            const float dh =
                prms_ch_dh(cc, row, n, nres, grad_h_pre, grad_h_post, grad_h_res, h_pre, h_post, compute_h_eps);
            const float alpha             = (cc < n) ? ap : ((cc < 2 * n) ? apo : ar);
            const float pv                = prms_to_float(proj[(size_t)row * N + cc]);
            gpv_scr[(size_t)row * N + cc] = dh * alpha * rpr;
            if (cc == 0) rpr_scr[row] = rpr;
            atomicAdd(&ph_gr[rr], dh * alpha * pv);
            atomicAdd(&ph_bias[cc], dh);
            atomicAdd(&ph_alpha[(cc < n) ? 0 : ((cc < 2 * n) ? 1 : 2)], dh * pv * rpr);
        }
        __syncthreads();
        if (tid == 0) {
            for (int r = 0; r < PH_MB && row0 + r < M; r++) gr_scr[row0 + r] = ph_gr[r];
            for (int c = 0; c < N; c++) atomicAdd(&grad_bias[c], ph_bias[c]);
            atomicAdd(&grad_alpha[0], ph_alpha[0]);
            atomicAdd(&grad_alpha[1], ph_alpha[1]);
            atomicAdd(&grad_alpha[2], ph_alpha[2]);
        }
        return;
    }

    const int b2 = bid;
    if (b2 < nbw) {
        constexpr int NTILE = GW_NTILE;
        const int nt        = b2 / kkblock;
        const int ktb       = b2 - nt * kkblock;
        const int n0        = nt * NTILE;
        const int warp      = tid >> 6;
        const int lane      = tid & 63;
        const int wn        = 0;  // n-tile of this warp
        const int k0        = ktb * GW_K + warp * GW_KT;

        constexpr int A_SZ = NTILE * GW_S;              // a tile per buffer (padded)
        constexpr int B_SZ = GW_KT * GW_S;              // b tile per warp per buffer
        C* a_lds           = (C*)smem_raw;              // [2][NTILE n][GW_S]
        C* b_lds           = a_lds + (size_t)2 * A_SZ;  // [2][4][16k][GW_S]

        DUFragment<accumulator, 16, 16, MK, float> acc[GW_NF];
#    pragma unroll
        for (int r = 0; r < GW_NF; r++) du_fill_fragment(acc[r], 0.0f);

        const int nsteps = (M + GW_MS - 1) / GW_MS;

        // gp^T [16 n][GW_MS m] -> a_lds[buf][n*GW_S + m].  The score
        // epilogue (dh = d(h_act)/d(h_lin) * grad) is fused into the
        // staging, so grad_proj is never written to global memory.
        // Element-wise staging, two elements per thread: the independent
        // global loads of both elements are issued back-to-back so the
        // L2 latency of the dh epilogue overlaps.
        auto stage_a = [&](int s, int buf) {
            const int m0 = s * GW_MS;
#    pragma unroll 2
            for (int u = tid; u < NTILE * GW_MS; u += PRMS_THREADS) {
                const int mm  = u / NTILE;
                const int c   = n0 + u - mm * NTILE;
                const int g_m = m0 + mm;
                float gpv     = 0.0f;
                if (g_m < M && c < N) { gpv = gpv_scr[(size_t)g_m * N + c]; }
                a_lds[(size_t)buf * A_SZ + (size_t)(c - n0) * GW_S + mm] = prms_from_float<C>(gpv);
            }
        };

        // x^T per warp [16 k][GW_MS m] -> b_lds[buf][warp][k*GW_S + m].
        auto stage_b_lds = [&](int s, int buf) {
            const int m0     = s * GW_MS;
            constexpr int GV = 16 / (int)sizeof(C);
            C* bw            = b_lds + (size_t)(buf * 4 + warp) * B_SZ;
            constexpr int BJ = (sizeof(C) == 4) ? (GW_MS / 16) : (GW_MS / 32);
#    pragma unroll
            for (int j = 0; j < BJ; j++) {
                int mm, kb;
                if constexpr (sizeof(C) == 4) {
                    mm = (lane >> 1) + 32 * (j >> 1);
                    kb = (lane & 1) * 8 + (j & 1) * 4;
                } else {
                    mm = (lane >> 1) + 32 * j;
                    kb = (lane & 1) * 8;
                }
                const int g_m = m0 + mm;
                // The 8-column K granularity covers whole four-element loads.
                const bool live_columns = !MaskK || k0 + kb < K;
                if (live_columns && g_m + GV <= M) {
                    C tmp[GV];
                    prms_copy_convert_vec<C, T, GV>(tmp, x + (size_t)g_m * K + k0 + kb);
#    pragma unroll
                    for (int e = 0; e < GV; e++) bw[(size_t)(kb + e) * GW_S + mm] = tmp[e];
                } else {
#    pragma unroll
                    for (int e = 0; e < GV; e++) {
                        bw[(size_t)(kb + e) * GW_S + mm] = (live_columns && g_m < M)
                                                               ? prms_convert<C>(x[(size_t)g_m * K + k0 + kb + e])
                                                               : prms_zero<C>();
                    }
                }
            }
        };

        stage_b_lds(0, 0);
        stage_a(0, 0);
        __syncthreads();

#    pragma unroll 1
        for (int s = 0; s < nsteps; s++) {
            if (s + 1 < nsteps) {
                stage_a(s + 1, (s + 1) & 1);  // prefetch next step
                stage_b_lds(s + 1, (s + 1) & 1);
            }
            const C* ab = a_lds + (size_t)(s & 1) * A_SZ;
            const C* bb = b_lds + (size_t)((s & 1) * 4 + warp) * B_SZ;
#    pragma unroll
            for (int mc = 0; mc < GW_NF; mc++) {
                DUFragment<matrix_b, 16, 16, MK, C, col_major> b;
                du_load_matrix_sync(b, bb + mc * MK, GW_S);
                DUFragment<matrix_a, 16, 16, MK, C, row_major> a;
                du_load_matrix_sync(a, ab + (size_t)wn * GW_KT * GW_S + mc * MK, GW_S);
                du_mma_sync(acc[mc], a, b, acc[mc]);
            }
            __syncthreads();
        }

        float sum[4];
#    pragma unroll
        for (int r = 0; r < 4; r++) sum[r] = 0.0f;
#    pragma unroll
        for (int r = 0; r < 4; r++)
#    pragma unroll
            for (int a = 0; a < GW_NF; a++) sum[r] += acc[a].x[r];
        const int nn  = n0 + wn * GW_KT + (lane & 15);
        const int col = k0 + (lane >> 4);
        if (nn < N) {
            if (col < K) grad_w[(size_t)nn * K + col] = prms_from_float<W>(sum[0]);
            if (col + 4 < K) grad_w[(size_t)nn * K + col + 4] = prms_from_float<W>(sum[1]);
            if (col + 8 < K) grad_w[(size_t)nn * K + col + 8] = prms_from_float<W>(sum[2]);
            if (col + 12 < K) grad_w[(size_t)nn * K + col + 12] = prms_from_float<W>(sum[3]);
        }
        return;
    }

    // ---- grad_x: MB_X rows x KS_X cols, LDS-staged w + inline gp ----
    const int gx   = b2 - nbw;
    const int kx   = gx % nkx;
    const int rblk = gx / nkx;
    const int r4   = tid >> 6;
    const int kg   = tid & 63;
    const int k0   = kx * KS_X + kg * VEC;

    C* w_lds      = (C*)smem_raw;                        // [N][KS_X]
    float* gp_lds = (float*)(w_lds + (size_t)N * KS_X);  // [MB_X][N]
    // All compute types read phase-0 precomputed gpv / gr_scr, avoiding
    // per-k-block nonlinear score recomputation and partial reductions.
    {
        constexpr int VPR = KS_X / VEC;
        for (int u = tid; u < N * VPR; u += PRMS_THREADS) {
            int nn = u / VPR;
            int vv = u - nn * VPR;
            prms_copy_convert_vec<C, W, VEC>(w_lds + (size_t)nn * KS_X + vv * VEC,
                                             weight + (size_t)nn * K + kx * KS_X + vv * VEC);
        }
        __syncthreads();
        for (int u = tid; u < MB_X * N; u += PRMS_THREADS) {
            const int rr  = u / N;
            const int nn  = u - rr * N;
            const int row = rblk * MB_X + rr;
            float gpv     = 0.0f;
            if (row < M) { gpv = gpv_scr[(size_t)row * N + nn]; }
            gp_lds[u] = gpv;
        }
    }
    __syncthreads();

    constexpr int ROWS = 8;  // rows per thread
    float acc[ROWS][VEC];
#    pragma unroll
    for (int r = 0; r < ROWS; r++)
#    pragma unroll
        for (int v = 0; v < VEC; v++) acc[r][v] = 0.0f;

    const float* gp_rows = gp_lds + (size_t)r4 * ROWS * N;
#    pragma unroll 4
    for (int nn = 0; nn < N; nn++) {
        float wv[VEC];
        prms_load_vec<C, VEC>(wv, w_lds + (size_t)nn * KS_X + kg * VEC);
#    pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const float gpv = gp_rows[r * N + nn];
#    pragma unroll
            for (int v = 0; v < VEC; v++) acc[r][v] += gpv * wv[v];
        }
    }

// Fused r epilogue: rs = dL/dr_pr * d(r_pr)/dx, with the loss-side
// grad_r_ch folded into the r_pr convention: dL/dr_pr = gr_h - g_r_ch/r_pr^2.
#    pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const int row = rblk * MB_X + r4 * ROWS + r;
        if (row >= M) continue;
        const float rpr      = rpr_scr[row];
        const float rf       = fmaxf(rpr, 1e-10f);
        const float gr_h     = gr_scr[row];
        const float gr_total = gr_h - prms_to_float(grad_r_ch[row]) / (rf * rf);
        // Algebraically fold sqrt(K) * sqrt(K) into K.  This is the same
        // RMS derivative but removes the vector sqrt instruction from every
        // row of the mixed bf16/fp32 grad-x epilogue.
        const float rms_term = 1.0f / rf - eps;
        const float denom    = (float)K * rms_term;
        const float rs       = (denom > 0.0f) ? gr_total * (-rf * rf) / denom : 0.0f;

        float xv[VEC];
#    pragma unroll
        for (int v = 0; v < VEC; v++) xv[v] = prms_to_compute_float<C>(x[(size_t)row * K + k0 + v]);
#    pragma unroll
        for (int v = 0; v < VEC; v++) acc[r][v] += rs * xv[v];
        prms_store_vec<T, VEC>(grad_x + (size_t)row * K + k0, acc[r]);
    }
}

// FP32 grad_x tile. Four waves share one weight tile and cover 64 input rows;
// each wave reuses its A fragment across four output-column fragments. The
// staging storage is reused for coalesced output after all MMAC reads finish.
template<typename T, typename W, typename O, bool MaskK>
__global__ void __launch_bounds__(PRMS_THREADS)
    proj_rms_ch_grad_x_mma_kernel(const float* grad_proj, const float* rpr, const float* grad_r_from_h, const O* r,
                                  const O* grad_r_ext, const T* x, const W* weight, T* grad_x, int M, int N, int K) {
    constexpr int TM = 64, TK = 64, TN = 32;
    constexpr int AS = 40, BS = 72, OS = 68;
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int m0 = blockIdx.y * TM, k0 = blockIdx.x * TK;
    extern __shared__ float shared[];
    float* a = shared;
    float* b = a + TM * AS;
    for (int u = threadIdx.x; u < TM * TN; u += PRMS_THREADS) {
        const int row = u / TN, col = u % TN;
        a[row * AS + col] = m0 + row < M && col < N ? grad_proj[(size_t)(m0 + row) * N + col] : 0.0f;
    }
    for (int u = threadIdx.x * 4; u < TN * TK; u += PRMS_THREADS * 4) {
        const int row = u / TK, col = u % TK;
        if (row < N && (!MaskK || k0 + col < K))
            prms_copy_convert_vec<float, W, 4>(b + row * BS + col, weight + (size_t)row * K + k0 + col);
        else
            *(float4*)(b + row * BS + col) = make_float4(0, 0, 0, 0);
    }
    __syncthreads();
    DUFragment<accumulator, 16, 16, 8, float> acc[4];
#    pragma unroll
    for (int j = 0; j < 4; ++j) du_fill_fragment(acc[j], 0.0f);
#    pragma unroll
    for (int kk = 0; kk < TN / 8; ++kk) {
        if (kk * 8 < N) {
            DUFragment<matrix_a, 16, 16, 8, float, row_major> af;
            du_load_matrix_sync(af, a + wave * 16 * AS + kk * 8, AS);
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                DUFragment<matrix_b, 16, 16, 8, float, row_major> bf;
                du_load_matrix_sync(bf, b + kk * 8 * BS + j * 16, BS);
                du_mma_sync(acc[j], af, bf, acc[j]);
            }
        }
    }
    // All four waves must finish reading A/B before output staging aliases it.
    __syncthreads();
    const int row = wave * 16 + (lane & 15), col = lane >> 4;
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
#    pragma unroll
        for (int q = 0; q < 4; ++q) shared[row * OS + j * 16 + col + q * 4] = acc[j].x[q];
    }
    __syncthreads();
    constexpr int VEC = 16 / sizeof(T);
    for (int u = threadIdx.x * VEC; u < TM * TK; u += PRMS_THREADS * VEC) {
        const int rr = u / TK, cc = u % TK, m = m0 + rr;
        if (m < M && (!MaskK || k0 + cc < K)) {
            const float rv = prms_to_float(r[m]), inv = rpr[m];
            const float rs =
                rv > 0.0f ? (prms_to_float(grad_r_ext[m]) - grad_r_from_h[m] * inv * inv) / ((float)K * rv) : 0.0f;
            float xv[VEC], values[VEC];
            const T* src = x + (size_t)m * K + k0 + cc;
            if (!MaskK || (reinterpret_cast<std::uintptr_t>(src) & 15) == 0) {
                prms_load_vec<T, VEC>(xv, src);
            } else {
#    pragma unroll
                for (int j = 0; j < VEC; ++j) xv[j] = prms_to_float(src[j]);
            }
#    pragma unroll
            for (int j = 0; j < VEC; ++j) values[j] = shared[rr * OS + cc + j] + rs * xv[j];
            prms_store_vec<T, VEC>(grad_x + (size_t)m * K + k0 + cc, values);
        }
    }
}

#else  // no MMAC intrinsics on this arch — kernels are never launched at runtime.

template<typename T, typename W, typename O, bool MaskK>
__global__ void __launch_bounds__(PRMS_THREADS)
    proj_rms_ch_grad_x_mma_kernel(const float*, const float*, const float*, const O*, const O*, const T*, const W*, T*,
                                  int, int, int) {}

template<typename T, typename W, typename C, typename O, bool PREPARE, bool ORDERED = false, typename P = O,
         bool MaskK = false>
__global__ void __launch_bounds__(PRMS_THREADS)
    proj_rms_ch_bwd_fused_mma_kernel(const O*, const O*, const O*, const O*, const O*, const P*, const O*, const O*,
                                     const T*, const W*, const float*, const float*, const float*, T*, W*, float*,
                                     float*, float*, float*, float*, int, int, int, int, int, float, float) {}

#endif
template<typename T, typename W, typename C, typename O, typename P>
__global__ void __launch_bounds__(256)
    proj_rms_ch_bwd_portable_kernel(const O* __restrict__ grad_h_pre, const O* __restrict__ grad_h_post,
                                    const O* __restrict__ grad_h_res, const O* __restrict__ h_pre,
                                    const O* __restrict__ h_post, const P* __restrict__ proj,
                                    const O* __restrict__ r_ch, const O* __restrict__ grad_r_ch,
                                    const T* __restrict__ x, const W* __restrict__ weight,
                                    const float* __restrict__ alpha_pre, const float* __restrict__ alpha_post,
                                    const float* __restrict__ alpha_res, T* __restrict__ grad_x, W* __restrict__ grad_w,
                                    float* __restrict__ grad_bias, float* __restrict__ grad_alpha, int M, int N, int n,
                                    int nres, int K, float eps, float compute_h_eps) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int TX = 16, TY = 16;
    const int nkx   = (K + TX - 1) / TX;
    const int nbw   = nkx * ((N + TY - 1) / TY);
    const int txx   = tid % TX;
    const int tyy   = tid / TX;
    const float ap  = alpha_pre[0];
    const float apo = alpha_post[0];
    const float ar  = alpha_res[0];

    if (bid < nbw) {
        const int nt = bid / nkx;
        const int kt = bid - nt * nkx;
        const int nn = nt * TY + tyy;
        const int k  = kt * TX + txx;
        if (nn >= N || k >= K) return;
        float acc = 0.0f;
        for (int m = 0; m < M; m++) {
            const float dh =
                prms_ch_dh(nn, m, n, nres, grad_h_pre, grad_h_post, grad_h_res, h_pre, h_post, compute_h_eps);
            const float alpha  = (nn < n) ? ap : ((nn < 2 * n) ? apo : ar);
            const float rpr    = 1.0f / (prms_to_float(r_ch[m]) + eps);
            acc               += (dh * alpha * rpr) * prms_to_compute_float<C>(x[(size_t)m * K + k]);
        }
        grad_w[(size_t)nn * K + k] = prms_from_float<W>(acc);
        return;
    }

    const int gx  = bid - nbw;
    const int kt  = gx % nkx;
    const int row = (gx / nkx) * TY + tyy;
    const int k   = kt * TX + txx;
    if (row >= M || k >= K) return;

    const float xv  = prms_to_float(x[(size_t)row * K + k]);
    const float rpr = 1.0f / (prms_to_float(r_ch[row]) + eps);
    const float rf  = fmaxf(rpr, 1e-10f);
    float gp_acc = 0.0f, gr_h = 0.0f;
    const P* prow  = proj + (size_t)row * N;
    const W* w_col = weight + k;
    for (int c = 0; c < N; c++) {
        const float dh = prms_ch_dh(c, row, n, nres, grad_h_pre, grad_h_post, grad_h_res, h_pre, h_post, compute_h_eps);
        const float alpha  = (c < n) ? ap : ((c < 2 * n) ? apo : ar);
        const float pv     = prms_to_float(prow[c]);
        gp_acc            += (dh * alpha * rpr) * prms_to_compute_float<C>(w_col[(size_t)c * K]);
        gr_h              += dh * pv * alpha;
    }
    const float gr_total = gr_h - prms_to_float(grad_r_ch[row]) / (rf * rf);
    const float norm     = sqrtf((float)K) * (1.0f / rf - eps);
    float dr_acc         = 0.0f;
    if (norm > 0.0f) dr_acc = gr_total * (-rf * rf) * xv / (norm * sqrtf((float)K));
    grad_x[(size_t)row * K + k] = prms_from_float<T>(gp_acc + dr_acc);

    // Reductions: each row has exactly one kt == 0 block; within it, the
    // thread with txx == 0 owns the row's reduction.
    if (grad_bias && kt == 0 && txx == 0) {
        float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f;
        for (int c = 0; c < N; c++) {
            const float dh =
                prms_ch_dh(c, row, n, nres, grad_h_pre, grad_h_post, grad_h_res, h_pre, h_post, compute_h_eps);
            atomicAdd(&grad_bias[c], dh);
            const float da = dh * prms_to_float(prow[c]) * rpr;
            if (c < n)
                ga0 += da;
            else if (c < 2 * n)
                ga1 += da;
            else
                ga2 += da;
        }
        atomicAdd(&grad_alpha[0], ga0);
        atomicAdd(&grad_alpha[1], ga1);
        atomicAdd(&grad_alpha[2], ga2);
    }
}

// Portable shapes use the same 32-row partial layout as the MMA producer.
template<typename O, typename P>
__global__ void proj_rms_ch_scalar_partials(const O* gpre, const O* gpost, const O* gres, const O* hpre, const O* hpost,
                                            const P* proj, const O* r_ch, float* bias_partials, float* alpha_partials,
                                            int M, int N, int n, float eps, float compute_h_eps) {
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= N) return;
    float db = 0.0f, da = 0.0f;
    const int row0 = blockIdx.x * 32;
    for (int i = 0; i < 32 && row0 + i < M; ++i) {
        const int row    = row0 + i;
        const float dh   = prms_ch_dh(c, row, n, N - 2 * n, gpre, gpost, gres, hpre, hpost, compute_h_eps);
        const float rpr  = 1.0f / (prms_to_float(r_ch[row]) + eps);
        db              += dh;
        da              += dh * prms_to_float(proj[(size_t)row * N + c]) * rpr;
    }
    const size_t idx    = (size_t)blockIdx.x * N + c;
    bias_partials[idx]  = db;
    alpha_partials[idx] = da;
}

// One CTA owns a row: FP32 norm reduction, then one thread per projection
// column. Only tail/wide shapes use this path; aligned production uses MMAC.

// ===========================================================================

template<typename KernelStorage>
static bool prms_ch_bwd_fast_path(int M, int N, int K) {
    constexpr int KS_X = sizeof(KernelStorage) == 4 ? 256 : 512;
    return M > 0 && N > 0 && N <= 32 && K > 0 && K % KS_X == 0 && proj_rms_mma_supported();
}

template<typename T, typename W>
using PrmsCompute = typename std::conditional<std::is_same<T, W>::value, T, float>::type;

template<typename T, typename W>
using PrmsChBackwardCompute =
    typename std::conditional<std::is_same<T, __half>::value && std::is_same<W, __half>::value, float,
                              PrmsCompute<T, W>>::type;

namespace ftrain {
namespace mhc {
namespace {
template<class Implementation, typename T, typename W, typename KernelStorage, typename P>
static bool launch_proj_rms_ch_bwd_single_t(hipStream_t stream, const T* grad_h_pre, const T* grad_h_post,
                                            const T* grad_h_res, const T* h_pre, const T* h_post, const P* proj,
                                            const T* r_ch, const T* grad_r_ch, const T* x, const W* w,
                                            const float* alpha_pre, const float* alpha_post, const float* alpha_res,
                                            T* grad_x, W* grad_w, float* grad_bias, float* grad_alpha, float* workspace,
                                            int M, int N, int n, int K, float eps, float compute_h_eps, bool ordered);

template<class Implementation, typename T, typename W, typename KernelStorage, typename P>
static bool launch_proj_rms_ch_bwd_single_t(hipStream_t stream, const T* grad_h_pre, const T* grad_h_post,
                                            const T* grad_h_res, const T* h_pre, const T* h_post, const P* proj,
                                            const T* r_ch, const T* grad_r_ch, const T* x, const W* w,
                                            const float* alpha_pre, const float* alpha_post, const float* alpha_res,
                                            T* grad_x, W* grad_w, float* grad_bias, float* grad_alpha, float* workspace,
                                            int M, int N, int n, int K, float eps, float compute_h_eps, bool ordered) {
    const int tiles           = (M + 31) / 32;
    constexpr bool portable   = Implementation::kPortable;
    float* bias_partials      = workspace + (portable ? 0 : (size_t)M * (N + 2));
    float* alpha_partials     = bias_partials + (size_t)tiles * N;
    const auto finish_scalars = [&] {
        hipLaunchKernelGGL(proj_rms_ch_finish_scalars,
                           dim3(N + 3),
                           64,
                           0,
                           stream,
                           bias_partials,
                           alpha_partials,
                           grad_bias,
                           grad_alpha,
                           tiles,
                           N,
                           n);
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "mapping scalar reduction: %s", hipGetErrorString(status));
    };
    const int nres     = N - 2 * n;
    constexpr int VEC  = (sizeof(KernelStorage) == 4) ? 4 : 8;
    constexpr int KS_X = 64 * VEC;
    if constexpr (!(Implementation::kPortable)) {
        constexpr int MB_X            = 32;
        const int nbx                 = (K / KS_X) * ((M + MB_X - 1) / MB_X);
        const int column_tiles        = K / 64 + (Implementation::kMmacGradX && K % 64 != 0);
        const int nbw                 = ((N + 15) / 16) * column_tiles;
        const int nphase              = (M + 31) / 32;
        float* gpv_scr                = workspace;
        float* rpr_scr                = gpv_scr + (size_t)M * N;
        float* gr_scr                 = rpr_scr + M;
        constexpr bool use_mma_grad_x = (Implementation::kMmacGradX);
        dim3 grid(nbw + (use_mma_grad_x ? 0 : nbx));
        constexpr int GW_MS_L  = (sizeof(KernelStorage) == 4) ? 32 : 96;
        constexpr int GW_PAD_L = (sizeof(KernelStorage) == 4) ? 10 : 2;
        size_t shm_gw          = (size_t)2 * (16 + 4 * 16) * (GW_MS_L + GW_PAD_L) * sizeof(KernelStorage);
        size_t shm_gx = (size_t)N * KS_X * sizeof(KernelStorage) + (size_t)(MB_X * N + MB_X + N + 3) * sizeof(float);
        size_t shm    = shm_gw > shm_gx ? shm_gw : shm_gx;
        if (ordered) {
            hipLaunchKernelGGL((proj_rms_ch_bwd_fused_mma_kernel<T, W, KernelStorage, T, true, true, P>),
                               dim3(nphase),
                               PRMS_THREADS,
                               3 * 32 * N * sizeof(float),
                               stream,
                               grad_h_pre,
                               grad_h_post,
                               grad_h_res,
                               h_pre,
                               h_post,
                               proj,
                               r_ch,
                               grad_r_ch,
                               x,
                               w,
                               alpha_pre,
                               alpha_post,
                               alpha_res,
                               grad_x,
                               grad_w,
                               bias_partials,
                               alpha_partials,
                               gpv_scr,
                               rpr_scr,
                               gr_scr,
                               M,
                               N,
                               n,
                               nres,
                               K,
                               eps,
                               compute_h_eps);
        } else {
            hipLaunchKernelGGL((proj_rms_ch_bwd_fused_mma_kernel<T, W, KernelStorage, T, true, false, P>),
                               dim3(nphase),
                               PRMS_THREADS,
                               (32 + N + 3) * sizeof(float),
                               stream,
                               grad_h_pre,
                               grad_h_post,
                               grad_h_res,
                               h_pre,
                               h_post,
                               proj,
                               r_ch,
                               grad_r_ch,
                               x,
                               w,
                               alpha_pre,
                               alpha_post,
                               alpha_res,
                               grad_x,
                               grad_w,
                               grad_bias,
                               grad_alpha,
                               gpv_scr,
                               rpr_scr,
                               gr_scr,
                               M,
                               N,
                               n,
                               nres,
                               K,
                               eps,
                               compute_h_eps);
        }
        {
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                             "proj_rms_compute_h_bwd kernel launch failed: %s",
                             hipGetErrorString(status));
            }
        }
        const auto launch_gradients = [&](auto mask) {
            constexpr bool mask_k = decltype(mask)::value;
            hipLaunchKernelGGL((proj_rms_ch_bwd_fused_mma_kernel<T, W, KernelStorage, T, false, false, P, mask_k>),
                               grid,
                               PRMS_THREADS,
                               shm,
                               stream,
                               grad_h_pre,
                               grad_h_post,
                               grad_h_res,
                               h_pre,
                               h_post,
                               proj,
                               r_ch,
                               grad_r_ch,
                               x,
                               w,
                               alpha_pre,
                               alpha_post,
                               alpha_res,
                               grad_x,
                               grad_w,
                               grad_bias,
                               grad_alpha,
                               gpv_scr,
                               rpr_scr,
                               gr_scr,
                               M,
                               N,
                               n,
                               nres,
                               K,
                               eps,
                               compute_h_eps);
            {
                const hipError_t status = hipGetLastError();
                if (status != hipSuccess) {
                    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                                 "proj_rms_compute_h_bwd kernel launch failed: %s",
                                 hipGetErrorString(status));
                }
            }
            if constexpr (use_mma_grad_x) {
                hipLaunchKernelGGL((proj_rms_ch_grad_x_mma_kernel<T, W, T, mask_k>),
                                   dim3(column_tiles, (M + 63) / 64),
                                   PRMS_THREADS,
                                   (64 * 40 + 32 * 72) * sizeof(float),
                                   stream,
                                   gpv_scr,
                                   rpr_scr,
                                   gr_scr,
                                   r_ch,
                                   grad_r_ch,
                                   x,
                                   w,
                                   grad_x,
                                   M,
                                   N,
                                   K);
                const auto status = hipGetLastError();
                if (status != hipSuccess)
                    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "mapping grad-X launch: %s", hipGetErrorString(status));
            }
        };
        const bool mask_k =
            use_mma_grad_x && K % 256 != 0 &&
            (K % 64 != 0 || ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w)) & 15) != 0);
        if (mask_k)
            launch_gradients(std::true_type{});
        else
            launch_gradients(std::false_type{});
        if (ordered) finish_scalars();
        return true;
    }
    const int TX = 16, TY = 16;
    const int nkx = (K + TX - 1) / TX;
    const int nbx = nkx * ((M + TY - 1) / TY);
    const int nbw = nkx * ((N + TY - 1) / TY);
    dim3 grid(nbw + nbx);
    hipLaunchKernelGGL((proj_rms_ch_bwd_portable_kernel<T, W, KernelStorage, T, P>),
                       grid,
                       256,
                       0,
                       stream,
                       grad_h_pre,
                       grad_h_post,
                       grad_h_res,
                       h_pre,
                       h_post,
                       proj,
                       r_ch,
                       grad_r_ch,
                       x,
                       w,
                       alpha_pre,
                       alpha_post,
                       alpha_res,
                       grad_x,
                       grad_w,
                       ordered ? nullptr : grad_bias,
                       ordered ? nullptr : grad_alpha,
                       M,
                       N,
                       n,
                       nres,
                       K,
                       eps,
                       compute_h_eps);
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "proj_rms_compute_h_bwd kernel launch failed: %s",
                         hipGetErrorString(status));
        }
    }
    if (ordered) {
        hipLaunchKernelGGL((proj_rms_ch_scalar_partials<T, P>),
                           dim3(tiles, (N + 63) / 64),
                           64,
                           0,
                           stream,
                           grad_h_pre,
                           grad_h_post,
                           grad_h_res,
                           h_pre,
                           h_post,
                           proj,
                           r_ch,
                           bias_partials,
                           alpha_partials,
                           M,
                           N,
                           n,
                           eps,
                           compute_h_eps);
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "mapping scalar partials: %s", hipGetErrorString(status));
        finish_scalars();
    }
    return true;
}

template<class Implementation>
static size_t proj_rms_ch_bwd_workspace_floats(int M, int N, int K) {
    size_t count = 0;
    {
        using KernelStorage = PrmsChBackwardCompute<__hip_bfloat16, __hip_bfloat16>;
        if (!(Implementation::kPortable)) count = (size_t)M * ((size_t)N + 2);
    }
    return count + 2 * ((size_t(M) + 31) / 32) * N;
}

template<class Implementation, bool FP32Projection>
static bool launch_proj_rms_ch_bwd_single(hipStream_t stream, const void* grad_h_pre, const void* grad_h_post,
                                          const void* grad_h_res, const void* h_pre, const void* h_post,
                                          const void* proj, const void* r_ch, const void* grad_r_ch, const void* x,
                                          const void* w, const float* alpha_pre, const float* alpha_post,
                                          const float* alpha_res, void* grad_x, void* grad_w, float* grad_bias,
                                          float* grad_alpha, float* workspace, int M, int N, int n, int K, float eps,
                                          float compute_h_eps, bool ordered) {
    {
        using T             = __hip_bfloat16;
        using W             = __hip_bfloat16;
        using KernelStorage = float;
        using P             = std::conditional_t<FP32Projection, float, T>;
        return launch_proj_rms_ch_bwd_single_t<Implementation, T, W, KernelStorage, P>(
            stream,
            static_cast<const T*>(grad_h_pre),
            static_cast<const T*>(grad_h_post),
            static_cast<const T*>(grad_h_res),
            static_cast<const T*>(h_pre),
            static_cast<const T*>(h_post),
            static_cast<const P*>(proj),
            static_cast<const T*>(r_ch),
            static_cast<const T*>(grad_r_ch),
            static_cast<const T*>(x),
            static_cast<const W*>(w),
            alpha_pre,
            alpha_post,
            alpha_res,
            static_cast<T*>(grad_x),
            static_cast<W*>(grad_w),
            grad_bias,
            grad_alpha,
            workspace,
            M,
            N,
            n,
            K,
            eps,
            compute_h_eps,
            ordered);
    }
}
}  // namespace

template<class Implementation>
std::uint64_t bf16ProjRmsComputeHBwdWorkspaceFloats(int rows, int outputs, int reduction) {
    return static_cast<std::uint64_t>(proj_rms_ch_bwd_workspace_floats<Implementation>(rows, outputs, reduction));
}

template<class Implementation>
bool launchBf16ProjRmsComputeHBwd(hipStream_t stream, const void* grad_h_pre, const void* grad_h_post,
                                  const void* grad_h_res, const void* grad_r, const void* h_pre, const void* h_post,
                                  const void* proj, const void* r, const void* x, const void* weight,
                                  const float* alpha_pre, const float* alpha_post, const float* alpha_res, void* grad_x,
                                  void* grad_weight, float* grad_alpha, float* grad_bias, float* workspace, int rows,
                                  int outputs, int num_streams, int reduction, float eps, float compute_h_eps,
                                  bool ordered, bool fp32_projection) {
    if (fp32_projection) {
        return launch_proj_rms_ch_bwd_single<Implementation, true>(stream,
                                                                   grad_h_pre,
                                                                   grad_h_post,
                                                                   grad_h_res,
                                                                   h_pre,
                                                                   h_post,
                                                                   proj,
                                                                   r,
                                                                   grad_r,
                                                                   x,
                                                                   weight,
                                                                   alpha_pre,
                                                                   alpha_post,
                                                                   alpha_res,
                                                                   grad_x,
                                                                   grad_weight,
                                                                   grad_bias,
                                                                   grad_alpha,
                                                                   workspace,
                                                                   rows,
                                                                   outputs,
                                                                   num_streams,
                                                                   reduction,
                                                                   eps,
                                                                   compute_h_eps,
                                                                   ordered);
    }
    return launch_proj_rms_ch_bwd_single<Implementation, false>(stream,
                                                                grad_h_pre,
                                                                grad_h_post,
                                                                grad_h_res,
                                                                h_pre,
                                                                h_post,
                                                                proj,
                                                                r,
                                                                grad_r,
                                                                x,
                                                                weight,
                                                                alpha_pre,
                                                                alpha_post,
                                                                alpha_res,
                                                                grad_x,
                                                                grad_weight,
                                                                grad_bias,
                                                                grad_alpha,
                                                                workspace,
                                                                rows,
                                                                outputs,
                                                                num_streams,
                                                                reduction,
                                                                eps,
                                                                compute_h_eps,
                                                                ordered);
}

void bf16ProjRmsComputeHBwdZeroMemory(hipStream_t stream, void* memory, std::uint64_t bytes) {
    if (bytes == 0 || memory == nullptr) { return; }
    const hipError_t status = hip_dsa_numeric::zero_workspace(memory, bytes, stream);
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "Workspace zero-fill failed: %s", hipGetErrorString(status));
    }
}

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template std::uint64_t bf16ProjRmsComputeHBwdWorkspaceFloats<Bf16ProjRmsComputeHBwdMmacGradX>(int rows, int outputs,
                                                                                              int reduction);
template std::uint64_t bf16ProjRmsComputeHBwdWorkspaceFloats<Bf16ProjRmsComputeHBwd>(int rows, int outputs,
                                                                                     int reduction);
template std::uint64_t bf16ProjRmsComputeHBwdWorkspaceFloats<Bf16ProjRmsComputeHBwdMmac>(int rows, int outputs,
                                                                                         int reduction);
}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template bool launchBf16ProjRmsComputeHBwd<Bf16ProjRmsComputeHBwdMmacGradX>(
    hipStream_t stream, const void* grad_h_pre, const void* grad_h_post, const void* grad_h_res, const void* grad_r,
    const void* h_pre, const void* h_post, const void* proj, const void* r, const void* x, const void* weight,
    const float* alpha_pre, const float* alpha_post, const float* alpha_res, void* grad_x, void* grad_weight,
    float* grad_alpha, float* grad_bias, float* workspace, int rows, int outputs, int num_streams, int reduction,
    float eps, float compute_h_eps, bool ordered, bool fp32_projection);
template bool launchBf16ProjRmsComputeHBwd<Bf16ProjRmsComputeHBwd>(
    hipStream_t stream, const void* grad_h_pre, const void* grad_h_post, const void* grad_h_res, const void* grad_r,
    const void* h_pre, const void* h_post, const void* proj, const void* r, const void* x, const void* weight,
    const float* alpha_pre, const float* alpha_post, const float* alpha_res, void* grad_x, void* grad_weight,
    float* grad_alpha, float* grad_bias, float* workspace, int rows, int outputs, int num_streams, int reduction,
    float eps, float compute_h_eps, bool ordered, bool fp32_projection);
template bool launchBf16ProjRmsComputeHBwd<Bf16ProjRmsComputeHBwdMmac>(
    hipStream_t stream, const void* grad_h_pre, const void* grad_h_post, const void* grad_h_res, const void* grad_r,
    const void* h_pre, const void* h_post, const void* proj, const void* r, const void* x, const void* weight,
    const float* alpha_pre, const float* alpha_post, const float* alpha_res, void* grad_x, void* grad_weight,
    float* grad_alpha, float* grad_bias, float* workspace, int rows, int outputs, int num_streams, int reduction,
    float eps, float compute_h_eps, bool ordered, bool fp32_projection);
}  // namespace mhc
}  // namespace ftrain
