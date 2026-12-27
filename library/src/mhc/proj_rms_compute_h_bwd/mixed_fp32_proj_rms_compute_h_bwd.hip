// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <math.h>
#include <type_traits>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/mmac_device.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/mixed_fp32_proj_rms_compute_h_bwd.hpp"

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
template<typename T, typename W, typename C, typename O, bool PREPARE, bool ORDERED = false, int GW_SPLITS = 1>
__global__ void __launch_bounds__(PRMS_THREADS) proj_rms_ch_bwd_fused_mma_kernel(
    const O* __restrict__ grad_h_pre, const O* __restrict__ grad_h_post, const O* __restrict__ grad_h_res,
    const O* __restrict__ h_pre, const O* __restrict__ h_post, const O* __restrict__ proj, const O* __restrict__ r_ch,
    const O* __restrict__ grad_r_ch, const T* __restrict__ x, const W* __restrict__ weight,
    const float* __restrict__ alpha_pre, const float* __restrict__ alpha_post, const float* __restrict__ alpha_res,
    T* __restrict__ grad_x, W* __restrict__ grad_w, float* __restrict__ grad_bias, float* __restrict__ grad_alpha,
    float* __restrict__ gpv_scr, float* __restrict__ rpr_scr, float* __restrict__ gr_scr, int M, int N, int n, int nres,
    int K, float eps, float compute_h_eps) {
    constexpr int VEC             = (sizeof(C) == 4) ? 4 : 8;
    constexpr int KS_X            = 64 * VEC;  // grad_x k-width per block
    constexpr int MB_X            = 32;        // grad_x rows per block
    constexpr int GW_KT           = 16;        // grad_w k-cols per warp
    constexpr int MK              = PrmsCfg<C>::kfrag;
    constexpr int GW_MS           = (sizeof(C) == 2) ? 96 : 32;  // grad_w M step per staging
    constexpr int GW_K            = 4 * GW_KT;                   // grad_w k-cols per block (64)
    constexpr int GW_NF           = GW_MS / MK;                  // m-fragments per buffer
    constexpr int GW_NT           = 16;                          // grad_w n-rows per warp
    constexpr int GW_OUTPUT_TILES = GW_SPLITS > 1 ? 2 : 1;
    constexpr int GW_NTILE        = 16 * GW_OUTPUT_TILES;
    // Conflict-free LDS K... M stride for the MMA fragment loads:
    //   fp32 : bank(r) = (S*r + c) mod 32; S%32 == 10 -> 16 distinct row banks
    //   fp16/bf16: bank(r) = (S*r + c)/2 mod 32; S%32 == 2 -> 16 distinct rows
    constexpr int GW_PAD     = (sizeof(C) == 4) ? 10 : 2;
    constexpr bool COMPACT_X = GW_SPLITS > 1 && sizeof(C) == 4 && std::is_same<T, __hip_bfloat16>::value;
    using XTile              = typename std::conditional<COMPACT_X, __hip_bfloat16, C>::type;
    constexpr int XStride    = COMPACT_X ? GW_MS + 2 : GW_MS + GW_PAD;
    constexpr int GW_S       = GW_MS + GW_PAD;  // padded M stride
    const int bid            = blockIdx.x;
    const int tid            = threadIdx.x;

    extern __shared__ char smem_raw[];

    const int nkx     = K / KS_X;
    const int nbx     = nkx * ((M + MB_X - 1) / MB_X);
    const int nbt     = (N + GW_NTILE - 1) / GW_NTILE;
    const int kkblock = K / GW_K;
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
        const int k0        = ktb * GW_K + warp * GW_KT;

        constexpr int A_SZ = NTILE * GW_S;                                        // a tile per buffer (padded)
        constexpr int B_SZ = GW_KT * XStride;                                     // b tile per warp per buffer
        C* a_lds           = (C*)smem_raw;                                        // [2][NTILE n][GW_S]
        XTile* b_lds       = reinterpret_cast<XTile*>(a_lds + (size_t)2 * A_SZ);  // [2][4][16k][GW_S]

        DUFragment<accumulator, 16, 16, MK, float> acc[GW_OUTPUT_TILES][GW_NF];
#    pragma unroll
        for (int j = 0; j < GW_OUTPUT_TILES; ++j) {
#    pragma unroll
            for (int r = 0; r < GW_NF; ++r) du_fill_fragment(acc[j][r], 0.0f);
        }

        const int begin = blockIdx.y * (M / GW_SPLITS);
        const int end   = GW_SPLITS == 1 ? M : begin + M / GW_SPLITS;
        if constexpr (GW_SPLITS != 1) grad_w += size_t(blockIdx.y) * N * K;
        const int nsteps = (end - begin + GW_MS - 1) / GW_MS;

        // gp^T [16 n][GW_MS m] -> a_lds[buf][n*GW_S + m].  The score
        // epilogue (dh = d(h_act)/d(h_lin) * grad) is fused into the
        // staging, so grad_proj is never written to global memory.
        // Element-wise staging, two elements per thread: the independent
        // global loads of both elements are issued back-to-back so the
        // L2 latency of the dh epilogue overlaps.
        auto stage_a = [&](int s, int buf) {
            const int m0 = begin + s * GW_MS;
#    pragma unroll 2
            for (int u = tid; u < NTILE * GW_MS; u += PRMS_THREADS) {
                const int mm  = u / NTILE;
                const int c   = n0 + u - mm * NTILE;
                const int g_m = m0 + mm;
                float gpv     = 0.0f;
                if (g_m < end && c < N) { gpv = gpv_scr[(size_t)g_m * N + c]; }
                a_lds[(size_t)buf * A_SZ + (size_t)(c - n0) * GW_S + mm] = prms_from_float<C>(gpv);
            }
        };

        // x^T per warp [16 k][GW_MS m] -> b_lds[buf][warp][k*GW_S + m].
        auto stage_b_lds = [&](int s, int buf) {
            const int m0     = begin + s * GW_MS;
            constexpr int GV = 16 / (int)sizeof(XTile);
            XTile* bw        = b_lds + (size_t)(buf * 4 + warp) * B_SZ;
            constexpr int BJ = (sizeof(XTile) == 4) ? (GW_MS / 16) : (GW_MS / 32);
#    pragma unroll
            for (int j = 0; j < BJ; j++) {
                int mm, kb;
                if constexpr (sizeof(XTile) == 4) {
                    mm = (lane >> 1) + 32 * (j >> 1);
                    kb = (lane & 1) * 8 + (j & 1) * 4;
                } else {
                    mm = (lane >> 1) + 32 * j;
                    kb = (lane & 1) * 8;
                }
                const int g_m = m0 + mm;
                if (g_m + GV <= end) {
                    XTile tmp[GV];
                    prms_copy_convert_vec<XTile, T, GV>(tmp, x + (size_t)g_m * K + k0 + kb);
#    pragma unroll
                    for (int e = 0; e < GV; e++) bw[(size_t)(kb + e) * XStride + mm] = tmp[e];
                } else {
#    pragma unroll
                    for (int e = 0; e < GV; e++) {
                        bw[(size_t)(kb + e) * XStride + mm] =
                            (g_m < end) ? prms_convert<XTile>(x[(size_t)g_m * K + k0 + kb + e]) : prms_zero<XTile>();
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
            const C* ab     = a_lds + (size_t)(s & 1) * A_SZ;
            const XTile* bb = b_lds + (size_t)((s & 1) * 4 + warp) * B_SZ;
#    pragma unroll
            for (int mc = 0; mc < GW_NF; mc++) {
                DUFragment<matrix_b, 16, 16, MK, C, col_major> b;
                if constexpr (COMPACT_X) {
                    const auto* src = bb + (lane & 15) * XStride + mc * MK + (lane >> 4) * 2;
                    uint32_t packed = *reinterpret_cast<const uint32_t*>(src);
                    // The high words of the FP32 operands are the original BF16 bits.
                    b.x[0] = __uint_as_float(packed << 16);
                    b.x[1] = __uint_as_float(packed & 0xffff0000u);
                } else {
                    du_load_matrix_sync(b, bb + mc * MK, XStride);
                }
#    pragma unroll
                for (int tile = 0; tile < GW_OUTPUT_TILES; ++tile) {
                    DUFragment<matrix_a, 16, 16, MK, C, row_major> a;
                    du_load_matrix_sync(a, ab + (size_t)tile * GW_KT * GW_S + mc * MK, GW_S);
                    du_mma_sync(acc[tile][mc], a, b, acc[tile][mc]);
                }
            }
            __syncthreads();
        }

#    pragma unroll
        for (int tile = 0; tile < GW_OUTPUT_TILES; ++tile) {
            float sum[4];
#    pragma unroll
            for (int r = 0; r < 4; r++) sum[r] = 0.0f;
#    pragma unroll
            for (int r = 0; r < 4; r++)
#    pragma unroll
                for (int a = 0; a < GW_NF; a++) sum[r] += acc[tile][a].x[r];
            const int nn  = n0 + tile * GW_KT + (lane & 15);
            const int col = k0 + (lane >> 4);
            if (nn < N) {
                if (col < K) grad_w[(size_t)nn * K + col] = prms_from_float<W>(sum[0]);
                if (col + 4 < K) grad_w[(size_t)nn * K + col + 4] = prms_from_float<W>(sum[1]);
                if (col + 8 < K) grad_w[(size_t)nn * K + col + 8] = prms_from_float<W>(sum[2]);
                if (col + 12 < K) grad_w[(size_t)nn * K + col + 12] = prms_from_float<W>(sum[3]);
            }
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
template<typename T, typename W, typename O, bool MASK_K = false>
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
        if (row < N && (!MASK_K || k0 + col < K)) {
            const auto* src = weight + (size_t)row * K + k0 + col;
            if (!MASK_K || (reinterpret_cast<uintptr_t>(src) & 15) == 0)
                prms_copy_convert_vec<float, W, 4>(b + row * BS + col, src);
            else {
#    pragma unroll
                for (int i = 0; i < 4; ++i) b[row * BS + col + i] = prms_to_float(src[i]);
            }
        } else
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
        if (m < M && (!MASK_K || k0 + cc < K)) {
            const float rv = prms_to_float(r[m]), inv = rpr[m];
            const float rs =
                rv > 0.0f ? (prms_to_float(grad_r_ext[m]) - grad_r_from_h[m] * inv * inv) / ((float)K * rv) : 0.0f;
            float xv[VEC], values[VEC];
            const auto* src = x + (size_t)m * K + k0 + cc;
            auto* dst       = grad_x + (size_t)m * K + k0 + cc;
            if (!MASK_K || (reinterpret_cast<uintptr_t>(src) & 15) == 0)
                prms_load_vec<T, VEC>(xv, src);
            else {
#    pragma unroll
                for (int j = 0; j < VEC; ++j) xv[j] = prms_to_float(src[j]);
            }
#    pragma unroll
            for (int j = 0; j < VEC; ++j) values[j] = shared[rr * OS + cc + j] + rs * xv[j];
            if (!MASK_K || (reinterpret_cast<uintptr_t>(dst) & 15) == 0)
                prms_store_vec<T, VEC>(dst, values);
            else {
#    pragma unroll
                for (int j = 0; j < VEC; ++j) dst[j] = prms_from_float<T>(values[j]);
            }
        }
    }
}

#else  // no MMAC intrinsics on this arch — kernels are never launched at runtime.

template<typename T, typename W, typename O, bool MASK_K = false>
__global__ void __launch_bounds__(PRMS_THREADS)
    proj_rms_ch_grad_x_mma_kernel(const float*, const float*, const float*, const O*, const O*, const T*, const W*, T*,
                                  int, int, int) {}

template<typename T, typename W, typename C, typename O, bool PREPARE, bool ORDERED = false, int GW_SPLITS = 1>
__global__ void __launch_bounds__(PRMS_THREADS)
    proj_rms_ch_bwd_fused_mma_kernel(const O*, const O*, const O*, const O*, const O*, const O*, const O*, const O*,
                                     const T*, const W*, const float*, const float*, const float*, T*, W*, float*,
                                     float*, float*, float*, float*, int, int, int, int, int, float, float) {}

#endif
template<typename T, typename W, typename C, typename O>
__global__ void __launch_bounds__(256)
    proj_rms_ch_bwd_portable_kernel(const O* __restrict__ grad_h_pre, const O* __restrict__ grad_h_post,
                                    const O* __restrict__ grad_h_res, const O* __restrict__ h_pre,
                                    const O* __restrict__ h_post, const O* __restrict__ proj,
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
    const O* prow  = proj + (size_t)row * N;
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
template<typename O>
__global__ void proj_rms_ch_scalar_partials(const O* gpre, const O* gpost, const O* gres, const O* hpre, const O* hpost,
                                            const O* proj, const O* r_ch, float* bias_partials, float* alpha_partials,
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

namespace ftrain {
namespace mhc {
namespace {
// A split transports full FP32 dW accumulators. The last reduction uses
// a fixed partition order for both execution modes.
// Each wave computes both output tiles and reuses its packed BF16 X tile.
// Separate FP32 accumulator fragments preserve each row partition's order.
template<bool FIXED_GLM, bool PAD_ROWS = false, bool MASK_K = false>
__global__ __launch_bounds__(256) void proj_rms_ch_grad_w_compact(const __hip_bfloat16* x, const float* score_grad,
                                                                  float* grad_w, int split_rows, int rows, int outputs,
                                                                  int reduction_size) {
#if defined(__gfx936__) || defined(__gfx938__)
    const int K         = FIXED_GLM ? 16384 : reduction_size;
    const int N         = FIXED_GLM ? 24 : outputs;
    constexpr int MStep = 32, AStride = 42;
    constexpr int Scores = 32 * AStride, Activations = MStep * 16;
    using Words2  = unsigned __attribute__((ext_vector_type(2)));
    using Words4  = unsigned __attribute__((ext_vector_type(4)));
    using Floats4 = float __attribute__((ext_vector_type(4)));
    struct Panel {
        Floats4 score;
        Words4 x;
    };

    extern __shared__ float lds[];
    auto* values  = reinterpret_cast<uint16_t*>(lds + 2 * Scores);
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int col_block  = blockIdx.x * 64 + wave * 16;
    const int row_begin  = blockIdx.y * split_rows;
    const int score_lane = tid ^ ((((tid >> 2) ^ (tid >> 5)) & 1) * 36);
    const int score_row = score_lane / 8, score_col = 4 * (score_lane % 8);
    const int x_row = lane >> 1, x_col = 8 * (lane & 1);
    const int steps = split_rows / MStep;
    DUFragment<accumulator, 16, 16, 8, float> acc[2][4];
#    pragma unroll
    for (auto& out : acc)
#    pragma unroll
        for (auto& a : out) du_fill_fragment(a, 0.0f);

    const auto load = [&](int step, Panel& p) {
        p.score         = {0.f, 0.f, 0.f, 0.f};
        const int first = row_begin + step * MStep;
        if (score_col < N) {
            const float* gp = score_grad + size_t(first + score_row) * N + score_col;
            asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(p.score) : "v"(gp) : "memory");
        }
        const auto* input = x + size_t(first + x_row) * K + col_block + x_col;
        asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(p.x) : "v"(input) : "memory");
    };
    const auto publish = [&](int slot, const Panel& p) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) lds[slot * Scores + (score_col + i) * AStride + score_row] = p.score[i];
        uint16_t* dst = values + (slot * 4 + wave) * Activations + x_row * 16 + x_col;
        auto* addr    = reinterpret_cast<Words4*>(dst);
        *addr         = p.x;
    };
    auto update = [&](int slot) {
        const float* a        = lds + slot * Scores + (lane & 15) * AStride + 2 * (lane >> 4);
        const uint16_t* b     = values + (slot * 4 + wave) * Activations + 2 * (lane >> 4) * 16 + (lane & 14);
        const unsigned a_addr = (unsigned)(uintptr_t)a, b_addr = (unsigned)(uintptr_t)b;
        const int shift = (lane & 1) * 16;
        const auto pair = [&](auto first) {
            constexpr int i = decltype(first)::value;
            Words2 a0, a1, a2, a3, b0, b1;
            asm volatile(
                "ds_read_b64 %0, %6 offset:%c8\n\t"
                "ds_read_b64 %1, %6 offset:%c9\n\t"
                "ds_read_b64 %2, %6 offset:%c10\n\t"
                "ds_read_b64 %3, %6 offset:%c11\n\t"
                "ds_read2_b32 %4, %7 offset0:%c12 offset1:%c13\n\t"
                "ds_read2_b32 %5, %7 offset0:%c14 offset1:%c15\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(a0), "=&v"(a1), "=&v"(a2), "=&v"(a3), "=&v"(b0), "=&v"(b1)
                : "v"(a_addr), "v"(b_addr), "i"(i * 32), "i"((i + 1) * 32),
                  "i"(16 * AStride * 4 + i * 32), "i"(16 * AStride * 4 + (i + 1) * 32),
                  "i"(i * 64), "i"(i * 64 + 8), "i"((i + 1) * 64), "i"((i + 1) * 64 + 8)
                : "memory");
            DUFragment<matrix_a, 16, 16, 8, float, row_major> a_frag[2][2];
            DUFragment<matrix_b, 16, 16, 8, float, col_major> b_frag[2];
            __builtin_memcpy(a_frag[0][0].x, &a0, sizeof(a0));
            __builtin_memcpy(a_frag[0][1].x, &a1, sizeof(a1));
            __builtin_memcpy(a_frag[1][0].x, &a2, sizeof(a2));
            __builtin_memcpy(a_frag[1][1].x, &a3, sizeof(a3));
#    pragma unroll
            for (int e = 0; e < 2; ++e) {
                b_frag[0].x[e] = __uint_as_float((b0[e] >> shift) << 16);
                b_frag[1].x[e] = __uint_as_float((b1[e] >> shift) << 16);
            }
#    pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                du_mma_sync(acc[tile][i], a_frag[tile][0], b_frag[0], acc[tile][i]);
                du_mma_sync(acc[tile][i + 1], a_frag[tile][1], b_frag[1], acc[tile][i + 1]);
            }
        };
        pair(std::integral_constant<int, 0>{});
        pair(std::integral_constant<int, 2>{});
    };

    const auto read_checked_panel = [&](int step) {
        const int first = row_begin + step * MStep;
        Panel panel{};
        if (score_col < N && first + score_row < rows) {
            const auto* gp = score_grad + size_t(first + score_row) * N + score_col;
            if (!MASK_K || (reinterpret_cast<uintptr_t>(gp) & 15) == 0)
                panel.score = *reinterpret_cast<const Floats4*>(gp);
            else
                panel.score = {gp[0], gp[1], gp[2], gp[3]};
        }
        if (first + x_row < rows && (!MASK_K || col_block + x_col < K)) {
            const auto* input = x + size_t(first + x_row) * K + col_block + x_col;
            if (!MASK_K || (reinterpret_cast<uintptr_t>(input) & 15) == 0) {
                panel.x = *reinterpret_cast<const Words4*>(input);
            } else {
                __hip_bfloat16 values[8];
#    pragma unroll
                for (int i = 0; i < 8; ++i) values[i] = input[i];
                __builtin_memcpy(&panel.x, values, sizeof(panel.x));
            }
        }
        return panel;
    };
#    if defined(__gfx938__)
    if (MASK_K || ((!PAD_ROWS || row_begin <= rows - split_rows) && (PAD_ROWS || steps % 2 != 0))) {
        const auto read_panel = [&](int step) {
            if constexpr (MASK_K) return read_checked_panel(step);
            Panel panel{};
            const int first = row_begin + step * MStep;
            if (score_col < N) {
                const float* score = score_grad + size_t(first + score_row) * N + score_col;
                panel.score        = *reinterpret_cast<const Floats4*>(score);
            }
            const auto* input = x + size_t(first + x_row) * K + col_block + x_col;
            panel.x           = *reinterpret_cast<const Words4*>(input);
            return panel;
        };
        publish(0, read_panel(0));
        __syncthreads();
        for (int step = 1; step < steps; ++step) {
            const Panel next = read_panel(step);
            update((step - 1) & 1);
            publish(step & 1, next);
            __syncthreads();
        }
        update((steps - 1) & 1);
    } else
#    endif
        if (!MASK_K && !PAD_ROWS && steps % 2 == 0) {
        Panel first{}, near{}, far{};
        load(0, first);
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(first.score), "+v"(first.x)::"memory");
        publish(0, first);
        __syncthreads();
        if (steps > 1) load(1, near);
        if (steps > 2) load(2, far);
        int step = 0;
#    pragma unroll 1
        for (; step + 2 < steps; step += 2) {
            // Every wave issues one activation and one partial score load per
            // panel. Wait for the older pair while the newer pair can progress.
            asm volatile("s_waitcnt vmcnt(2)"
                         : "+v"(near.score), "+v"(near.x)
                         : "v"(acc[0][0].x[0]), "v"(acc[1][0].x[0])
                         : "memory");
            publish((step + 1) & 1, near);
            if (step + 3 < steps) load(step + 3, near);
            update(step & 1);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
            if (step + 3 < steps) {
                asm volatile("s_waitcnt vmcnt(2)"
                             : "+v"(far.score), "+v"(far.x)
                             : "v"(acc[0][0].x[0]), "v"(acc[1][0].x[0])
                             : "memory");
            } else {
                asm volatile("s_waitcnt vmcnt(0)"
                             : "+v"(far.score), "+v"(far.x)
                             : "v"(acc[0][0].x[0]), "v"(acc[1][0].x[0])
                             : "memory");
            }
            publish((step + 2) & 1, far);
            if (step + 4 < steps) load(step + 4, far);
            update((step + 1) & 1);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
        }
        if (step + 1 < steps) {
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(near.score), "+v"(near.x)::"memory");
            publish((step + 1) & 1, near);
            update(step & 1);
            __syncthreads();
            ++step;
        }
        update(step & 1);
    } else {
        // Zero-pad the last row partition using compiler-tracked vector
        // loads. Masked lanes cannot share the two-load VMEM wait schedule.
        for (int step = 0; step < steps; ++step) {
            publish(0, read_checked_panel(step));
            __syncthreads();
            update(0);
            __syncthreads();
        }
    }
    grad_w += size_t(blockIdx.y) * N * K;
#    pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int n = tile * 16 + (lane & 15);
        if (n < N) {
#    pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = 0;
#    pragma unroll
                for (int k = 0; k < 4; ++k) v += acc[tile][k].x[e];
                const int col = col_block + (lane >> 4) + 4 * e;
                if (!MASK_K || col < K) grad_w[size_t(n) * K + col] = v;
            }
        }
    }
#endif
}

// Reuse the completed split-dW scratch for a private FP32 W permutation.
// Compute one radial term per input row for the gradient epilogue.
__global__ void proj_rms_ch_pack_grad_x_weights(const float* w, float* packed, const float* inv, const float* rms,
                                                const float* rms_grad, float* radial, int rows, int N, int K) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < rows) {
        const float r = rms[t], inv_r = inv[t];
        radial[t] = r > 0 ? (rms_grad[t] - radial[t] * inv_r * inv_r) / (K * r) : 0;
    }
    const unsigned i            = t * 4;
    const unsigned packed_count = ((N + 7) & ~7) * K;
    if (i >= packed_count) return;
    const int tile = t / 64, lane = t % 64;
    float4 p{};
    float* dst = &p.x;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n        = (tile / (K / 32)) * 8 + 2 * (lane >> 4) + (e & 1);
        const int physical = (lane & 15) + 16 * (e / 2);
#if defined(__gfx938__)
        const int permuted = (physical & 3) + 8 * ((physical >> 2) & 3) + 4 * (physical >> 4);
#else
        const int permuted = 8 * (physical & 3) + ((physical >> 2) & 3) + 4 * (physical >> 4);
#endif
        dst[e] = n < N ? w[size_t(n) * K + (tile % (K / 32)) * 32 + permuted] : 0.0f;
    }
    *reinterpret_cast<float4*>(packed + i) = p;
}

template<int FixedK, int Rows = 64>
__global__ __launch_bounds__(128) void proj_rms_ch_grad_x_packed(const float* score_grad, const float* radial,
                                                                 const __hip_bfloat16* x, const float* weights,
                                                                 __hip_bfloat16* grad_x, int outputs,
                                                                 int reduction_size) {
#if defined(__gfx936__) || defined(__gfx938__)
    const int K            = FixedK ? FixedK : reduction_size;
    const int N            = FixedK ? 24 : outputs;
    constexpr int Channels = 64, Panel = 8, RowPanels = Rows / 16;
    const int panels = (N + Panel - 1) / Panel;
    using Pair       = float __attribute__((ext_vector_type(2)));
    using Quad       = float __attribute__((ext_vector_type(4)));
    using SharedPair = Pair __attribute__((address_space(3)));
    __shared__ __align__(16) float score_tile[2][Rows * Panel];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int row0 = blockIdx.y * Rows, col0 = blockIdx.x * Channels;

    struct Tile {
        Quad w;
        float gp[RowPanels];
    };
    auto load = [&](int p) {
        Tile t;
        const size_t i = (size_t(p) * (K / 32) + col0 / 32 + wave) * 256 + 4 * lane;
        const auto w   = *reinterpret_cast<const float4*>(weights + i);
        t.w            = {w.x, w.y, w.z, w.w};
#    pragma unroll
        for (int j = 0; j < RowPanels; ++j) {
            const int output = p * Panel + (tid & 7);
            t.gp[j]          = output < N ? score_grad[size_t(row0 + (tid >> 3) + 16 * j) * N + output] : 0.0f;
        }
        return t;
    };
    auto publish = [&](float* dst, const Tile& t) {
#    pragma unroll
        for (int j = 0; j < RowPanels; ++j)
            dst[((tid >> 3) + 16 * j) * Panel + ((tid & 7) ^ ((tid >> 4) & 6))] = t.gp[j];
    };

    using Words = unsigned __attribute__((ext_vector_type(4)));
    struct Input {
        Words x;
        float radial;
    };
    const int col = col0 + 32 * wave + 8 * (lane & 3);
    auto prefetch = [&](int row) {
        Input in;
        const auto* px = x + size_t(row) * K + col;
        const auto* pr = radial + row;
        asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(in.x) : "v"(px) : "memory");
        asm volatile("global_load_dword %0, %1, off" : "=v"(in.radial) : "v"(pr) : "memory");
        return in;
    };
    Input input{};

    Quad acc[RowPanels][2]{};
    Tile t = load(0);
    publish(score_tile[0], t);
    __syncthreads();
#    pragma unroll
    for (int p = 0; p < panels; ++p) {
        const Quad w = t.w;
        if (p + 1 < panels)
            t = load(p + 1);
        else
            input = prefetch(row0 + (lane >> 2));
        const float* smem = score_tile[p % 2];
        Pair g[RowPanels];
        const int reduction = (2 * (lane >> 4)) ^ ((lane >> 1) & 6);
#    pragma unroll
        for (int j = 0; j < RowPanels; ++j)
            g[j] = *(const volatile SharedPair*)(smem + (16 * j + (lane & 15)) * Panel + reduction);
        if constexpr (RowPanels == 4) {
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(g[0]), "+v"(g[1]), "+v"(g[2]), "+v"(g[3])::"memory");
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(g[0]), "+v"(g[1]), "+v"(g[2])::"memory");
        }
        const Pair wp[2] = {
            {w[0], w[1]},
            {w[2], w[3]}
        };
#    pragma unroll
        for (int j = 0; j < RowPanels; ++j) {
#    pragma unroll
            for (int i = 0; i < 2; ++i) {
#    if defined(__gfx938__)
                acc[j][i] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(g[j], wp[i], acc[j][i], true, false);
#    else
                acc[j][i] = __builtin_amdgcn_mmac_f32_16x16x8f32(g[j], wp[i], acc[j][i]);
#    endif
            }
        }
        if (p + 1 < panels) {
            publish(score_tile[(p + 1) % 2], t);
            __syncthreads();
        }
    }

    const int source_lane = (lane >> 2) + 16 * (lane & 3);
#    pragma unroll
    for (int j = 0; j < RowPanels; ++j) {
        const int row = row0 + 16 * j + (lane >> 2);
        Input next{};
        // There are exactly two older VMEM loads for the current 16 rows.
        // Keep the next pair in flight during the lane transpose and store.
        if (j + 1 < RowPanels) {
            next = prefetch(row + 16);
            asm volatile("s_waitcnt vmcnt(2)" : "+v"(input.x), "+v"(input.radial)::"memory");
        } else {
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(input.x), "+v"(input.radial)::"memory");
        }
        __hip_bfloat16 activations[8];
        __builtin_memcpy(activations, &input.x, sizeof(input.x));
        float result[8];
        const float scale = input.radial;
#    pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned bits = __float_as_uint(acc[j][e / 4][e % 4]);
#    if defined(__gfx936__)
            const unsigned ordered = __builtin_amdgcn_ds_bpermute(source_lane * 4, bits);
#    else
            const unsigned lo      = __builtin_amdgcn_ds_bpermute((source_lane & 31) * 4, bits);
            const unsigned hi      = __builtin_amdgcn_ds_bpermute(((source_lane & 31) + 32) * 4, bits);
            const unsigned ordered = source_lane & 32 ? hi : lo;
#    endif
            result[e] = fmaf(scale, prms_to_float(activations[e]), __uint_as_float(ordered));
        }
        auto* output = grad_x + size_t(row) * K + col;
#    if defined(__gfx938__)
        // The packed instruction canonicalizes NaNs. Keep the scalar HIP
        // conversion for that case so sign and payload retain existing behavior.
        unsigned largest = 0;
#        pragma unroll
        for (int e = 0; e < 8; ++e) largest = max(largest, __float_as_uint(result[e]) & 0x7fffffffu);
        if (largest <= 0x7f800000u) {
            Words bits;
#        pragma unroll
            for (int e = 0; e < 4; ++e) {
                const auto value = __builtin_hcu_cvt_pk_bf16_f32(0, result[2 * e], 0, result[2 * e + 1], 0);
                unsigned word;
                __builtin_memcpy(&word, &value, sizeof(word));
                bits[e] = word;
            }
            __builtin_memcpy(output, &bits, sizeof(bits));
        } else
#    endif
        {
            prms_store_vec<__hip_bfloat16, 8>(output, result);
        }
        input = next;
    }
#endif
}

constexpr int PRMS_GRAD_W_SPLITS = 4;
static bool prms_ch_masked_grad_shape(int rows, int outputs, int reduction) {
    return rows >= 64 && outputs > 16 && outputs <= 32 && outputs % 4 == 0 && reduction >= 4096 &&
           reduction % 16 == 0 && reduction % 256 != 0;
}

static bool prms_ch_split_grad_w_shape(int M, int N, int K) {
    return N > 16 && N <= 32 && N % 4 == 0 && K >= 7168 && K % 256 == 0 &&
           (M >= 2048 || (M >= 512 && (ftrain::currentDevice().arch == "gfx938")));
}

static bool prms_ch_pack_grad_x_shape(int rows, int outputs, int reduction) {
    // Register panels use eight output rows and 64 contiguous channels.
    // Keep K tails on the ordinary MMAC route; M tails use a separate launch.
    return rows / 64 <= 65535 && outputs >= 16 && outputs <= 32 && outputs % 4 == 0 && reduction >= 7168 &&
           reduction % 256 == 0 &&
           (rows >= 2048 || (rows >= 512 && outputs > 16 && (ftrain::currentDevice().arch == "gfx938")));
}

static size_t prms_ch_gradient_scratch(int rows, int outputs, int reduction) {
    if (prms_ch_split_grad_w_shape(rows, outputs, reduction) || prms_ch_masked_grad_shape(rows, outputs, reduction))
        return size_t(PRMS_GRAD_W_SPLITS) * outputs * reduction;
    return prms_ch_pack_grad_x_shape(rows, outputs, reduction) ? size_t((outputs + 7) & ~7) * reduction + 3 : 0;
}

static __global__ void proj_rms_ch_finish_grad_w(const float* partials, float* grad_w, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float accum = 0;
#pragma unroll
    for (int part = 0; part < PRMS_GRAD_W_SPLITS; ++part) accum += partials[size_t(part) * count + i];
    grad_w[i] = accum;
}

template<class Implementation, typename T, typename W, typename KernelStorage, typename O>
static bool launch_proj_rms_ch_bwd_single_t(hipStream_t stream, const O* grad_h_pre, const O* grad_h_post,
                                            const O* grad_h_res, const O* h_pre, const O* h_post, const O* proj,
                                            const O* r_ch, const O* grad_r_ch, const T* x, const W* w,
                                            const float* alpha_pre, const float* alpha_post, const float* alpha_res,
                                            T* grad_x, W* grad_w, float* grad_bias, float* grad_alpha, float* workspace,
                                            int M, int N, int n, int K, float eps, float compute_h_eps, bool ordered);

template<class Implementation, typename T, typename W, typename KernelStorage, typename O>
static bool launch_proj_rms_ch_bwd_single_t(hipStream_t stream, const O* grad_h_pre, const O* grad_h_post,
                                            const O* grad_h_res, const O* h_pre, const O* h_post, const O* proj,
                                            const O* r_ch, const O* grad_r_ch, const T* x, const W* w,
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
        const int nbw                 = ((N + 15) / 16) * (K / 64);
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
            hipLaunchKernelGGL((proj_rms_ch_bwd_fused_mma_kernel<T, W, KernelStorage, O, true, true>),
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
            hipLaunchKernelGGL((proj_rms_ch_bwd_fused_mma_kernel<T, W, KernelStorage, O, true>),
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
        bool split_grad_w = false;
        if constexpr (use_mma_grad_x && std::is_same<T, __hip_bfloat16>::value && std::is_same<W, float>::value) {
            const bool aligned = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gpv_scr)) & 15) == 0;
            const bool masked  = prms_ch_masked_grad_shape(M, N, K);
            split_grad_w       = masked || (prms_ch_split_grad_w_shape(M, N, K) && (aligned || M % 128 == 0));
            if (split_grad_w) {
                float* partials = alpha_partials + size_t(tiles) * N;
                if (masked) {
                    constexpr size_t gw_lds = 2 * 32 * 42 * sizeof(float) + 2 * 4 * 32 * 16 * sizeof(uint16_t);
                    const int split_rows    = ((M - 1) / (32 * PRMS_GRAD_W_SPLITS) + 1) * 32;
                    hipLaunchKernelGGL((proj_rms_ch_grad_w_compact<false, true, true>),
                                       dim3((K + 63) / 64, PRMS_GRAD_W_SPLITS),
                                       256,
                                       gw_lds,
                                       stream,
                                       x,
                                       gpv_scr,
                                       partials,
                                       split_rows,
                                       M,
                                       N,
                                       K);
                } else if (aligned) {
                    constexpr size_t gw_lds = 2 * 32 * 42 * sizeof(float) + 2 * 4 * 32 * 16 * sizeof(uint16_t);
                    const dim3 grid(K / 64, PRMS_GRAD_W_SPLITS);
                    constexpr int rows_per_partition_step = 32 * PRMS_GRAD_W_SPLITS;
                    const int split_rows                  = ((M - 1) / rows_per_partition_step + 1) * 32;
                    if (M % rows_per_partition_step != 0) {
                        hipLaunchKernelGGL((proj_rms_ch_grad_w_compact<false, true>),
                                           grid,
                                           256,
                                           gw_lds,
                                           stream,
                                           x,
                                           gpv_scr,
                                           partials,
                                           split_rows,
                                           M,
                                           N,
                                           K);
                    } else if (N == 24 && K == 16384) {
                        hipLaunchKernelGGL((proj_rms_ch_grad_w_compact<true>),
                                           grid,
                                           256,
                                           gw_lds,
                                           stream,
                                           x,
                                           gpv_scr,
                                           partials,
                                           split_rows,
                                           M,
                                           N,
                                           K);
                    } else {
                        hipLaunchKernelGGL((proj_rms_ch_grad_w_compact<false>),
                                           grid,
                                           256,
                                           gw_lds,
                                           stream,
                                           x,
                                           gpv_scr,
                                           partials,
                                           split_rows,
                                           M,
                                           N,
                                           K);
                    }
                } else {
                    hipLaunchKernelGGL(
                        (proj_rms_ch_bwd_fused_mma_kernel<T, W, KernelStorage, O, false, false, PRMS_GRAD_W_SPLITS>),
                        dim3((K / 64) * ((N + 31) / 32), PRMS_GRAD_W_SPLITS),
                        PRMS_THREADS,
                        2 * 32 * (GW_MS_L + GW_PAD_L) * sizeof(KernelStorage) + 2 * 64 * (GW_MS_L + 2) * sizeof(T),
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
                        partials,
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
                const auto status = hipGetLastError();
                if (status != hipSuccess)
                    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "split grad-W launch: %s", hipGetErrorString(status));
                hipLaunchKernelGGL(
                    proj_rms_ch_finish_grad_w, dim3((N * K + 255) / 256), 256, 0, stream, partials, grad_w, N * K);
            }
        }
        if (!split_grad_w) {
            hipLaunchKernelGGL((proj_rms_ch_bwd_fused_mma_kernel<T, W, KernelStorage, O, false>),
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
        }
        {
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                             "proj_rms_compute_h_bwd kernel launch failed: %s",
                             hipGetErrorString(status));
            }
        }
        if constexpr (use_mma_grad_x) {
            const auto launch_grad_x = [&] {
                if constexpr (std::is_same_v<T, __hip_bfloat16> && std::is_same_v<W, float> &&
                              std::is_same_v<O, float>) {
                    if (prms_ch_masked_grad_shape(M, N, K)) {
                        hipLaunchKernelGGL((proj_rms_ch_grad_x_mma_kernel<T, W, O, true>),
                                           dim3((K + 63) / 64, (M + 63) / 64),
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
                        return;
                    }
                }
                hipLaunchKernelGGL((proj_rms_ch_grad_x_mma_kernel<T, W, O>),
                                   dim3(K / 64, (M + 63) / 64),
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
            };
            if constexpr (std::is_same<T, __hip_bfloat16>::value && std::is_same<W, float>::value &&
                          std::is_same<O, float>::value) {
                if (prms_ch_pack_grad_x_shape(M, N, K) &&
                    ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(grad_x)) & 15) == 0) {
                    const auto end = reinterpret_cast<uintptr_t>(alpha_partials + size_t(tiles) * N);
                    auto* packed_w = reinterpret_cast<float*>((end + 15) & ~uintptr_t(15));
                    // A 48-row tile avoids a separate remainder launch when
                    // a 64-row tile cannot cover the whole batch.
                    const int row_tile       = M % 64 != 0 && M % 48 == 0 && M / 48 <= 65535 ? 48 : 64;
                    const int full_rows      = M / row_tile * row_tile;
                    const int padded_outputs = (N + 7) & ~7;
                    hipLaunchKernelGGL(proj_rms_ch_pack_grad_x_weights,
                                       dim3((std::max(full_rows, padded_outputs * K / 4) + 255) / 256),
                                       256,
                                       0,
                                       stream,
                                       w,
                                       packed_w,
                                       rpr_scr,
                                       r_ch,
                                       grad_r_ch,
                                       gr_scr,
                                       full_rows,
                                       N,
                                       K);
                    const auto status = hipGetLastError();
                    if (status != hipSuccess)
                        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "grad-X launch: %s", hipGetErrorString(status));
                    const dim3 packed_grid(K / 64, full_rows / row_tile);
                    if (row_tile == 48) {
                        hipLaunchKernelGGL((proj_rms_ch_grad_x_packed<0, 48>),
                                           packed_grid,
                                           128,
                                           0,
                                           stream,
                                           gpv_scr,
                                           gr_scr,
                                           x,
                                           packed_w,
                                           grad_x,
                                           N,
                                           K);
                    } else if (N == 24 && K == 16384) {
                        hipLaunchKernelGGL((proj_rms_ch_grad_x_packed<16384>),
                                           packed_grid,
                                           128,
                                           0,
                                           stream,
                                           gpv_scr,
                                           gr_scr,
                                           x,
                                           packed_w,
                                           grad_x,
                                           N,
                                           K);
                    } else if (N == 24 && (K == 7168 || K == 8192) && (ftrain::currentDevice().arch == "gfx938")) {
                        if (K == 7168) {
                            hipLaunchKernelGGL((proj_rms_ch_grad_x_packed<7168>),
                                               packed_grid,
                                               128,
                                               0,
                                               stream,
                                               gpv_scr,
                                               gr_scr,
                                               x,
                                               packed_w,
                                               grad_x,
                                               N,
                                               K);
                        } else {
                            hipLaunchKernelGGL((proj_rms_ch_grad_x_packed<8192>),
                                               packed_grid,
                                               128,
                                               0,
                                               stream,
                                               gpv_scr,
                                               gr_scr,
                                               x,
                                               packed_w,
                                               grad_x,
                                               N,
                                               K);
                        }
                    } else {
                        hipLaunchKernelGGL((proj_rms_ch_grad_x_packed<0>),
                                           packed_grid,
                                           128,
                                           0,
                                           stream,
                                           gpv_scr,
                                           gr_scr,
                                           x,
                                           packed_w,
                                           grad_x,
                                           N,
                                           K);
                    }
                    if (full_rows != M) {
                        if (const auto status = hipGetLastError(); status != hipSuccess) {
                            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "packed grad-X: %s", hipGetErrorString(status));
                        }
                        const size_t input_offset = size_t(full_rows) * K;
                        hipLaunchKernelGGL((proj_rms_ch_grad_x_mma_kernel<T, W, O>),
                                           dim3(K / 64, 1),
                                           PRMS_THREADS,
                                           (64 * 40 + 32 * 72) * sizeof(float),
                                           stream,
                                           gpv_scr + size_t(full_rows) * N,
                                           rpr_scr + full_rows,
                                           gr_scr + full_rows,
                                           r_ch + full_rows,
                                           grad_r_ch + full_rows,
                                           x + input_offset,
                                           w,
                                           grad_x + input_offset,
                                           M - full_rows,
                                           N,
                                           K);
                    }
                } else {
                    launch_grad_x();
                }
            } else {
                launch_grad_x();
            }
            const auto status = hipGetLastError();
            if (status != hipSuccess)
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "mapping grad-X launch: %s", hipGetErrorString(status));
        }
        if (ordered) finish_scalars();
        return true;
    }
    const int TX = 16, TY = 16;
    const int nkx = (K + TX - 1) / TX;
    const int nbx = nkx * ((M + TY - 1) / TY);
    const int nbw = nkx * ((N + TY - 1) / TY);
    dim3 grid(nbw + nbx);
    hipLaunchKernelGGL((proj_rms_ch_bwd_portable_kernel<T, W, KernelStorage, O>),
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
        hipLaunchKernelGGL((proj_rms_ch_scalar_partials<O>),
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
static size_t proj_rms_ch_bwd_workspace_floats(int M, int N, int K, bool bf16_fp32) {
    size_t count = 0;
    {
        using KernelStorage = float;
        if (!(Implementation::kPortable)) count = (size_t)M * ((size_t)N + 2);
    }
    if (Implementation::kMmacGradX && bf16_fp32) count += prms_ch_gradient_scratch(M, N, K);
    return count + 2 * ((size_t(M) + 31) / 32) * N;
}

template<class Implementation, typename T, typename W, bool FP32_STATE>
static bool launch_proj_rms_ch_bwd_single(hipStream_t stream, const void* grad_h_pre, const void* grad_h_post,
                                          const void* grad_h_res, const void* h_pre, const void* h_post,
                                          const void* proj, const void* r_ch, const void* grad_r_ch, const void* x,
                                          const void* w, const float* alpha_pre, const float* alpha_post,
                                          const float* alpha_res, void* grad_x, void* grad_w, float* grad_bias,
                                          float* grad_alpha, float* workspace, int M, int N, int n, int K, float eps,
                                          float compute_h_eps, bool ordered) {
    {
        using KernelStorage = float;
        using O             = std::conditional_t<FP32_STATE, float, T>;
        return launch_proj_rms_ch_bwd_single_t<Implementation, T, W, KernelStorage, O>(
            stream,
            static_cast<const O*>(grad_h_pre),
            static_cast<const O*>(grad_h_post),
            static_cast<const O*>(grad_h_res),
            static_cast<const O*>(h_pre),
            static_cast<const O*>(h_post),
            static_cast<const O*>(proj),
            static_cast<const O*>(r_ch),
            static_cast<const O*>(grad_r_ch),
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
std::uint64_t mixedFp32ProjRmsComputeHBwdWorkspaceFloats(int rows, int outputs, int reduction, bool bf16_fp32) {
    return static_cast<std::uint64_t>(
        proj_rms_ch_bwd_workspace_floats<Implementation>(rows, outputs, reduction, bf16_fp32));
}

void mixedFp32ProjRmsComputeHBwdZeroMemory(hipStream_t stream, void* memory, std::uint64_t bytes) {
    if (bytes == 0 || memory == nullptr) { return; }
    const hipError_t status = hipMemsetAsync(memory, 0, static_cast<std::size_t>(bytes), stream);
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "Workspace zero-fill failed: %s", hipGetErrorString(status));
    }
}

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template std::uint64_t mixedFp32ProjRmsComputeHBwdWorkspaceFloats<MixedFp32ProjRmsComputeHBwdMmacGradX>(int rows,
                                                                                                        int outputs,
                                                                                                        int reduction,
                                                                                                        bool bf16_fp32);
template std::uint64_t mixedFp32ProjRmsComputeHBwdWorkspaceFloats<MixedFp32ProjRmsComputeHBwd>(int rows, int outputs,
                                                                                               int reduction,
                                                                                               bool bf16_fp32);
template std::uint64_t mixedFp32ProjRmsComputeHBwdWorkspaceFloats<MixedFp32ProjRmsComputeHBwdMmac>(int rows,
                                                                                                   int outputs,
                                                                                                   int reduction,
                                                                                                   bool bf16_fp32);
}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {

template<class Implementation, FTrainDataType X_TYPE, FTrainDataType W_TYPE, bool FP32_STATE>
bool launchMixedFp32ProjRmsComputeHBwd(hipStream_t stream, const void* grad_h_pre, const void* grad_h_post,
                                       const void* grad_h_res, const void* grad_r, const void* h_pre,
                                       const void* h_post, const void* proj, const void* r, const void* x,
                                       const void* weight, const float* alpha_pre, const float* alpha_post,
                                       const float* alpha_res, void* grad_x, void* grad_weight, float* grad_alpha,
                                       float* grad_bias, float* workspace, int rows, int outputs, int num_streams,
                                       int reduction, float eps, float compute_h_eps, bool ordered,
                                       FTrainDataType x_type, FTrainDataType weight_type) {
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_BF16 && W_TYPE == FTRAIN_DATA_TYPE_FP16) {
        return launch_proj_rms_ch_bwd_single<Implementation, __hip_bfloat16, __half, FP32_STATE>(stream,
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
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_BF16 && W_TYPE == FTRAIN_DATA_TYPE_FP32) {
        return launch_proj_rms_ch_bwd_single<Implementation, __hip_bfloat16, float, FP32_STATE>(stream,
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
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_FP16 && W_TYPE == FTRAIN_DATA_TYPE_BF16) {
        return launch_proj_rms_ch_bwd_single<Implementation, __half, __hip_bfloat16, FP32_STATE>(stream,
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
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_FP16 && W_TYPE == FTRAIN_DATA_TYPE_FP32) {
        return launch_proj_rms_ch_bwd_single<Implementation, __half, float, FP32_STATE>(stream,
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
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_FP32 && W_TYPE == FTRAIN_DATA_TYPE_BF16) {
        return launch_proj_rms_ch_bwd_single<Implementation, float, __hip_bfloat16, FP32_STATE>(stream,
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
    if constexpr (X_TYPE == FTRAIN_DATA_TYPE_FP32 && W_TYPE == FTRAIN_DATA_TYPE_FP16) {
        return launch_proj_rms_ch_bwd_single<Implementation, float, __half, FP32_STATE>(stream,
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
    return false;
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_STATE(Implementation, X_TYPE, W_TYPE, FP32_STATE)                     \
    template bool launchMixedFp32ProjRmsComputeHBwd<Implementation, X_TYPE, W_TYPE, FP32_STATE>( \
        hipStream_t stream,                                                                      \
        const void* grad_h_pre,                                                                  \
        const void* grad_h_post,                                                                 \
        const void* grad_h_res,                                                                  \
        const void* grad_r,                                                                      \
        const void* h_pre,                                                                       \
        const void* h_post,                                                                      \
        const void* proj,                                                                        \
        const void* r,                                                                           \
        const void* x,                                                                           \
        const void* weight,                                                                      \
        const float* alpha_pre,                                                                  \
        const float* alpha_post,                                                                 \
        const float* alpha_res,                                                                  \
        void* grad_x,                                                                            \
        void* grad_weight,                                                                       \
        float* grad_alpha,                                                                       \
        float* grad_bias,                                                                        \
        float* workspace,                                                                        \
        int rows,                                                                                \
        int outputs,                                                                             \
        int num_streams,                                                                         \
        int reduction,                                                                           \
        float eps,                                                                               \
        float compute_h_eps,                                                                     \
        bool ordered,                                                                            \
        FTrainDataType x_type,                                                                   \
        FTrainDataType weight_type);
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, X_TYPE, W_TYPE)    \
    FTRAIN_INSTANTIATE_STATE(Implementation, X_TYPE, W_TYPE, false); \
    FTRAIN_INSTANTIATE_STATE(Implementation, X_TYPE, W_TYPE, true);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_0(Implementation, W_TYPE)               \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_FP32, W_TYPE); \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_BF16, W_TYPE);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_1(Implementation, W_TYPE)               \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_FP32, W_TYPE); \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_FP16, W_TYPE);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_2(Implementation, W_TYPE)               \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_FP16, W_TYPE); \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, FTRAIN_DATA_TYPE_BF16, W_TYPE);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(MixedFp32ProjRmsComputeHBwd, FTRAIN_DATA_TYPE_FP32);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(MixedFp32ProjRmsComputeHBwd, FTRAIN_DATA_TYPE_FP16);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(MixedFp32ProjRmsComputeHBwd, FTRAIN_DATA_TYPE_BF16);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(MixedFp32ProjRmsComputeHBwdMmac, FTRAIN_DATA_TYPE_FP32);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(MixedFp32ProjRmsComputeHBwdMmac, FTRAIN_DATA_TYPE_FP16);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(MixedFp32ProjRmsComputeHBwdMmac, FTRAIN_DATA_TYPE_BF16);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(MixedFp32ProjRmsComputeHBwdMmacGradX, FTRAIN_DATA_TYPE_FP32);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(MixedFp32ProjRmsComputeHBwdMmacGradX, FTRAIN_DATA_TYPE_FP16);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(MixedFp32ProjRmsComputeHBwdMmacGradX, FTRAIN_DATA_TYPE_BF16);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_2
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_1
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_0
#undef FTRAIN_INSTANTIATE_LAUNCH
#undef FTRAIN_INSTANTIATE_STATE

}  // namespace mhc
}  // namespace ftrain
