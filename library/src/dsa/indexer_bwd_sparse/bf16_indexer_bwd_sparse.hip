// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>
#include <optional>
#include <stdint.h>
#include <type_traits>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipcub/block/block_radix_sort.hpp>
#include <hipcub/device/device_radix_sort.hpp>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/bf16_indexer_bwd_sparse.hpp"

#if FTRAIN_DSA_SUPPORTED_DEVICE
#    include <du_mma.h>
#endif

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

namespace hip_dsa_numeric {

__device__ __forceinline__ static uint16_t bf16_rne(float value) { return __builtin_bit_cast(uint16_t, (__bf16)value); }

__device__ __forceinline__ static uint32_t bf16_pair(float lo, float hi) {
#if defined(__gfx938__)
    // Exact call shape from the local Hygon FlashMLA and FlashAttention sources.
    // gfx936 lacks hcu-bf16-insts; use the verified compiler lowering below.
    auto bits = __builtin_hcu_cvt_pk_bf16_f32(0, lo, 0, hi, 0);
    return __builtin_bit_cast(uint32_t, bits);
#else
    using Float2  = float __attribute__((ext_vector_type(2)));
    using BFloat2 = __bf16 __attribute__((ext_vector_type(2)));
    BFloat2 bits  = __builtin_convertvector((Float2){lo, hi}, BFloat2);
    return __builtin_bit_cast(uint32_t, bits);
#endif
}
}  // namespace hip_dsa_numeric

// Adapted from fused_dsa/hip_dsa/kernels/indexer_bwd.hip.

/**
 * indexer_bwd.hip
 * HIP kernels for DSA indexer backward (sparse and dense).
 *
 * Fused MMAC compute implementations (mixed inputs are normalized by bindings):
 *   - indexer_bwd_sparse: one kernel computes provided predict -> score gradient -> dq/dw/dk.
 *   - indexer_bwd_dense: fused P1/P2/dq/dk pipeline (see dense_mmac.hip).
 * Non-fused kernels were removed; the bindings error out on unsupported shapes.
 */

typedef uint16_t bf16;

#define MAX_H 128
#define MAX_D 128      // indexer head_dim for DSv4
#define IDXB_CHUNK 16  // 16-key chunk: half the K arena -> more CTAs/CU
#define IDXB_THREADS 256

// ---------------------------------------------------------------------------
// bf16 conversion + vectorized load helpers
// ---------------------------------------------------------------------------

__device__ static inline float bf16_to_float(uint16_t v) {
    union {
        float f;
        uint32_t u;
    } conv;
    conv.u = (uint32_t)v << 16;
    return conv.f;
}

__device__ __forceinline__ static uint16_t float_to_bf16(float f) { return hip_dsa_numeric::bf16_rne(f); }

#if defined(__HIP_PLATFORM_AMD__) && __has_builtin(__builtin_amdgcn_flat_atomic_fadd_f32)

#else

#endif

// FP32 scratch may retain MMAC column order; public dK is restored at cast.
template<bool SWIZZLED>
__device__ __forceinline__ static float4 idxb_cast_load(const float4* src, size_t i) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if constexpr (SWIZZLED) {
        const float* p = (const float*)src + (i / 4) * 16 + (i % 4);
        return make_float4(p[0], p[4], p[8], p[12]);
    }
#endif
    return src[i];
}

#if FTRAIN_DSA_SUPPORTED_DEVICE

using namespace du::dumma;
typedef __hip_bfloat16 hbf16;

using idxb_floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;

#    if defined(__gfx92a__)
__device__ __forceinline__ static void idxb_atomic_add4_scalar(float* destination, idxb_floatx4 values) {
#        pragma unroll
    for (int element = 0; element < 4; ++element) { atomicAdd(destination + element, values[element]); }
}
#    endif

// MMAC accumulator lanes g=0..3 own columns {g,g+4,g+8,g+12}.  Transpose
// four participating lanes into contiguous four-float groups before the
// native x4 global atomic on the supported gfx936/gfx938 targets.
__device__ __forceinline__ static void idxb_atomic_add_mmac_row(float* row16, int g, float x0, float x1, float x2,
                                                                float x3) {
    const float p0 = __shfl_xor(x0, 16, 64);
    const float p1 = __shfl_xor(x1, 16, 64);
    const float p2 = __shfl_xor(x2, 16, 64);
    const float p3 = __shfl_xor(x3, 16, 64);
    const float y0 = (g & 1) ? p1 : x0;
    const float y1 = (g & 1) ? x1 : p0;
    const float y2 = (g & 1) ? p3 : x2;
    const float y3 = (g & 1) ? x3 : p2;
    const float q0 = __shfl_xor(y0, 32, 64);
    const float q1 = __shfl_xor(y1, 32, 64);
    const float q2 = __shfl_xor(y2, 32, 64);
    const float q3 = __shfl_xor(y3, 32, 64);
    idxb_floatx4 v;
    v[0] = (g & 2) ? q2 : y0;
    v[1] = (g & 2) ? q3 : y1;
    v[2] = (g & 2) ? y2 : q0;
    v[3] = (g & 2) ? y3 : q1;
#    if defined(__gfx92a__)
    idxb_atomic_add4_scalar(row16 + 4 * g, v);
#    else
    __builtin_amdgcn_global_atomic_fadd_v4f32((idxb_floatx4*)(row16 + 4 * g), v);
#    endif
}

template<bool SWIZZLED>
__device__ __forceinline__ static void idxb_atomic_add_sparse(float* row16, int g, float x0, float x1, float x2,
                                                              float x3) {
    if constexpr (SWIZZLED) {
        idxb_floatx4 v = {x0, x1, x2, x3};
#    if defined(__gfx92a__)
        idxb_atomic_add4_scalar(row16 + 4 * g, v);
#    else
        __builtin_amdgcn_global_atomic_fadd_v4f32((idxb_floatx4*)(row16 + 4 * g), v);
#    endif
        return;
    }
    idxb_atomic_add_mmac_row(row16, g, x0, x1, x2, x3);
}

// Exact HIP BF16 RNE, including NaN/Inf payload handling, without divergent branches.
__device__ __forceinline__ static hbf16 idxb_rne(float f) { return __ushort_as_bfloat16(hip_dsa_numeric::bf16_rne(f)); }

// The sparse API supplies probabilities aligned with its top-k slots.
// Match cuDNN ScoreGradSm90: 128 thread-local sums followed by the same
// ascending serial reduction. Keep predict read-only and overwrite target
// only after every thread has finished reading it.
template<bool SCORE_GLOBAL = false>
__device__ __forceinline__ static void indexer_sparse_score_grad(float* trow, const float* predict, float* score,
                                                                 float* red, int topk, float c) {
    // Match cuDNN SM90's 128-thread score_grad: index_score already
    // contains the forward probabilities. No second score/softmax pass.
    const float eps = expf(-100.f);
    if (threadIdx.x < 128) {
        float local_sum = 0.f;
        for (int pos = threadIdx.x; pos < topk; pos += 128) {
            const float target_eff  = ftrain::dsa::idxb_clamp_min(trow[pos], eps);
            const float pp          = predict[pos];
            const float gate        = pp >= eps ? 1.f : 0.f;
            local_sum              += -target_eff * gate * c;
        }
        red[threadIdx.x] = local_sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
#    pragma unroll
        for (int i = 0; i < 128; i++) sum += red[i];
        red[0] = sum;
    }
    __syncthreads();
    const float sum_grad = red[0];
    if constexpr (SCORE_GLOBAL) {
        float values[8];
#    pragma unroll
        for (int j = 0; j < 8; j++) {
            const int pos = threadIdx.x + j * IDXB_THREADS;
            if (pos < topk) {
                const float target_eff = ftrain::dsa::idxb_clamp_min(trow[pos], eps);
                const float pp         = predict[pos];
                const float gate       = pp >= eps ? 1.f : 0.f;
                const float gi         = -target_eff * gate * c;
                values[j]              = gi - pp * sum_grad;
            }
        }
        __syncthreads();
#    pragma unroll
        for (int j = 0; j < 8; j++) {
            const int pos = threadIdx.x + j * IDXB_THREADS;
            if (pos < topk) trow[pos] = values[j];
        }
        __syncthreads();
    } else {
        for (int pos = threadIdx.x; pos < topk; pos += IDXB_THREADS) {
            const float target_eff = ftrain::dsa::idxb_clamp_min(trow[pos], eps);
            const float pp         = predict[pos];
            const float gate       = pp >= eps ? 1.f : 0.f;
            const float gi         = -target_eff * gate * c;
            score[pos]             = gi - pp * sum_grad;
        }
        __syncthreads();
        for (int pos = threadIdx.x; pos < topk; pos += IDXB_THREADS) trow[pos] = score[pos];
        __syncthreads();
    }
}

// Keep host scalar instantiations unchanged; the tensor specialization reads
// the current device value on every launch, including graph replay.
__device__ __forceinline__ static float idxb_grad_scale(float value) { return value; }
__device__ __forceinline__ static float idxb_grad_scale(const float* value) { return *value; }

// H17..32/D128 needs one-block launch bounds to avoid register spills.
// The paired layout alone still spills under the old two-block bound.
// NW==4 (the D128 fast path) instead benefits from two blocks: hipcc budgets
// 65536/(256*2)=128 VGPRs, which lands 132->128, spills only 16 B/workitem and
// raises resident CTAs from ~4.7 to ~5.55 (+20% waves, -4% kernel time);
// three blocks budget 85 VGPRs and cost +250% from spills.
template<int D, int NW, bool FULL_TILES = false, bool SCORE_GLOBAL = false, bool IDX_GLOBAL = false,
         typename GradScale = float, bool CsrSlots = false, bool ReuseIndices = false, bool CompactDs = false>
__global__ static void __launch_bounds__(IDXB_THREADS,
                                         ((D == 128 && (NW == 2 || (NW == 4 && SCORE_GLOBAL && IDX_GLOBAL))) ? 1 : 2))
    indexer_bwd_sparse_mmac_kernel(const bf16* __restrict__ q,         // (B, Sq, Hq, D)
                                   const bf16* __restrict__ w,         // (B, Sq, Hq)
                                   const bf16* __restrict__ k,         // (B, Sk, D)
                                   float* __restrict__ target,         // (B, Sq, topk) IN-PLACE: overwritten
                                                                       // with grad_signal (cuDNN contract)
                                   const float* __restrict__ predict,  // (B, Sq, topk), read-only probabilities
                                   const int* __restrict__ idxs,       // (B, Sq, topk)
                                   bf16* __restrict__ dq,              // (B, Sq, Hq, D) bf16
                                   bf16* __restrict__ dw,              // (B, Sq, Hq) bf16
                                   float* __restrict__ dk_float,       // (B, Sk, D) f32 (zeroed by caller)
                                   bf16* __restrict__ dk,              // (B, Sk, D) bf16 output
                                   int* __restrict__ done_count,       // zeroed by caller; last-block cast
                                   int B, int Sq, int Sk, int Hq, int topk, float sm_scale, float loss_coeff,
                                   GradScale grad_loss, bool topk_indices_global, const unsigned* remap = nullptr) {
    constexpr bool FAST = D == 128 && (NW == 1 || NW == 2 || NW == 4);
    static_assert(!CompactDs || (D == 128 && NW == 2 && FULL_TILES && CsrSlots && ReuseIndices));
    // dQ uses the register dS fragment on this measured path, leaving
    // dK as the only reader of mask_lds. Orient that private tile for dK.
    constexpr bool TRANSPOSE_MASK = FAST;
    constexpr int ND              = D / 16;
    // K LDS row stride: D+8 (=136 for D=128) was the measured winner of a
    // stride sweep {D, D+1, D+4, D+8} (18.18ms best at sweep time), despite
    // leaving a 2-way conflict pattern on the 16-row B-tile loads.
    constexpr int KLD    = D + 8;
    constexpr int n_warp = NW;  // warps with data
    // Head waves own score/dQ/dW tiles. All four waves can independently
    // own dK column tiles even when TP leaves only one or two head tiles.
    constexpr int dk_warps = D == 128 ? 4 : NW;
    constexpr int n_dc_w   = (ND + dk_warps - 1) / dk_warps;
    const int row          = blockIdx.x;
    if (row >= B * Sq) return;
    const int b    = row / Sq;
    const int lane = threadIdx.x & 63;
    const int warp = threadIdx.x >> 6;
    const int r0   = warp * 16;
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int h    = r0 + r;
    // ``grad_scale = loss_coeff / (B * Sq)``: the KL loss is a *mean* over
    // query rows, so the per-row gradient carries the 1/row_count factor.
    // Matches cuDNN's indexer_backward_wrapper, which folds the same divisor
    // into its runtime ``grad_scale`` (see cudnn DSA indexer_backward/api.py).
    const float c         = (loss_coeff / (float)(B * Sq)) * idxb_grad_scale(grad_loss);
    const bool warp_ok    = (warp < n_warp);
    const bool dk_warp_ok = (warp < dk_warps);

    extern __shared__ char smem_raw[];
    hbf16* k_lds = (hbf16*)smem_raw;  // (IDXB_CHUNK, KLD)
    const int* idx_lds =
        IDX_GLOBAL ? idxs + (size_t)row * topk : (const int*)(k_lds + (size_t)IDXB_CHUNK * KLD);  // [topk]
    float* score = SCORE_GLOBAL ? target + (size_t)row * topk : (float*)(idx_lds + topk);         // [topk]
    float* red   = (float*)(k_lds + (size_t)IDXB_CHUNK * KLD) + (IDX_GLOBAL ? 0 : topk) +
                 (SCORE_GLOBAL ? 0 : topk);  // [IDXB_THREADS]
    // Mask tiles: 4 warps x 2 ntiles x (16 heads x 16 keys).  Row stride
    // 20 bf16 (40B) walks 16 distinct LDS bank groups instead of aliasing
    // 4 rows per bank (stride 16 bf16 = 32B rows).
    hbf16* mask_lds = (hbf16*)(red + IDXB_THREADS);                      // [4][ntiles][16*20]
    float* w_lds    = (float*)(mask_lds + 4 * (IDXB_CHUNK / 16) * 320);  // [Hq]

    const int* idx_row = idxs + (size_t)row * topk;
    float* trow        = target + (size_t)row * topk;

    // Bound both passes by the last valid selection, without assuming that
    // invalid keys form a contiguous suffix.  Empty rows perform no MMAC.
    int last_valid = 0;
    // ---- Load idxs / weights; Q is read directly from global (L1-cached) ----
    for (int i = threadIdx.x; i < topk; i += IDXB_THREADS) {
        if constexpr (!IDX_GLOBAL) ((int*)idx_lds)[i] = idx_row[i];
        if constexpr ((NW == 4 || (NW <= 2 && FULL_TILES && SCORE_GLOBAL))) {
            if (idx_row[i] >= 0 && idx_row[i] < (topk_indices_global ? B * Sk : Sk))
                last_valid = max(last_valid, i + 1);
        }
        if constexpr (!SCORE_GLOBAL) score[i] = 0.0f;
    }
    if constexpr ((NW == 4 || (NW <= 2 && FULL_TILES && SCORE_GLOBAL))) {
#    pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) last_valid = max(last_valid, __shfl_xor(last_valid, offset));
        if (lane == 0) red[warp] = (float)last_valid;
    }
    for (int i = threadIdx.x; i < Hq; i += IDXB_THREADS) w_lds[i] = bf16_to_float(w[row * Hq + i]);
    __syncthreads();

    const float w_h = (h < Hq) ? w_lds[h] : 0.0f;
    // Keep the original tight-register schedule for fewer than four head
    // waves: the variable traversal bound regressed small H=32 workloads.
    // NW counts head waves, not block waves: IDXB_THREADS is always 256 here.
    // All four lane-0 threads wrote red[0..3], including NW=2 (outside warp_ok).
    const int last_key = (NW == 4 || (NW <= 2 && FULL_TILES && SCORE_GLOBAL))
                             ? (int)fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]))
                             : topk;
    const int n_chunks = (last_key + IDXB_CHUNK - 1) / IDXB_CHUNK;
    // All waves must consume the bound before score_grad reuses red[0..127].
    if constexpr (NW == 4 || (NW <= 2 && FULL_TILES && SCORE_GLOBAL)) { __syncthreads(); }

    // The score-MMA Q operand (h x d fragment, 8B per d-tile) is
    // chunk-invariant: cache it in registers once per block so the per-chunk
    // global re-loads disappear (same idea as the dk qdk cache).
    uint64_t qa64[ND];
    if (warp_ok) {
#    pragma unroll
        for (int kk = 0; kk < ND; kk++) {
            const int qrow  = (r0 + r < Hq) ? (r0 + r) : (Hq - 1);
            const hbf16* qp = (const hbf16*)(q + ((size_t)row * Hq + qrow) * D + kk * 16);
            uint64_t v      = *(const uint64_t*)(qp + (g << 2));
            if (r0 + r >= Hq) v = 0;
            qa64[kk] = v;
        }
    }

    // Keep one LDS K tile. The next tile stays in registers while MMAC
    // consumes the current tile, then commits after all readers finish.
    // All four block waves load K and compute dK, even when only two
    // waves compute the head tiles. The lane broadcast is identical.
    constexpr bool SHARED_INDEX =
        D == 128 && (NW == 4 || ReuseIndices) && FULL_TILES && SCORE_GLOBAL && IDX_GLOBAL && IDXB_CHUNK == 16;
    static_assert(!ReuseIndices || (SHARED_INDEX && CsrSlots && NW == 2));
    int current_idx = -1, future_idx = -1;
    if constexpr (SHARED_INDEX) {
        current_idx = r < topk ? idx_lds[r] : -1;
        future_idx  = 16 + r < topk ? idx_lds[16 + r] : -1;
    }
    auto prefetch_k = [&](int ch, uint4* regs, int shared_idx) {
#    pragma unroll
        for (int j = 0; j < IDXB_CHUNK / 16; j++) {
            const int u     = threadIdx.x + j * IDXB_THREADS;
            const int row_k = u / 16, d8 = u % 16, ki = ch * IDXB_CHUNK + row_k;
            int ix;
            if constexpr (SHARED_INDEX)
                ix = __shfl(shared_idx, warp * 4 + lane / 16, 64);
            else
                ix = ki < topk ? idx_lds[ki] : 0;
            // Match cuDNN sparse gather: an invalid slot stages a zero key.
            // Nonzero probabilities at invalid slots must not read key zero.
            regs[j] = (ki < topk && ix >= 0 && ix < (topk_indices_global ? B * Sk : Sk))
                          ? *((const uint4*)(k + ((size_t)(topk_indices_global ? 0 : b) * Sk + ix) * D + d8 * 8))
                          : make_uint4(0, 0, 0, 0);
        }
    };
    auto commit_k = [&](const uint4* regs) {
#    pragma unroll
        for (int j = 0; j < IDXB_CHUNK / 16; j++) {
            const int u                                        = threadIdx.x + j * IDXB_THREADS;
            *((uint4*)(k_lds + (u / 16) * KLD + (u % 16) * 8)) = regs[j];
        }
    };
    indexer_sparse_score_grad<SCORE_GLOBAL>(trow, predict + (size_t)row * topk, score, red, topk, c);

    // ---- Pass 2: grads ----
    DUFragment<accumulator, 16, 16, 16, float> dqacc[ND];
#    pragma unroll
    for (int dc = 0; dc < ND; dc++) du_fill_fragment(dqacc[dc], 0.0f);
    float dwacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // The dk Q operand (matrix_b, h x d) is chunk-invariant: cache each
    // lane's 4 strided elements for all head groups / d-tiles once per block
    // instead of re-loading them in every chunk (measured: the per-chunk
    // scalar strided Q loads dominate the dk pass).
    hbf16 qdk[n_dc_w][n_warp][4];
    auto* ds_out = reinterpret_cast<bf16*>(dk_float);
    if (dk_warp_ok) {
#    pragma unroll
        for (int dl = 0; dl < n_dc_w; dl++) {
            const int dc = warp + dl * dk_warps;
            if (dc < ND) {
#    pragma unroll
                for (int hc = 0; hc < n_warp; hc++) {
                    const int hg0    = hc * 16 + (g << 2);
                    const int hcl    = (hg0 < Hq) ? hg0 : (Hq - 1);
                    const hbf16* qp2 = (const hbf16*)(q + ((size_t)row * Hq + hcl) * D + dc * 16 + r);
                    qdk[dl][hc][0]   = (hg0 < Hq) ? qp2[0] : hbf16(0);
                    qdk[dl][hc][1]   = (hg0 + 1 < Hq) ? qp2[(size_t)D] : hbf16(0);
                    qdk[dl][hc][2]   = (hg0 + 2 < Hq) ? qp2[2 * (size_t)D] : hbf16(0);
                    qdk[dl][hc][3]   = (hg0 + 3 < Hq) ? qp2[3 * (size_t)D] : hbf16(0);
                    if constexpr (CompactDs) {
                        auto* packed_q    = reinterpret_cast<uint64_t*>(ds_out + size_t(B) * Sq * topk * 32);
                        const auto offset = ((size_t(row) * 8 + dc) * 2 + hc) * 64 + lane;
                        packed_q[offset]  = *reinterpret_cast<const uint64_t*>(qdk[dl][hc]);
                    }
                }
            }
        }
    }

    if constexpr (FAST) {
        uint4 first_k[2];
        prefetch_k(0, first_k, current_idx);
        commit_k(first_k);
        __syncthreads();
    }
    for (int chunk = 0; chunk < n_chunks; chunk++) {
        // The full-tile dispatch requires K % 32 == 0. last_key <= K,
        // so every executed chunk owns 32 physical slots. Holes and
        // arbitrary/repeated key indices retain their original checks.
        const int ck     = FULL_TILES ? IDXB_CHUNK : min(IDXB_CHUNK, topk - chunk * IDXB_CHUNK);
        const int ntiles = FULL_TILES ? (IDXB_CHUNK / 16) : (ck + 15) >> 4;

        int next_idx = -1, after_idx = -1;
        if constexpr (SHARED_INDEX) {
            next_idx      = future_idx;
            const int pos = (chunk + 2) * 16 + r;
            if (pos < topk) after_idx = idx_lds[pos];
        }
        uint4 next_k[2];
        if constexpr (FAST) {
            if (chunk + 1 < n_chunks) prefetch_k(chunk + 1, next_k, next_idx);
        } else {
            // Gather K chunk again (same layout as pass 1).
            for (int u = threadIdx.x; u < ck * (D / 8); u += IDXB_THREADS) {
                int kk    = u / (D / 8);
                int d8    = u - kk * (D / 8);
                int kv    = idx_lds[chunk * IDXB_CHUNK + kk];
                bf16* dst = (bf16*)(k_lds + (size_t)kk * KLD + d8 * 8);
                if (kv >= 0 && kv < (topk_indices_global ? B * Sk : Sk)) {
                    const bf16* src   = k + ((size_t)(topk_indices_global ? 0 : b) * Sk + (size_t)kv) * D + d8 * 8;
                    ((float2*)dst)[0] = ((const float2*)src)[0];
                    ((float2*)dst)[1] = ((const float2*)src)[1];
                } else {
                    ((uint4*)dst)[0] = make_uint4(0, 0, 0, 0);
                }
            }
            if (ck < IDXB_CHUNK) {
                for (int u = threadIdx.x; u < (IDXB_CHUNK - ck) * D; u += IDXB_THREADS) {
                    int kk                      = ck + u / D;
                    int d                       = u - (u / D) * D;
                    k_lds[(size_t)kk * KLD + d] = hbf16(0);
                }
            }
            // The whole block cooperatively fills k_lds above and every warp
            // then reads *other* threads' rows through the QK matrix loads, so
            // this barrier is required.  Removing it (a leftover probe edit in
            // the d26e9fd handoff commit) made the dq/dw/dk of every non-FAST
            // instance (D != 128, or D == 128 with NW 1/3) depend on warp
            // timing and intermittently exceed tolerance.
            __syncthreads();
        }

        // One lane-distributed score read per 16-key tile. These immutable
        // FP32 grad signals are shared by the 16 heads of every wave.
        // Prefetch before QK; broadcast bits to the original accumulator layout.
        float score_prefetch[2];
        if constexpr (FAST && SCORE_GLOBAL && FULL_TILES) {
#    pragma unroll
            for (int nt = 0; nt < 2; nt++) score_prefetch[nt] = score[chunk * IDXB_CHUNK + nt * 16 + r];
        }
        DUFragment<accumulator, 16, 16, 16, float> acc[2];
#    pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            if (nt < ntiles) du_fill_fragment(acc[nt], 0.0f);
        }
        if (warp_ok) {
            for (int kk = 0; kk < ND; kk++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                *(uint64_t*)&a.x[0] = qa64[kk];
#    pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    if (nt < ntiles) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bf;
                        du_load_matrix_sync(bf, k_lds + (size_t)(nt * 16) * KLD + kk * 16, KLD);
                        du_mma_sync(acc[nt], a, bf, acc[nt]);
                    }
                }
            }
        }

        uint16_t grad_c[2][4];
        // Store the per-warp (16 h x 16 k) rounded dS tiles to LDS so the
        // transposed (k x h) operand for the dk MMA can be built.
        if (warp_ok) {
#    pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                if (nt < ntiles) {
                    hbf16* mt = mask_lds + ((size_t)warp * (IDXB_CHUNK / 16) + nt) * 320;
#    pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int col = g + 4 * j;
                        grad_c[nt][j] = 0;
                        if (col < ck) {
                            // CuTe SM90: dS = BF16(grad_signal * w * relu_gate).
                            // Q/K MMAs accumulate FP32; scale is applied after them.
                            const int pos = chunk * IDXB_CHUNK + nt * 16 + col;
                            float dsc;
                            if constexpr (FAST && SCORE_GLOBAL && FULL_TILES)
                                dsc = __shfl(score_prefetch[nt], g + 4 * j, 64);
                            else
                                dsc = pos < topk ? score[pos] : 0.0f;
                            const float dot = acc[nt].x[j] * sm_scale;
                            const hbf16 ds  = idxb_rne(dot > 0.0f ? dsc * w_h : 0.0f);
                            grad_c[nt][j]   = *(const uint16_t*)&ds;
                            if constexpr (CompactDs) {
                                ds_out[(size_t(row) * topk + pos) * 32 + h] = grad_c[nt][j];
                            } else if constexpr (TRANSPOSE_MASK)
                                mt[(size_t)col * 20 + r] = ds;
                            else
                                mt[(size_t)r * 20 + col] = ds;
                            dwacc[j] += dsc * (dot > 0.0f ? dot : 0.0f);
                        }
                    }
                }
            }
        }
        if constexpr (!CompactDs) __syncthreads();

        if constexpr (D == 128 && NW == 4 && FULL_TILES && SCORE_GLOBAL && IDX_GLOBAL && IDXB_CHUNK == 16 &&
                      !CsrSlots) {
            idxb_floatx4 av0 = {0, 0, 0, 0}, av1 = {0, 0, 0, 0};
            // ---- dk: acc += A(k x h) @ Q(h x d); direct per-warp atomics ----
            // Each warp computes the full h-sum for its own disjoint set of
            // (nt, dc) tiles, so no cross-warp LDS staging / extra barriers are
            // needed; Q is read from global (L1-cached) as the matrix_b operand.
            {
                DUFragment<accumulator, 16, 16, 16, float> dkacc[2][n_dc_w];
#    pragma unroll
                for (int nt = 0; nt < 2; nt++) {
#    pragma unroll
                    for (int dl = 0; dl < n_dc_w; dl++) du_fill_fragment(dkacc[nt][dl], 0.0f);
                }
#    pragma unroll
                for (int hc = 0; hc < n_warp; hc++) {
                    const int hbase = hc * 16;
#    pragma unroll
                    for (int nt = 0; nt < 2; nt++) {
                        if (nt < ntiles) {
                            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adk;
                            const hbf16* mt = mask_lds + ((size_t)hc * (IDXB_CHUNK / 16) + nt) * 320;
                            if constexpr (TRANSPOSE_MASK) {
                                // Four adjacent heads occupy one aligned 8B
                                // vector. Preserve the rounded dS bits exactly.
                                *(uint64_t*)&adk.x[0] = *(const uint64_t*)(mt + (size_t)r * 20 + g * 4);
                            } else {
#    pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    // A element (row = t = r, col = h) of (t x h).
                                    // Tile already holds w_h * relu(S) in bf16
                                    // (phantom-head rows are zero), so load directly.
                                    adk.x[j] = mt[(size_t)(g * 4 + j) * 20 + r];
                                }
                            }
#    pragma unroll
                            for (int dl = 0; dl < n_dc_w; dl++) {
                                const int dc = warp + dl * dk_warps;
                                if (dc < ND) {
                                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bf;
                                    // Phantom heads (h >= Hq, e.g. H=8 with a
                                    // 16-head tile) must NOT read past the Hq
                                    // block of q (out-of-bounds at the last row)
                                    // and their contributions must be zero: the
                                    // adk operand already carries a zero weight
                                    // there, so 0 * stale (possibly NaN) would
                                    // otherwise poison the whole dk row.
                                    const int hg0    = hbase + (g << 2);
                                    const int hcl    = (hg0 < Hq) ? hg0 : (Hq - 1);
                                    const hbf16* qp2 = (const hbf16*)(q + ((size_t)row * Hq + hcl) * D + dc * 16 + r);
                                    bf.x[0]          = (hg0 < Hq) ? qdk[dl][hc][0] : hbf16(0);
                                    bf.x[1]          = (hg0 + 1 < Hq) ? qdk[dl][hc][1] : hbf16(0);
                                    bf.x[2]          = (hg0 + 2 < Hq) ? qdk[dl][hc][2] : hbf16(0);
                                    bf.x[3]          = (hg0 + 3 < Hq) ? qdk[dl][hc][3] : hbf16(0);

                                    du_mma_sync(dkacc[nt][dl], adk, bf, dkacc[nt][dl]);
                                }
                            }
                        }
                    }
                }
                // Stage both destination indices before the first atomic. The
                // global-index path otherwise waits for prior atomic returns to
                // load the second index. Keep compiler-managed return lifetimes.
                int prefetched_kidx[2];
                if constexpr (FAST && NW == 4) {
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        prefetched_kidx[nt] =
                            SHARED_INDEX ? current_idx : (nt < ntiles ? idx_lds[chunk * IDXB_CHUNK + nt * 16 + r] : -1);
                    asm volatile("" ::"v"(prefetched_kidx[0]), "v"(prefetched_kidx[1]) : "memory");
                }
                av0              = {sm_scale * dkacc[0][0].x[0],
                                    sm_scale * dkacc[0][0].x[1],
                                    sm_scale * dkacc[0][0].x[2],
                                    sm_scale * dkacc[0][0].x[3]};
                av1              = {sm_scale * dkacc[0][1].x[0],
                                    sm_scale * dkacc[0][1].x[1],
                                    sm_scale * dkacc[0][1].x[2],
                                    sm_scale * dkacc[0][1].x[3]};
                uint64_t address = (uint64_t)dk_float +
                                   (((uint64_t)(topk_indices_global ? 0 : b) * Sk + (uint32_t)prefetched_kidx[0]) * D +
                                    warp * 16 + 4 * g) *
                                       sizeof(float);
                const uint64_t mask = __ballot(r < ck && prefetched_kidx[0] >= 0 &&
                                               prefetched_kidx[0] < (topk_indices_global ? B * Sk : Sk));
#    if defined(__gfx92a__)
                if ((mask >> (threadIdx.x & 63)) & 1u) {
                    auto* dst = reinterpret_cast<float*>(address);
                    idxb_atomic_add4_scalar(dst, av0);
                    idxb_atomic_add4_scalar(dst + 64, av1);
                }
#    else
                uint64_t saved;
                asm volatile("s_and_saveexec_b64 %[saved], %[mask]\n\t"
                         "global_atomic_add_f32_x4 %[v0], %[addr], %[v0], off glc\n\t"
                         "global_atomic_add_f32_x4 %[v1], %[addr], %[v1], off offset:256 glc\n\t"
                         "s_mov_b64 exec, %[saved]"
                 : [v0] "+v"(av0),[v1] "+v"(av1),[saved] "=&s"(saved),[addr] "+v"(address)
                 : [mask] "s"(mask) : "exec","memory");
#    endif
            }
            // ---- dq: acc += A(h x k) @ K(k x d); dw: dscore*relu ----
            if (warp_ok) {
#    pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    if (nt < ntiles) {
                        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq;
                        const int kbase = chunk * IDXB_CHUNK + nt * 16;
                        hbf16* mt0      = mask_lds + ((size_t)warp * (IDXB_CHUNK / 16) + nt) * 320;
                        if constexpr (FAST) {
                            // The stored dK tile and register dQ operand contain
                            // exactly the same rounded dS values, as in CuTe.
                            const uint16_t* eb = grad_c[nt];
                            unsigned a         = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
                            unsigned b         = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
                            unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                            unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                            unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                            unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                            if (g & 2)
                                lo = other;
                            else
                                hi = other;
                            ((unsigned*)&adq.x[0])[0] = lo;
                            ((unsigned*)&adq.x[0])[1] = hi;
                        } else {
#    pragma unroll
                            for (int j = 0; j < 4; j++) {
                                // matrix_a fragment element (row = r, col = g*4+j) of the
                                // (h x t) A operand. The LDS tile holds BF16(grad_signal *
                                // w_h * ReLU_gate), shared with the dK contraction.
                                const int col = g * 4 + j;
                                adq.x[j]      = (col < ck) ? mt0[(size_t)r * 20 + col] : hbf16(0);
                            }
                        }
                        if constexpr (FAST) {
                            typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
                            mat4 packed[4];
#    pragma unroll
                            for (int z = 0; z < 4; z++) {
                                const unsigned addr = (unsigned)(size_t)(k_lds + (size_t)(nt * 16) * KLD + z * 32 +
                                                                         (lane / 4) * KLD + (lane % 4) * 8);
                                asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed[z]) : "v"(addr) : "memory");
                            }
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                            for (int z = 0; z < 4; z++) {
                                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                                ((uint32_t*)&b0.x[0])[0] = packed[z][0];
                                ((uint32_t*)&b0.x[0])[1] = packed[z][1];
                                ((uint32_t*)&b1.x[0])[0] = packed[z][2];
                                ((uint32_t*)&b1.x[0])[1] = packed[z][3];
                                du_mma_sync(dqacc[2 * z], adq, b0, dqacc[2 * z]);
                                du_mma_sync(dqacc[2 * z + 1], adq, b1, dqacc[2 * z + 1]);
                            }
                        } else {
#    pragma unroll
                            for (int dc = 0; dc < ND; dc++) {
                                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bf;
                                du_load_matrix_sync(bf, k_lds + (size_t)(nt * 16) * KLD + dc * 16, KLD);
                                du_mma_sync(dqacc[dc], adq, bf, dqacc[dc]);
                            }
                        }
                    }
                }
            }

            asm volatile("s_waitcnt vmcnt(0)" : "+v"(av0), "+v"(av1)::"memory");
        } else {
            // ---- dq: acc += A(h x k) @ K(k x d); dw: dscore*relu ----
            if (warp_ok) {
#    pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    if (nt < ntiles) {
                        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq;
                        const int kbase = chunk * IDXB_CHUNK + nt * 16;
                        hbf16* mt0      = mask_lds + ((size_t)warp * (IDXB_CHUNK / 16) + nt) * 320;
                        if constexpr (FAST) {
                            // The stored dK tile and register dQ operand contain
                            // exactly the same rounded dS values, as in CuTe.
                            const uint16_t* eb = grad_c[nt];
                            unsigned a         = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
                            unsigned b         = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
                            unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                            unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                            unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                            unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                            if (g & 2)
                                lo = other;
                            else
                                hi = other;
                            ((unsigned*)&adq.x[0])[0] = lo;
                            ((unsigned*)&adq.x[0])[1] = hi;
                        } else {
#    pragma unroll
                            for (int j = 0; j < 4; j++) {
                                // matrix_a fragment element (row = r, col = g*4+j) of the
                                // (h x t) A operand. The LDS tile holds BF16(grad_signal *
                                // w_h * ReLU_gate), shared with the dK contraction.
                                const int col = g * 4 + j;
                                adq.x[j]      = (col < ck) ? mt0[(size_t)r * 20 + col] : hbf16(0);
                            }
                        }
                        if constexpr (FAST) {
                            typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
                            mat4 packed[4];
#    pragma unroll
                            for (int z = 0; z < 4; z++) {
                                const unsigned addr = (unsigned)(size_t)(k_lds + (size_t)(nt * 16) * KLD + z * 32 +
                                                                         (lane / 4) * KLD + (lane % 4) * 8);
                                asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed[z]) : "v"(addr) : "memory");
                            }
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                            for (int z = 0; z < 4; z++) {
                                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                                ((uint32_t*)&b0.x[0])[0] = packed[z][0];
                                ((uint32_t*)&b0.x[0])[1] = packed[z][1];
                                ((uint32_t*)&b1.x[0])[0] = packed[z][2];
                                ((uint32_t*)&b1.x[0])[1] = packed[z][3];
                                du_mma_sync(dqacc[2 * z], adq, b0, dqacc[2 * z]);
                                du_mma_sync(dqacc[2 * z + 1], adq, b1, dqacc[2 * z + 1]);
                            }
                        } else {
#    pragma unroll
                            for (int dc = 0; dc < ND; dc++) {
                                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bf;
                                du_load_matrix_sync(bf, k_lds + (size_t)(nt * 16) * KLD + dc * 16, KLD);
                                du_mma_sync(dqacc[dc], adq, bf, dqacc[dc]);
                            }
                        }
                    }
                }
            }

            // ---- dk: acc += A(k x h) @ Q(h x d); direct per-warp atomics ----
            // Each warp computes the full h-sum for its own disjoint set of
            // (nt, dc) tiles, so no cross-warp LDS staging / extra barriers are
            // needed; Q is read from global (L1-cached) as the matrix_b operand.
            if (!CompactDs && dk_warp_ok) {
                DUFragment<accumulator, 16, 16, 16, float> dkacc[2][n_dc_w];
#    pragma unroll
                for (int nt = 0; nt < 2; nt++) {
#    pragma unroll
                    for (int dl = 0; dl < n_dc_w; dl++) du_fill_fragment(dkacc[nt][dl], 0.0f);
                }
#    pragma unroll
                for (int hc = 0; hc < n_warp; hc++) {
                    const int hbase = hc * 16;
#    pragma unroll
                    for (int nt = 0; nt < 2; nt++) {
                        if (nt < ntiles) {
                            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adk;
                            const hbf16* mt = mask_lds + ((size_t)hc * (IDXB_CHUNK / 16) + nt) * 320;
                            if constexpr (TRANSPOSE_MASK) {
                                // Four adjacent heads occupy one aligned 8B
                                // vector. Preserve the rounded dS bits exactly.
                                *(uint64_t*)&adk.x[0] = *(const uint64_t*)(mt + (size_t)r * 20 + g * 4);
                            } else {
#    pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    // A element (row = t = r, col = h) of (t x h).
                                    // Tile already holds w_h * relu(S) in bf16
                                    // (phantom-head rows are zero), so load directly.
                                    adk.x[j] = mt[(size_t)(g * 4 + j) * 20 + r];
                                }
                            }
#    pragma unroll
                            for (int dl = 0; dl < n_dc_w; dl++) {
                                const int dc = warp + dl * dk_warps;
                                if (dc < ND) {
                                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bf;
                                    // Phantom heads (h >= Hq, e.g. H=8 with a
                                    // 16-head tile) must NOT read past the Hq
                                    // block of q (out-of-bounds at the last row)
                                    // and their contributions must be zero: the
                                    // adk operand already carries a zero weight
                                    // there, so 0 * stale (possibly NaN) would
                                    // otherwise poison the whole dk row.
                                    const int hg0    = hbase + (g << 2);
                                    const int hcl    = (hg0 < Hq) ? hg0 : (Hq - 1);
                                    const hbf16* qp2 = (const hbf16*)(q + ((size_t)row * Hq + hcl) * D + dc * 16 + r);
                                    bf.x[0]          = (hg0 < Hq) ? qdk[dl][hc][0] : hbf16(0);
                                    bf.x[1]          = (hg0 + 1 < Hq) ? qdk[dl][hc][1] : hbf16(0);
                                    bf.x[2]          = (hg0 + 2 < Hq) ? qdk[dl][hc][2] : hbf16(0);
                                    bf.x[3]          = (hg0 + 3 < Hq) ? qdk[dl][hc][3] : hbf16(0);

                                    du_mma_sync(dkacc[nt][dl], adk, bf, dkacc[nt][dl]);
                                }
                            }
                        }
                    }
                }
                // Stage both destination indices before the first atomic. The
                // global-index path otherwise waits for prior atomic returns to
                // load the second index. Keep compiler-managed return lifetimes.
                int prefetched_kidx[2];
                if constexpr (FAST && NW == 4) {
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        prefetched_kidx[nt] =
                            SHARED_INDEX ? current_idx : (nt < ntiles ? idx_lds[chunk * IDXB_CHUNK + nt * 16 + r] : -1);
                    asm volatile("" ::"v"(prefetched_kidx[0]), "v"(prefetched_kidx[1]) : "memory");
                }
// Flush this warp's disjoint tiles directly to the f32 workspace
// (each (k, d) gets exactly one atomicAdd per block).
#    pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    if (nt < ntiles) {
                        const int kidx = ReuseIndices        ? current_idx
                                         : (FAST && NW == 4) ? prefetched_kidx[nt]
                                                             : idx_lds[chunk * IDXB_CHUNK + nt * 16 + r];
                        if (r < ck && kidx >= 0 && kidx < (topk_indices_global ? B * Sk : Sk)) {
                            const float sc = sm_scale;
                            float* destination;
                            if constexpr (CsrSlots) {
                                const auto slot = size_t(row) * topk + chunk * IDXB_CHUNK + nt * 16 + r;
                                destination     = dk_float + (remap ? size_t(remap[slot]) : slot) * D;
                            } else {
                                destination = dk_float + ((size_t)(topk_indices_global ? 0 : b) * Sk + kidx) * D;
                            }
#    pragma unroll
                            for (int dl = 0; dl < n_dc_w; dl++) {
                                const int dc = warp + dl * dk_warps;
                                if (dc < ND) {
                                    float* address     = destination + dc * 16;
                                    const float4 value = make_float4(sc * dkacc[nt][dl].x[0],
                                                                     sc * dkacc[nt][dl].x[1],
                                                                     sc * dkacc[nt][dl].x[2],
                                                                     sc * dkacc[nt][dl].x[3]);
                                    if constexpr (CsrSlots) {
                                        if constexpr (D == 128) {
                                            *reinterpret_cast<float4*>(address + g * 4) = value;
                                        } else {
                                            address[g]      = value.x;
                                            address[g + 4]  = value.y;
                                            address[g + 8]  = value.z;
                                            address[g + 12] = value.w;
                                        }
                                    } else {
                                        idxb_atomic_add_sparse<FAST>(address, g, value.x, value.y, value.z, value.w);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (FAST) {
            if (chunk + 1 < n_chunks) commit_k(next_k);
            __syncthreads();
            if constexpr (SHARED_INDEX) {
                current_idx = next_idx;
                future_idx  = after_idx;
            }
        }
    }

    // ---- dq / dw epilogues ----
    if (h < Hq) {
        bf16* dqbase = dq + (size_t)row * Hq * D + (size_t)h * D;
        if constexpr (FAST) {
// ALT B loads produce adjacent output columns in pairs.
// Preserve the final conversion, then exchange pairs for 128-bit stores.
#    pragma unroll
            for (int dc = 0; dc < ND; dc += 2) {
                uint32_t v[4], x[4], y[4];
#    pragma unroll
                for (int z = 0; z < 4; z++)
                    v[z] = hip_dsa_numeric::bf16_pair(sm_scale * dqacc[dc].x[z], sm_scale * dqacc[dc + 1].x[z]);
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    uint32_t peer = __shfl_xor(v[z ^ 1], 16);
                    x[z]          = ((g ^ z) & 1) ? peer : v[z];
                }
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    uint32_t peer = __shfl_xor(x[z ^ 2], 32);
                    y[z]          = ((g ^ z) & 2) ? peer : x[z];
                }
                *(uint4*)(dqbase + (dc / 2) * 32 + g * 8) = make_uint4(y[0], y[1], y[2], y[3]);
            }
        } else {
#    pragma unroll
            for (int dc = 0; dc < ND; dc++) {
                const int col    = dc * 16 + g;
                dqbase[col]      = float_to_bf16(sm_scale * dqacc[dc].x[0]);
                dqbase[col + 4]  = float_to_bf16(sm_scale * dqacc[dc].x[1]);
                dqbase[col + 8]  = float_to_bf16(sm_scale * dqacc[dc].x[2]);
                dqbase[col + 12] = float_to_bf16(sm_scale * dqacc[dc].x[3]);
            }
        }
        float v  = (dwacc[0] + dwacc[1] + dwacc[2] + dwacc[3]);
        v       += __shfl_xor(v, 16);
        v       += __shfl_xor(v, 32);
        if (g == 0) dw[row * Hq + h] = float_to_bf16(v);
    }

    if (done_count == nullptr) return;
    // ---- Last-block cast: dk_float (fp32 atomics) -> bf16 dk.  All blocks
    // have committed their dk atomics at this point (per-chunk __syncthreads
    // above), so the last block to arrive casts the whole buffer in place:
    // the operator stays exactly one kernel launch. ----
    __threadfence();
    __syncthreads();
    __shared__ int fused_last;
    if (threadIdx.x == 0) fused_last = (atomicAdd(done_count, 1) == gridDim.x - 1);
    __syncthreads();
    if (fused_last) {
        // Vectorized + unrolled cast: the single last block must sweep the
        // whole (B*Sk*D) f32 buffer, and a scalar dependent load->store loop
        // is latency-bound (~0.9ms for 1M elements).  float4 loads with an
        // 8-way unrolled stride keep 8 independent loads in flight per lane.
        const long n4      = ((long)B * Sk * D) >> 2;
        const float4* src4 = (const float4*)dk_float;
        uint64_t* dst      = (uint64_t*)dk;
        long i             = threadIdx.x;
        for (; i + 7 * (long)IDXB_THREADS < n4; i += 8 * (long)IDXB_THREADS) {
#    pragma unroll
            for (int u = 0; u < 8; u++) {
                const float4 v                  = idxb_cast_load<FAST>(src4, i + (long)u * IDXB_THREADS);
                const uint64_t b0               = (uint64_t)(uint16_t)float_to_bf16(v.x);
                const uint64_t b1               = (uint64_t)(uint16_t)float_to_bf16(v.y);
                const uint64_t b2               = (uint64_t)(uint16_t)float_to_bf16(v.z);
                const uint64_t b3               = (uint64_t)(uint16_t)float_to_bf16(v.w);
                dst[i + (long)u * IDXB_THREADS] = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
            }
        }
        for (; i < n4; i += IDXB_THREADS) {
            const float4 v    = idxb_cast_load<FAST>(src4, i);
            const uint64_t b0 = (uint64_t)(uint16_t)float_to_bf16(v.x);
            const uint64_t b1 = (uint64_t)(uint16_t)float_to_bf16(v.y);
            const uint64_t b2 = (uint64_t)(uint16_t)float_to_bf16(v.z);
            const uint64_t b3 = (uint64_t)(uint16_t)float_to_bf16(v.w);
            dst[i]            = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
        }
    }
}

#else  // no MMAC intrinsics on this arch

template<int D, int NW, bool FULL_TILES = false, bool SCORE_GLOBAL = false, bool IDX_GLOBAL = false,
         typename GradScale = float, bool CsrSlots = false, bool ReuseIndices = false, bool CompactDs = false>
__global__ static void __launch_bounds__(IDXB_THREADS,
                                         ((D == 128 && (NW == 2 || (NW == 4 && SCORE_GLOBAL && IDX_GLOBAL))) ? 1 : 2))
    indexer_bwd_sparse_mmac_kernel(const bf16*, const bf16*, const bf16*, float*, const float*, const int*, bf16*,
                                   bf16*, float*, bf16*, int*, int, int, int, int, int, float, float, GradScale, bool,
                                   const unsigned* = nullptr) {}

#endif

template<typename GradScale, bool Ordered = false, int ActiveHeads = 64, bool ShareK = false, bool OneWave = false,
         bool FuseGfx936QPack = false, bool SwizzleK = false, bool ReuseScoreK = false, int Gfx936Schedule = 0>
__global__ __launch_bounds__(128, 1) static void indexer_bwd_sparse_two_wave_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ k, float* __restrict__ target,
    const float* __restrict__ predict, const int* __restrict__ idxs, bf16* __restrict__ dq, bf16* __restrict__ dw,
    float* __restrict__ dk_float, bf16* __restrict__ dk, int* done_count, int batch, int query_length, int key_length,
    int Hq, int selection_width, float sm_scale, float loss_coeff, GradScale grad_loss, bool topk_indices_global,
    const int* pad_flags = nullptr) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
#    if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__)
    if constexpr (SwizzleK) return;
#    endif
    static_assert(!ShareK || (Ordered && ActiveHeads == 64));
    static_assert(!SwizzleK || ShareK);
    static_assert(!OneWave || (Ordered && ActiveHeads == 32 && !ShareK));
    static_assert(!FuseGfx936QPack || (Ordered && ActiveHeads == 64 && !ShareK && !OneWave));
#    if defined(__gfx938__)
    constexpr bool one_wave = OneWave;
    constexpr bool share_k  = ShareK || one_wave;
    constexpr bool wave_pds = share_k;
#    else
    constexpr bool one_wave = false;
#        if defined(__gfx936__)
    constexpr bool share_k  = Gfx936Schedule == 2;
    constexpr bool wave_pds = share_k;
#        else
    constexpr bool share_k  = false;
    constexpr bool wave_pds = false;
#        endif
#    endif
    static_assert(!ReuseScoreK || (Ordered && ActiveHeads == 64));
    constexpr bool reuse_score_k = share_k || ReuseScoreK;
    constexpr bool swizzle_k     = share_k && (SwizzleK || Gfx936Schedule == 2);
    constexpr bool csa2_k512     = swizzle_k;
    const int topk               = (csa2_k512 || Gfx936Schedule != 0) ? 512 : selection_width;
#    if defined(__gfx938__)
    constexpr bool fixed_geometry = csa2_k512;
#    else
    constexpr bool fixed_geometry = false;
#    endif
    const int B     = fixed_geometry ? 1 : batch;
    const int Sq    = fixed_geometry ? 4096 : query_length;
    const int Sk    = fixed_geometry ? 2048 : key_length;
    constexpr int D = 128, KLD = swizzle_k ? 128 : 136, ND = 8;
    const auto k_column = [](int key, int column) {
        // Rotate the three low key bits when selecting the LDS bank group.
        // Consecutive key rows use different 32-element halves of the tile.
        if constexpr (swizzle_k) column ^= ((key & 1) << 5) | (((key >> 1) & 3) << 3);
        return column;
    };
    // The longest causal prefixes enter the grid first.
    const int row = share_k ? Sq - 1 - int(blockIdx.x) : int(blockIdx.x);
    const int b = row / Sq, lane = threadIdx.x & 63, warp = one_wave ? 0 : threadIdx.x >> 6;
    const int r = lane & 15, g = lane >> 4;
    static_assert(ActiveHeads == 64 || Ordered);
#    if defined(__gfx938__)
    if constexpr (Ordered) {
        if ((pad_flags[0] == 0 && pad_flags[row + 1] == 0) != (ActiveHeads == 32)) return;
    }
#    else
    if constexpr (ActiveHeads == 32) return;
#    endif
    constexpr int head_groups = one_wave ? 2 : ActiveHeads / 32;
    extern __shared__ char raw[];
    hbf16* klds        = (hbf16*)raw;
    float* red         = (float*)(klds + 16 * KLD);
    hbf16* mask        = (hbf16*)(red + 128);
    const int* indices = idxs + (size_t)row * topk;
    float* signal      = target + (size_t)row * topk;
    const float* prob  = predict + (size_t)row * topk;
#    if defined(__gfx938__)
    const bool full_width = csa2_k512 && unsigned(indices[topk - 1]) < unsigned(Sk);
#    else
    constexpr bool full_width = false;
#    endif
    int chunks = topk / 16;
    if (!full_width) {
        int last = 0;
        for (int i = threadIdx.x; i < topk; i += one_wave ? 64 : 128) {
            int ix = indices[i];
            if (ix >= 0 && ix < (topk_indices_global ? B * Sk : Sk)) last = max(last, i + 1);
        }
#    pragma unroll
        for (int off = 32; off; off >>= 1) last = max(last, __shfl_xor(last, off));
        if constexpr (one_wave) {
            chunks = (last + 15) / 16;
        } else {
            if (lane == 0) red[warp] = (float)last;
            __syncthreads();
            chunks = ((int)fmaxf(red[0], red[1]) + 15) / 16;
        }
    }
#    if defined(__gfx938__)
    if constexpr (one_wave) {
        // Each lane evaluates two logical lanes of the original ordered FP32 reduction.
        const float c = loss_coeff / (float)(B * Sq) * idxb_grad_scale(grad_loss), eps = expf(-100.f);
#        pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int logical = lane + half * 64;
            float sum         = 0.f;
            for (int pos = logical; pos < topk; pos += 128) {
                const float t = ftrain::dsa::idxb_clamp_min(signal[pos], eps), p = prob[pos];
                sum += -t * (p >= eps ? 1.f : 0.f) * c;
            }
            red[logical] = sum;
        }
        __syncthreads();
        if (lane == 0) {
            float total = 0.f;
#        pragma unroll
            for (int i = 0; i < 128; ++i) total += red[i];
            red[0] = total;
        }
        __syncthreads();
        const float total = red[0];
        for (int pos = lane; pos < topk; pos += 64) {
            const float t = ftrain::dsa::idxb_clamp_min(signal[pos], eps), p = prob[pos];
            signal[pos] = -t * (p >= eps ? 1.f : 0.f) * c - p * total;
        }
        __syncthreads();
    } else if constexpr (csa2_k512) {
        const float c   = loss_coeff / float(B * Sq) * idxb_grad_scale(grad_loss);
        const float eps = expf(-100.f);
        float targets[4], predictions[4];
        float sum = 0.f;
#        pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int pos  = threadIdx.x + i * 128;
            targets[i]     = ftrain::dsa::idxb_clamp_min(signal[pos], eps);
            predictions[i] = prob[pos];
            sum            = fmaf(-c, targets[i] * (predictions[i] >= eps ? 1.f : 0.f), sum);
        }
        // Partial rows consumed red[0:2] during the last-index reduction.
        if (!full_width) __syncthreads();
        red[threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.f;
#        pragma unroll
            for (int i = 0; i < 128; ++i) total += red[i];
            red[0] = total;
        }
        __syncthreads();
        const float total = red[0];
#        pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int pos = threadIdx.x + i * 128;
            const float t = targets[i], p = predictions[i];
            signal[pos] = fmaf(c, -t * (p >= eps ? 1.f : 0.f), -(p * total));
        }
        __syncthreads();
    } else if (topk == 1024) {
        const float c = loss_coeff / (float)(B * Sq) * idxb_grad_scale(grad_loss), eps = expf(-100.f);
        float targets[8], predictions[8], gradients[8];
        float sum = 0.f;
#        pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int pos  = threadIdx.x + j * 128;
            targets[j]     = ftrain::dsa::idxb_clamp_min(signal[pos], eps);
            predictions[j] = prob[pos];
            sum            = fmaf(-c, targets[j] * (predictions[j] >= eps ? 1.f : 0.f), sum);
        }
        __syncthreads();
        red[threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.f;
#        pragma unroll
            for (int i = 0; i < 128; ++i) total += red[i];
            red[0] = total;
        }
        __syncthreads();
        const float total = red[0];
#        pragma unroll
        for (int j = 0; j < 8; ++j)
            gradients[j] = fmaf(c, -targets[j] * (predictions[j] >= eps ? 1.f : 0.f), -(predictions[j] * total));
        __syncthreads();
#        pragma unroll
        for (int j = 0; j < 8; ++j) signal[threadIdx.x + j * 128] = gradients[j];
        __syncthreads();
    } else
#    endif
    {
        // Reproduce the original SM90-compatible128-thread ascending reduction.
        const float c = loss_coeff / (float)(B * Sq) * idxb_grad_scale(grad_loss), eps = expf(-100.f);
        float sum = 0.f;
        for (int pos = threadIdx.x; pos < topk; pos += 128) {
            const float t = ftrain::dsa::idxb_clamp_min(signal[pos], eps), p = prob[pos];
            sum += -t * (p >= eps ? 1.f : 0.f) * c;
        }
        // Every wave has consumed red[0:2] before this storage is reused.
        __syncthreads();
        red[threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.f;
#    pragma unroll
            for (int i = 0; i < 128; i++) total += red[i];
            red[0] = total;
        }
        __syncthreads();
        const float total = red[0];
        float scores[16];
#    pragma unroll
        for (int j = 0; j < 16; j++) {
            const int pos = threadIdx.x + j * 128;
            if (pos < topk) {
                const float t = ftrain::dsa::idxb_clamp_min(signal[pos], eps), p = prob[pos];
                scores[j] = -t * (p >= eps ? 1.f : 0.f) * c - p * total;
            }
        }
        __syncthreads();
#    pragma unroll
        for (int j = 0; j < 16; j++)
            if (threadIdx.x + j * 128 < topk) signal[threadIdx.x + j * 128] = scores[j];
        __syncthreads();
    }
    uint64_t qa[2][ND];
    float wh[2];
#    pragma unroll
    for (int hs = 0; hs < head_groups; hs++) {
        const int h = hs * (one_wave ? 16 : 32) + warp * 16 + r;
        wh[hs]      = bf16_to_float(w[(size_t)row * 64 + h]);
#    pragma unroll
        for (int dc = 0; dc < ND; dc++)
            qa[hs][dc] = *(const uint64_t*)(q + ((size_t)row * 64 + h) * D + dc * 16 + g * 4);
    }
    uint32_t qdk[4][4][2];
#    if defined(__gfx938__)
    if constexpr (Ordered) {
        // Reuse the row producer to pack the dK operands. The H32
        // producer only touches its two head tiles, which the reducer
        // reads after the padding proof.
        const size_t rows = size_t(B) * Sq;
        auto* packed      = reinterpret_cast<uint64_t*>(reinterpret_cast<bf16*>(dk_float) + rows * topk * 64);
        bool has_upper    = false;
        if constexpr (share_k) {
            // Reuse each wave's QK fragments when packing the ordered dK operand.
            constexpr int q_pitch     = 40;
            auto* q_tile              = klds + warp * 16 * q_pitch;
            const unsigned write_addr = unsigned(size_t(q_tile + r * q_pitch + g * 4));
            const unsigned read_addr  = unsigned(size_t(q_tile + (lane / 4) * q_pitch + (lane % 4) * 8));
            using PackedQ             = unsigned __attribute__((ext_vector_type(4)));
#        pragma unroll
            for (int hs = 0; hs < 2; ++hs) {
                const int head_tile = one_wave ? hs : hs * 2 + warp;
#        pragma unroll
                for (int dc = 0; dc < ND; dc += 2) {
                    asm volatile("ds_write2_b64 %0, %1, %2 offset0:0 offset1:4" ::"v"(write_addr),
                                 "v"(qa[hs][dc]),
                                 "v"(qa[hs][dc + 1])
                                 : "memory");
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    __builtin_amdgcn_wave_barrier();
                    PackedQ pair;
                    asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(pair) : "v"(read_addr) : "memory");
                    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(pair)::"memory");
                    // ALT returns adjacent D columns. Store them in the matching fragment lanes.
                    const int out_fragment = dc + (r >> 3);
                    const int out_lane     = (lane & 48) + (r & 7) * 2;
                    auto* out = packed + ((size_t(row) * ND + out_fragment) * 4 + head_tile) * 64 + out_lane;
                    __builtin_memcpy(out, &pair, sizeof(pair));
                    has_upper |= !one_wave && hs == 1 && ((qa[hs][dc] | qa[hs][dc + 1]) & 0x7fff7fff7fff7fffULL) != 0;
                }
            }
        } else {
#        pragma unroll
            for (int dl = 0; dl < 4; ++dl) {
                const int column = warp + dl * 2;
#        pragma unroll
                for (int hc = 0; hc < ActiveHeads / 16; ++hc) {
                    const int h         = hc * 16 + g * 4;
                    const bf16* src     = q + (size_t(row) * 64 + h) * D + column * 16 + r;
                    const uint64_t bits = uint64_t(src[0]) | (uint64_t(src[D]) << 16) | (uint64_t(src[2 * D]) << 32) |
                                          (uint64_t(src[3 * D]) << 48);
                    packed[((size_t(row) * 8 + column) * 4 + hc) * 64 + lane] = bits;
                    has_upper |= hc >= 2 && (bits & 0x7fff7fff7fff7fffULL) != 0;
                }
            }
        }
        if constexpr (ActiveHeads == 64) has_upper = __syncthreads_or(has_upper);
        if (threadIdx.x == 0) reinterpret_cast<int*>(packed + rows * 8 * 4 * 64)[row] = has_upper;
    }
#    elif defined(__gfx936__)
    if constexpr (FuseGfx936QPack) {
        // This producer visits every row on gfx936. Write all head tiles,
        // including the tiles read by the full-head dK fallback.
        auto* packed = reinterpret_cast<uint64_t*>(reinterpret_cast<bf16*>(dk_float) + size_t(B) * Sq * topk * 64);
#        pragma unroll
        for (int dim_pair = 0; dim_pair < 4; ++dim_pair) {
            const int column = warp + dim_pair * 2;
#        pragma unroll
            for (int head_tile = 0; head_tile < 4; ++head_tile) {
                const int head      = head_tile * 16 + g * 4;
                const bf16* src     = q + (size_t(row) * 64 + head) * D + column * 16 + r;
                const uint64_t bits = uint64_t(src[0]) | (uint64_t(src[D]) << 16) | (uint64_t(src[2 * D]) << 32) |
                                      (uint64_t(src[3 * D]) << 48);
                packed[((size_t(row) * 8 + column) * 4 + head_tile) * 64 + lane] = bits;
            }
        }
    }
#    endif
    if constexpr (!Ordered) {
#    pragma unroll
        for (int dl = 0; dl < 4; dl++) {
            const int dc = warp + dl * 2;
#    pragma unroll
            for (int hc = 0; hc < 4; hc++) {
                const int h    = hc * 16 + g * 4;
                const bf16* qp = q + ((size_t)row * 64 + h) * D + dc * 16 + r;
#    pragma unroll
                for (int e = 0; e < 2; e++) {
                    uint32_t v = (uint32_t)qp[(2 * e) * D] | ((uint32_t)qp[(2 * e + 1) * D] << 16);
                    asm volatile("" : "+v"(v));
                    qdk[dl][hc][e] = v;
                }
            }
        }
    }
    DUFragment<accumulator, 16, 16, 16, float> dqacc[2][ND];
    float dwacc[2][4];
#    pragma unroll
    for (int hs = 0; hs < head_groups; hs++) {
#    pragma unroll
        for (int dc = 0; dc < ND; dc++) du_fill_fragment(dqacc[hs][dc], 0.f);
#    pragma unroll
        for (int j = 0; j < 4; j++) dwacc[hs][j] = 0.f;
    }
    auto prefetch = [&](int shared_idx, uint4* regs) {
#    pragma unroll
        for (int j = 0; j < (one_wave ? 4 : 2); ++j) {
            const int u     = threadIdx.x + j * (one_wave ? 64 : 128);
            const int group = one_wave ? g + j * 4 : warp * 4 + g + j * 8;
            const int ix    = __shfl(shared_idx, group, 64);
            regs[j]         = (ix >= 0 && ix < (topk_indices_global ? B * Sk : Sk))
                                  ? *(const uint4*)(k + ((size_t)(topk_indices_global ? 0 : b) * Sk + ix) * D + (u % 16) * 8)
                                  : make_uint4(0, 0, 0, 0);
        }
    };
    auto commit = [&](const uint4* regs) {
#    pragma unroll
        for (int j = 0; j < (one_wave ? 4 : 2); ++j) {
            const int u = threadIdx.x + j * (one_wave ? 64 : 128);
            if constexpr (swizzle_k) {
                const int key                                             = u / 16;
                *(uint4*)(klds + key * KLD + k_column(key, (u % 16) * 8)) = regs[j];
            } else {
                *(uint4*)(klds + (u / 16) * KLD + (u % 16) * 8) = regs[j];
            }
        }
    };
    int current_idx = indices[r], future_idx = 16 + r < topk ? indices[16 + r] : -1;
    float carried_score = signal[r];
    uint4 initial[one_wave ? 4 : 2];
    prefetch(current_idx, initial);
    commit(initial);
    __syncthreads();
    for (int chunk = 0; chunk < chunks; chunk++) {
        const int next_idx = future_idx, pos = (chunk + 2) * 16 + r;
        const int after_idx = pos < topk ? indices[pos] : -1;
        uint4 next_k[one_wave ? 4 : 2];
        if (chunk + 1 < chunks) prefetch(next_idx, next_k);
        const float score      = carried_score;
        const float next_score = (chunk + 1) * 16 + r < topk ? signal[(chunk + 1) * 16 + r] : 0.f;
#    if defined(__gfx938__)
        uint32_t grad_pair[2][2];
#    else
        uint16_t grad[2][4];
#    endif
        DUFragment<accumulator, 16, 16, 16, float> dots[2];
        if constexpr (reuse_score_k) {
            // Each head group still accumulates in ascending D-fragment order.
            du_fill_fragment(dots[0], 0.f);
            du_fill_fragment(dots[1], 0.f);
#    pragma unroll
            for (int dc = 0; dc < ND; ++dc) {
                DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> kb;
                if constexpr (swizzle_k) {
                    // The col-major BF16 fragment consumes four contiguous
                    // dimensions for key r, starting at dimension dc*16+g*4.
                    const int column                   = k_column(r, dc * 16 + g * 4);
                    *reinterpret_cast<uint64_t*>(kb.x) = *reinterpret_cast<const uint64_t*>(klds + r * KLD + column);
                } else {
                    du_load_matrix_sync(kb, klds + dc * 16, KLD);
                }
#    pragma unroll
                for (int hs = 0; hs < 2; ++hs) {
                    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                    *reinterpret_cast<uint64_t*>(a.x) = qa[hs][dc];
                    du_mma_sync(dots[hs], a, kb, dots[hs]);
                }
            }
        }
#    pragma unroll
        for (int hs = 0; hs < head_groups; ++hs) {
            DUFragment<accumulator, 16, 16, 16, float> dot;
            if constexpr (reuse_score_k) {
                dot = dots[hs];
            } else {
                du_fill_fragment(dot, 0.f);
#    pragma unroll
                for (int dc = 0; dc < ND; ++dc) {
                    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                    DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> kb;
                    *reinterpret_cast<uint64_t*>(a.x) = qa[hs][dc];
                    du_load_matrix_sync(kb, klds + dc * 16, KLD);
                    du_mma_sync(dot, a, kb, dot);
                }
            }
            hbf16* mt = mask + (hs * 2 + warp) * 320;
#    if defined(__gfx938__)
#        pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const int col0  = g + 4 * j;
                const int col1  = col0 + 4;
                const float ds0 = __shfl(score, col0, 64), v0 = dot.x[j] * sm_scale;
                const float ds1 = __shfl(score, col1, 64), v1 = dot.x[j + 1] * sm_scale;
                const uint32_t pair =
                    hip_dsa_numeric::bf16_pair(v0 > 0.f ? ds0 * wh[hs] : 0.f, v1 > 0.f ? ds1 * wh[hs] : 0.f);
                grad_pair[hs][j / 2] = pair;
                if constexpr (!wave_pds) mt[col0 * 20 + r] = __ushort_as_bfloat16(uint16_t(pair));
                if constexpr (!wave_pds) mt[col1 * 20 + r] = __ushort_as_bfloat16(uint16_t(pair >> 16));
                dwacc[hs][j]     += ds0 * (v0 > 0.f ? v0 : 0.f);
                dwacc[hs][j + 1] += ds1 * (v1 > 0.f ? v1 : 0.f);
            }
#    else
#        pragma unroll
            for (int j = 0; j < 4; j++) {
                const int col  = g + 4 * j;
                const float ds = __shfl(score, col, 64), v = dot.x[j] * sm_scale;
                hbf16 rounded = idxb_rne(v > 0.f ? ds * wh[hs] : 0.f);
                grad[hs][j]   = *(uint16_t*)&rounded;
                if constexpr (!wave_pds) mt[col * 20 + r] = rounded;
                dwacc[hs][j] += ds * (v > 0.f ? v : 0.f);
            }
#    endif
        }
        if constexpr (!wave_pds) __syncthreads();
        idxb_floatx4 av[4];
        if constexpr (Ordered && !wave_pds) {
            auto* ds = reinterpret_cast<bf16*>(dk_float) + (size_t(row) * topk + chunk * 16) * 64;
            // Keep the 64-wide workspace stride. The compact consumer
            // reads only the leading half when the Q proof is set.
            constexpr int threads_per_key = ActiveHeads / 8;
            if (threadIdx.x < 16 * threads_per_key) {
                const int key     = threadIdx.x / threads_per_key;
                const int head    = threadIdx.x % threads_per_key * 8;
                const auto* src   = mask + head / 16 * 320 + key * 20 + head % 16;
                auto* dst         = reinterpret_cast<uint64_t*>(ds + key * 64 + head);
                const auto* words = reinterpret_cast<const uint64_t*>(src);
                dst[0]            = words[0];
                dst[1]            = words[1];
            }
        } else if constexpr (!Ordered) {
            DUFragment<accumulator, 16, 16, 16, float> dkacc[4];
#    pragma unroll
            for (int dl = 0; dl < 4; dl++) du_fill_fragment(dkacc[dl], 0.f);
#    pragma unroll
            for (int hc = 0; hc < 4; hc++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                *(uint64_t*)a.x = *(const uint64_t*)(mask + hc * 320 + r * 20 + g * 4);
#    pragma unroll
                for (int dl = 0; dl < 4; dl++) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb;
                    ((uint32_t*)qb.x)[0] = qdk[dl][hc][0];
                    ((uint32_t*)qb.x)[1] = qdk[dl][hc][1];
                    du_mma_sync(dkacc[dl], a, qb, dkacc[dl]);
                }
            }
#    pragma unroll
            for (int dl = 0; dl < 4; dl++)
                av[dl] = {sm_scale * dkacc[dl].x[0],
                          sm_scale * dkacc[dl].x[1],
                          sm_scale * dkacc[dl].x[2],
                          sm_scale * dkacc[dl].x[3]};
            uint64_t address =
                (uint64_t)dk_float +
                (((uint64_t)(topk_indices_global ? 0 : b) * Sk + (uint32_t)current_idx) * D + warp * 16 + 4 * g) *
                    sizeof(float);
            const uint64_t live = __ballot(current_idx >= 0 && current_idx < (topk_indices_global ? B * Sk : Sk));
            uint64_t saved;
#    if defined(__gfx938__)
            // FP32 dK needs only the add. Keep the same addresses and EXEC mask
            // while removing the unused readback, as in the source kernel.
            asm volatile("s_and_saveexec_b64 %[saved], %[live]\n\t"
                         "global_atomic_add_f32_x4 %[addr], %[v0], off\n\t"
                         "global_atomic_add_f32_x4 %[addr], %[v1], off offset:128\n\t"
                         "global_atomic_add_f32_x4 %[addr], %[v2], off offset:256\n\t"
                         "global_atomic_add_f32_x4 %[addr], %[v3], off offset:384\n\t"
                         "s_mov_b64 exec, %[saved]"
                         : [saved] "=&s"(saved)
                         : [v0] "v"(av[0]), [v1] "v"(av[1]), [v2] "v"(av[2]), [v3] "v"(av[3]),
                           [addr] "v"(address), [live] "s"(live)
                         : "exec", "memory");
#    elif defined(__gfx92a__)
            if ((live >> (threadIdx.x & 63)) & 1u) {
                auto* dst = reinterpret_cast<float*>(address);
#        pragma unroll
                for (int fragment = 0; fragment < 4; ++fragment) {
                    idxb_atomic_add4_scalar(dst + fragment * 32, av[fragment]);
                }
            }
#    else
            asm volatile("s_and_saveexec_b64 %[saved], %[live]\n\t"
                   "global_atomic_add_f32_x4 %[v0], %[addr], %[v0], off glc\n\t"
                   "global_atomic_add_f32_x4 %[v1], %[addr], %[v1], off offset:128 glc\n\t"
                   "global_atomic_add_f32_x4 %[v2], %[addr], %[v2], off offset:256 glc\n\t"
                   "global_atomic_add_f32_x4 %[v3], %[addr], %[v3], off offset:384 glc\n\t"
                   "s_mov_b64 exec, %[saved]"
          :[v0] "+v"(av[0]),[v1] "+v"(av[1]),[v2] "+v"(av[2]),[v3] "+v"(av[3]),[addr] "+v"(address),[saved] "=&s"(saved)
          :[live] "s"(live):"exec","memory");
#    endif
        }
        if constexpr (share_k) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq[2];
#    pragma unroll
            for (int hs = 0; hs < 2; ++hs) {
#    if defined(__gfx938__)
                const unsigned a = grad_pair[hs][0], b = grad_pair[hs][1];
#    else
                unsigned a = unsigned(grad[hs][0]) | (unsigned(grad[hs][1]) << 16),
                         b = unsigned(grad[hs][2]) | (unsigned(grad[hs][3]) << 16);
#    endif
                unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                if (g & 2)
                    lo = other;
                else
                    hi = other;
                ((unsigned*)adq[hs].x)[0] = lo;
                ((unsigned*)adq[hs].x)[1] = hi;
            }
            using Mat4 = unsigned __attribute__((ext_vector_type(4)));
            if constexpr (wave_pds) {
                // Two wave-private tiles produce the original key-major dS slots.
                constexpr int pitch          = 40;
                auto* wave_ds                = mask + warp * 16 * pitch;
                const auto* lower            = reinterpret_cast<const uint32_t*>(adq[0].x);
                const auto* upper            = reinterpret_cast<const uint32_t*>(adq[1].x);
                const uint32_t key0          = (lower[0] & 0xffffu) | (upper[0] << 16);
                const uint32_t key1          = (lower[0] >> 16) | (upper[0] & 0xffff0000u);
                const uint32_t key2          = (lower[1] & 0xffffu) | (upper[1] << 16);
                const uint32_t key3          = (lower[1] >> 16) | (upper[1] & 0xffff0000u);
                const int store_row          = g * 4 + (r % 4);
                const int store_column       = (r / 4) * 2;
                const unsigned store_address = unsigned(size_t(wave_ds + store_row * pitch + store_column));
                asm volatile(
                    "ds_write2_b32 %0, %1, %2 offset0:0 offset1:4\n\t" "ds_write2_b32 %0, %3, %4 offset0:8 "
                                                                       "offset1:12" ::"v"(store_address),
                    "v"(key0),
                    "v"(key1),
                    "v"(key2),
                    "v"(key3)
                    : "memory");
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                const unsigned load_address = unsigned(size_t(wave_ds + (lane / 4) * pitch + (lane % 4) * 8));
                Mat4 packed_ds;
                asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed_ds) : "v"(load_address) : "memory");
                asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(packed_ds)::"memory");
                const int key = chunk * 16 + lane / 4;
                if (key < topk) {
                    auto* dst = reinterpret_cast<bf16*>(dk_float) + (size_t(row) * topk + key) * 64 + warp * 16 +
                                (lane % 4) * 4;
                    *reinterpret_cast<uint64_t*>(dst) = uint64_t(packed_ds[0]) | (uint64_t(packed_ds[1]) << 32);
                    *reinterpret_cast<uint64_t*>(dst + (one_wave ? 16 : 32)) =
                        uint64_t(packed_ds[2]) | (uint64_t(packed_ds[3]) << 32);
                }
            }
#    pragma unroll
            for (int zb = 0; zb < 4; zb += 2) {
                Mat4 packed[2];
#    pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int z = zb + j;
                    unsigned address;
                    if constexpr (swizzle_k) {
                        const int key    = lane / 4;
                        const int column = k_column(key, z * 32 + (lane % 4) * 8);
                        address          = unsigned(size_t(klds + key * KLD + column));
                    } else {
                        address = unsigned(size_t(klds + z * 32 + (lane / 4) * KLD + (lane % 4) * 8));
                    }
                    asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed[j]) : "v"(address) : "memory");
                }
                asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(packed[0]), "+v"(packed[1])::"memory");
#    pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int z = zb + j;
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                    reinterpret_cast<uint32_t*>(b0.x)[0] = packed[j][0];
                    reinterpret_cast<uint32_t*>(b0.x)[1] = packed[j][1];
                    reinterpret_cast<uint32_t*>(b1.x)[0] = packed[j][2];
                    reinterpret_cast<uint32_t*>(b1.x)[1] = packed[j][3];
#    pragma unroll
                    for (int hs = 0; hs < 2; ++hs) {
                        du_mma_sync(dqacc[hs][2 * z], adq[hs], b0, dqacc[hs][2 * z]);
                        du_mma_sync(dqacc[hs][2 * z + 1], adq[hs], b1, dqacc[hs][2 * z + 1]);
                    }
                }
            }
        } else {
#    pragma unroll
            for (int hs = 0; hs < head_groups; hs++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq;
#    if defined(__gfx938__)
                const unsigned a = grad_pair[hs][0], b = grad_pair[hs][1];
#    else
                unsigned a = unsigned(grad[hs][0]) | (unsigned(grad[hs][1]) << 16),
                         b = unsigned(grad[hs][2]) | (unsigned(grad[hs][3]) << 16);
#    endif
                unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                if (g & 2)
                    lo = other;
                else
                    hi = other;
                ((unsigned*)adq.x)[0] = lo;
                ((unsigned*)adq.x)[1] = hi;
                typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
                for (int zb = 0; zb < 4; zb += 2) {
                    mat4 packed[2];
#    pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int z         = zb + j;
                        const unsigned addr = (unsigned)(size_t)(klds + z * 32 + (lane / 4) * KLD + (lane % 4) * 8);
                        asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed[j]) : "v"(addr) : "memory");
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int z = zb + j;
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                        ((uint32_t*)b0.x)[0] = packed[j][0];
                        ((uint32_t*)b0.x)[1] = packed[j][1];
                        ((uint32_t*)b1.x)[0] = packed[j][2];
                        ((uint32_t*)b1.x)[1] = packed[j][3];
                        du_mma_sync(dqacc[hs][2 * z], adq, b0, dqacc[hs][2 * z]);
                        du_mma_sync(dqacc[hs][2 * z + 1], adq, b1, dqacc[hs][2 * z + 1]);
                    }
                }
            }
        }
        if constexpr (!Ordered) {
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(av[0]), "+v"(av[1]), "+v"(av[2]), "+v"(av[3])::"memory");
        }
        __syncthreads();
        if (chunk + 1 < chunks) commit(next_k);
        __syncthreads();
        current_idx   = next_idx;
        future_idx    = after_idx;
        carried_score = next_score;
    }
#    pragma unroll
    for (int hs = 0; hs < head_groups; hs++) {
        const int h = hs * (one_wave ? 16 : 32) + warp * 16 + r;
        bf16* dest  = dq + ((size_t)row * 64 + h) * D;
#    pragma unroll
        for (int dc = 0; dc < ND; dc += 2) {
            uint32_t v[4], x[4], y[4];
#    pragma unroll
            for (int z = 0; z < 4; z++)
                v[z] = hip_dsa_numeric::bf16_pair(sm_scale * dqacc[hs][dc].x[z], sm_scale * dqacc[hs][dc + 1].x[z]);
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                uint32_t peer = __shfl_xor(v[z ^ 1], 16);
                x[z]          = ((g ^ z) & 1) ? peer : v[z];
            }
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                uint32_t peer = __shfl_xor(x[z ^ 2], 32);
                y[z]          = ((g ^ z) & 2) ? peer : x[z];
            }
            *(uint4*)(dest + (dc / 2) * 32 + g * 8) = make_uint4(y[0], y[1], y[2], y[3]);
        }
        float v  = (dwacc[hs][0] + dwacc[hs][1] + dwacc[hs][2] + dwacc[hs][3]);
        v       += __shfl_xor(v, 16);
        v       += __shfl_xor(v, 32);
        if (g == 0) dw[(size_t)row * 64 + h] = float_to_bf16(v);
    }
    if constexpr (ActiveHeads == 32) {
        auto* dst = reinterpret_cast<uint4*>(dq + (size_t(row) * 64 + 32) * D);
        for (int i = threadIdx.x; i < 32 * D / 8; i += blockDim.x) dst[i] = make_uint4(0, 0, 0, 0);
        if (threadIdx.x < 32) dw[size_t(row) * 64 + 32 + threadIdx.x] = 0;
    }
    if (done_count == nullptr) return;
    __threadfence();
    __syncthreads();
    __shared__ int last_block;
    if (threadIdx.x == 0) last_block = atomicAdd(done_count, 1) == gridDim.x - 1;
    __syncthreads();
    if (last_block) {
        const size_t n4 = (size_t)B * Sk * D / 4;
        for (size_t i = threadIdx.x; i < n4; i += 128) {
            const float4 v     = idxb_cast_load<true>((const float4*)dk_float, i);
            ((uint64_t*)dk)[i] = (uint64_t)float_to_bf16(v.x) | ((uint64_t)float_to_bf16(v.y) << 16) |
                                 ((uint64_t)float_to_bf16(v.z) << 32) | ((uint64_t)float_to_bf16(v.w) << 48);
        }
    }
#endif
}

// Each query owns its routing table. Duplicate slots are linked in ascending
// selection order so their contributions have a fixed accumulation order.
template<bool CollectTiles = false, bool WideTiles = false, bool TrackPrefix = false, bool CompleteLds = false,
         int LdsKeys = 1024, typename Link = int>
static __global__ void idxb_build_ordered_inverse(const int* indices, int* inverse, Link* next, int* duplicates, int Sk,
                                                  int topk, unsigned* row_tiles = nullptr) {
    const size_t first = size_t(blockIdx.x) * topk;
    int* destination   = inverse + size_t(blockIdx.x) * Sk;
    __shared__ int lds_heads[CompleteLds ? LdsKeys : 1];
    int* heads = CompleteLds ? lds_heads : destination;
    static_assert(!TrackPrefix || (CollectTiles && !WideTiles));
    static_assert(!CompleteLds || (CollectTiles && !WideTiles));
    // Slot zero must name key zero for every nonempty identity prefix.
    const bool maybe_prefix = TrackPrefix && indices[first] == 0;
    int cached_keys[4];
    if (maybe_prefix) {
        constexpr int width = 1024;
        int first_missing   = width;
        int live_end        = 0;
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int slot = threadIdx.x + part * 256;
            const int key = cached_keys[part] = indices[first + slot];
            if (key >= 0 && key < width) {
                live_end = max(live_end, slot + 1);
                if (key != slot) first_missing = 0;
            } else {
                first_missing = min(first_missing, slot);
            }
        }
        __shared__ unsigned wave_prefix[4];
        for (int shift = 32; shift > 0; shift >>= 1) {
            live_end      = max(live_end, __shfl_xor(live_end, shift));
            first_missing = min(first_missing, __shfl_xor(first_missing, shift));
        }
        if (threadIdx.x % 64 == 0) wave_prefix[threadIdx.x / 64] = (first_missing << 16) | live_end;
        __syncthreads();
        int end = 0, missing = width;
#pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            const unsigned range = wave_prefix[wave];
            missing              = min(missing, int(range >> 16));
            end                  = max(end, int(range & 0xffffu));
        }
        if (end <= missing) {
            const int columns = CompleteLds ? width : end;
            for (int slot = threadIdx.x; slot < columns; slot += blockDim.x) {
                const bool live   = slot < end;
                destination[slot] = live ? slot + 1 : 0;
                if (live) next[first + slot] = 0;
            }
            if (threadIdx.x == 0) {
                const unsigned tiles   = (1u << ((end + 63) / 64)) - 1u;
                row_tiles[blockIdx.x]  = (unsigned(end + 1) << 16) | tiles;
                duplicates[blockIdx.x] = 0;
            }
            return;
        }
    }
    if constexpr (CompleteLds) {
        for (int key = threadIdx.x; key < Sk; key += blockDim.x) heads[key] = 0;
        __syncthreads();
    }
    bool repeated = false;
    using Mask    = std::conditional_t<WideTiles, unsigned long long, unsigned>;
    Mask tiles    = 0;
    auto publish  = [&](int slot, int key) {
        if (key < 0 || key >= Sk) return;
        if constexpr (CollectTiles) tiles |= Mask{1} << (key / 64);
        next[first + slot]  = 0;
        repeated           |= atomicCAS(heads + key, 0, slot + 1) != 0;
    };
    if constexpr (TrackPrefix) {
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int slot = threadIdx.x + part * 256;
            publish(slot, maybe_prefix ? cached_keys[part] : indices[first + slot]);
        }
    } else {
        for (int slot = threadIdx.x; slot < topk; slot += blockDim.x) publish(slot, indices[first + slot]);
    }
    if constexpr (CollectTiles) {
        __shared__ Mask wave_tiles[4];
        for (int shift = 32; shift > 0; shift >>= 1) tiles |= __shfl_xor(tiles, shift);
        if (threadIdx.x % 64 == 0) wave_tiles[threadIdx.x / 64] = tiles;
        __syncthreads();
        if (threadIdx.x == 0) {
            const Mask combined = wave_tiles[0] | wave_tiles[1] | wave_tiles[2] | wave_tiles[3];
            if constexpr (WideTiles) {
                row_tiles[2 * blockIdx.x]     = static_cast<unsigned>(combined);
                row_tiles[2 * blockIdx.x + 1] = static_cast<unsigned>(combined >> 32);
            } else {
                row_tiles[blockIdx.x] = combined;
            }
        }
    }
    const bool row_has_duplicates = __syncthreads_or(repeated);
    if (threadIdx.x == 0) duplicates[blockIdx.x] = row_has_duplicates;
    if (!row_has_duplicates) {
        if constexpr (CompleteLds) {
            for (int key = threadIdx.x; key < Sk; key += blockDim.x) destination[key] = heads[key];
        }
        return;
    }
    for (int key = threadIdx.x; key < Sk; key += blockDim.x) destination[key] = 0;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int slot = topk; slot-- > 0;) {
        const int key = indices[first + slot];
        if (key < 0 || key >= Sk) continue;
        next[first + slot] = destination[key];
        destination[key]   = slot + 1;
    }
}

#if __clang_major__ >= 22
// Two 16-bit positions fit in each LDS word. Both positions are expanded
// into the existing 32-bit inverse table for the ordered reducers.
__global__ __launch_bounds__(256, 1) static void idxb_build_csa2_local_inverse(const int* indices, int* inverse,
                                                                               uint16_t* next, int* duplicates,
                                                                               unsigned* row_tiles) {
#    if defined(__gfx938__)
    constexpr int Keys = 2048, Slots = 512, Threads = 256, Wave = 64;
    const int row = blockIdx.x, tid = threadIdx.x;
    const size_t slot_base = size_t(row) * Slots;
    auto* destination      = inverse + size_t(row) * Keys;
    __shared__ unsigned heads[Keys / 2];
    __shared__ unsigned wave_tiles[Threads / Wave];
#        pragma unroll
    for (int pair = tid; pair < Keys / 2; pair += Threads) heads[pair] = 0;
    __syncthreads();

    bool duplicate = false;
    unsigned tiles = 0;
#        pragma unroll
    for (int slot = tid; slot < Slots; slot += Threads) {
        const unsigned key = indices[slot_base + slot];
        if (key >= Keys) continue;
        tiles                   |= 1u << (key / 64);
        next[slot_base + slot]   = 0;
        const int shift          = (key & 1) * 16;
        const unsigned previous  = atomicOr(heads + key / 2, unsigned(slot + 1) << shift);
        duplicate               |= ((previous >> shift) & 0xffffu) != 0;
    }
#        pragma unroll
    for (int distance = Wave / 2; distance > 0; distance >>= 1) tiles |= __shfl_xor(tiles, distance);
    if (tid % Wave == 0) wave_tiles[tid / Wave] = tiles;
    const bool repeated = __syncthreads_or(duplicate);
    if (tid == 0) {
        row_tiles[row]  = wave_tiles[0] | wave_tiles[1] | wave_tiles[2] | wave_tiles[3];
        duplicates[row] = repeated;
    }
    if (repeated) {
        for (int key = tid; key < Keys; key += Threads) destination[key] = 0;
        __syncthreads();
        if (tid != 0) return;
        // Restore the original ascending duplicate chains.
        for (int slot = Slots; slot-- > 0;) {
            const unsigned key = indices[slot_base + slot];
            if (key >= Keys) continue;
            next[slot_base + slot] = destination[key];
            destination[key]       = slot + 1;
        }
        return;
    }
#        pragma unroll
    for (int pair = tid; pair < Keys / 2; pair += Threads) {
        const unsigned word                        = heads[pair];
        reinterpret_cast<int2*>(destination)[pair] = make_int2(int(word & 0xffffu), int(word >> 16));
    }
#    endif
}
#endif

// Packed slots use 8 KiB of inverse LDS plus four wave masks.
__global__ __launch_bounds__(256, 1) static void idxb_build_wide_local_inverse(const int* indices, int* inverse,
                                                                               int* next, int* duplicates,
                                                                               unsigned* row_tiles) {
#if defined(__gfx938__)
    constexpr int keys       = 4096;
    constexpr int selections = 2048;
    const int row = blockIdx.x, tid = threadIdx.x;
    const size_t slot_base = size_t(row) * selections;
    const size_t key_base  = size_t(row) * keys;
    __shared__ unsigned heads[keys / 2];
    __shared__ unsigned long long wave_tiles[4];
    for (int pair = tid; pair < keys / 2; pair += 256) heads[pair] = 0;
    __syncthreads();
    bool duplicate           = false;
    unsigned long long tiles = 0;
    for (int slot = tid; slot < selections; slot += 256) {
        const int key = indices[slot_base + slot];
        if (key < 0 || key >= keys) continue;
        tiles                   |= 1ull << (key / 64);
        next[slot_base + slot]   = 0;
        const int shift          = (key & 1) * 16;
        const unsigned previous  = atomicOr(heads + key / 2, unsigned(slot + 1) << shift);
        duplicate               |= ((previous >> shift) & 0xffffu) != 0;
    }
#    pragma unroll
    for (int distance = 32; distance > 0; distance >>= 1) tiles |= __shfl_xor(tiles, distance);
    if (tid % 64 == 0) wave_tiles[tid / 64] = tiles;
    const bool repeated = __syncthreads_or(duplicate);
    if (tid == 0) {
        const auto joined      = wave_tiles[0] | wave_tiles[1] | wave_tiles[2] | wave_tiles[3];
        row_tiles[2 * row]     = unsigned(joined);
        row_tiles[2 * row + 1] = unsigned(joined >> 32);
        duplicates[row]        = repeated;
    }
    if (repeated) {
        for (int key = tid; key < keys; key += 256) inverse[key_base + key] = 0;
        __syncthreads();
        if (tid != 0) return;
        // Restore the original ascending duplicate chains.
        for (int slot = selections; slot-- > 0;) {
            const int key = indices[slot_base + slot];
            if (key < 0 || key >= keys) continue;
            next[slot_base + slot]  = inverse[key_base + key];
            inverse[key_base + key] = slot + 1;
        }
        return;
    }
    // Missing keys are explicitly zero, including rows rejected by later proofs.
    for (int pair = tid; pair < keys / 2; pair += 256) {
        const unsigned word              = heads[pair];
        inverse[key_base + 2 * pair]     = int(word & 0xffffu);
        inverse[key_base + 2 * pair + 1] = int(word >> 16);
    }
#endif
}

static __global__ void idxb_pack_ordered_q(const bf16* q, uint64_t* packed, int rows) {
    const size_t row = blockIdx.x;
#if defined(__gfx938__)
    bool has_upper = false;
#endif
    for (int i = threadIdx.x; i < 8 * 4 * 64; i += blockDim.x) {
        const int col   = (i / 256) * 16 + (i & 15);
        const int head  = ((i / 64) % 4) * 16 + ((i % 64) / 16) * 4;
        const bf16* src = q + (row * 64 + head) * 128 + col;
        const uint64_t bits =
            uint64_t(src[0]) | (uint64_t(src[128]) << 16) | (uint64_t(src[256]) << 32) | (uint64_t(src[384]) << 48);
        packed[row * 8 * 4 * 64 + i] = bits;
#if defined(__gfx938__)
        has_upper |= head >= 32 && (bits & 0x7fff7fff7fff7fffULL) != 0;
#endif
    }
#if defined(__gfx938__)
    const bool full = __syncthreads_or(has_upper);
    if (threadIdx.x == 0) reinterpret_cast<int*>(packed + size_t(rows) * 8 * 4 * 64)[row] = full;
#endif
}

static __global__ void idxb_reduce_ordered_dk(const float* partial, bf16* dk, size_t count, int groups, float scale) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value = 0.f;
    for (int group = 0; group < groups; ++group) value += partial[size_t(group) * count + i];
    dk[i] = float_to_bf16(value * scale);
}

constexpr int kSparseRouteRejected = 1;
constexpr int kSparseRouteFull     = 2;
constexpr int kSparseRouteCompact  = 4;

#if __clang_major__ >= 22
// Only the full fixed CSA2 route elides writes for entirely empty groups.
// Keep adding those groups' +0 in the original order.
static __global__ void idxb_reduce_full_csa2_groups(const float* partial, bf16* dk, const int* pad_flags,
                                                    const int* route, const unsigned* bitmap, float scale) {
#    if defined(__gfx938__) || defined(__gfx936__)
    constexpr int elements = 2048 * 128, groups = 4096 / 128, words = 4096 / 32;
    const size_t i   = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned present = ~0u;
    if (!pad_flags[0] && *route == kSparseRouteFull) {
        const int lane = threadIdx.x & 63;
        bool has_rows  = false;
        if (lane < groups) {
            const size_t key_tile = i / (64 * 128);
            const unsigned* group = bitmap + key_tile * words + lane * 4;
            has_rows              = (group[0] | group[1] | group[2] | group[3]) != 0;
        }
        present = static_cast<unsigned>(__ballot(has_rows));
    }
    float value = 0.f;
#        pragma unroll 1
    for (int group = 0; group < groups; ++group) {
        const float contribution  = (present >> group) & 1u ? partial[size_t(group) * elements + i] : 0.f;
        value                    += contribution;
    }
    dk[i] = float_to_bf16(value * scale);
#    endif
}
#endif

// Each word selects query rows with at least one key in the owned 64-key tile.
static __global__ void idxb_sparse_query_tiles(const unsigned* row_tiles, const int* duplicates, const int* padding,
                                               unsigned* bitmap, int* route, int rows, int tile_words) {
    const int lane         = threadIdx.x % 64;
    const int row          = blockIdx.y * 64 + lane;
    const int tile         = blockIdx.x * 4 + threadIdx.x / 64;
    const unsigned present = row < rows ? row_tiles[row * tile_words + tile / 32] : 0u;
    const auto mask        = __ballot((present >> (tile % 32)) & 1u);
    const int words        = (rows + 31) / 32;
    const int word         = blockIdx.y * 2;
    if (lane == 0) {
        bitmap[tile * words + word] = static_cast<unsigned>(mask);
        if (word + 1 < words) bitmap[tile * words + word + 1] = static_cast<unsigned>(mask >> 32);
    }
    if (tile == 0) {
        const bool full      = row < rows && padding[row + 1];
        const bool compact   = row < rows && !padding[row + 1];
        const bool duplicate = row < rows && duplicates[row];
        const int route_bits = (__ballot(full) ? kSparseRouteFull : 0) | (__ballot(compact) ? kSparseRouteCompact : 0) |
                               (__ballot(duplicate) ? kSparseRouteRejected : 0);
        if (lane == 0) atomicOr(route, route_bits);
    }
}

template<int KB, bool CompactMls = false>
__global__ __launch_bounds__(256, 1) void idxb_ordered_sparse_h32_dk(
    const uint64_t* __restrict__ packed, const bf16* __restrict__ ds, const int* __restrict__ inv,
    float* __restrict__ out, int rows, int S, int K, int query_chunk, const int* __restrict__ pad_flags,
    const int* __restrict__ route, const unsigned* __restrict__ bitmap) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (pad_flags[0] || *route != kSparseRouteCompact) return;
    constexpr int KR = KB * 16, LD = 36;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, r = lane & 15, g = lane >> 4,
              keybase = blockIdx.x * KR;
    const int first = blockIdx.y * query_chunk, last = min(rows, first + query_chunk);
#    if defined(__gfx938__)
    constexpr bool compact_mls = CompactMls;
#    else
    constexpr bool compact_mls = false;
#    endif
    constexpr int wave_stride = 16 * 32 + 4;
    __shared__ __align__(16) hbf16 stage[compact_mls ? KB * wave_stride : KR * LD];
    DUFragment<accumulator, 16, 16, 16, float> acc[KB][2];
#    pragma unroll
    for (int kb = 0; kb < KB; kb++)
        for (int dc = 0; dc < 2; dc++) du_fill_fragment(acc[kb][dc], 0.f);
    const int query_words = (rows + 31) / 32;
    for (int word = first / 32; word < (last + 31) / 32; word++) {
        unsigned mask = bitmap[(size_t)blockIdx.x * query_words + word];
        if (word == first / 32) mask &= ~0u << (first & 31);
        if (word == last / 32 && (last & 31)) mask &= (1u << (last & 31)) - 1u;
        while (mask) {
            const int t  = word * 32 + __ffs(mask) - 1;
            mask        &= mask - 1;

            static_assert(KB == 4, "bundled staging owns exactly64 keys");
            if constexpr (compact_mls) {
                // One wave owns a slab of sixteen keys and four 16-byte head packets per key.
                const int key         = tid / 4;
                const int global_key  = keybase + key;
                const int pos         = global_key < S ? inv[size_t(t) * S + global_key] : 0;
                const unsigned offset = unsigned(pos ? pos - 1 : K) * 128u + ((tid & 3) ^ (key & 3)) * 16u;
                using Desc            = unsigned __attribute__((ext_vector_type(4)));
                const auto address    = reinterpret_cast<uint64_t>(ds + size_t(t) * K * 64);
                const Desc desc       = {
                    unsigned(address), unsigned(address >> 32) | 0x40000000u, unsigned(K) * 128u, 0x00020000u};
                const auto local   = unsigned(reinterpret_cast<uint64_t>(stage + wave * wave_stride));
                const unsigned lds = __builtin_amdgcn_readfirstlane(local);
                asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds" ::"v"(offset),
                             "s"(lds),
                             "s"(desc)
                             : "m0", "memory");
                // The existing Q bundle's vmcnt(0) retires this MLS before the CTA barrier.
            } else {
                int positions[2];
                uint64_t values[2];
#    pragma unroll
                for (int u = 0; u < 2; u++) {
                    const int key = keybase + (tid + u * 256) / 8;
                    positions[u]  = key < S ? inv[(size_t)t * S + key] : 0;
                }
                asm volatile("" : "+v"(positions[0]), "+v"(positions[1])::"memory");
#    pragma unroll
                for (int u = 0; u < 2; u++) {
                    const int h = (tid % 8) * 4, pos = positions[u];
                    values[u] = pos ? *(const uint64_t*)(ds + ((size_t)t * K + pos - 1) * 64 + h) : 0;
                }
                asm volatile("" : "+v"(values[0]), "+v"(values[1])::"memory");
#    pragma unroll
                for (int u = 0; u < 2; u++)
                    *(uint64_t*)(stage + ((tid + u * 256) / 8) * LD + (tid % 8) * 4) = values[u];
            }

            uint64_t qbits[2][2];
            const uint64_t qaddress = (uint64_t)(packed + (((size_t)t * 8 + wave * 2) * 4) * 64 + lane);
            // Issue independent Q operands together. Early-clobber prevents a load
            // destination from aliasing the address used by later loads in this block.
            // Complete every load before leaving the opaque block; no pending payload
            // can be reused by compiler scheduling across its boundary.
            asm volatile("global_load_dwordx2 %[q00], %[addr], off\n\t"
               "global_load_dwordx2 %[q01], %[addr], off offset:512\n\t"
               "global_load_dwordx2 %[q10], %[addr], off offset:2048\n\t"
               "global_load_dwordx2 %[q11], %[addr], off offset:2560\n\t"
               "s_waitcnt vmcnt(0)"
       :[q00] "=&v"(qbits[0][0]),[q01] "=&v"(qbits[0][1]),
        [q10] "=&v"(qbits[1][0]),[q11] "=&v"(qbits[1][1])
       :[addr] "v"(qaddress):"memory");
            __syncthreads();
#    pragma unroll
            for (int hg = 0; hg < 2; hg++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a[KB];
#    pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    if constexpr (compact_mls) {
                        const int column = (hg * 16 + g * 4) ^ ((r & 3) * 8);
                        *reinterpret_cast<uint64_t*>(a[kb].x) =
                            *reinterpret_cast<const uint64_t*>(stage + kb * wave_stride + r * 32 + column);
                    } else {
                        du_load_matrix_sync(a[kb], stage + kb * 16 * LD + hg * 16, LD);
                    }
                }
#    pragma unroll
                for (int dc = 0; dc < 2; dc++) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> q;
                    *(uint64_t*)q.x = qbits[dc][hg];
#    pragma unroll
                    for (int kb = 0; kb < KB; kb++) du_mma_sync(acc[kb][dc], a[kb], q, acc[kb][dc]);
                }
            }
            __syncthreads();
        }
    }
#    pragma unroll
    for (int kb = 0; kb < KB; kb++)
        if (keybase + kb * 16 + r < S) {
#    pragma unroll
            for (int dc = 0; dc < 2; dc++)
                for (int e = 0; e < 4; e++)
                    out[((size_t)blockIdx.y * S + keybase + kb * 16 + r) * 128 + (wave * 2 + dc) * 16 + g + 4 * e] =
                        acc[kb][dc].x[e];
        }
#endif
}

template<int KB, bool DirectLds = false, bool PrefetchQ = false, bool BatchPositions = false, bool VectorStage = false
#if __clang_major__ >= 22
         ,
         bool SkipEmptyGroups = false
#endif
         >
__global__ __launch_bounds__(256, 1) void idxb_ordered_sparse_h64_dk(
    const uint64_t* __restrict__ packed, const bf16* __restrict__ ds, const int* __restrict__ inv,
    float* __restrict__ out, int rows, int S, int K, int query_chunk, const int* __restrict__ pad_flags,
    const int* __restrict__ route, const unsigned* __restrict__ bitmap, const unsigned* __restrict__ row_tiles) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
#    if __clang_major__ >= 22 && defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__) && !defined(__gfx936__)
    if constexpr (SkipEmptyGroups) return;
#    endif
    if (pad_flags[0] || *route != kSparseRouteFull) return;
    constexpr int KR = KB * 16, LD = 68;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, r = lane & 15, g = lane >> 4,
              keybase = blockIdx.x * KR;
    int group         = blockIdx.y;
#    if __clang_major__ >= 22 && defined(__gfx938__)
    if constexpr (SkipEmptyGroups) group = gridDim.y - 1 - group;
#    endif
    const int first = group * query_chunk, last = min(rows, first + query_chunk);
#    if __clang_major__ >= 22
    if constexpr (SkipEmptyGroups) {
        // The fixed 128-query group spans four complete bitmap words.
        const unsigned* present = bitmap + size_t(blockIdx.x) * (rows / 32) + first / 32;
        if ((present[0] | present[1] | present[2] | present[3]) == 0) return;
    }
#    endif
#    if defined(__gfx938__)
    constexpr bool direct_lds = DirectLds;
#    else
    constexpr bool direct_lds = false;
#    endif
#    if defined(__gfx936__)
    constexpr bool prefetch_q   = !DirectLds && PrefetchQ;
    constexpr bool vector_stage = VectorStage;
#    else
    constexpr bool prefetch_q   = direct_lds && PrefetchQ;
    constexpr bool vector_stage = false;
#    endif
    constexpr bool batch_positions = prefetch_q && BatchPositions;
    constexpr int packet_stride    = 8 * 64 + (vector_stage ? 8 : 4);
    __shared__ __align__(16) hbf16 stage[(direct_lds || vector_stage) ? (KR / 8) * packet_stride : KR * LD];
    DUFragment<accumulator, 16, 16, 16, float> acc[KB][2];
#    pragma unroll
    for (int kb = 0; kb < KB; kb++)
        for (int dc = 0; dc < 2; dc++) du_fill_fragment(acc[kb][dc], 0.f);
    const int query_words = (rows + 31) / 32;
    for (int word = first / 32; word < (last + 31) / 32; word++) {
        unsigned mask = bitmap[(size_t)blockIdx.x * query_words + word];
        if (word == first / 32) mask &= ~0u << (first & 31);
        if (word == last / 32 && (last & 31)) mask &= (1u << (last & 31)) - 1u;
#    if __clang_major__ >= 22
        int next_positions[2]          = {};
        bool have_prefetched_positions = false;
#    endif
        while (mask) {
            const int t  = word * 32 + __ffs(mask) - 1;
            mask        &= mask - 1;

            uint64_t prefetched_q[2][2];
            const auto load_q =
                [&](int head_group, uint64_t (&fragment)[2]) {
                    const uint64_t address =
                        reinterpret_cast<uint64_t>(packed + (((size_t)t * 8 + wave * 2) * 4 + head_group) * 64 + lane);
                    asm volatile("global_load_dwordx2 %[q0], %[addr], off\n\t"
                   "global_load_dwordx2 %[q1], %[addr], off offset:2048"
          : [q0] "=&v"(fragment[0]), [q1] "=&v"(fragment[1])
          : [addr] "v"(address) : "memory");
                };
            if constexpr (prefetch_q) load_q(0, prefetched_q[0]);

            static_assert(KB == 4, "bundled staging owns exactly64 keys");
            if constexpr (direct_lds) {
                using Desc      = unsigned __attribute__((ext_vector_type(4)));
                const auto row  = reinterpret_cast<uint64_t>(ds + size_t(t) * K * 64);
                const Desc desc = {unsigned(row), unsigned(row >> 32) | 0x40000000u, unsigned(K) * 128u, 0x00020000u};
                const unsigned prefix = row_tiles ? row_tiles[t] >> 16 : 0;
                int positions[2];
                if constexpr (batch_positions) {
                    const int* inverse_row = inv + size_t(t) * S + keybase;
#    if __clang_major__ >= 22
                    if constexpr (SkipEmptyGroups) {
                        if (have_prefetched_positions) {
                            positions[0] = next_positions[0];
                            positions[1] = next_positions[1];
                        } else {
                            positions[0] = inverse_row[tid / 8];
                            positions[1] = inverse_row[tid / 8 + 32];
                        }
                    } else
#    endif
                    {
                        positions[0] = inverse_row[tid / 8];
                        positions[1] = inverse_row[tid / 8 + 32];
                    }
                    // Expose both independent position gathers before either dS load.
                    asm volatile("" : "+v"(positions[0]), "+v"(positions[1])::"memory");
                }
#    pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const int packet     = tid + part * 256;
                    const int key        = packet / 8;
                    const int global_key = keybase + key;
                    int pos;
                    if constexpr (batch_positions) {
                        pos = positions[part];
                    } else {
                        pos = prefix ? (unsigned(global_key + 1) < prefix ? global_key + 1 : 0)
                                     : (global_key < S ? inv[size_t(t) * S + global_key] : 0);
                    }
                    const int head_packet = (packet & 7) ^ (key & 7);
                    // A missing key points just past this row so MLS produces a zero operand.
                    const unsigned offset = unsigned(pos ? pos - 1 : K) * 128u + head_packet * 16u;
                    const unsigned lds    = __builtin_amdgcn_readfirstlane(
                        unsigned(reinterpret_cast<uint64_t>(stage + (wave + part * 4) * packet_stride)));
                    asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds" ::"v"(offset),
                                 "s"(lds),
                                 "s"(desc)
                                 : "m0", "memory");
                }
                if constexpr (prefetch_q) {
                    // Drain dS before the CTA barrier and make the first Q fragment ready.
                    asm volatile("s_waitcnt vmcnt(0)" : "+v"(prefetched_q[0][0]), "+v"(prefetched_q[0][1])::"memory");
                } else {
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
            } else if constexpr (vector_stage) {
                using Packet = unsigned __attribute__((ext_vector_type(4)));
                // Eight lanes cover all 64 heads for each key and broadcast the
                // inverse positions for the two independent dS loads.
                const int key          = tid / 8;
                const int* inverse_row = inv + size_t(t) * S + keybase;
                const int position     = inverse_row[key + (tid & 1) * 32];
                const int positions[2] = {
                    __builtin_amdgcn_mov_dpp(position, 0x00, 0xf, 0xf, true),
                    __builtin_amdgcn_mov_dpp(position, 0x55, 0xf, 0xf, true),
                };
                const int head  = ((tid & 7) ^ (key & 7)) * 8;
                const auto* row = ds + size_t(t) * K * 64;
                Packet values[2]{};
#    pragma unroll
                for (int part = 0; part < 2; ++part) {
                    if (positions[part]) {
                        values[part] = *reinterpret_cast<const Packet*>(row + (positions[part] - 1) * 64 + head);
                    }
                }
                asm volatile("" : "+v"(values[0]), "+v"(values[1])::"memory");
#    pragma unroll
                for (int part = 0; part < 2; ++part) {
                    *reinterpret_cast<Packet*>(stage + (wave + part * 4) * packet_stride + lane * 8) = values[part];
                }
                asm volatile("s_waitcnt vmcnt(0)" : "+v"(prefetched_q[0][0]), "+v"(prefetched_q[0][1])::"memory");
            } else {
                int positions[4];
                uint64_t values[4];
                if constexpr (batch_positions) {
                    // Lanes in each quad stage the four keys visited by its original LDS owner.
                    const int key    = keybase + tid / 16 + (tid & 3) * 16;
                    const int packet = inv[size_t(t) * S + key];
                    positions[0]     = __builtin_amdgcn_mov_dpp(packet, 0x00, 0xf, 0xf, true);
                    positions[1]     = __builtin_amdgcn_mov_dpp(packet, 0x55, 0xf, 0xf, true);
                    positions[2]     = __builtin_amdgcn_mov_dpp(packet, 0xaa, 0xf, 0xf, true);
                    positions[3]     = __builtin_amdgcn_mov_dpp(packet, 0xff, 0xf, 0xf, true);
                } else {
#    pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const int key = keybase + (tid + u * 256) / 16;
                        positions[u]  = key < S ? inv[(size_t)t * S + key] : 0;
                    }
                }
                asm volatile(
                    ""
                    : "+v"(positions[0]), "+v"(positions[1]), "+v"(positions[2]), "+v"(positions[3])::"memory");
#    pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int h = (tid % 16) * 4, pos = positions[u];
                    values[u] = pos ? *(const uint64_t*)(ds + ((size_t)t * K + pos - 1) * 64 + h) : 0;
                }
                asm volatile("" : "+v"(values[0]), "+v"(values[1]), "+v"(values[2]), "+v"(values[3])::"memory");
#    pragma unroll
                for (int u = 0; u < 4; u++)
                    *(uint64_t*)(stage + ((tid + u * 256) / 16) * LD + (tid % 16) * 4) = values[u];
                if constexpr (prefetch_q) {
                    asm volatile("s_waitcnt vmcnt(0)" : "+v"(prefetched_q[0][0]), "+v"(prefetched_q[0][1])::"memory");
                }
            }

            __syncthreads();
#    pragma unroll
            for (int hg = 0; hg < 4; hg++) {
                uint64_t qbits[2];
#    if __clang_major__ >= 22
                if constexpr (SkipEmptyGroups) {
                    if (hg + 1 < 4) load_q(hg + 1, prefetched_q[(hg + 1) & 1]);
                } else
#    endif
                    if constexpr (prefetch_q) {
                    auto& current = prefetched_q[hg & 1];
                    if (hg != 0) asm volatile("s_waitcnt vmcnt(0)" : "+v"(current[0]), "+v"(current[1])::"memory");
                    if (hg + 1 < 4) load_q(hg + 1, prefetched_q[(hg + 1) & 1]);
                    qbits[0] = current[0];
                    qbits[1] = current[1];
                } else {
                    const uint64_t qaddress = (uint64_t)(packed + (((size_t)t * 8 + wave * 2) * 4 + hg) * 64 + lane);
                    asm volatile("global_load_dwordx2 %[q0], %[addr], off\n\t"
                    "global_load_dwordx2 %[q1], %[addr], off offset:2048\n\t"
                    "s_waitcnt vmcnt(0)"
           :[q0] "=&v"(qbits[0]),[q1] "=&v"(qbits[1])
           :[addr] "v"(qaddress):"memory");
                }
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a[KB];
#    pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    if constexpr (direct_lds || vector_stage) {
                        const int key                         = kb * 16 + r;
                        const int column                      = (hg * 16 + g * 4) ^ ((key & 7) * 8);
                        *reinterpret_cast<uint64_t*>(a[kb].x) = *reinterpret_cast<const uint64_t*>(
                            stage + (key / 8) * packet_stride + (key % 8) * 64 + column);
                    } else {
                        du_load_matrix_sync(a[kb], stage + kb * 16 * LD + hg * 16, LD);
                    }
                }
#    if __clang_major__ >= 22
                if constexpr (SkipEmptyGroups) {
                    auto& current = prefetched_q[hg & 1];
                    // The two newer Q loads can remain in flight while this head group runs.
                    if (hg != 0)
                        asm volatile("s_waitcnt vmcnt(%2)"
                                     : "+v"(current[0]), "+v"(current[1])
                                     : "n"(hg + 1 < 4 ? 2 : 0)
                                     : "memory");
                    qbits[0] = current[0];
                    qbits[1] = current[1];
                    if (direct_lds && hg == 1) {
                        have_prefetched_positions = mask != 0;
                        if (have_prefetched_positions) {
                            const int next_query = word * 32 + __ffs(mask) - 1;
                            const auto address =
                                reinterpret_cast<uint64_t>(inv + size_t(next_query) * S + keybase + tid / 8);
                            asm volatile("global_load_dword %[first], %[addr], off\n\t"
                            "global_load_dword %[second], %[addr], off offset:128"
                   : [first] "=&v"(next_positions[0]), [second] "=&v"(next_positions[1])
                   : [addr] "v"(address) : "memory");
                        }
                        // Head group 2's wait retires the inverse loads before the
                        // following query consumes them. Each new bitmap word primes itself.
                    }
                }
#    endif
#    pragma unroll
                for (int dc = 0; dc < 2; dc++) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> q;
                    *(uint64_t*)q.x = qbits[dc];
#    pragma unroll
                    for (int kb = 0; kb < KB; kb++) du_mma_sync(acc[kb][dc], a[kb], q, acc[kb][dc]);
                }
            }
            __syncthreads();
        }
    }
#    pragma unroll
    for (int kb = 0; kb < KB; kb++)
        if (keybase + kb * 16 + r < S) {
#    pragma unroll
            for (int dc = 0; dc < 2; dc++)
                for (int e = 0; e < 4; e++)
                    out[((size_t)group * S + keybase + kb * 16 + r) * 128 + (wave * 2 + dc) * 16 + g + 4 * e] =
                        acc[kb][dc].x[e];
        }
#endif
}

// Same tiled BF16 dS x Q contraction as the ordered source kernel, with
// one disjoint FP32 result per key/query group.
template<typename Link = int>
static __global__ __launch_bounds__(256, 1) void idxb_ordered_sparse_dk(
    const uint64_t* packed, const bf16* ds, const int* inverse, const Link* next, const int* duplicates, float* partial,
    int Sq, int Sk, int topk, int query_chunk, const int* pad_flags, const int* route, const unsigned* bitmap) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    bool mixed_unique = false;
    if (route && !pad_flags[0]) {
        const int selection = *route;
        if (selection == kSparseRouteCompact || selection == kSparseRouteFull) return;
        mixed_unique = selection == (kSparseRouteCompact | kSparseRouteFull);
    }
    constexpr int key_tiles = 4, key_count = key_tiles * 16, pitch = 68;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const int r = lane % 16, g = lane / 16;
    const int key_base = blockIdx.x * key_count, batch = blockIdx.z;
#    if defined(__gfx938__)
    const int* has_upper_q = reinterpret_cast<const int*>(packed + size_t(gridDim.z) * Sq * 8 * 4 * 64);
#    endif
    const int first = batch * Sq + blockIdx.y * query_chunk;
    const int last  = min((batch + 1) * Sq, first + query_chunk);
    __shared__ int position[key_count];
    __shared__ hbf16 stage[key_count * pitch];
    DUFragment<accumulator, 16, 16, 16, float> acc[key_tiles][2];
#    pragma unroll
    for (int tile = 0; tile < key_tiles; ++tile)
        for (int d = 0; d < 2; ++d) du_fill_fragment(acc[tile][d], 0.f);
    // The mixed compact/full route still has one slot per valid key. Use its
    // call-local bitmap before touching the inverse rows or synchronizing.
    const int query_words = (Sq + 31) / 32;
    const auto* presence  = mixed_unique && bitmap ? bitmap + size_t(blockIdx.x) * query_words : nullptr;
    for (int next_row = first; next_row < last;) {
        int row = next_row++;
        if (presence) {
            const int word      = row / 32;
            const unsigned bits = presence[word] & (~0u << (row & 31));
            if (!bits) {
                next_row = (word + 1) * 32;
                continue;
            }
            row = word * 32 + __ffs(bits) - 1;
            if (row >= last) break;
            next_row = row + 1;
        }
#    if defined(__gfx938__)
        const bool compact = has_upper_q[row] == 0;
#    else
        constexpr bool compact = false;
#    endif
        int slot = 0;
        if (tid < key_count) {
            const int key = key_base + tid;
            slot          = key < Sk ? inverse[size_t(row) * Sk + key] : 0;
            position[tid] = slot;
        }
        if (!__syncthreads_or(slot != 0)) continue;
        const bool row_has_duplicates = __builtin_amdgcn_readfirstlane(duplicates[row]) != 0;
        do {
            const int head_words = compact ? 8 : 16;
            for (int i = tid; i < key_count * head_words; i += blockDim.x) {
                const int key  = compact ? i >> 3 : i >> 4;
                const int slot = position[key], head = (compact ? i & 7 : i & 15) * 4;
                const auto* src     = reinterpret_cast<const uint64_t*>(ds + size_t(row) * topk * 64 + head);
                const uint64_t bits = slot ? src[(slot - 1) * 16] : 0;
                *reinterpret_cast<uint64_t*>(stage + key * pitch + head) = bits;
            }
            __syncthreads();
            DUFragment<accumulator, 16, 16, 16, float> saved[key_tiles][2];
#    pragma unroll
            for (int tile = 0; tile < key_tiles; ++tile)
                for (int d = 0; d < 2; ++d) saved[tile][d] = acc[tile][d];
#    pragma unroll
            for (int h = 0; h < (compact ? 2 : 4); ++h) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a[key_tiles];
#    pragma unroll
                for (int tile = 0; tile < key_tiles; ++tile)
                    du_load_matrix_sync(a[tile], stage + tile * 16 * pitch + h * 16, pitch);
#    pragma unroll
                for (int d = 0; d < 2; ++d) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b;
                    *reinterpret_cast<uint64_t*>(b.x) =
                        packed[(((size_t(row) * 8 + wave * 2 + d) * 4 + h) * 64) + lane];
#    pragma unroll
                    for (int tile = 0; tile < key_tiles; ++tile) du_mma_sync(acc[tile][d], a[tile], b, acc[tile][d]);
                }
            }
            // A missing key must retain its accumulator even for nonfinite Q.
#    pragma unroll
            for (int tile = 0; tile < key_tiles; ++tile)
                if (!position[tile * 16 + r])
                    for (int d = 0; d < 2; ++d) acc[tile][d] = saved[tile][d];
            __syncthreads();
            if (!row_has_duplicates) break;
            if (tid < key_count) {
                if (slot) slot = next[size_t(row) * topk + slot - 1];
                position[tid] = slot;
            }
        } while (__syncthreads_or(slot != 0));
    }
#    pragma unroll
    for (int tile = 0; tile < key_tiles; ++tile) {
        const int key = key_base + tile * 16 + r;
        if (key >= Sk) continue;
        float* result = partial + ((size_t(blockIdx.y) * gridDim.z + batch) * Sk + key) * 128;
#    pragma unroll
        for (int d = 0; d < 2; ++d)
            for (int e = 0; e < 4; ++e) result[(wave * 2 + d) * 16 + g + 4 * e] = acc[tile][d].x[e];
    }
#endif
}

// Large dk outputs should not be converted by one last CTA.
template<bool SWIZZLED = false>
__global__ static void indexer_dk_cast_kernel(const float* src, bf16* dst, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v        = idxb_cast_load<SWIZZLED>((const float4*)src, i);
        const uint64_t packed = (uint64_t)float_to_bf16(v.x) | ((uint64_t)float_to_bf16(v.y) << 16) |
                                ((uint64_t)float_to_bf16(v.z) << 32) | ((uint64_t)float_to_bf16(v.w) << 48);
        ((uint64_t*)dst)[i] = packed;
    }
}

// Adapted from fused_dsa/hip_dsa/kernels/indexer_bwd.hip.

// Included after common sparse backward device helpers.
template<typename GradScale, int LIVE = 64>
static __global__ __launch_bounds__(128, 1) void indexer_bwd_sparse_padded_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ k, float* __restrict__ target,
    const float* __restrict__ predict, const int* __restrict__ idxs, bf16* __restrict__ dq, bf16* __restrict__ dw,
    float* __restrict__ dk_float, bf16* __restrict__ dk, int* done_count, int B, int Sq, int Sk, int Hq, int topk,
    float sm_scale, float loss_coeff, GradScale grad_loss, bool topk_indices_global,
    const int* padding_flags = nullptr) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int D = 128, KLD = 136, ND = 8;
    const int row = blockIdx.x, b = row / Sq, lane = threadIdx.x & 63, warp = threadIdx.x >> 6;
    const int r = lane & 15, g = lane >> 4;
    if (padding_flags) {
        const bool safe = padding_flags[0] == 0 && padding_flags[row + 1] == 0;
        if ((LIVE == 32) != safe) return;
    }
    extern __shared__ char raw[];
    hbf16* klds        = (hbf16*)raw;
    float* red         = (float*)(klds + 16 * KLD);
    hbf16* mask        = (hbf16*)(red + 128);
    const int* indices = idxs + (size_t)row * topk;
    float* signal      = target + (size_t)row * topk;
    const float* prob  = predict + (size_t)row * topk;
    int last           = 0;
    for (int i = threadIdx.x; i < topk; i += 128) {
        int ix = indices[i];
        if (ix >= 0 && ix < Sk) last = max(last, i + 1);
    }
#    pragma unroll
    for (int off = 32; off; off >>= 1) last = max(last, __shfl_xor(last, off));
    if (lane == 0) red[warp] = (float)last;
    __syncthreads();
    const int chunks = ((int)fmaxf(red[0], red[1]) + 15) / 16;
    // Reproduce the original SM90-compatible128-thread ascending reduction.
    const float c = loss_coeff / (float)(B * Sq) * idxb_grad_scale(grad_loss), eps = expf(-100.f);
    float sum = 0.f;
    for (int pos = threadIdx.x; pos < topk; pos += 128) {
        const float t = ftrain::dsa::idxb_clamp_min(signal[pos], eps), p = prob[pos];
        sum += -t * (p >= eps ? 1.f : 0.f) * c;
    }
    // Every wave has consumed red[0:2] before this storage is reused.
    __syncthreads();
    red[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
#    pragma unroll
        for (int i = 0; i < 128; i++) total += red[i];
        red[0] = total;
    }
    __syncthreads();
    const float total = red[0];
    float scores[16];
#    pragma unroll
    for (int j = 0; j < 16; j++) {
        const int pos = threadIdx.x + j * 128;
        if (pos < topk) {
            const float t = ftrain::dsa::idxb_clamp_min(signal[pos], eps), p = prob[pos];
            scores[j] = -t * (p >= eps ? 1.f : 0.f) * c - p * total;
        }
    }
    __syncthreads();
#    pragma unroll
    for (int j = 0; j < 16; j++)
        if (threadIdx.x + j * 128 < topk) signal[threadIdx.x + j * 128] = scores[j];
    __syncthreads();
    uint64_t qa[LIVE / 32][ND];
    float wh[LIVE / 32];
#    pragma unroll
    for (int hs = 0; hs < LIVE / 32; hs++) {
        const int h = hs * 32 + warp * 16 + r;
        wh[hs]      = bf16_to_float(w[(size_t)row * 64 + h]);
#    pragma unroll
        for (int dc = 0; dc < ND; dc++)
            qa[hs][dc] = *(const uint64_t*)(q + ((size_t)row * 64 + h) * D + dc * 16 + g * 4);
    }
    uint32_t qdk[4][LIVE / 16][2];
#    pragma unroll
    for (int dl = 0; dl < 4; dl++) {
        const int dc = warp + dl * 2;
#    pragma unroll
        for (int hc = 0; hc < LIVE / 16; hc++) {
            const int h    = hc * 16 + g * 4;
            const bf16* qp = q + ((size_t)row * 64 + h) * D + dc * 16 + r;
#    pragma unroll
            for (int e = 0; e < 2; e++) {
                uint32_t v = (uint32_t)qp[(2 * e) * D] | ((uint32_t)qp[(2 * e + 1) * D] << 16);
                asm volatile("" : "+v"(v));
                qdk[dl][hc][e] = v;
            }
        }
    }
    DUFragment<accumulator, 16, 16, 16, float> dqacc[LIVE / 32][ND];
    float dwacc[LIVE / 32][4];
#    pragma unroll
    for (int hs = 0; hs < LIVE / 32; hs++) {
#    pragma unroll
        for (int dc = 0; dc < ND; dc++) du_fill_fragment(dqacc[hs][dc], 0.f);
#    pragma unroll
        for (int j = 0; j < 4; j++) dwacc[hs][j] = 0.f;
    }
    auto prefetch = [&](int shared_idx, uint4* regs) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const int u = threadIdx.x + j * 128, ix = __shfl(shared_idx, warp * 4 + g + j * 8, 64);
            regs[j] = (ix >= 0 && ix < Sk)
                          ? *(const uint4*)(k + ((size_t)(topk_indices_global ? 0 : b) * Sk + ix) * D + (u % 16) * 8)
                          : make_uint4(0, 0, 0, 0);
        }
    };
    auto commit = [&](const uint4* regs) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const int u                                     = threadIdx.x + j * 128;
            *(uint4*)(klds + (u / 16) * KLD + (u % 16) * 8) = regs[j];
        }
    };
    int current_idx = indices[r], future_idx = 16 + r < topk ? indices[16 + r] : -1;
    float carried_score = signal[r];
    uint4 initial[2];
    prefetch(current_idx, initial);
    commit(initial);
    __syncthreads();
    for (int chunk = 0; chunk < chunks; chunk++) {
        const int next_idx = future_idx, pos = (chunk + 2) * 16 + r;
        const int after_idx = pos < topk ? indices[pos] : -1;
        uint4 next_k[2];
        if (chunk + 1 < chunks) prefetch(next_idx, next_k);
        const float score      = carried_score;
        const float next_score = (chunk + 1) * 16 + r < topk ? signal[(chunk + 1) * 16 + r] : 0.f;
        uint16_t grad[LIVE / 32][4];
#    pragma unroll
        for (int hs = 0; hs < LIVE / 32; hs++) {
            DUFragment<accumulator, 16, 16, 16, float> dot;
            du_fill_fragment(dot, 0.f);
#    pragma unroll
            for (int dc = 0; dc < ND; dc++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> kb;
                *(uint64_t*)a.x = qa[hs][dc];
                du_load_matrix_sync(kb, klds + dc * 16, KLD);
                du_mma_sync(dot, a, kb, dot);
            }
            hbf16* mt = mask + (hs * 2 + warp) * 320;
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                const int col  = g + 4 * j;
                const float ds = __shfl(score, col, 64), v = dot.x[j] * sm_scale;
                hbf16 rounded     = idxb_rne(v > 0.f ? ds * wh[hs] : 0.f);
                grad[hs][j]       = *(uint16_t*)&rounded;
                mt[col * 20 + r]  = rounded;
                dwacc[hs][j]     += ds * (v > 0.f ? v : 0.f);
            }
        }
        __syncthreads();
        DUFragment<accumulator, 16, 16, 16, float> dkacc[4];
#    pragma unroll
        for (int dl = 0; dl < 4; dl++) du_fill_fragment(dkacc[dl], 0.f);
#    pragma unroll
        for (int hc = 0; hc < LIVE / 16; hc++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
            *(uint64_t*)a.x = *(const uint64_t*)(mask + hc * 320 + r * 20 + g * 4);
#    pragma unroll
            for (int dl = 0; dl < 4; dl++) {
                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb;
                ((uint32_t*)qb.x)[0] = qdk[dl][hc][0];
                ((uint32_t*)qb.x)[1] = qdk[dl][hc][1];
                du_mma_sync(dkacc[dl], a, qb, dkacc[dl]);
            }
        }
        idxb_floatx4 av[4];
#    pragma unroll
        for (int dl = 0; dl < 4; dl++)
            av[dl] = {sm_scale * dkacc[dl].x[0],
                      sm_scale * dkacc[dl].x[1],
                      sm_scale * dkacc[dl].x[2],
                      sm_scale * dkacc[dl].x[3]};
        uint64_t address =
            (uint64_t)dk_float + (((uint64_t)b * Sk + (uint32_t)current_idx) * D + warp * 16 + 4 * g) * sizeof(float);
        const uint64_t live = __ballot(current_idx >= 0 && current_idx < Sk);
#    if defined(__gfx92a__)
        if ((live >> (threadIdx.x & 63)) & 1u) {
            auto* dst = reinterpret_cast<float*>(address);
#        pragma unroll
            for (int fragment = 0; fragment < 4; ++fragment) {
                idxb_atomic_add4_scalar(dst + fragment * 32, av[fragment]);
            }
        }
#    else
        uint64_t saved;
        asm volatile("s_and_saveexec_b64 %[saved], %[live]\n\t"
               "global_atomic_add_f32_x4 %[v0], %[addr], %[v0], off glc\n\t"
               "global_atomic_add_f32_x4 %[v1], %[addr], %[v1], off offset:128 glc\n\t"
               "global_atomic_add_f32_x4 %[v2], %[addr], %[v2], off offset:256 glc\n\t"
               "global_atomic_add_f32_x4 %[v3], %[addr], %[v3], off offset:384 glc\n\t"
               "s_mov_b64 exec, %[saved]"
      :[v0] "+v"(av[0]),[v1] "+v"(av[1]),[v2] "+v"(av[2]),[v3] "+v"(av[3]),[addr] "+v"(address),[saved] "=&s"(saved)
      :[live] "s"(live):"exec","memory");
#    endif
#    pragma unroll
        for (int hs = 0; hs < LIVE / 32; hs++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq;
            unsigned a  = unsigned(grad[hs][0]) | (unsigned(grad[hs][1]) << 16),
                     b  = unsigned(grad[hs][2]) | (unsigned(grad[hs][3]) << 16);
            unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
            unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
            unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
            unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
            if (g & 2)
                lo = other;
            else
                hi = other;
            ((unsigned*)adq.x)[0] = lo;
            ((unsigned*)adq.x)[1] = hi;
            typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
            for (int zb = 0; zb < 4; zb += 2) {
                mat4 packed[2];
#    pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int z         = zb + j;
                    const unsigned addr = (unsigned)(size_t)(klds + z * 32 + (lane / 4) * KLD + (lane % 4) * 8);
                    asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed[j]) : "v"(addr) : "memory");
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int z = zb + j;
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                    ((uint32_t*)b0.x)[0] = packed[j][0];
                    ((uint32_t*)b0.x)[1] = packed[j][1];
                    ((uint32_t*)b1.x)[0] = packed[j][2];
                    ((uint32_t*)b1.x)[1] = packed[j][3];
                    du_mma_sync(dqacc[hs][2 * z], adq, b0, dqacc[hs][2 * z]);
                    du_mma_sync(dqacc[hs][2 * z + 1], adq, b1, dqacc[hs][2 * z + 1]);
                }
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(av[0]), "+v"(av[1]), "+v"(av[2]), "+v"(av[3])::"memory");
        __syncthreads();
        if (chunk + 1 < chunks) commit(next_k);
        __syncthreads();
        current_idx   = next_idx;
        future_idx    = after_idx;
        carried_score = next_score;
    }
#    pragma unroll
    for (int hs = 0; hs < LIVE / 32; hs++) {
        const int h = hs * 32 + warp * 16 + r;
        bf16* dest  = dq + ((size_t)row * 64 + h) * D;
#    pragma unroll
        for (int dc = 0; dc < ND; dc += 2) {
            uint32_t v[4], x[4], y[4];
#    pragma unroll
            for (int z = 0; z < 4; z++)
                v[z] = hip_dsa_numeric::bf16_pair(sm_scale * dqacc[hs][dc].x[z], sm_scale * dqacc[hs][dc + 1].x[z]);
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                uint32_t peer = __shfl_xor(v[z ^ 1], 16);
                x[z]          = ((g ^ z) & 1) ? peer : v[z];
            }
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                uint32_t peer = __shfl_xor(x[z ^ 2], 32);
                y[z]          = ((g ^ z) & 2) ? peer : x[z];
            }
            *(uint4*)(dest + (dc / 2) * 32 + g * 8) = make_uint4(y[0], y[1], y[2], y[3]);
        }
        float v  = (dwacc[hs][0] + dwacc[hs][1] + dwacc[hs][2] + dwacc[hs][3]);
        v       += __shfl_xor(v, 16);
        v       += __shfl_xor(v, 32);
        if (g == 0) dw[(size_t)row * 64 + h] = float_to_bf16(v);
    }
    if constexpr (LIVE == 32) {
        const bf16 z = float_to_bf16(sm_scale * 0.f);
        for (int u = threadIdx.x; u < 32 * 128; u += 128) dq[(size_t)row * 64 * 128 + 32 * 128 + u] = z;
        if (threadIdx.x < 32) dw[(size_t)row * 64 + 32 + threadIdx.x] = float_to_bf16(0.f);
    }
    if (done_count == nullptr) return;
    __threadfence();
    __syncthreads();
    __shared__ int last_block;
    if (threadIdx.x == 0) last_block = atomicAdd(done_count, 1) == gridDim.x - 1;
    __syncthreads();
    if (last_block) {
        const size_t n4 = (size_t)B * Sk * D / 4;
        for (size_t i = threadIdx.x; i < n4; i += 128) {
            const float4 v     = idxb_cast_load<true>((const float4*)dk_float, i);
            ((uint64_t*)dk)[i] = (uint64_t)float_to_bf16(v.x) | ((uint64_t)float_to_bf16(v.y) << 16) |
                                 ((uint64_t)float_to_bf16(v.z) << 32) | ((uint64_t)float_to_bf16(v.w) << 48);
        }
    }
#endif
}

template<typename GradScale, int LIVE = 64>
static __global__ __launch_bounds__(128, 1) void indexer_bwd_sparse_buffer_padded_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ k, float* __restrict__ target,
    const float* __restrict__ predict, const int* __restrict__ idxs, bf16* __restrict__ dq, bf16* __restrict__ dw,
    float* __restrict__ dk_float, bf16* __restrict__ dk, int* done_count, int B, int Sq, int Sk, int Hq, int topk,
    float sm_scale, float loss_coeff, GradScale grad_loss, bool topk_indices_global,
    const int* padding_flags = nullptr) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int D = 128, KLD = 136, ND = 8;
    const int row = blockIdx.x, b = row / Sq, lane = threadIdx.x & 63, warp = threadIdx.x >> 6;
    const int r = lane & 15, g = lane >> 4;
    if (padding_flags) {
        const bool safe = padding_flags[0] == 0 && padding_flags[row + 1] == 0;
        if ((LIVE == 32) != safe) return;
    }
    // Host chooses this entry only when the complete buffer fits signed32 byte offsets.
    using BufferDesc             = int __attribute__((ext_vector_type(4)));
    const uint64_t base          = (uint64_t)dk_float;
    const unsigned bytes         = (unsigned)((size_t)B * Sk * D * sizeof(float));
    const BufferDesc dk_resource = {(int)base, (int)((base >> 32) | 0x40000000u), (int)bytes, 0x00020000};
    extern __shared__ char raw[];
    hbf16* klds        = (hbf16*)raw;
    float* red         = (float*)(klds + 16 * KLD);
    hbf16* mask        = (hbf16*)(red + 128);
    const int* indices = idxs + (size_t)row * topk;
    float* signal      = target + (size_t)row * topk;
    const float* prob  = predict + (size_t)row * topk;
    int last           = 0;
    for (int i = threadIdx.x; i < topk; i += 128) {
        int ix = indices[i];
        if (ix >= 0 && ix < Sk) last = max(last, i + 1);
    }
#    pragma unroll
    for (int off = 32; off; off >>= 1) last = max(last, __shfl_xor(last, off));
    if (lane == 0) red[warp] = (float)last;
    __syncthreads();
    const int chunks = ((int)fmaxf(red[0], red[1]) + 15) / 16;
    // Reproduce the original SM90-compatible128-thread ascending reduction.
    const float c = loss_coeff / (float)(B * Sq) * idxb_grad_scale(grad_loss), eps = expf(-100.f);
    float sum = 0.f;
    for (int pos = threadIdx.x; pos < topk; pos += 128) {
        const float t = ftrain::dsa::idxb_clamp_min(signal[pos], eps), p = prob[pos];
        sum += -t * (p >= eps ? 1.f : 0.f) * c;
    }
    // Every wave has consumed red[0:2] before this storage is reused.
    __syncthreads();
    red[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
#    pragma unroll
        for (int i = 0; i < 128; i++) total += red[i];
        red[0] = total;
    }
    __syncthreads();
    const float total = red[0];
    float scores[16];
#    pragma unroll
    for (int j = 0; j < 16; j++) {
        const int pos = threadIdx.x + j * 128;
        if (pos < topk) {
            const float t = ftrain::dsa::idxb_clamp_min(signal[pos], eps), p = prob[pos];
            scores[j] = -t * (p >= eps ? 1.f : 0.f) * c - p * total;
        }
    }
    __syncthreads();
#    pragma unroll
    for (int j = 0; j < 16; j++)
        if (threadIdx.x + j * 128 < topk) signal[threadIdx.x + j * 128] = scores[j];
    __syncthreads();
    uint64_t qa[LIVE / 32][ND];
    float wh[LIVE / 32];
#    pragma unroll
    for (int hs = 0; hs < LIVE / 32; hs++) {
        const int h = hs * 32 + warp * 16 + r;
        wh[hs]      = bf16_to_float(w[(size_t)row * 64 + h]);
#    pragma unroll
        for (int dc = 0; dc < ND; dc++)
            qa[hs][dc] = *(const uint64_t*)(q + ((size_t)row * 64 + h) * D + dc * 16 + g * 4);
    }
    uint32_t qdk[4][LIVE / 16][2];
#    pragma unroll
    for (int dl = 0; dl < 4; dl++) {
        const int dc = warp + dl * 2;
#    pragma unroll
        for (int hc = 0; hc < LIVE / 16; hc++) {
            const int h    = hc * 16 + g * 4;
            const bf16* qp = q + ((size_t)row * 64 + h) * D + dc * 16 + r;
#    pragma unroll
            for (int e = 0; e < 2; e++) {
                uint32_t v = (uint32_t)qp[(2 * e) * D] | ((uint32_t)qp[(2 * e + 1) * D] << 16);
                asm volatile("" : "+v"(v));
                qdk[dl][hc][e] = v;
            }
        }
    }
    DUFragment<accumulator, 16, 16, 16, float> dqacc[LIVE / 32][ND];
    float dwacc[LIVE / 32][4];
#    pragma unroll
    for (int hs = 0; hs < LIVE / 32; hs++) {
#    pragma unroll
        for (int dc = 0; dc < ND; dc++) du_fill_fragment(dqacc[hs][dc], 0.f);
#    pragma unroll
        for (int j = 0; j < 4; j++) dwacc[hs][j] = 0.f;
    }
    auto prefetch = [&](int shared_idx, uint4* regs) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const int u = threadIdx.x + j * 128, ix = __shfl(shared_idx, warp * 4 + g + j * 8, 64);
            regs[j] = (ix >= 0 && ix < Sk)
                          ? *(const uint4*)(k + ((size_t)(topk_indices_global ? 0 : b) * Sk + ix) * D + (u % 16) * 8)
                          : make_uint4(0, 0, 0, 0);
        }
    };
    auto commit = [&](const uint4* regs) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const int u                                     = threadIdx.x + j * 128;
            *(uint4*)(klds + (u / 16) * KLD + (u % 16) * 8) = regs[j];
        }
    };
    int current_idx = indices[r], future_idx = 16 + r < topk ? indices[16 + r] : -1;
    float carried_score = signal[r];
    uint4 initial[2];
    prefetch(current_idx, initial);
    commit(initial);
    __syncthreads();
    for (int chunk = 0; chunk < chunks; chunk++) {
        const int next_idx = future_idx, pos = (chunk + 2) * 16 + r;
        const int after_idx = pos < topk ? indices[pos] : -1;
        uint4 next_k[2];
        if (chunk + 1 < chunks) prefetch(next_idx, next_k);
        const float score      = carried_score;
        const float next_score = (chunk + 1) * 16 + r < topk ? signal[(chunk + 1) * 16 + r] : 0.f;
        uint16_t grad[LIVE / 32][4];
#    pragma unroll
        for (int hs = 0; hs < LIVE / 32; hs++) {
            DUFragment<accumulator, 16, 16, 16, float> dot;
            du_fill_fragment(dot, 0.f);
#    pragma unroll
            for (int dc = 0; dc < ND; dc++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> kb;
                *(uint64_t*)a.x = qa[hs][dc];
                du_load_matrix_sync(kb, klds + dc * 16, KLD);
                du_mma_sync(dot, a, kb, dot);
            }
            hbf16* mt = mask + (hs * 2 + warp) * 320;
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                const int col  = g + 4 * j;
                const float ds = __shfl(score, col, 64), v = dot.x[j] * sm_scale;
                hbf16 rounded     = idxb_rne(v > 0.f ? ds * wh[hs] : 0.f);
                grad[hs][j]       = *(uint16_t*)&rounded;
                mt[col * 20 + r]  = rounded;
                dwacc[hs][j]     += ds * (v > 0.f ? v : 0.f);
            }
        }
        __syncthreads();
        DUFragment<accumulator, 16, 16, 16, float> dkacc[4];
#    pragma unroll
        for (int dl = 0; dl < 4; dl++) du_fill_fragment(dkacc[dl], 0.f);
#    pragma unroll
        for (int hc = 0; hc < LIVE / 16; hc++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
            *(uint64_t*)a.x = *(const uint64_t*)(mask + hc * 320 + r * 20 + g * 4);
#    pragma unroll
            for (int dl = 0; dl < 4; dl++) {
                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb;
                ((uint32_t*)qb.x)[0] = qdk[dl][hc][0];
                ((uint32_t*)qb.x)[1] = qdk[dl][hc][1];
                du_mma_sync(dkacc[dl], a, qb, dkacc[dl]);
            }
        }
        idxb_floatx4 av[4];
#    pragma unroll
        for (int dl = 0; dl < 4; dl++)
            av[dl] = {sm_scale * dkacc[dl].x[0],
                      sm_scale * dkacc[dl].x[1],
                      sm_scale * dkacc[dl].x[2],
                      sm_scale * dkacc[dl].x[3]};
        if (current_idx >= 0 && current_idx < Sk) {
            const unsigned offset =
                (unsigned)((((uint64_t)b * Sk + (uint32_t)current_idx) * D + warp * 16 + 4 * g) * sizeof(float));
#    if defined(__gfx92a__)
            auto* dst = dk_float + offset / sizeof(float);
#        pragma unroll
            for (int fragment = 0; fragment < 4; ++fragment) {
                idxb_atomic_add4_scalar(dst + fragment * 32, av[fragment]);
            }
#    else
            // MR88 exact signature; MR70 requires unused result / GLC=0 here.
            (void)__builtin_amdgcn_buffer_atomic_fadd_v4f32(av[0], dk_resource, 0, (int)offset, false);
            (void)__builtin_amdgcn_buffer_atomic_fadd_v4f32(av[1], dk_resource, 0, (int)(offset + 128), false);
            (void)__builtin_amdgcn_buffer_atomic_fadd_v4f32(av[2], dk_resource, 0, (int)(offset + 256), false);
            (void)__builtin_amdgcn_buffer_atomic_fadd_v4f32(av[3], dk_resource, 0, (int)(offset + 384), false);
#    endif
        }
#    pragma unroll
        for (int hs = 0; hs < LIVE / 32; hs++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq;
            unsigned a  = unsigned(grad[hs][0]) | (unsigned(grad[hs][1]) << 16),
                     b  = unsigned(grad[hs][2]) | (unsigned(grad[hs][3]) << 16);
            unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
            unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
            unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
            unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
            if (g & 2)
                lo = other;
            else
                hi = other;
            ((unsigned*)adq.x)[0] = lo;
            ((unsigned*)adq.x)[1] = hi;
            typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
            for (int zb = 0; zb < 4; zb += 2) {
                mat4 packed[2];
#    pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int z         = zb + j;
                    const unsigned addr = (unsigned)(size_t)(klds + z * 32 + (lane / 4) * KLD + (lane % 4) * 8);
                    asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed[j]) : "v"(addr) : "memory");
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int z = zb + j;
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                    ((uint32_t*)b0.x)[0] = packed[j][0];
                    ((uint32_t*)b0.x)[1] = packed[j][1];
                    ((uint32_t*)b1.x)[0] = packed[j][2];
                    ((uint32_t*)b1.x)[1] = packed[j][3];
                    du_mma_sync(dqacc[hs][2 * z], adq, b0, dqacc[hs][2 * z]);
                    du_mma_sync(dqacc[hs][2 * z + 1], adq, b1, dqacc[hs][2 * z + 1]);
                }
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (chunk + 1 < chunks) commit(next_k);
        __syncthreads();
        current_idx   = next_idx;
        future_idx    = after_idx;
        carried_score = next_score;
    }
#    pragma unroll
    for (int hs = 0; hs < LIVE / 32; hs++) {
        const int h = hs * 32 + warp * 16 + r;
        bf16* dest  = dq + ((size_t)row * 64 + h) * D;
#    pragma unroll
        for (int dc = 0; dc < ND; dc += 2) {
            uint32_t v[4], x[4], y[4];
#    pragma unroll
            for (int z = 0; z < 4; z++)
                v[z] = hip_dsa_numeric::bf16_pair(sm_scale * dqacc[hs][dc].x[z], sm_scale * dqacc[hs][dc + 1].x[z]);
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                uint32_t peer = __shfl_xor(v[z ^ 1], 16);
                x[z]          = ((g ^ z) & 1) ? peer : v[z];
            }
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                uint32_t peer = __shfl_xor(x[z ^ 2], 32);
                y[z]          = ((g ^ z) & 2) ? peer : x[z];
            }
            *(uint4*)(dest + (dc / 2) * 32 + g * 8) = make_uint4(y[0], y[1], y[2], y[3]);
        }
        float v  = (dwacc[hs][0] + dwacc[hs][1] + dwacc[hs][2] + dwacc[hs][3]);
        v       += __shfl_xor(v, 16);
        v       += __shfl_xor(v, 32);
        if (g == 0) dw[(size_t)row * 64 + h] = float_to_bf16(v);
    }
    if constexpr (LIVE == 32) {
        const bf16 z = float_to_bf16(sm_scale * 0.f);
        for (int u = threadIdx.x; u < 32 * 128; u += 128) dq[(size_t)row * 64 * 128 + 32 * 128 + u] = z;
        if (threadIdx.x < 32) dw[(size_t)row * 64 + 32 + threadIdx.x] = float_to_bf16(0.f);
    }
    if (done_count == nullptr) return;
    __threadfence();
    __syncthreads();
    // The last CTA may reuse the retired score reduction arena.
    int& last_block = *reinterpret_cast<int*>(red);
    if (threadIdx.x == 0) last_block = atomicAdd(done_count, 1) == gridDim.x - 1;
    __syncthreads();
    if (last_block) {
        const size_t n4 = (size_t)B * Sk * D / 4;
        for (size_t i = threadIdx.x; i < n4; i += 128) {
            const float4 v     = idxb_cast_load<true>((const float4*)dk_float, i);
            ((uint64_t*)dk)[i] = (uint64_t)float_to_bf16(v.x) | ((uint64_t)float_to_bf16(v.y) << 16) |
                                 ((uint64_t)float_to_bf16(v.z) << 32) | ((uint64_t)float_to_bf16(v.w) << 48);
        }
    }
#endif
}

static __global__ void classify_sparse_pad(const bf16* q, const bf16* w, const bf16* k, const float* target,
                                           const float* prob, int* flags, int rows, int Sk, int B, int topk,
                                           float scale, float coeff) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    int row            = blockIdx.x;
    bool bad           = !isfinite(scale) || !isfinite(coeff) || fabsf(coeff) > 1.f;
    const uint64_t* qp = (const uint64_t*)(q + ((size_t)row * 64 + 32) * 128);
    for (int i = threadIdx.x; i < 32 * 128 / 4; i += 256) bad |= (qp[i] & 0x7fff7fff7fff7fffULL) != 0;
    if (threadIdx.x < 32) bad |= (w[(size_t)row * 64 + 32 + threadIdx.x] & 0x7fffu) != 0;
    for (int i = threadIdx.x; i < topk; i += 256) {
        float t = target[(size_t)row * topk + i], v = prob[(size_t)row * topk + i];
        bad |= !isfinite(t) || !isfinite(v) || fabsf(t) > 1000.f || fabsf(v) > 1000.f;
    }
    __shared__ int any[4];
    int wb = __ballot(bad) != 0;
    if ((threadIdx.x & 63) == 0) any[threadIdx.x >> 6] = wb;
    __syncthreads();
    if (threadIdx.x == 0) flags[row + 1] = any[0] | any[1] | any[2] | any[3];
    bool badk = false;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < (size_t)B * Sk * 128; i += (size_t)gridDim.x * 256)
        badk |= (k[i] & 0x7f80u) == 0x7f80u;
    if (__ballot(badk) != 0 && (threadIdx.x & 63) == 0) atomicOr(flags, 1);
#endif
}
template<typename GradScale>
static __global__ void classify_sparse_pad_device_scale(const bf16* q, const bf16* w, const bf16* k,
                                                        const float* target, const float* prob, int* flags, int rows,
                                                        int Sk, int B, int topk, float scale, float loss_coeff,
                                                        GradScale grad_loss, int* route = nullptr) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    int row            = blockIdx.x;
    const float coeff  = loss_coeff / (float)rows * idxb_grad_scale(grad_loss);
    bool bad           = !isfinite(scale) || !isfinite(coeff) || fabsf(coeff) > 1.f;
    const uint64_t* qp = (const uint64_t*)(q + ((size_t)row * 64 + 32) * 128);
    for (int i = threadIdx.x; i < 32 * 128 / 4; i += 256) bad |= (qp[i] & 0x7fff7fff7fff7fffULL) != 0;
    if (threadIdx.x < 32) bad |= (w[(size_t)row * 64 + 32 + threadIdx.x] & 0x7fffu) != 0;
    // Any failed Q/W/coefficient condition already selects the full path.
    // Keep the complete K check below for all rows, including rejected rows.
    __shared__ int q_bad_waves[4];
    const int q_bad = __ballot(bad) != 0;
    if ((threadIdx.x & 63) == 0) q_bad_waves[threadIdx.x >> 6] = q_bad;
    __syncthreads();
    const bool reject = q_bad_waves[0] | q_bad_waves[1] | q_bad_waves[2] | q_bad_waves[3];
    if (!reject) {
        for (int i = threadIdx.x; i < topk; i += 256) {
            float t = target[(size_t)row * topk + i], v = prob[(size_t)row * topk + i];
            bad |= !isfinite(t) || !isfinite(v) || fabsf(t) > 1000.f || fabsf(v) > 1000.f;
        }
    }
    __shared__ int any[4];
    int wb = __ballot(bad) != 0;
    if ((threadIdx.x & 63) == 0) any[threadIdx.x >> 6] = wb;
    __syncthreads();
    if (threadIdx.x == 0) flags[row + 1] = any[0] | any[1] | any[2] | any[3];
    if (route) {
        const uint64_t* lower = reinterpret_cast<const uint64_t*>(q + size_t(row) * 64 * 128);
        bool nonfinite        = false;
        for (int i = threadIdx.x; i < 64 * 128 / 4; i += 256) {
            const uint64_t bits  = (lower[i] & 0x7f807f807f807f80ULL) ^ 0x7f807f807f807f80ULL;
            nonfinite           |= ((bits - 0x0001000100010001ULL) & ~bits & 0x8000800080008000ULL) != 0;
        }
        if (__ballot(nonfinite) && (threadIdx.x & 63) == 0) atomicOr(route, kSparseRouteRejected);
    }
    bool badk = false;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < (size_t)B * Sk * 128; i += (size_t)gridDim.x * 256)
        badk |= (k[i] & 0x7f80u) == 0x7f80u;
    if (__ballot(badk) != 0 && (threadIdx.x & 63) == 0) atomicOr(flags, 1);
#endif
}

// This fixed geometry classifies one query per CTA. Inspect the upper
// heads for zero padding and all heads for nonfinite data in one pass.
template<typename GradScale>
static __global__ __launch_bounds__(256) void classify_sparse_csa2_packets(const bf16* q, const bf16* w, const bf16* k,
                                                                           const float* target, const float* prob,
                                                                           int* flags, float scale, float loss_coeff,
                                                                           GradScale grad_loss, int* route) {
#if __clang_major__ >= 22 && (defined(__gfx936__) || defined(__gfx938__))
    constexpr int rows = 4096, keys = 2048, width = 512, heads = 64, dim = 128;
    constexpr int threads = 256, packets_per_half = 32 * dim / 8;
    const int row = blockIdx.x, tid = threadIdx.x;
    const auto* q_packets = reinterpret_cast<const uint4*>(q + size_t(row) * heads * dim);

    auto has_nonfinite = [](uint32_t v) {
        const uint32_t exp_difference = (v & 0x7f807f80u) ^ 0x7f807f80u;
        return ((exp_difference - 0x00010001u) & ~exp_difference & 0x80008000u) != 0;
    };
    auto packet_has_nonfinite = [&](uint4 v) {
        return has_nonfinite(v.x) | has_nonfinite(v.y) | has_nonfinite(v.z) | has_nonfinite(v.w);
    };
    bool nonfinite_q    = false;
    unsigned upper_bits = 0;
#    pragma unroll
    for (int offset = 0; offset < packets_per_half; offset += threads) {
        const uint4 lower  = q_packets[offset + tid];
        const uint4 upper  = q_packets[packets_per_half + offset + tid];
        upper_bits        |= upper.x | upper.y | upper.z | upper.w;
        nonfinite_q       |= packet_has_nonfinite(lower) | packet_has_nonfinite(upper);
    }

    const float coeff = loss_coeff / float(rows) * idxb_grad_scale(grad_loss);
    bool bad          = !isfinite(scale) || !isfinite(coeff) || fabsf(coeff) > 1.f || (upper_bits & 0x7fff7fffu) != 0;
    if (tid < 32) bad |= (w[size_t(row) * heads + 32 + tid] & 0x7fffu) != 0;

    __shared__ int wave_flags[4];
    const int q_result = (__ballot(bad) != 0) | ((__ballot(nonfinite_q) != 0) << 1);
    if ((tid & 63) == 0) wave_flags[tid >> 6] = q_result;
    __syncthreads();
    const int q_mask = wave_flags[0] | wave_flags[1] | wave_flags[2] | wave_flags[3];
    if (q_mask & 1) {
        if (tid == 0) flags[row + 1] = 1;
    } else {
#    pragma unroll
        for (int slot = tid; slot < width; slot += threads) {
            const float t  = target[size_t(row) * width + slot];
            const float v  = prob[size_t(row) * width + slot];
            bad           |= !isfinite(t) || !isfinite(v) || fabsf(t) > 1000.f || fabsf(v) > 1000.f;
        }
        // Reuse a separate LDS array so all readers of wave_flags remain live.
        __shared__ int score_flags[4];
        const int reject = __ballot(bad) != 0;
        if ((tid & 63) == 0) score_flags[tid >> 6] = reject;
        __syncthreads();
        if (tid == 0) flags[row + 1] = score_flags[0] | score_flags[1] | score_flags[2] | score_flags[3];
    }
    if (tid == 0 && (q_mask & 2)) atomicOr(route, kSparseRouteRejected);

    constexpr int k_packets = keys * dim / 8;
    if (row < k_packets / threads) {
        const uint4 key = reinterpret_cast<const uint4*>(k)[row * threads + tid];
        if (__ballot(packet_has_nonfinite(key)) != 0 && (tid & 63) == 0) atomicOr(flags, 1);
    }
#endif
}

// File-local launch check: observe each stage before a later HIP call can clear its error.
#define INDEXER_BWD_SPARSE_CHECKED_LAUNCH(kernel, ...)                   \
    do {                                                                 \
        hipLaunchKernelGGL(kernel, __VA_ARGS__);                         \
        const hipError_t launch_status = hipGetLastError();              \
        if (launch_status != hipSuccess) {                               \
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,                   \
                         "bf16_indexer_bwd_sparse %s launch failed: %s", \
                         #kernel,                                        \
                         hipGetErrorString(launch_status));              \
        }                                                                \
    } while (0)

// Stable radix sort of (key, original slot) keeps each key's slots in
// ascending query order, including repeated positions and padding.
__global__ void idxb_csr_entries(const int* indices, unsigned* keys, unsigned* slots, int count, int S) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(count); i += gridDim.x * blockDim.x) {
        const int key = indices[i];
        keys[i]       = unsigned(key) < unsigned(S) ? key : S;
        slots[i]      = i;
    }
}

__device__ __forceinline__ int idxb_csr_lower_bound(const unsigned* sorted, int begin, int end, unsigned target) {
    while (begin < end) {
        const int mid = begin + (end - begin) / 2;
        if (sorted[mid] < target)
            begin = mid + 1;
        else
            end = mid;
    }
    return begin;
}

__global__ void idxb_csr_offsets(const unsigned* keys, unsigned* offsets, int count, int S) {
    const int key = blockIdx.x * blockDim.x + threadIdx.x;
    if (key <= S) offsets[key] = idxb_csr_lower_bound(keys, 0, count, key);
}

// The sorter already produces keys in query/slot order. Remap each
// producer position to that order so dK can stream adjacent FP32 tiles.
__global__ void idxb_csr_remap(const unsigned* slots, unsigned* remap, int count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(count); i += gridDim.x * blockDim.x)
        remap[slots[i]] = i;
}

template<bool KeyMajor>
__global__ __launch_bounds__(256, 1) void idxb_reduce_sparse_csr(const float4* partial, const unsigned* slots,
                                                                 const unsigned* offsets, bf16* dk, float* group_out,
                                                                 int rows, int S, int K, int groups, int query_chunk) {
    constexpr int Lanes = 32;
    constexpr int Keys  = 256 / Lanes;
    const int key       = blockIdx.x * Keys + threadIdx.x / Lanes;
    const int lane      = threadIdx.x % Lanes;
    if (key >= S) return;
    int first = offsets[key], last = offsets[key + 1];
    if (groups > 1) {
        first = idxb_csr_lower_bound(slots, first, last, blockIdx.y * query_chunk * K);
        last  = idxb_csr_lower_bound(slots, first, last, min(rows, (int(blockIdx.y) + 1) * query_chunk) * K);
    }
    float4 sum            = {};
    const auto accumulate = [&](float4 v) {
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    };
    // Read independent slot addresses and payloads before issuing the
    // original FP32 recurrence. The chunk size does not change the sum order.
    constexpr int Ahead = 4;
    int item            = first;
    for (; item + Ahead <= last; item += Ahead) {
        float4 values[Ahead];
#pragma unroll
        for (int i = 0; i < Ahead; ++i) {
            const auto slot = KeyMajor ? item + i : slots[item + i];
            values[i]       = partial[size_t(slot) * Lanes + lane];
        }
#pragma unroll
        for (int i = 0; i < Ahead; ++i) accumulate(values[i]);
    }
    for (; item < last; ++item) accumulate(partial[size_t(KeyMajor ? item : slots[item]) * Lanes + lane]);
    // The MMAC producer stores each 16-channel fragment in lane order.
    const size_t col = size_t(key) * 128 + (lane / 4) * 16 + lane % 4;
    if (groups > 1) {
        auto* out = group_out + size_t(blockIdx.y) * S * 128 + col;
        out[0]    = sum.x;
        out[4]    = sum.y;
        out[8]    = sum.z;
        out[12]   = sum.w;
    } else {
        dk[col]      = float_to_bf16(sum.x);
        dk[col + 4]  = float_to_bf16(sum.y);
        dk[col + 8]  = float_to_bf16(sum.z);
        dk[col + 12] = float_to_bf16(sum.w);
    }
}

constexpr size_t kSparseCsrAlignment = 256;
constexpr int kSparseCsrWidth        = 512;
constexpr int kSparseCsrHeadWidth    = 128;

struct SparseCsrWorkspace {
    int entries;
    int groups;
    size_t partial_elements;
    size_t group_elements;
    int key_bits;
    size_t sort_bytes;

    size_t bytes() const {
        return kSparseCsrAlignment - 1 + (partial_elements + group_elements) * sizeof(float) +
               size_t(entries) * 4 * sizeof(unsigned) + sort_bytes;
    }
};

static void checkSparseCsrSort(hipError_t status) {
    if (status != hipSuccess)
        FTRAIN_THROW(
            FTRAIN_STATUS_INTERNAL_ERROR, "sparse indexer CSR radix sort failed: %s", hipGetErrorString(status));
}

static SparseCsrWorkspace sparseCsrLayout(int rows, int keys, hipStream_t stream) {
    const int entries         = rows * kSparseCsrWidth;
    const size_t key_elements = size_t(keys) * kSparseCsrHeadWidth;
    const int max_groups      = std::max(1, int((32u << 20) / (key_elements * sizeof(float))));
    const int groups          = std::min((rows + 127) / 128, max_groups);
    const int key_bits        = 32 - __builtin_clz(static_cast<unsigned>(keys));
    size_t sort_bytes         = 0;
    hipcub::DoubleBuffer<unsigned> key_buffers(nullptr, nullptr);
    hipcub::DoubleBuffer<unsigned> slot_buffers(nullptr, nullptr);
    checkSparseCsrSort(hipcub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes, key_buffers, slot_buffers, entries, 0, key_bits, stream));
    return {entries,
            groups,
            size_t(entries) * kSparseCsrHeadWidth,
            groups > 1 ? size_t(groups) * key_elements : 0,
            key_bits,
            sort_bytes};
}

enum class OrderedSparseArch { Other, Gfx936, Gfx938 };

static OrderedSparseArch ordered_sparse_arch() {
    // The calling thread's device, as the SDK reports it: its architecture's name is up to ':'.
    const std::string& name = ftrain::currentDevice().arch;
    if (name == "gfx936") { return OrderedSparseArch::Gfx936; }
    if (name == "gfx938") { return OrderedSparseArch::Gfx938; }
    return OrderedSparseArch::Other;
}

template<class Implementation, int WIDTH, int NW, typename GradScale>
static bool launch_indexer_bwd_sparse_mmac(hipStream_t stream, const void* index_q, const void* weights,
                                           const void* index_k, float* attn_score, const float* index_score,
                                           const int* topk_indices, void* dq, void* dw, void* dk_float, void* dk,
                                           int* done_count, int B, int Sq, int Sk, int Hq, int D, int topk,
                                           float sm_scale, float loss_coeff, GradScale grad_loss,
                                           bool topk_indices_global) {
    const size_t dk_elements = (size_t)B * Sk * D;
    // A 128K-element accumulator already benefits from distributing the
    // final cast across CTAs; smaller outputs keep the fused last-CTA path.
    constexpr bool parallel_cast =
        (Implementation::kGenericCast || Implementation::kAlignedCast || Implementation::kCachedScoresCast ||
         Implementation::kTwoWaveCast || Implementation::kPaddedBufferCast || Implementation::kPaddedFlatCast);
    int* kernel_done_count = parallel_cast ? nullptr : done_count;
    const int KLD          = D + 8;
    size_t shm = (size_t)IDXB_CHUNK * KLD * 2 + (size_t)topk * 4 + (size_t)topk * 4 + (size_t)IDXB_THREADS * 4 +
                 (size_t)4 * (IDXB_CHUNK / 16) * 320 * 2 + (size_t)Hq * 4;
    dim3 grid(B * Sq);
    if constexpr (Implementation::kOrderedCsr) {
        const auto layout = sparseCsrLayout(Sq, Sk, stream);
        const auto base =
            (reinterpret_cast<uintptr_t>(dk_float) + kSparseCsrAlignment - 1) & ~uintptr_t(kSparseCsrAlignment - 1);
        auto* partial      = reinterpret_cast<float*>(base);
        auto* group_out    = partial + layout.partial_elements;
        auto* keys         = reinterpret_cast<unsigned*>(group_out + layout.group_elements);
        auto* other_keys   = keys + layout.entries;
        auto* slots        = other_keys + layout.entries;
        auto* other_slots  = slots + layout.entries;
        auto* sort_storage = other_slots + layout.entries;
        hipcub::DoubleBuffer<unsigned> key_buffers(keys, other_keys);
        hipcub::DoubleBuffer<unsigned> slot_buffers(slots, other_slots);
        const dim3 entries_grid(std::min(4096, (layout.entries + 255) / 256));
        INDEXER_BWD_SPARSE_CHECKED_LAUNCH(
            idxb_csr_entries, entries_grid, 256, 0, stream, topk_indices, keys, slots, layout.entries, Sk);
        size_t sort_bytes = layout.sort_bytes;
        checkSparseCsrSort(hipcub::DeviceRadixSort::SortPairs(
            sort_storage, sort_bytes, key_buffers, slot_buffers, layout.entries, 0, layout.key_bits, stream));
        // Both sort key buffers are reusable after the offsets have been computed.
        auto* remap   = key_buffers.Current();
        auto* offsets = remap == keys ? other_keys : keys;
        INDEXER_BWD_SPARSE_CHECKED_LAUNCH(
            idxb_csr_offsets, dim3((Sk + 256) / 256), 256, 0, stream, remap, offsets, layout.entries, Sk);
        const bool key_major = topk_indices_global || ((Hq == 32 || Hq == 64) && Sq >= 4096);
        if (key_major) {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH(
                idxb_csr_remap, entries_grid, 256, 0, stream, slot_buffers.Current(), remap, layout.entries);
        }
        const size_t direct_lds = shm - size_t(topk) * (sizeof(float) + sizeof(int));
        INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_mmac_kernel<128, NW, true, true, true, GradScale, true>),
                                          grid,
                                          256,
                                          direct_lds,
                                          stream,
                                          static_cast<const bf16*>(index_q),
                                          static_cast<const bf16*>(weights),
                                          static_cast<const bf16*>(index_k),
                                          attn_score,
                                          index_score,
                                          topk_indices,
                                          static_cast<bf16*>(dq),
                                          static_cast<bf16*>(dw),
                                          partial,
                                          static_cast<bf16*>(dk),
                                          nullptr,
                                          1,
                                          Sq,
                                          Sk,
                                          Hq,
                                          topk,
                                          sm_scale,
                                          loss_coeff,
                                          grad_loss,
                                          false,
                                          key_major ? remap : nullptr);
        const int query_chunk = (Sq + layout.groups - 1) / layout.groups;
        const auto reduce     = [&](auto mode) {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_reduce_sparse_csr<decltype(mode)::value>),
                                              dim3((Sk + 7) / 8, layout.groups),
                                              256,
                                              0,
                                              stream,
                                              reinterpret_cast<const float4*>(partial),
                                              slot_buffers.Current(),
                                              offsets,
                                              static_cast<bf16*>(dk),
                                              group_out,
                                              Sq,
                                              Sk,
                                              topk,
                                              layout.groups,
                                              query_chunk);
        };
        if (key_major)
            reduce(std::true_type{});
        else
            reduce(std::false_type{});
        if (layout.groups > 1)
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH(idxb_reduce_ordered_dk,
                                              dim3((dk_elements + 255) / 256),
                                              256,
                                              0,
                                              stream,
                                              group_out,
                                              static_cast<bf16*>(dk),
                                              dk_elements,
                                              layout.groups,
                                              1.0f);
        return true;
    } else if constexpr (Implementation::kOrdered) {
        const size_t rows             = size_t(B) * Sq;
        const int chunk               = ftrain::dsa::kIndexerBwdSparseOrderedQueryChunk;
        const int groups              = (Sq + chunk - 1) / chunk;
        auto* ds                      = static_cast<bf16*>(dk_float);
        auto* packed                  = reinterpret_cast<uint64_t*>(ds + rows * topk * 64);
        auto* next                    = done_count + rows * Sk;
        auto* duplicates              = next + rows * topk;
        auto* pad_flags               = duplicates + rows;
        auto* partial                 = reinterpret_cast<float*>(pad_flags + rows + 1);
        const auto arch               = ordered_sparse_arch();
        const bool fused_pack         = arch == OrderedSparseArch::Gfx938;
        const bool gfx938_small_tiles = fused_pack && B == 1 && Sq == 4096 && Sk == 1024 && topk == 512;
        const bool compact_links = gfx938_small_tiles || ((arch == OrderedSparseArch::Gfx936 || fused_pack) && B == 1 &&
                                                          Sq == 4096 && Sk == 2048 && topk == 512);
        const bool gfx936_tiles =
            arch == OrderedSparseArch::Gfx936 &&
            (compact_links || ftrain::dsa::bf16IndexerBwdSparseUsesGfx936QueryTiles(B, Sq, Sk, topk));
        const bool tiled = compact_links || gfx936_tiles ||
                           (fused_pack && ftrain::dsa::bf16IndexerBwdSparseUsesQueryTiles(B, Sq, Sk, topk));
        // This geometry stores slot numbers 0..512. Use the upper half
        // of its existing duplicate-link allocation for tile metadata.
        auto* short_next        = reinterpret_cast<uint16_t*>(next);
        int* route              = compact_links ? reinterpret_cast<int*>(short_next + rows * topk)
                                  : tiled       ? reinterpret_cast<int*>(partial + size_t(groups) * dk_elements)
                                                : nullptr;
        unsigned* row_tiles     = tiled ? reinterpret_cast<unsigned*>(route + 1) : nullptr;
        const bool wide_tiles   = Sk == 4096;
        const bool prefix_tiles = tiled && B == 1 && Sq == 4096 && Sk == 1024 && topk == 1024;
        const bool complete_inverse =
            compact_links || gfx936_tiles ||
            (tiled && B == 1 && ((Sk == 1024 && topk == 1024) || (Sq == 4096 && Sk == 4096 && topk == 2048)));
        if (!complete_inverse) {
            const auto status = hip_dsa_numeric::zero_workspace(done_count, rows * Sk * sizeof(int), stream);
            if (status != hipSuccess) {
                FTRAIN_THROW(
                    FTRAIN_STATUS_INTERNAL_ERROR, "ordered sparse inverse clear failed: %s", hipGetErrorString(status));
            }
        }
        const int tile_words = wide_tiles ? 2 : 1;
        unsigned* bitmap     = tiled ? row_tiles + rows * tile_words : nullptr;
        if (tiled) {
            const auto status = hipMemsetAsync(route, 0, sizeof(int), stream);
            if (status != hipSuccess)
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                             "ordered sparse tile guard clear failed: %s",
                             hipGetErrorString(status));
        }
        const hipError_t clear_status = hipMemsetAsync(pad_flags, 0, sizeof(int), stream);
        if (clear_status != hipSuccess)
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "ordered sparse padding clear failed: %s",
                         hipGetErrorString(clear_status));
#if __clang_major__ >= 22
        const uintptr_t packet_addresses = reinterpret_cast<uintptr_t>(index_q) | reinterpret_cast<uintptr_t>(index_k);
        const bool gfx936_csa2_pipeline  = arch == OrderedSparseArch::Gfx936 && compact_links && Hq == 64 && Sk == 2048;
        if ((gfx936_csa2_pipeline || (fused_pack && compact_links && Hq == 64 && Sk == 2048)) &&
            (packet_addresses & 15u) == 0) {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((classify_sparse_csa2_packets<GradScale>),
                                              grid,
                                              256,
                                              0,
                                              stream,
                                              static_cast<const bf16*>(index_q),
                                              static_cast<const bf16*>(weights),
                                              static_cast<const bf16*>(index_k),
                                              attn_score,
                                              index_score,
                                              pad_flags,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              route);
        } else
#endif
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((classify_sparse_pad_device_scale<GradScale>),
                                              grid,
                                              256,
                                              0,
                                              stream,
                                              static_cast<const bf16*>(index_q),
                                              static_cast<const bf16*>(weights),
                                              static_cast<const bf16*>(index_k),
                                              attn_score,
                                              index_score,
                                              pad_flags,
                                              B * Sq,
                                              Sk,
                                              B,
                                              topk,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              route);
        constexpr size_t row_lds = 16 * 136 * 2 + 128 * 4 + 4 * 320 * 2;
        if (tiled) {
#if __clang_major__ >= 22
            if (fused_pack && compact_links && Hq == 64 && Sk == 2048 &&
                (reinterpret_cast<uintptr_t>(done_count) & (alignof(int2) - 1)) == 0) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH(idxb_build_csa2_local_inverse,
                                                  grid,
                                                  256,
                                                  0,
                                                  stream,
                                                  topk_indices,
                                                  done_count,
                                                  short_next,
                                                  duplicates,
                                                  row_tiles);
            } else
#endif
                if (gfx938_small_tiles) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH(
                    (idxb_build_ordered_inverse<true, false, false, true, 1024, uint16_t>),
                    grid,
                    256,
                    0,
                    stream,
                    topk_indices,
                    done_count,
                    short_next,
                    duplicates,
                    Sk,
                    topk,
                    row_tiles);
            } else if (compact_links) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH(
                    (idxb_build_ordered_inverse<true, false, false, true, 2048, uint16_t>),
                    grid,
                    256,
                    0,
                    stream,
                    topk_indices,
                    done_count,
                    short_next,
                    duplicates,
                    Sk,
                    topk,
                    row_tiles);
            } else if (wide_tiles && B == 1 && Sq == 4096 && topk == 2048) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH(idxb_build_wide_local_inverse,
                                                  grid,
                                                  256,
                                                  0,
                                                  stream,
                                                  topk_indices,
                                                  done_count,
                                                  next,
                                                  duplicates,
                                                  row_tiles);
            } else if (wide_tiles) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_build_ordered_inverse<true, true>),
                                                  grid,
                                                  256,
                                                  0,
                                                  stream,
                                                  topk_indices,
                                                  done_count,
                                                  next,
                                                  duplicates,
                                                  Sk,
                                                  topk,
                                                  row_tiles);
            } else if (prefix_tiles) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_build_ordered_inverse<true, false, true, true>),
                                                  grid,
                                                  256,
                                                  0,
                                                  stream,
                                                  topk_indices,
                                                  done_count,
                                                  next,
                                                  duplicates,
                                                  Sk,
                                                  topk,
                                                  row_tiles);
            } else {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_build_ordered_inverse<true, false, false, true>),
                                                  grid,
                                                  256,
                                                  0,
                                                  stream,
                                                  topk_indices,
                                                  done_count,
                                                  next,
                                                  duplicates,
                                                  Sk,
                                                  topk,
                                                  row_tiles);
            }
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH(idxb_sparse_query_tiles,
                                              dim3(Sk / 256, (Sq + 63) / 64),
                                              256,
                                              0,
                                              stream,
                                              row_tiles,
                                              duplicates,
                                              pad_flags,
                                              bitmap,
                                              route,
                                              Sq,
                                              tile_words);
        } else {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_build_ordered_inverse<false>),
                                              grid,
                                              256,
                                              0,
                                              stream,
                                              topk_indices,
                                              done_count,
                                              next,
                                              duplicates,
                                              Sk,
                                              topk,
                                              nullptr);
        }
        if (!fused_pack && !gfx936_tiles)
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH(
                idxb_pack_ordered_q, grid, 256, 0, stream, static_cast<const bf16*>(index_q), packed, rows);
        const auto run_producer = [&](auto heads, auto fuse_q_pack, auto reuse_score_k, auto schedule) {
            constexpr int Heads        = decltype(heads)::value;
            constexpr bool FuseQPack   = decltype(fuse_q_pack)::value;
            constexpr bool ReuseScoreK = decltype(reuse_score_k)::value;
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_two_wave_kernel<GradScale,
                                                                                  true,
                                                                                  Heads,
                                                                                  false,
                                                                                  false,
                                                                                  FuseQPack,
                                                                                  false,
                                                                                  ReuseScoreK,
                                                                                  decltype(schedule)::value>),
                                              grid,
                                              128,
                                              row_lds - (decltype(schedule)::value == 2 ? 16 * 8 * sizeof(bf16) : 0),
                                              stream,
                                              static_cast<const bf16*>(index_q),
                                              static_cast<const bf16*>(weights),
                                              static_cast<const bf16*>(index_k),
                                              attn_score,
                                              index_score,
                                              topk_indices,
                                              static_cast<bf16*>(dq),
                                              static_cast<bf16*>(dw),
                                              static_cast<float*>(dk_float),
                                              static_cast<bf16*>(dk),
                                              nullptr,
                                              B,
                                              Sq,
                                              Sk,
                                              Hq,
                                              topk,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              false,
                                              pad_flags);
        };
        if (tiled && B == 1 && Sq == 4096 && Sk == 4096 && topk == 2048) {
            constexpr size_t compact_lds = 16 * 136 * 2 + 128 * 4 + 16 * 40 * 2;
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_two_wave_kernel<GradScale, true, 32, false, true>),
                                              grid,
                                              64,
                                              compact_lds,
                                              stream,
                                              static_cast<const bf16*>(index_q),
                                              static_cast<const bf16*>(weights),
                                              static_cast<const bf16*>(index_k),
                                              attn_score,
                                              index_score,
                                              topk_indices,
                                              static_cast<bf16*>(dq),
                                              static_cast<bf16*>(dw),
                                              static_cast<float*>(dk_float),
                                              static_cast<bf16*>(dk),
                                              nullptr,
                                              B,
                                              Sq,
                                              Sk,
                                              Hq,
                                              topk,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              false,
                                              pad_flags);
        } else {
#if __clang_major__ >= 22
            // This gfx936 specialization's full-head producer owns all rows.
            if (!gfx936_csa2_pipeline)
#endif
                run_producer(std::integral_constant<int, 32>{},
                             std::false_type{},
                             std::false_type{},
                             std::integral_constant<int, 0>{});
        }
#if __clang_major__ >= 22
        if (fused_pack && compact_links && Sk == 2048) {
            constexpr size_t swizzled_lds = row_lds - 16 * 8 * sizeof(bf16);
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH(
                (indexer_bwd_sparse_two_wave_kernel<GradScale, true, 64, true, false, false, true>),
                grid,
                128,
                swizzled_lds,
                stream,
                static_cast<const bf16*>(index_q),
                static_cast<const bf16*>(weights),
                static_cast<const bf16*>(index_k),
                attn_score,
                index_score,
                topk_indices,
                static_cast<bf16*>(dq),
                static_cast<bf16*>(dw),
                static_cast<float*>(dk_float),
                static_cast<bf16*>(dk),
                nullptr,
                B,
                Sq,
                Sk,
                Hq,
                topk,
                sm_scale,
                loss_coeff,
                grad_loss,
                false,
                pad_flags);
        } else
#endif
            if ((tiled && B == 1 && Sq == 4096 && Sk == 1024 && topk == 1024) || (fused_pack && compact_links)) {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_two_wave_kernel<GradScale, true, 64, true>),
                                              grid,
                                              128,
                                              row_lds,
                                              stream,
                                              static_cast<const bf16*>(index_q),
                                              static_cast<const bf16*>(weights),
                                              static_cast<const bf16*>(index_k),
                                              attn_score,
                                              index_score,
                                              topk_indices,
                                              static_cast<bf16*>(dq),
                                              static_cast<bf16*>(dw),
                                              static_cast<float*>(dk_float),
                                              static_cast<bf16*>(dk),
                                              nullptr,
                                              B,
                                              Sq,
                                              Sk,
                                              Hq,
                                              topk,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              false,
                                              pad_flags);
        } else if (gfx936_tiles) {
#if __clang_major__ >= 22
            if (Hq == 64 && B == 1 && Sq == 4096 && Sk == 2048 && topk == 512) {
                run_producer(std::integral_constant<int, 64>{},
                             std::true_type{},
                             std::true_type{},
                             std::integral_constant<int, 2>{});
            } else
#endif
            {
                run_producer(std::integral_constant<int, 64>{},
                             std::true_type{},
                             std::false_type{},
                             std::integral_constant<int, 0>{});
            }
        } else {
            run_producer(std::integral_constant<int, 64>{},
                         std::false_type{},
                         std::false_type{},
                         std::integral_constant<int, 0>{});
        }
#if __clang_major__ >= 22
        const bool skip_empty_groups = (fused_pack || gfx936_csa2_pipeline) && compact_links && Hq == 64 &&
                                       Sk == 2048 && (reinterpret_cast<uintptr_t>(ds) & 15u) == 0;
#endif
        if (tiled) {
            const bool compact_mls =
                B == 1 && Sq == 4096 && Sk == 4096 && topk == 2048 && (reinterpret_cast<uintptr_t>(ds) & 15u) == 0;
            if (compact_mls) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h32_dk<4, true>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap);
            } else {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h32_dk<4>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap);
            }
            const bool direct_ds =
                prefix_tiles || (fused_pack && compact_links && (reinterpret_cast<uintptr_t>(ds) & 15u) == 0);
#if __clang_major__ >= 22
            if (skip_empty_groups && gfx936_csa2_pipeline) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h64_dk<4, false, true, true, true, true>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap,
                                                  nullptr);
            } else if (skip_empty_groups) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h64_dk<4, true, true, true, false, true>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap,
                                                  nullptr);
            } else
#endif
                if (direct_ds && fused_pack && compact_links && Hq == 64 && Sk == 2048) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h64_dk<4, true, true, true>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap,
                                                  nullptr);
            } else if (direct_ds && fused_pack && compact_links && Hq == 64) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h64_dk<4, true, true>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap,
                                                  nullptr);
            } else if (direct_ds) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h64_dk<4, true>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap,
                                                  prefix_tiles ? row_tiles : nullptr);
            } else if (arch == OrderedSparseArch::Gfx936 && B == 1 && Sq == 4096 &&
                       (Sk == 1024 || (Sk == 2048 && compact_links)) && Hq == 64 && topk == 512 &&
                       (reinterpret_cast<uintptr_t>(ds) & 15u) == 0) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h64_dk<4, false, true, true, true>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap,
                                                  nullptr);
            } else if (arch == OrderedSparseArch::Gfx936 && compact_links && B == 1 && Sq == 4096 && Sk == 2048 &&
                       Hq == 64 && topk == 512) {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h64_dk<4, false, true, true>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap,
                                                  nullptr);
            } else {
                INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_h64_dk<4>),
                                                  dim3(Sk / 64, groups),
                                                  256,
                                                  0,
                                                  stream,
                                                  packed,
                                                  ds,
                                                  done_count,
                                                  partial,
                                                  Sq,
                                                  Sk,
                                                  topk,
                                                  chunk,
                                                  pad_flags,
                                                  route,
                                                  bitmap,
                                                  nullptr);
            }
        }
        if (compact_links) {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_dk<uint16_t>),
                                              dim3((Sk + 63) / 64, groups, B),
                                              256,
                                              0,
                                              stream,
                                              packed,
                                              ds,
                                              done_count,
                                              short_next,
                                              duplicates,
                                              partial,
                                              Sq,
                                              Sk,
                                              topk,
                                              chunk,
                                              pad_flags,
                                              route,
                                              bitmap);
        } else {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((idxb_ordered_sparse_dk<>),
                                              dim3((Sk + 63) / 64, groups, B),
                                              256,
                                              0,
                                              stream,
                                              packed,
                                              ds,
                                              done_count,
                                              next,
                                              duplicates,
                                              partial,
                                              Sq,
                                              Sk,
                                              topk,
                                              chunk,
                                              pad_flags,
                                              route,
                                              bitmap);
        }
#if __clang_major__ >= 22
        if (skip_empty_groups) {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH(idxb_reduce_full_csa2_groups,
                                              dim3(dk_elements / 256),
                                              256,
                                              0,
                                              stream,
                                              partial,
                                              static_cast<bf16*>(dk),
                                              pad_flags,
                                              route,
                                              bitmap,
                                              sm_scale);
        } else
#endif
        {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH(idxb_reduce_ordered_dk,
                                              dim3((dk_elements + 255) / 256),
                                              256,
                                              0,
                                              stream,
                                              partial,
                                              static_cast<bf16*>(dk),
                                              dk_elements,
                                              groups,
                                              sm_scale);
        }
        return true;
    } else if constexpr ((Implementation::kPaddedBufferCast || Implementation::kPaddedFlatCast)) {
        shm        -= static_cast<size_t>(topk) * (sizeof(float) + sizeof(int));
        int* flags  = done_count + 1;
        INDEXER_BWD_SPARSE_CHECKED_LAUNCH((classify_sparse_pad_device_scale<GradScale>),
                                          grid,
                                          256,
                                          0,
                                          stream,
                                          (const bf16*)index_q,
                                          (const bf16*)weights,
                                          (const bf16*)index_k,
                                          attn_score,
                                          index_score,
                                          flags,
                                          B * Sq,
                                          Sk,
                                          B,
                                          topk,
                                          sm_scale,
                                          loss_coeff,
                                          grad_loss);
        if constexpr ((Implementation::kPaddedBufferCast)) {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_buffer_padded_kernel<GradScale, 32>),
                                              grid,
                                              128,
                                              shm,
                                              stream,
                                              (const bf16*)index_q,
                                              (const bf16*)weights,
                                              (const bf16*)index_k,
                                              attn_score,
                                              index_score,
                                              topk_indices,
                                              (bf16*)dq,
                                              (bf16*)dw,
                                              (float*)dk_float,
                                              (bf16*)dk,
                                              kernel_done_count,
                                              B,
                                              Sq,
                                              Sk,
                                              Hq,
                                              topk,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              topk_indices_global,
                                              flags);
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_buffer_padded_kernel<GradScale, 64>),
                                              grid,
                                              128,
                                              shm,
                                              stream,
                                              (const bf16*)index_q,
                                              (const bf16*)weights,
                                              (const bf16*)index_k,
                                              attn_score,
                                              index_score,
                                              topk_indices,
                                              (bf16*)dq,
                                              (bf16*)dw,
                                              (float*)dk_float,
                                              (bf16*)dk,
                                              kernel_done_count,
                                              B,
                                              Sq,
                                              Sk,
                                              Hq,
                                              topk,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              topk_indices_global,
                                              flags);
        } else {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_padded_kernel<GradScale, 32>),
                                              grid,
                                              128,
                                              shm,
                                              stream,
                                              (const bf16*)index_q,
                                              (const bf16*)weights,
                                              (const bf16*)index_k,
                                              attn_score,
                                              index_score,
                                              topk_indices,
                                              (bf16*)dq,
                                              (bf16*)dw,
                                              (float*)dk_float,
                                              (bf16*)dk,
                                              kernel_done_count,
                                              B,
                                              Sq,
                                              Sk,
                                              Hq,
                                              topk,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              topk_indices_global,
                                              flags);
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_padded_kernel<GradScale, 64>),
                                              grid,
                                              128,
                                              shm,
                                              stream,
                                              (const bf16*)index_q,
                                              (const bf16*)weights,
                                              (const bf16*)index_k,
                                              attn_score,
                                              index_score,
                                              topk_indices,
                                              (bf16*)dq,
                                              (bf16*)dw,
                                              (float*)dk_float,
                                              (bf16*)dk,
                                              kernel_done_count,
                                              B,
                                              Sq,
                                              Sk,
                                              Hq,
                                              topk,
                                              sm_scale,
                                              loss_coeff,
                                              grad_loss,
                                              topk_indices_global,
                                              flags);
        }
    } else if constexpr ((Implementation::kCachedScores || Implementation::kCachedScoresCast)) {
        shm -= (size_t)topk * (sizeof(float) + sizeof(int));
        {
            const hipError_t status =
                hipFuncSetAttribute((const void*)indexer_bwd_sparse_mmac_kernel<128, NW, true, true, true, GradScale>,
                                    hipFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)shm);
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status));
            }
        }
        INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_mmac_kernel<128, NW, true, true, true, GradScale>),
                                          grid,
                                          IDXB_THREADS,
                                          shm,
                                          stream,
                                          (const bf16*)index_q,
                                          (const bf16*)weights,
                                          (const bf16*)index_k,
                                          attn_score,
                                          index_score,
                                          topk_indices,
                                          (bf16*)dq,
                                          (bf16*)dw,
                                          (float*)dk_float,
                                          (bf16*)dk,
                                          kernel_done_count,
                                          B,
                                          Sq,
                                          Sk,
                                          Hq,
                                          topk,
                                          sm_scale,
                                          loss_coeff,
                                          grad_loss,
                                          topk_indices_global);
    } else if constexpr ((Implementation::kTwoWave || Implementation::kTwoWaveCast)) {
        // The existing target output holds grad_signal after the read barrier.
        // Read immutable indices through cache as well, keeping LDS below
        // the four-CTA residency threshold. Other top-k sizes retain
        // the measured faster LDS-score path. No user configuration required.
        shm -= (size_t)topk * (sizeof(float) + sizeof(int));
        {
            const hipError_t status = hipFuncSetAttribute((const void*)indexer_bwd_sparse_two_wave_kernel<GradScale>,
                                                          hipFuncAttributeMaxDynamicSharedMemorySize,
                                                          (int)shm);
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status));
            }
        }
        INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_two_wave_kernel<GradScale>),
                                          grid,
                                          128,
                                          shm,
                                          stream,
                                          (const bf16*)index_q,
                                          (const bf16*)weights,
                                          (const bf16*)index_k,
                                          attn_score,
                                          index_score,
                                          topk_indices,
                                          (bf16*)dq,
                                          (bf16*)dw,
                                          (float*)dk_float,
                                          (bf16*)dk,
                                          kernel_done_count,
                                          B,
                                          Sq,
                                          Sk,
                                          Hq,
                                          topk,
                                          sm_scale,
                                          loss_coeff,
                                          grad_loss,
                                          topk_indices_global);
    } else if constexpr ((Implementation::kAligned || Implementation::kAlignedCast)) {
        {
            const hipError_t status =
                hipFuncSetAttribute((const void*)indexer_bwd_sparse_mmac_kernel<128, 4, true, false, false, GradScale>,
                                    hipFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)shm);
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status));
            }
        }
        INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_mmac_kernel<128, 4, true, false, false, GradScale>),
                                          grid,
                                          IDXB_THREADS,
                                          shm,
                                          stream,
                                          (const bf16*)index_q,
                                          (const bf16*)weights,
                                          (const bf16*)index_k,
                                          attn_score,
                                          index_score,
                                          topk_indices,
                                          (bf16*)dq,
                                          (bf16*)dw,
                                          (float*)dk_float,
                                          (bf16*)dk,
                                          kernel_done_count,
                                          B,
                                          Sq,
                                          Sk,
                                          Hq,
                                          topk,
                                          sm_scale,
                                          loss_coeff,
                                          grad_loss,
                                          topk_indices_global);
    } else {
#define IDXB_SETATTR(DD, NWW)                                                                                         \
    do {                                                                                                              \
        const hipError_t status =                                                                                     \
            hipFuncSetAttribute((const void*)indexer_bwd_sparse_mmac_kernel<DD, NWW, false, false, false, GradScale>, \
                                hipFuncAttributeMaxDynamicSharedMemorySize,                                           \
                                (int)shm);                                                                            \
        if (status != hipSuccess) {                                                                                   \
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status));  \
        }                                                                                                             \
    } while (0)
#define IDXB_LAUNCH(DD, NWW)                                                                                     \
    INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_bwd_sparse_mmac_kernel<DD, NWW, false, false, false, GradScale>), \
                                      grid,                                                                      \
                                      IDXB_THREADS,                                                              \
                                      shm,                                                                       \
                                      stream,                                                                    \
                                      (const bf16*)index_q,                                                      \
                                      (const bf16*)weights,                                                      \
                                      (const bf16*)index_k,                                                      \
                                      attn_score,                                                                \
                                      index_score,                                                               \
                                      topk_indices,                                                              \
                                      (bf16*)dq,                                                                 \
                                      (bf16*)dw,                                                                 \
                                      (float*)dk_float,                                                          \
                                      (bf16*)dk,                                                                 \
                                      kernel_done_count,                                                         \
                                      B,                                                                         \
                                      Sq,                                                                        \
                                      Sk,                                                                        \
                                      Hq,                                                                        \
                                      topk,                                                                      \
                                      sm_scale,                                                                  \
                                      loss_coeff,                                                                \
                                      grad_loss,                                                                 \
                                      topk_indices_global)
        IDXB_SETATTR(WIDTH, NW);
        IDXB_LAUNCH(WIDTH, NW);
#undef IDXB_SETATTR
#undef IDXB_LAUNCH
    }

    if constexpr (parallel_cast) {
        const size_t n4 = dk_elements / 4;
        // Match the producer's constexpr FAST layout (D128, NW1/2/4).
        // This decodes the accumulator storage; the two casts are not interchangeable algorithms.
        if constexpr (WIDTH == 128 && (NW == 1 || NW == 2 || NW == 4)) {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_dk_cast_kernel<true>),
                                              dim3((n4 + 255) / 256),
                                              256,
                                              0,
                                              stream,
                                              (const float*)dk_float,
                                              (bf16*)dk,
                                              n4);
        } else {
            INDEXER_BWD_SPARSE_CHECKED_LAUNCH((indexer_dk_cast_kernel<false>),
                                              dim3((n4 + 255) / 256),
                                              256,
                                              0,
                                              stream,
                                              (const float*)dk_float,
                                              (bf16*)dk,
                                              n4);
        }
    }
    return true;
}

static void launch_bf16_indexer_bwd_sparse_ordered_slots(hipStream_t handle,
                                                         const ftrain::dsa::SparseIndexerHashArgs& a, float* partial,
                                                         bool compact_ds) {
    const auto stream         = reinterpret_cast<hipStream_t>(handle);
    const size_t shared_bytes = size_t(IDXB_CHUNK) * (a.dim + 8) * 2 + size_t(a.width) * (sizeof(int) + sizeof(float)) +
                                size_t(IDXB_THREADS) * sizeof(float) + 4 * (IDXB_CHUNK / 16) * 320 * 2 +
                                size_t(a.heads) * sizeof(float);
    auto dispatch = [&](auto grad) {
        using GradScale = decltype(grad);
        const auto* q   = static_cast<const bf16*>(a.q);
        const auto* w   = static_cast<const bf16*>(a.w);
        const auto* k   = static_cast<const bf16*>(a.k);
        auto* dq        = static_cast<bf16*>(a.dq);
        auto* dw        = static_cast<bf16*>(a.dw);
        auto* dk        = static_cast<bf16*>(a.dk);
#define LAUNCH_ORDERED_SPARSE(WIDTH, WAVES, FAST, LDS, REUSE, COMPACT)                                     \
    INDEXER_BWD_SPARSE_CHECKED_LAUNCH(                                                                     \
        (indexer_bwd_sparse_mmac_kernel<WIDTH, WAVES, FAST, FAST, FAST, GradScale, true, REUSE, COMPACT>), \
        dim3(a.rows),                                                                                      \
        IDXB_THREADS,                                                                                      \
        LDS,                                                                                               \
        stream,                                                                                            \
        q,                                                                                                 \
        w,                                                                                                 \
        k,                                                                                                 \
        a.signal,                                                                                          \
        a.probabilities,                                                                                   \
        a.indices,                                                                                         \
        dq,                                                                                                \
        dw,                                                                                                \
        partial,                                                                                           \
        dk,                                                                                                \
        nullptr,                                                                                           \
        a.batches,                                                                                         \
        a.queries_per_batch,                                                                               \
        a.keys_per_batch,                                                                                  \
        a.heads,                                                                                           \
        a.width,                                                                                           \
        a.scale,                                                                                           \
        a.loss,                                                                                            \
        grad,                                                                                              \
        a.global)
        if (a.dim == 128 && a.width % 16 == 0 && (a.heads == 32 || a.heads == 64)) {
            const auto fast_bytes = shared_bytes - size_t(a.width) * (sizeof(int) + sizeof(float));
            if (a.heads == 32) {
                if (compact_ds) {
                    LAUNCH_ORDERED_SPARSE(128, 2, true, fast_bytes, true, true);
                } else if (a.width == 2048 && ordered_sparse_arch() == OrderedSparseArch::Gfx938) {
                    LAUNCH_ORDERED_SPARSE(128, 2, true, fast_bytes, true, false);
                } else {
                    LAUNCH_ORDERED_SPARSE(128, 2, true, fast_bytes, false, false);
                }
            } else {
                LAUNCH_ORDERED_SPARSE(128, 4, true, fast_bytes, false, false);
            }
            return;
        }
        switch (a.dim) {
#define LAUNCH_WIDTH(WIDTH) \
    case WIDTH: LAUNCH_ORDERED_SPARSE(WIDTH, 4, false, shared_bytes, false, false); break
            LAUNCH_WIDTH(16);
            LAUNCH_WIDTH(32);
            LAUNCH_WIDTH(48);
            LAUNCH_WIDTH(64);
            LAUNCH_WIDTH(80);
            LAUNCH_WIDTH(96);
            LAUNCH_WIDTH(112);
            LAUNCH_WIDTH(128);
#undef LAUNCH_WIDTH
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "invalid ordered sparse indexer head width");
        }
#undef LAUNCH_ORDERED_SPARSE
    };
    if (a.grad_device)
        dispatch(a.grad_device);
    else
        dispatch(a.grad);
}

void ftrain::dsa::launchBf16IndexerBwdSparseOrderedSlots(hipStream_t handle,
                                                         const ftrain::dsa::SparseIndexerHashArgs& a, float* partial,
                                                         std::size_t /*shared_bytes*/) {
    launch_bf16_indexer_bwd_sparse_ordered_slots(handle, a, partial, false);
}

#undef INDEXER_BWD_SPARSE_CHECKED_LAUNCH

// Dense BF16 backward lives with the native sparse/dense variants above.
#if FTRAIN_DSA_SUPPORTED_DEVICE
using dm_floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;

// ---------------------------------------------------------------------------
// Dense backward consumes the forward FP32 score/LSE to form the KL gradient.
// Each query then streams K once to recover per-head ReLU scores, accumulate
// dW in FP32, and contract BF16 dS with K/Q. dK accumulates in FP32 before
// the last block converts it to the requested output dtype.
// ---------------------------------------------------------------------------

// Load ck K-rows of chunk `chunk` from a packed/offset K base (krow) — the
// THD / per-segment analogue of dm_load_k (no per-batch Sk stride).

// Generic dtype path for native fp16/fp32 MMAC.  All-bf16 calls use the
// established optimized kernels above.

#else

#endif
// ---------------------------------------------------------------------------
// Dense indexer backward: ONE fused kernel for the whole (BSHD or THD) batch.
// dk_float (dk_rows_total x D f32) and done_count (1 int) are zeroed by the
// caller on the stream; the kernel's last block casts dk_float -> dk (bf16)
// in place, so the operator is exactly one kernel launch with no global
// dscore/A/partial workspaces and no persistent hipMalloc buffers.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Launch functions
// ---------------------------------------------------------------------------
template<class Implementation, int WIDTH, int NW, bool DEVICE_SCALE>
static bool launch_indexer_bwd_sparse(hipStream_t stream, const void* index_q, const void* weights, const void* index_k,
                                      float* attn_score, const float* index_score, const int* topk_indices, void* dq,
                                      void* dw, void* dk, float* dk_float, int* done_count, int B, int Sq, int Sk,
                                      int H, int D, int topk, float sm_scale, float loss_coeff, float grad_loss,
                                      bool topk_indices_global, const float* grad_loss_device) {
    if constexpr (DEVICE_SCALE) {
        return launch_indexer_bwd_sparse_mmac<Implementation, WIDTH, NW>(stream,
                                                                         index_q,
                                                                         weights,
                                                                         index_k,
                                                                         attn_score,
                                                                         index_score,
                                                                         topk_indices,
                                                                         dq,
                                                                         dw,
                                                                         dk_float,
                                                                         dk,
                                                                         done_count,
                                                                         B,
                                                                         Sq,
                                                                         Sk,
                                                                         H,
                                                                         D,
                                                                         topk,
                                                                         sm_scale,
                                                                         loss_coeff,
                                                                         grad_loss_device,
                                                                         topk_indices_global);
    }
    return launch_indexer_bwd_sparse_mmac<Implementation, WIDTH, NW>(stream,
                                                                     index_q,
                                                                     weights,
                                                                     index_k,
                                                                     attn_score,
                                                                     index_score,
                                                                     topk_indices,
                                                                     dq,
                                                                     dw,
                                                                     dk_float,
                                                                     dk,
                                                                     done_count,
                                                                     B,
                                                                     Sq,
                                                                     Sk,
                                                                     H,
                                                                     D,
                                                                     topk,
                                                                     sm_scale,
                                                                     loss_coeff,
                                                                     grad_loss,
                                                                     topk_indices_global);
}

// ---------------------------------------------------------------------------
// THD (packed variable-length) dense indexer backward
//
// Same math as the BSHD dense backward, over packed rows:
//   index_q : (total_q, H, D), weights : (total_q, H), index_k : (total_k, D)
//   attn_score / raw_scores : (total_q, max_sk), attn_l1norm : (total_q,)
//   dq : (total_q, H, D), dw : (total_q, H), dk : (total_k, D)
// Column ``k_idx`` of row ``row`` maps to packed K row ``cu_seqlens_kv[b]+k_idx``.
// ---------------------------------------------------------------------------

namespace ftrain {
namespace dsa {

std::uint64_t bf16IndexerBwdSparseCsrWorkspaceBytes(int rows, int keys) {
    return sparseCsrLayout(rows, keys, nullptr).bytes();
}

void bf16IndexerBwdSparseZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes) {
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

template<class Implementation, int WIDTH, int NW, bool DEVICE_SCALE>
bool launchBf16IndexerBwdSparse(hipStream_t stream, const void* index_q, const void* weights, const void* index_k,
                                float* attn_score, const float* index_score, const int* topk_indices, void* dq,
                                void* dw, void* dk, float* dk_float, int* done_count, int batch, int query_length,
                                int key_length, int heads, int head_dim, int selection_width, float sm_scale,
                                float loss_coeff, float grad_loss, bool topk_indices_global,
                                const float* grad_loss_device) {
    return launch_indexer_bwd_sparse<Implementation, WIDTH, NW, DEVICE_SCALE>(stream,
                                                                              index_q,
                                                                              weights,
                                                                              index_k,
                                                                              attn_score,
                                                                              index_score,
                                                                              topk_indices,
                                                                              dq,
                                                                              dw,
                                                                              dk,
                                                                              dk_float,
                                                                              done_count,
                                                                              batch,
                                                                              query_length,
                                                                              key_length,
                                                                              heads,
                                                                              head_dim,
                                                                              selection_width,
                                                                              sm_scale,
                                                                              loss_coeff,
                                                                              grad_loss,
                                                                              topk_indices_global,
                                                                              grad_loss_device);
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, WIDTH, NW, DEVICE_SCALE)                                      \
    template bool launchBf16IndexerBwdSparse<Implementation, WIDTH, NW, DEVICE_SCALE>(hipStream_t stream,       \
                                                                                      const void* index_q,      \
                                                                                      const void* weights,      \
                                                                                      const void* index_k,      \
                                                                                      float* attn_score,        \
                                                                                      const float* index_score, \
                                                                                      const int* topk_indices,  \
                                                                                      void* dq,                 \
                                                                                      void* dw,                 \
                                                                                      void* dk,                 \
                                                                                      float* dk_float,          \
                                                                                      int* done_count,          \
                                                                                      int batch,                \
                                                                                      int query_length,         \
                                                                                      int key_length,           \
                                                                                      int heads,                \
                                                                                      int head_dim,             \
                                                                                      int selection_width,      \
                                                                                      float sm_scale,           \
                                                                                      float loss_coeff,         \
                                                                                      float grad_loss,          \
                                                                                      bool topk_indices_global, \
                                                                                      const float* grad_loss_device);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_0(Implementation, NW, DEVICE_SCALE) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 112, NW, DEVICE_SCALE);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 128, NW, DEVICE_SCALE);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 16, NW, DEVICE_SCALE);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 32, NW, DEVICE_SCALE);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 48, NW, DEVICE_SCALE);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 64, NW, DEVICE_SCALE);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 80, NW, DEVICE_SCALE);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 96, NW, DEVICE_SCALE);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparse, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparse, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparse, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparse, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparse, 3, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparse, 3, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparse, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparse, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAligned, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAligned, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAligned, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAligned, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAligned, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAligned, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAligned, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAligned, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAlignedCast, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAlignedCast, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAlignedCast, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAlignedCast, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAlignedCast, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAlignedCast, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAlignedCast, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseAlignedCast, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScores, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScores, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScores, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScores, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScores, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScores, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScores, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScores, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScoresCast, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScoresCast, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScoresCast, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScoresCast, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScoresCast, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScoresCast, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScoresCast, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseCachedScoresCast, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparseGenericCast, 1, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparseGenericCast, 1, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparseGenericCast, 2, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparseGenericCast, 2, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparseGenericCast, 3, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparseGenericCast, 3, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparseGenericCast, 4, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16IndexerBwdSparseGenericCast, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedBufferCast, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedBufferCast, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedBufferCast, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedBufferCast, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedBufferCast, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedBufferCast, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedBufferCast, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedBufferCast, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedFlatCast, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedFlatCast, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedFlatCast, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedFlatCast, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedFlatCast, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedFlatCast, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedFlatCast, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparsePaddedFlatCast, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWave, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWave, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWave, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWave, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWave, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWave, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWave, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWave, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrderedCsr, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrderedCsr, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrderedCsr, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrderedCsr, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrdered, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrdered, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrdered, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrdered, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrdered, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrdered, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrdered, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseOrdered, 128, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWaveCast, 128, 1, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWaveCast, 128, 1, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWaveCast, 128, 2, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWaveCast, 128, 2, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWaveCast, 128, 3, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWaveCast, 128, 3, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWaveCast, 128, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdSparseTwoWaveCast, 128, 4, true);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_0
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {

template<class C>
__device__ __forceinline__ void dsa_store_from_float(void* dst, size_t index, float value) {
    if constexpr (std::is_same_v<C, __hip_bfloat16>)
        static_cast<C*>(dst)[index] = __float2bfloat16(value);
    else if constexpr (std::is_same_v<C, __half>)
        static_cast<C*>(dst)[index] = __float2half(value);
    else
        static_cast<C*>(dst)[index] = value;
}

// The row hash stores the first position of a key. The sorted link list
// keeps all duplicates in input order; the bitmap skips absent query rows.
constexpr unsigned IdxbSparsePositionMask = (1u << 12) - 1;

__device__ __forceinline__ unsigned idxb_sparse_bucket(unsigned key, unsigned words) {
    return (key * 0x9e3779b1u) >> (__clz(words) + 1);
}

template<int Items, bool Direct = false, bool PackedLinks = false>
__global__ __launch_bounds__(256) void idxb_build_sparse_hash(const int* indices, int* next, unsigned* inverse,
                                                              unsigned* bitmap, int rows, int K, int S, int words,
                                                              int queries_per_batch, int keys_per_batch, bool global) {
    static_assert(!PackedLinks || Direct);
    constexpr int Threads = 256;
    using Sort            = hipcub::BlockRadixSort<unsigned, Threads, Items>;
    __shared__ union {
        typename Sort::TempStorage sort;
        unsigned sorted[Threads * Items];
    } scratch;
    const int row = blockIdx.x, tid = threadIdx.x;
    const size_t base     = size_t(row) * K;
    const int query_words = 1 + (rows - 1) / 32;
    unsigned items[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int slot     = tid * Items + i;
        const int key      = slot < K ? indices[base + slot] : -1;
        const int limit    = global ? S : keys_per_batch;
        const int key_base = global ? 0 : (row / queries_per_batch) * keys_per_batch;
        items[i]           = key >= 0 && key < limit ? ((unsigned(key_base + key) + 1) << 12) | (slot + 1) : UINT32_MAX;
    }
    Sort(scratch.sort).SortBlockedToStriped(items);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Items; ++i) scratch.sorted[i * Threads + tid] = items[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int j         = i * Threads + tid;
        const unsigned item = items[i];
        if (item == UINT32_MAX) continue;
        const unsigned tag           = item & ~IdxbSparsePositionMask;
        const unsigned key           = (item >> 12) - 1;
        const unsigned slot          = (item & IdxbSparsePositionMask) - 1;
        const unsigned after         = j + 1 < K ? scratch.sorted[j + 1] : UINT32_MAX;
        const unsigned next_position = (after & ~IdxbSparsePositionMask) == tag ? after & IdxbSparsePositionMask : 0;
        if (j == 0 || (scratch.sorted[j - 1] & ~IdxbSparsePositionMask) != tag) {
            auto* hash = inverse + size_t(row) * words;
            if constexpr (Direct) {
                // The direct table index identifies the key. Pack the first
                // two slot positions so a unique row needs no next-table read.
                if constexpr (PackedLinks) {
                    hash[key] = (item & IdxbSparsePositionMask) | (next_position << 12);
                } else {
                    hash[key] = item;
                }
            } else {
                unsigned b = idxb_sparse_bucket(key, words);
                while (atomicCAS(hash + b, 0u, item) != 0) b = (b + 1) & (words - 1);
            }
            atomicOr(bitmap + size_t(key) * query_words + row / 32, 1u << (row & 31));
        }
        next[base + slot] = next_position;
    }
}

template<typename C, bool Direct = false>
__global__ void idxb_reduce_sparse_hash(const float* partial, const unsigned* inverse, const int* next,
                                        const unsigned* bitmap, void* dk, float* group_out, int rows, int K, int S,
                                        int D, int words, int groups, int query_chunk, bool swizzled) {
    const int key = blockIdx.x, col = threadIdx.x;
    if (col >= D) return;
    const int first = blockIdx.y * query_chunk, last = min(rows, first + query_chunk);
    const int query_words = 1 + (rows - 1) / 32;
    const auto* selected  = bitmap + size_t(key) * query_words;
    const unsigned tag    = (unsigned(key) + 1) << 12;
    const int pc          = swizzled ? (col & ~15) + (col & 3) * 4 + ((col & 15) / 4) : col;
    float sum             = 0.f;
    for (int word = first / 32; word < (last + 31) / 32; ++word) {
        unsigned pending = selected[word];
        if (word == first / 32) pending &= ~0u << (first & 31);
        if (word == last / 32 && (last & 31)) pending &= (1u << (last & 31)) - 1;
        while (pending) {
            const int row     = word * 32 + __ffs(pending) - 1;
            pending          &= pending - 1;
            const auto* hash  = inverse + size_t(row) * words;
            unsigned packed;
            if constexpr (Direct) {
                packed = hash[key];
            } else {
                unsigned b = idxb_sparse_bucket(key, words);
                packed     = hash[b];
                while (packed && (packed & ~IdxbSparsePositionMask) != tag) {
                    b      = (b + 1) & (words - 1);
                    packed = hash[b];
                }
            }
            const size_t base = size_t(row) * K;
            for (int p = packed & IdxbSparsePositionMask; p; p = next[base + p - 1])
                sum += partial[(base + p - 1) * D + pc];
        }
    }
    if (groups > 1)
        group_out[(size_t(blockIdx.y) * S + key) * D + col] = sum;
    else
        dsa_store_from_float<C>(dk, size_t(key) * D + col, sum);
}

// Each 32-lane subgroup reduces one key. The producer stores the four
// channels belonging to each lane consecutively in the dK slot workspace.
template<bool PackedLinks = false>
__global__ __launch_bounds__(128) void idxb_reduce_sparse_direct_v4(const float4* partial, const unsigned* inverse,
                                                                    const int* next, const unsigned* bitmap,
                                                                    __hip_bfloat16* dk, float* group_out, int rows,
                                                                    int S, int words, int groups, int query_chunk) {
    constexpr int K             = 2048;
    constexpr int lanes_per_key = 32;
    constexpr int vectors_ahead = 4;
    const int key               = blockIdx.x * (128 / lanes_per_key) + threadIdx.x / lanes_per_key;
    const int lane              = threadIdx.x % lanes_per_key;
    if (key >= S) return;

    const int first       = blockIdx.y * query_chunk;
    const int last        = min(rows, first + query_chunk);
    const auto* selected  = bitmap + size_t(key) * (1 + (rows - 1) / 32);
    const auto accumulate = [](float4& sum, const float4 value) {
        sum.x += value.x;
        sum.y += value.y;
        sum.z += value.z;
        sum.w += value.w;
    };
    float4 sum = {};
    for (int word = first / 32; word < (last + 31) / 32; ++word) {
        unsigned pending = selected[word];
        if (word == first / 32) pending &= ~0u << (first & 31);
        if (word == last / 32 && (last & 31)) pending &= (1u << (last & 31)) - 1;
        // Issue independent primary-slot loads before the ordered recurrence.
        // Process each row's duplicate links before adding the next row.
        while (__popc(pending) >= vectors_ahead) {
            size_t slots[vectors_ahead];
            unsigned second_positions[vectors_ahead];
            float4 values[vectors_ahead];
#pragma unroll
            for (int i = 0; i < vectors_ahead; ++i) {
                const int row          = word * 32 + __ffs(pending) - 1;
                pending               &= pending - 1;
                const unsigned packed  = inverse[size_t(row) * words + key];
                slots[i]               = size_t(row) * K + (packed & IdxbSparsePositionMask) - 1;
                if constexpr (PackedLinks) second_positions[i] = packed >> 12;
            }
#pragma unroll
            for (int i = 0; i < vectors_ahead; ++i) values[i] = partial[slots[i] * lanes_per_key + lane];
#pragma unroll
            for (int i = 0; i < vectors_ahead; ++i) {
                accumulate(sum, values[i]);
                const size_t row_base = slots[i] - slots[i] % K;
                const int second      = PackedLinks ? int(second_positions[i]) : next[slots[i]];
                for (int p = second; p; p = next[row_base + p - 1])
                    accumulate(sum, partial[(row_base + p - 1) * lanes_per_key + lane]);
            }
        }
        while (pending) {
            const int row          = word * 32 + __ffs(pending) - 1;
            pending               &= pending - 1;
            const size_t row_base  = size_t(row) * K;
            const unsigned packed  = inverse[size_t(row) * words + key];
            unsigned position      = packed & IdxbSparsePositionMask;
            if constexpr (PackedLinks) {
                accumulate(sum, partial[(row_base + position - 1) * lanes_per_key + lane]);
                position = packed >> 12;
            }
            for (int p = position; p; p = next[row_base + p - 1])
                accumulate(sum, partial[(row_base + p - 1) * lanes_per_key + lane]);
        }
    }
    const size_t col = size_t(key) * 128 + (lane / 4) * 16 + lane % 4;
    if (groups > 1) {
        float* out = group_out + size_t(blockIdx.y) * S * 128 + col;
        out[0]     = sum.x;
        out[4]     = sum.y;
        out[8]     = sum.z;
        out[12]    = sum.w;
    } else {
        dk[col]      = __float2bfloat16(sum.x);
        dk[col + 4]  = __float2bfloat16(sum.y);
        dk[col + 8]  = __float2bfloat16(sum.z);
        dk[col + 12] = __float2bfloat16(sum.w);
    }
}

static __global__ __launch_bounds__(256, 1) void idxb_reduce_sparse_compact_ds(const bf16* ds, const uint64_t* packed_q,
                                                                               const unsigned* inverse, const int* next,
                                                                               const unsigned* bitmap, float* groups,
                                                                               int rows, int keys, int words,
                                                                               int query_chunk, float scale) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    using Accumulator            = DUFragment<accumulator, 16, 16, 16, float>;
    using ScoreOperand           = DUFragment<matrix_a, 16, 16, 16, hbf16, row_major>;
    using QueryOperand           = DUFragment<matrix_b, 16, 16, 16, hbf16, row_major>;
    constexpr int slots          = 2048;
    constexpr int key_tiles      = 4;
    constexpr int keys_per_block = key_tiles * 16;
    constexpr int ds_stride      = 40;
    const int tid                = threadIdx.x;
    const int lane               = tid & 63;
    const int wave               = tid >> 6;
    const int r                  = lane & 15;
    const int g                  = lane >> 4;
    const int row_key            = tid / 4;
    const int key_base           = blockIdx.x * keys_per_block;
    const int key                = key_base + row_key;
    const int first              = blockIdx.y * query_chunk;
    const int last               = min(rows, first + query_chunk);
    const int query_words        = (rows + 31) / 32;
    __shared__ unsigned row_mask;
    __shared__ unsigned positions[keys_per_block];
    __shared__ __align__(16) bf16 stage[keys_per_block * ds_stride];
    Accumulator sums[key_tiles][2];
#    pragma unroll
    for (int tile = 0; tile < key_tiles; ++tile)
        for (int d = 0; d < 2; ++d) du_fill_fragment(sums[tile][d], 0.0f);

    for (int word = first / 32; word < (last + 31) / 32; ++word) {
        if (wave == 0) {
            unsigned mask = bitmap[size_t(key_base + lane) * query_words + word];
#    pragma unroll
            for (int offset = 32; offset > 0; offset >>= 1) mask |= __shfl_xor(mask, offset, 64);
            if (lane == 0) row_mask = mask;
        }
        __syncthreads();
        unsigned pending = row_mask;
        if (word == first / 32) pending &= ~0u << (first & 31);
        if (word == last / 32 && (last & 31)) pending &= (1u << (last & 31)) - 1;
        while (pending) {
            const int row           = word * 32 + __ffs(pending) - 1;
            pending                &= pending - 1;
            const size_t row_slots  = size_t(row) * slots;
            const unsigned entry    = inverse[size_t(row) * words + key];
            unsigned position       = entry & IdxbSparsePositionMask;
            unsigned second         = entry >> 12;

            QueryOperand q_tile[2][2];
#    pragma unroll
            for (int d = 0; d < 2; ++d) {
                const int dc = wave + 4 * d;
#    pragma unroll
                for (int hc = 0; hc < 2; ++hc) {
                    const auto offset                             = ((size_t(row) * 8 + dc) * 2 + hc) * 64 + lane;
                    *reinterpret_cast<uint64_t*>(q_tile[d][hc].x) = packed_q[offset];
                }
            }
            while (true) {
                const int head_packet = (tid & 3) * 8;
                const auto packet =
                    position ? *reinterpret_cast<const uint4*>(ds + (row_slots + position - 1) * 32 + head_packet)
                             : uint4{};
                *reinterpret_cast<uint4*>(stage + row_key * ds_stride + head_packet) = packet;
                if ((tid & 3) == 0) positions[row_key] = position;
                const bool has_duplicate = __syncthreads_or(second != 0);
#    pragma unroll
                for (int tile = 0; tile < key_tiles; ++tile) {
                    ScoreOperand ds_tile[2];
                    const auto* row_ds                         = stage + (tile * 16 + r) * ds_stride + g * 4;
                    *reinterpret_cast<uint64_t*>(ds_tile[0].x) = *reinterpret_cast<const uint64_t*>(row_ds);
                    *reinterpret_cast<uint64_t*>(ds_tile[1].x) = *reinterpret_cast<const uint64_t*>(row_ds + 16);
#    pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        Accumulator product;
                        du_fill_fragment(product, 0.0f);
                        du_mma_sync(product, ds_tile[0], q_tile[d][0], product);
                        du_mma_sync(product, ds_tile[1], q_tile[d][1], product);
                        if (positions[tile * 16 + r]) {
#    pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float contribution = scale * product.x[i];
                                // Keep the R9 multiplication rounded before the separate sum.
                                asm("" : "+v"(contribution));
                                sums[tile][d].x[i] += contribution;
                            }
                        }
                    }
                }
                __syncthreads();
                if (!has_duplicate) break;
                position = second;
                second   = position ? next[row_slots + position - 1] : 0;
            }
        }
        __syncthreads();
    }

#    pragma unroll
    for (int tile = 0; tile < key_tiles; ++tile) {
        float* row_out = groups + (size_t(blockIdx.y) * keys + key_base + tile * 16 + r) * 128;
#    pragma unroll
        for (int d = 0; d < 2; ++d) {
            const int dc = wave + 4 * d;
#    pragma unroll
            for (int i = 0; i < 4; ++i) row_out[dc * 16 + g + i * 4] = sums[tile][d].x[i];
        }
    }
#endif
}

__global__ void sparseSortedEntries(const int* indices, unsigned* keys, unsigned* slots, int entries, int width,
                                    int queries_per_batch, int keys_per_batch, int total_keys, bool global) {
    for (size_t i  = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(entries);
         i        += size_t(gridDim.x) * blockDim.x) {
        const int index = indices[i];
        const int limit = global ? total_keys : keys_per_batch;
        const int base  = global ? 0 : static_cast<int>(i / width / queries_per_batch) * keys_per_batch;
        keys[i]         = index >= 0 && index < limit ? base + index : total_keys;
        slots[i]        = static_cast<unsigned>(i);
    }
}

__device__ int lowerSlot(const unsigned* values, int first, int last, unsigned target) {
    while (first < last) {
        const int pivot = first + (last - first) / 2;
        if (values[pivot] < target)
            first = pivot + 1;
        else
            last = pivot;
    }
    return first;
}

__global__ void sparseSortedOffsets(const unsigned* sorted_keys, unsigned* offsets, int entries, int keys) {
    for (size_t key  = size_t(blockIdx.x) * blockDim.x + threadIdx.x; key <= size_t(keys);
         key        += size_t(gridDim.x) * blockDim.x) {
        offsets[key] = lowerSlot(sorted_keys, 0, entries, static_cast<unsigned>(key));
    }
}

template<class C>
__global__ void reduceSparseSortedSlots(const float* partial, const unsigned* sorted_slots, const unsigned* offsets,
                                        void* dk, float* group_out, int rows, int width, int keys, int dim, int groups,
                                        int query_chunk, bool swizzled) {
    const int key = blockIdx.x, col = threadIdx.x;
    if (col >= dim) return;
    int first = offsets[key], last = offsets[key + 1];
    if (groups > 1) {
        const int q_start = blockIdx.y * query_chunk;
        const int q_end   = min(rows, q_start + query_chunk);
        first             = lowerSlot(sorted_slots, first, last, q_start * width);
        last              = lowerSlot(sorted_slots, first, last, q_end * width);
    }

    const int pc = swizzled ? (col & ~15) + (col & 3) * 4 + ((col & 15) / 4) : col;
    float sum    = 0.f;
    for (int i = first; i < last; ++i) sum += partial[size_t(sorted_slots[i]) * dim + pc];
    const size_t element = size_t(key) * dim + col;
    if (groups > 1)
        group_out[size_t(blockIdx.y) * keys * dim + element] = sum;
    else
        dsa_store_from_float<C>(dk, element, sum);
}

template<class C>
__global__ void castSparseGroups(const float* partial, void* dk, size_t elements, int groups) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements; i += size_t(gridDim.x) * blockDim.x) {
        float sum = 0.0f;
        for (int g = 0; g < groups; ++g) sum += partial[size_t(g) * elements + i];
        dsa_store_from_float<C>(dk, i, sum);
    }
}

void checkHip(hipError_t status) {
    if (status != hipSuccess) {
        FTRAIN_THROW(
            FTRAIN_STATUS_INTERNAL_ERROR, "ordered sparse hash HIP call failed: %s", hipGetErrorString(status));
    }
}

}  // namespace

std::size_t sparseIndexerSortWorkspace(int slots, int keys) {
    const int key_bits = 32 - __builtin_clz(static_cast<unsigned>(keys));
    hipcub::DoubleBuffer<unsigned> key_buffers(nullptr, nullptr);
    hipcub::DoubleBuffer<unsigned> slot_buffers(nullptr, nullptr);
    std::size_t bytes = 0;
    checkHip(
        hipcub::DeviceRadixSort::SortPairs(nullptr, bytes, key_buffers, slot_buffers, slots, 0, key_bits, nullptr));
    return bytes;
}

bool useCompactSparseIndexerWorkspace(const SparseIndexerHashArgs& a, FTrainDataType type,
                                      const SparseIndexerHashWorkspace& layout) {
    if (layout.sorted || type != FTRAIN_DATA_TYPE_BF16 || a.dim != 128 || a.width != 2048 || a.heads != 32 ||
        a.batches != 1 || a.rows != 4096 || a.keys != 4096 || a.keys > layout.row_words || layout.groups <= 1)
        return false;
    const auto architecture = ordered_sparse_arch();
    return architecture == OrderedSparseArch::Gfx936 || architecture == OrderedSparseArch::Gfx938;
}

void launchSparseIndexerOrderedHash(hipStream_t handle, const SparseIndexerHashArgs& a, FTrainDataType type,
                                    const SparseIndexerHashWorkspace& layout, void* memory) {
    const auto stream = reinterpret_cast<hipStream_t>(handle);
    if (layout.compact_partial) {
        constexpr auto alignment = SparseIndexerHashWorkspace::compact_alignment;
        static_assert(alignment >= alignof(float4));
        const auto address = reinterpret_cast<std::uintptr_t>(memory);
        memory             = reinterpret_cast<void*>((address + alignment - 1) & ~std::uintptr_t(alignment - 1));
    }
    auto* partial             = static_cast<float*>(memory);
    auto* groups              = partial + layout.partial_elements;
    const size_t key_elements = size_t(a.keys) * a.dim;
    auto* keys_workspace = reinterpret_cast<unsigned*>(groups + (layout.groups > 1 ? layout.groups * key_elements : 0));
    const unsigned* sorted_slots = nullptr;
    unsigned* offsets            = nullptr;
    const unsigned* hash         = nullptr;
    const unsigned* bitmap       = nullptr;
    const int* next              = nullptr;
    // The GLM K2048 workspace has one inverse-table word per key. Direct
    // lookup keeps the same bitmap, duplicate links and FP32 sum order.
    const auto architecture    = ordered_sparse_arch();
    const bool direct_geometry = !layout.sorted && type == FTRAIN_DATA_TYPE_BF16 && a.dim == 128 && a.width == 2048 &&
                                 a.keys <= layout.row_words;
    const bool vector_reduce = direct_geometry && reinterpret_cast<uintptr_t>(partial) % alignof(float4) == 0 &&
                               (architecture == OrderedSparseArch::Gfx936 || architecture == OrderedSparseArch::Gfx938);
    const bool direct     = vector_reduce || (direct_geometry && architecture == OrderedSparseArch::Gfx938);
    const bool compact_ds = layout.compact_partial || (vector_reduce && a.heads == 32 && a.batches == 1 &&
                                                       a.rows == 4096 && a.keys == 4096 && layout.groups > 1);
    const bool packed_links =
        compact_ds || (vector_reduce && a.heads == 32 && architecture == OrderedSparseArch::Gfx938);
    if (layout.sorted) {
        const int entries        = static_cast<int>(layout.slots);
        auto* other_keys         = keys_workspace + layout.slots;
        auto* slots              = other_keys + layout.slots;
        auto* other_slots        = slots + layout.slots;
        offsets                  = other_slots + layout.slots;
        const auto after_offsets = reinterpret_cast<std::uintptr_t>(offsets + a.keys + 1);
        auto* temporary          = reinterpret_cast<void*>((after_offsets + 255) & ~std::uintptr_t(255));
        hipcub::DoubleBuffer<unsigned> key_buffers(keys_workspace, other_keys);
        hipcub::DoubleBuffer<unsigned> slot_buffers(slots, other_slots);
        const int key_bits     = 32 - __builtin_clz(static_cast<unsigned>(a.keys));
        const auto slot_blocks = std::min<size_t>(4096, (layout.slots + 255) / 256);
        hipLaunchKernelGGL(sparseSortedEntries,
                           dim3(slot_blocks),
                           256,
                           0,
                           stream,
                           a.indices,
                           keys_workspace,
                           slots,
                           entries,
                           a.width,
                           a.queries_per_batch,
                           a.keys_per_batch,
                           a.keys,
                           a.global);
        checkHip(hipGetLastError());
        auto sort_bytes = layout.sort_bytes;
        checkHip(hipcub::DeviceRadixSort::SortPairs(
            temporary, sort_bytes, key_buffers, slot_buffers, entries, 0, key_bits, stream));
        sorted_slots = slot_buffers.Current();
        hipLaunchKernelGGL(sparseSortedOffsets,
                           dim3(std::min(4096, (a.keys + 256) / 256)),
                           256,
                           0,
                           stream,
                           key_buffers.Current(),
                           offsets,
                           entries,
                           a.keys);
    } else {
        auto* hash_out   = keys_workspace;
        auto* bitmap_out = hash_out + layout.hash_elements;
        auto* next_out   = reinterpret_cast<int*>(bitmap_out + layout.bitmap_elements);
        hash             = hash_out;
        bitmap           = bitmap_out;
        next             = next_out;
        checkHip(
            hipMemsetAsync(hash_out, 0, (layout.hash_elements + layout.bitmap_elements) * sizeof(unsigned), stream));
        const auto build = [&](auto count) {
            hipLaunchKernelGGL((idxb_build_sparse_hash<decltype(count)::value>),
                               dim3(a.rows),
                               256,
                               0,
                               stream,
                               a.indices,
                               next_out,
                               hash_out,
                               bitmap_out,
                               a.rows,
                               a.width,
                               a.keys,
                               layout.row_words,
                               a.queries_per_batch,
                               a.keys_per_batch,
                               a.global);
        };
        if (packed_links) {
            hipLaunchKernelGGL((idxb_build_sparse_hash<8, true, true>),
                               dim3(a.rows),
                               256,
                               0,
                               stream,
                               a.indices,
                               next_out,
                               hash_out,
                               bitmap_out,
                               a.rows,
                               a.width,
                               a.keys,
                               layout.row_words,
                               a.queries_per_batch,
                               a.keys_per_batch,
                               a.global);
        } else if (direct) {
            hipLaunchKernelGGL((idxb_build_sparse_hash<8, true>),
                               dim3(a.rows),
                               256,
                               0,
                               stream,
                               a.indices,
                               next_out,
                               hash_out,
                               bitmap_out,
                               a.rows,
                               a.width,
                               a.keys,
                               layout.row_words,
                               a.queries_per_batch,
                               a.keys_per_batch,
                               a.global);
        } else if (a.width <= 256)
            build(std::integral_constant<int, 1>{});
        else if (a.width <= 512)
            build(std::integral_constant<int, 2>{});
        else if (a.width <= 1024)
            build(std::integral_constant<int, 4>{});
        else
            build(std::integral_constant<int, 8>{});
    }
    checkHip(hipGetLastError());

    const int query_chunk = 1 + (a.rows - 1) / layout.groups;
    const auto reduce     = [&](auto tag) {
        using C             = decltype(tag);
        constexpr bool bf16 = std::is_same_v<C, __hip_bfloat16>;
        const bool swizzled = bf16 && a.dim == 128;
        if (layout.sorted) {
            hipLaunchKernelGGL((reduceSparseSortedSlots<C>),
                               dim3(a.keys, layout.groups),
                               128,
                               0,
                               stream,
                               partial,
                               sorted_slots,
                               offsets,
                               a.dk,
                               groups,
                               a.rows,
                               a.width,
                               a.keys,
                               a.dim,
                               layout.groups,
                               query_chunk,
                               swizzled);
        } else if (compact_ds) {
            const auto* ds       = reinterpret_cast<const uint16_t*>(partial);
            const auto* q_packed = reinterpret_cast<const uint64_t*>(ds + size_t(a.rows) * a.width * 32);
            hipLaunchKernelGGL(idxb_reduce_sparse_compact_ds,
                               dim3(a.keys / 64, layout.groups),
                               256,
                               0,
                               stream,
                               ds,
                               q_packed,
                               hash,
                               next,
                               bitmap,
                               groups,
                               a.rows,
                               a.keys,
                               layout.row_words,
                               query_chunk,
                               a.scale);
        } else if (packed_links) {
            hipLaunchKernelGGL((idxb_reduce_sparse_direct_v4<true>),
                               dim3((a.keys + 3) / 4, layout.groups),
                               128,
                               0,
                               stream,
                               reinterpret_cast<const float4*>(partial),
                               hash,
                               next,
                               bitmap,
                               static_cast<__hip_bfloat16*>(a.dk),
                               groups,
                               a.rows,
                               a.keys,
                               layout.row_words,
                               layout.groups,
                               query_chunk);
        } else if (vector_reduce) {
            hipLaunchKernelGGL((idxb_reduce_sparse_direct_v4<>),
                               dim3((a.keys + 3) / 4, layout.groups),
                               128,
                               0,
                               stream,
                               reinterpret_cast<const float4*>(partial),
                               hash,
                               next,
                               bitmap,
                               static_cast<__hip_bfloat16*>(a.dk),
                               groups,
                               a.rows,
                               a.keys,
                               layout.row_words,
                               layout.groups,
                               query_chunk);
        } else if (direct) {
            hipLaunchKernelGGL((idxb_reduce_sparse_hash<C, true>),
                               dim3(a.keys, layout.groups),
                               128,
                               0,
                               stream,
                               partial,
                               hash,
                               next,
                               bitmap,
                               a.dk,
                               groups,
                               a.rows,
                               a.width,
                               a.keys,
                               a.dim,
                               layout.row_words,
                               layout.groups,
                               query_chunk,
                               swizzled);
        } else {
            hipLaunchKernelGGL((idxb_reduce_sparse_hash<C>),
                               dim3(a.keys, layout.groups),
                               128,
                               0,
                               stream,
                               partial,
                               hash,
                               next,
                               bitmap,
                               a.dk,
                               groups,
                               a.rows,
                               a.width,
                               a.keys,
                               a.dim,
                               layout.row_words,
                               layout.groups,
                               query_chunk,
                               swizzled);
        }
        if (layout.groups > 1) {
            hipLaunchKernelGGL((castSparseGroups<C>),
                               dim3(std::min<size_t>(4096, (key_elements + 255) / 256)),
                               256,
                               0,
                               stream,
                               groups,
                               a.dk,
                               key_elements,
                               layout.groups);
        }
    };
    switch (type) {
        case FTRAIN_DATA_TYPE_BF16:
            launch_bf16_indexer_bwd_sparse_ordered_slots(handle, a, partial, compact_ds);
            reduce(__hip_bfloat16{});
            break;
        case FTRAIN_DATA_TYPE_FP16:
            launchFp16IndexerBwdSparseOrderedSlots(handle, a, partial, layout.shared_bytes);
            reduce(__half{});
            break;
        case FTRAIN_DATA_TYPE_FP32:
            launchFp32IndexerBwdSparseOrderedSlots(handle, a, partial, layout.shared_bytes);
            reduce(float{});
            break;
        default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "invalid ordered sparse hash compute type");
    }
    checkHip(hipGetLastError());
}

}  // namespace dsa
}  // namespace ftrain
