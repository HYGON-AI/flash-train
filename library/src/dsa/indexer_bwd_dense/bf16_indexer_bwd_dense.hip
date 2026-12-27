// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Wide backward uses HIP warp synchronization intrinsics.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/indexer_bwd_dense/bf16_indexer_bwd_dense.hpp"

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

using ftrain::dsa::DenseIndexerGradLoss;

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

__device__ __forceinline__ static float idxb_dense_loss_sum(const float* target, float target_norm, const float* logits,
                                                            float logsumexp, float* reduction, int valid, float scale) {
    const float eps = expf(-100.0f);
    float local     = 0.0f;
    if (threadIdx.x < 128) {
        for (int i = threadIdx.x; i < valid; i += 128) {
            const float t          = target[i] / (target_norm + 1e-10f);
            const float effective  = t < eps ? eps : t;
            const float gate       = logits[i] - logsumexp >= -100.0f ? 1.0f : 0.0f;
            local                 += -effective * gate * scale;
        }
        for (int offset = 16; offset; offset >>= 1) local += __shfl_down(local, offset, 32);
        if ((threadIdx.x & 31) == 0) reduction[threadIdx.x >> 5] = local;
    }
    __syncthreads();
    return reduction[0] + reduction[1] + reduction[2] + reduction[3];
}

__device__ __forceinline__ static float idxb_dense_loss_cell(float target, float target_norm, float log_p, float sum,
                                                             float scale) {
    const float t         = target / (target_norm + 1e-10f);
    const float eps       = expf(-100.0f);
    const float effective = t < eps ? eps : t;
    const float gate      = log_p >= -100.0f ? 1.0f : 0.0f;
    return -effective * gate * scale - expf(log_p) * sum;
}

template<bool CheckRange = false>
__device__ __forceinline__ static bool dsa_dense_score_grad(const float* target, float target_norm, float* logits,
                                                            float logsumexp, float* score, float* reduction,
                                                            int columns, int valid, float scale) {
    bool out_of_range = false;
    const float sum   = idxb_dense_loss_sum(target, target_norm, logits, logsumexp, reduction, valid, scale);
    for (int i = threadIdx.x; i < columns; i += blockDim.x) {
        float value = 0.0f;
        if (i < valid) { value = idxb_dense_loss_cell(target[i], target_norm, logits[i] - logsumexp, sum, scale); }
        if constexpr (CheckRange) {
            // All NaN and infinity encodings exceed the positive threshold.
            out_of_range |= (__float_as_uint(value) & 0x7fffffffu) > __float_as_uint(.01f);
        }
        score[i]  = value;
        logits[i] = value;
    }
    if constexpr (!CheckRange) __syncthreads();
    return out_of_range;
}

#define DENSE_CHUNK 32
#define DENSE_THREADS 256
#define DENSE_DCHUNK 128

struct ThdRowMeta {
    int batch_id;    // segment (batch) index owning this row
    int pos_in_seq;  // row position inside its segment
    int kv_offset;   // first packed KV row of the segment
    int seqlen_kv;   // number of packed KV rows of the segment
};

__device__ __forceinline__ static int thd_batch_of_row(const int* __restrict__ cu_seqlens_q, int n_seqs, int row) {
    int lo = 0, hi = n_seqs;  // invariant: cu[lo] <= row < cu[hi]
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens_q[mid] <= row)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

__device__ __forceinline__ static ThdRowMeta thd_row_meta(const int* __restrict__ cu_seqlens_q,
                                                          const int* __restrict__ cu_seqlens_kv, int n_seqs, int row,
                                                          int total_k) {
    ThdRowMeta m;
    m.batch_id   = thd_batch_of_row(cu_seqlens_q, n_seqs, row);
    const int qs = cu_seqlens_q[m.batch_id], qe = cu_seqlens_q[m.batch_id + 1];
    const int ks = cu_seqlens_kv[m.batch_id], ke = cu_seqlens_kv[m.batch_id + 1];
    const bool valid = qs >= 0 && qs <= row && row < qe && ks >= 0 && ks <= ke && ke <= total_k;
    m.pos_in_seq     = valid ? row - qs : 0;
    m.kv_offset      = valid ? ks : 0;
    m.seqlen_kv      = valid ? ke - ks : 0;
    return m;
}

__device__ __forceinline__ static int thd_col_limit(const ThdRowMeta& m, int ratio) {
    int lim = (int)(((int64_t)m.pos_in_seq + 1) / ratio);
    if (lim > m.seqlen_kv) lim = m.seqlen_kv;
    return lim;
}

__device__ __forceinline__ static int thd_col_limit(const ThdRowMeta& m, int ratio,
                                                    const int* __restrict__ q_causal_offsets) {
    const int offset = q_causal_offsets == nullptr ? 0 : q_causal_offsets[m.batch_id];
    int64_t lim      = ((int64_t)offset + m.pos_in_seq + 1) / ratio;
    if (lim < 0) lim = 0;
    if (lim > m.seqlen_kv) lim = m.seqlen_kv;
    return lim;
}

// Adapted from fused_dsa/hip_dsa/kernels/indexer_bwd.hip.

typedef uint16_t bf16;

#define IDXB_CHUNK 16  // 16-key chunk: half the K arena -> more CTAs/CU
#define IDXB_THREADS 256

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

#if FTRAIN_DSA_SUPPORTED_DEVICE

using namespace du::dumma;
typedef __hip_bfloat16 hbf16;

#else  // no MMAC intrinsics on this arch

#endif

#if FTRAIN_DSA_SUPPORTED_DEVICE
#    if defined(__gfx92a__)
template<typename Vec4>
__device__ __forceinline__ static void idxb_atomic_add_contiguous(float* dst, Vec4 value) {
#        pragma unroll
    for (int element = 0; element < 4; ++element) atomicAdd(dst + element, value[element]);
}
#    endif

using dm_floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;

__device__ __forceinline__ static void dm_atomic_add_mmac_row(float* row16, int g, float x0, float x1, float x2,
                                                              float x3) {
#    if defined(__gfx92a__)
    float* dst = row16 + g;
    atomicAdd(dst, x0);
    atomicAdd(dst + 4, x1);
    atomicAdd(dst + 8, x2);
    atomicAdd(dst + 12, x3);
#    else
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
    dm_floatx4 v;
    v[0] = (g & 2) ? q2 : y0;
    v[1] = (g & 2) ? q3 : y1;
    v[2] = (g & 2) ? y2 : q0;
    v[3] = (g & 2) ? y3 : q1;
    __builtin_amdgcn_global_atomic_fadd_v4f32((dm_floatx4*)(row16 + 4 * g), v);
#    endif
}

__device__ __forceinline__ static void dm_load_k_from(hbf16* k_lds, const bf16* __restrict__ krow, int chunk, int ck,
                                                      int D, int KLD) {
    for (int u = threadIdx.x; u < ck * (D / 8); u += IDXB_THREADS) {
        int n             = u / (D / 8);
        int d8            = u % (D / 8);
        const bf16* src   = krow + (size_t)(chunk + n) * D + d8 * 8;
        bf16* dst         = (bf16*)(k_lds + (size_t)n * KLD + d8 * 8);
        ((float2*)dst)[0] = ((const float2*)src)[0];
        ((float2*)dst)[1] = ((const float2*)src)[1];
    }
}

template<int D, bool Ordered = false, bool NormFallback = false, bool StoreRowPartials = false>
static __global__ void __launch_bounds__(IDXB_THREADS)
    dense_indexer_bwd_fused_kernel(const bf16* __restrict__ q,            // BSHD: (B, Sq, Hq, D); THD: (total_q, Hq, D)
                                   const bf16* __restrict__ w,            // (rows, Hq)
                                   const bf16* __restrict__ k,            // BSHD: (B, Sk, D);  THD: (total_k, D)
                                   const float* __restrict__ attn_score,  // (rows, score_stride), read-only
                                   const float* __restrict__ attn_l1norm,  // (rows,)
                                   float* __restrict__ index_score,        // (rows, score_stride) IN-PLACE:
                                                                           // overwritten with grad_signal (cuDNN
                                                                           // dense contract, PredictRaw).
                                   const float* __restrict__ index_lse,    // supplied FP32 normalization
                                   bf16* __restrict__ dq,                  // (rows, Hq, D)
                                   bf16* __restrict__ dw,                  // (rows, Hq)
                                   float* __restrict__ dk_float,           // (dk_rows_total, D) f32, zeroed by caller
                                   bf16* __restrict__ dk,                  // (dk_rows_total, D) bf16 output
                                   int* __restrict__ done_count,           // zeroed by caller; last-block cast sync
                                   const int* __restrict__ cu_q,           // THD: (n_seqs + 1); NULL for BSHD
                                   const int* __restrict__ cu_kv,          // THD: (n_seqs + 1); NULL for BSHD
                                   const int* __restrict__ q_causal_offsets,  // THD: (n_seqs), optional
                                   int rows, int Sq, int Sk, int Hq, int D_rt, int n_seqs, int ratio, float sm_scale,
                                   float loss_coeff, DenseIndexerGradLoss grad_loss, int score_stride,
                                   int dk_rows_total) {
    constexpr bool PACK_DQ = D % 32 == 0;
    constexpr int nd       = D / 16;  // d-tiles (8 for D=128)
    constexpr int KLD      = D + 8;
    constexpr int ALDS     = IDXB_CHUNK + 2;
    // dk d-column split: when D divides into four 16-col tile groups
    // (D=64/128), each warp owns D/4 columns, so every (k, d) element is
    // flushed to the global dk accumulator exactly once per block instead
    // of once per head-warp (4x fewer global dk atomics).  dq keeps the
    // full D per warp (see pass 2).
    constexpr bool dsplit = (nd % 4) == 0;
    constexpr int ndq     = dsplit ? nd / 4 : nd;  // d-tiles per warp for dk
    (void)D_rt;
    const int row = blockIdx.x;
    if constexpr (NormFallback) {
        const float norm = attn_l1norm[row];
        if (isfinite(norm) && norm > 1e-10f) return;
    }
    const int lane   = threadIdx.x & 63;
    const int warp   = threadIdx.x >> 6;
    const int g      = lane >> 4;
    const int r      = lane & 15;
    const int Hq_pad = (Hq + 15) & ~15;
    const int r0     = warp * 16;
    const int h      = r0 + r;
    static_assert(!Ordered || D == 128);
    const int d0 = dsplit ? (warp * ndq) * 16 : 0;  // this warp's d-column base

    int kv_offset = 0;
    int col_limit = 0;
    if (cu_q != nullptr) {
        ThdRowMeta m = thd_row_meta(cu_q, cu_kv, n_seqs, row, dk_rows_total);
        kv_offset    = m.kv_offset;
        col_limit    = thd_col_limit(m, ratio, q_causal_offsets);
    } else {
        const int sq = row % Sq;
        kv_offset    = (row / Sq) * Sk;
        col_limit    = (sq + 1) / ratio;
        if (col_limit > Sk) col_limit = Sk;
    }
    if (col_limit > score_stride) col_limit = score_stride;
    const int n_valid = col_limit;
    const bf16* krow  = k + (size_t)kv_offset * D;

    extern __shared__ char smem_raw[];
    hbf16* k_lds = (hbf16*)smem_raw;                            // [IDXB_CHUNK][KLD]
    float* score = (float*)(k_lds + (size_t)IDXB_CHUNK * KLD);  // [Sk]
    float* red   = score + Sk;                                  // [IDXB_THREADS]
    hbf16* a_lds = (hbf16*)(red + IDXB_THREADS);                // [Hq_pad][ALDS]

    const float w_h = (h < Hq) ? bf16_to_float(w[(size_t)row * Hq + h]) : 0.0f;

    // Cache Q fragments for the per-head scores and this warp's dK slice.
    constexpr int hgmax = dsplit ? 4 : 1;  // head-groups contracted by dk
    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> af[nd];
    // bf[hg][dc]: Q fragments (head-group hg, this warp's d-tile dc) for the
    // dk MMAs.  With the d-split every warp must contract ALL head groups
    // (dk[k, d] sums over every h), so all valid groups are hoisted.
    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bf[hgmax][ndq];
    // Q fragments are loaded per-lane with rows past Hq clamped to row Hq-1
    // and zeroed: a plain du_load_matrix_sync of a 16-row fragment would
    // read past the head block (out-of-bounds at the last query row) and
    // feed stale/NaN data into the dk contraction (0 * stale = NaN).
    const int h_lane = r0 + (lane & 15);
    const int qrow_h = (h_lane < Hq) ? h_lane : (Hq - 1);
    if (r0 < Hq) {
        const hbf16* qrow = (const hbf16*)(q + (size_t)row * Hq * D + (size_t)qrow_h * D);
#    pragma unroll
        for (int kk = 0; kk < nd; kk++) {
            *(uint64_t*)&af[kk].x[0] = *(const uint64_t*)(qrow + kk * 16 + (g << 2));
            if (h_lane >= Hq) af[kk].x[0] = af[kk].x[1] = af[kk].x[2] = af[kk].x[3] = hbf16(0);
        }
    }
    // bf[] is consumed by the dk MMAs of EVERY warp (each warp owns a d
    // slice), including phantom-head warps, so hoist it unconditionally
    // (rows past Hq clamped + zeroed, same as af[]).
    if constexpr (!Ordered) {
#    pragma unroll
        for (int hg = 0; hg < hgmax; hg++) {
            const int hrow = dsplit ? hg * 16 : r0;
            if (hrow < Hq) {
                const int fr    = hrow + (g << 2);
                const hbf16* qh = (const hbf16*)(q + ((size_t)row * Hq + (size_t)hrow) * D + (size_t)(d0 + r));
#    pragma unroll
                for (int kk = 0; kk < ndq; kk++) {
                    const hbf16* qc = qh + kk * 16;
                    bf[hg][kk].x[0] = (fr < Hq) ? qc[(size_t)(g << 2) * D] : hbf16(0);
                    bf[hg][kk].x[1] = (fr + 1 < Hq) ? qc[((size_t)(g << 2) + 1) * D] : hbf16(0);
                    bf[hg][kk].x[2] = (fr + 2 < Hq) ? qc[((size_t)(g << 2) + 2) * D] : hbf16(0);
                    bf[hg][kk].x[3] = (fr + 3 < Hq) ? qc[((size_t)(g << 2) + 3) * D] : hbf16(0);
                }
            }
        }
    }

    for (int i = threadIdx.x; i < Sk; i += IDXB_THREADS) score[i] = 0.0f;
    // Zero k_lds once at kernel start: partial tail chunks leave rows beyond
    // ck untouched, and both MMA passes read all 16 rows of a B fragment.
    // Stale LDS (e.g. an INF/NaN bit pattern left by a previous kernel)
    // would turn 0 * stale into NaN and poison dq/dk accumulators.
    for (int i = threadIdx.x; i < IDXB_CHUNK * KLD; i += IDXB_THREADS) k_lds[i] = hbf16(0);
    // Zero a_lds with ALL threads: phantom-head rows (h >= Hq, e.g. H=8 with
    // Hq_pad=16) are never written by the per-chunk A build, but the dk MMAs
    // contract over all 16 rows of the A fragment.  Stale phantom rows (an
    // INF/NaN bit pattern left by a previous kernel) would corrupt every dk
    // column; dq is row-independent and would stay clean, masking the bug.
    for (int i = threadIdx.x; i < Hq_pad * ALDS; i += IDXB_THREADS) a_lds[i] = hbf16(0);
    __syncthreads();

    dsa_dense_score_grad(attn_score + (size_t)row * score_stride,
                         attn_l1norm[row],
                         index_score + (size_t)row * score_stride,
                         index_lse[row],
                         score,
                         red,
                         Sk,
                         n_valid,
                         (loss_coeff / (float)rows) * (grad_loss.device ? *grad_loss.device : grad_loss.host));

    // ---- Per-head ReLU derivative, dW, dQ and dK per K chunk.
    // dq keeps the full D per warp (each (h, d) element belongs to the warp
    // owning head h); only dk is d-split across warps (its partials over
    // disjoint d-slices are flushed once per (k, d) element).
    DUFragment<accumulator, 16, 16, 16, float> dqacc[nd];
    DUFragment<accumulator, 16, 16, 16, float> dkacc[ndq];
#    pragma unroll
    for (int dc = 0; dc < nd; dc++) du_fill_fragment(dqacc[dc], 0.0f);
#    pragma unroll
    for (int dc = 0; dc < ndq; dc++) du_fill_fragment(dkacc[dc], 0.0f);
    float my_dw = 0.0f;

    for (int chunk = 0; chunk < col_limit; chunk += IDXB_CHUNK) {
        int ck = col_limit - chunk;
        if (ck > IDXB_CHUNK) ck = IDXB_CHUNK;
        const int ntiles = (ck + 15) >> 4;

        dm_load_k_from(k_lds, krow, chunk, ck, D, KLD);
        __syncthreads();

        // Recompute the per-head scores for this chunk.
        constexpr int MAXT2 = IDXB_CHUNK / 16;
        DUFragment<accumulator, 16, 16, 16, float> acc[MAXT2];
#    pragma unroll
        for (int nt = 0; nt < MAXT2; nt++) {
            if (nt < ntiles) du_fill_fragment(acc[nt], 0.0f);
        }
        for (int kk = 0; kk < nd; kk++) {
#    pragma unroll
            for (int nt = 0; nt < MAXT2; nt++) {
                if (nt < ntiles) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr;
                    du_load_matrix_sync(bfr, k_lds + (size_t)(nt * 16) * KLD + kk * 16, KLD);
                    if (r0 < Hq) du_mma_sync(acc[nt], af[kk], bfr, acc[nt]);
                }
            }
        }

        // Build the bf16 A tile (head-major LDS: a_lds[h * ALDS + k]) and
        // accumulate the dw partial.  acc.x[i] = C[r][g + 4*i]: (h, k),
        // i.e. lane group g owns K columns g, g+4, g+8, g+12 of the tile
        // (same mapping as dm_score_chunk_epilogue and the dq/dk K tiles).
        if (r0 < Hq) {
            if (h < Hq) {
#    pragma unroll
                for (int nt = 0; nt < MAXT2; nt++) {
                    if (nt < ntiles) {
#    pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const int kk = nt * 16 + g + 4 * i;
                            if (kk < ck) {
                                const float s                = acc[nt].x[i] * sm_scale;
                                const float pre              = (s < 0.0f) ? 0.0f : s;
                                const float dsc              = score[chunk + kk];
                                const bf16 ds                = float_to_bf16((dsc * w_h) * (pre > 0.0f ? 1.0f : 0.0f));
                                a_lds[(size_t)h * ALDS + kk] = ds;
                                if constexpr (Ordered)
                                    reinterpret_cast<bf16*>(
                                        dk_float)[(size_t(row) * score_stride + chunk + kk) * 64 + h] = ds;
                                // CuTe keeps the ReLU score and dW product in FP32.
                                my_dw += dsc * pre;
                            }
                        }
                    }
                }
            }
            // Zero the tail columns [ck, ALDS) so partial-tile MMACs in dq/dk
            // never multiply stale A from the previous chunk.
            for (int kk = ck + g; kk < ALDS; kk += 4) a_lds[(size_t)h * ALDS + kk] = hbf16(0);
        }
        // Block-wide sync: every warp's A rows (and the zeroed phantom rows)
        // are visible before dq/dk contract over a_lds.  Must be outside the
        // r0 < Hq guard -- a conditional __syncthreads__ is UB.
        __syncthreads();

        // dq: dqacc[h, d] += A'[h, k] @ K[k, d]  (A head-major, rows h) --
        // only the warp owning head h touches (h, :), so valid warps only.
        // dk: dkacc[k, d] += A[k, h] @ Q[h, d]  (A col-major, rows k).
        //      The d-split makes each warp the sole writer of its d slice,
        //      so ALL warps (even phantom-head ones) must run the dk MMAs
        //      and contract every valid head group of a_lds.
        const int nksub = (ck + 15) >> 4;
        for (int ksub = 0; ksub < nksub; ksub++) {
            const int kk16 = ksub * 16;
#    pragma unroll
            for (int dc = 0; dc < ndq; dc++) du_fill_fragment(dkacc[dc], 0.0f);
            if (r0 < Hq) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> afr;
                du_load_matrix_sync(afr, a_lds + (size_t)r0 * ALDS + kk16, ALDS);
                if constexpr (PACK_DQ) {
                    typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
                    for (int dc = 0; dc < nd; dc += 2) {
                        const unsigned addr = (unsigned)(size_t)(k_lds + (size_t)kk16 * KLD + dc * 16 +
                                                                 (lane / 4) * KLD + (lane % 4) * 8);
                        mat4 packed;
                        asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed) : "v"(addr) : "memory");
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                        *(uint64_t*)&b0.x[0] = ((uint64_t*)&packed)[0];
                        *(uint64_t*)&b1.x[0] = ((uint64_t*)&packed)[1];
                        du_mma_sync(dqacc[dc], afr, b0, dqacc[dc]);
                        du_mma_sync(dqacc[dc + 1], afr, b1, dqacc[dc + 1]);
                    }
                } else {
#    pragma unroll
                    for (int dc = 0; dc < nd; dc++) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bfr;
                        du_load_matrix_sync(bfr, k_lds + (size_t)kk16 * KLD + dc * 16, KLD);
                        du_mma_sync(dqacc[dc], afr, bfr, dqacc[dc]);
                    }
                }
            }
            if constexpr (!Ordered) {
#    pragma unroll
                for (int hg = 0; hg < hgmax; hg++) {
                    const int hrow = dsplit ? hg * 16 : r0;
                    if (hrow < Hq) {
                        DUFragment<matrix_a, 16, 16, 16, hbf16, col_major> afc;
                        du_load_matrix_sync(afc, a_lds + (size_t)hrow * ALDS + kk16, ALDS);
#    pragma unroll
                        for (int dc = 0; dc < ndq; dc++) { du_mma_sync(dkacc[dc], afc, bf[hg][dc], dkacc[dc]); }
                    }
                }
                // Flush this k-subtile's 16 k rows to the f32 accumulator.
                // With the d-split each (k, d) element is owned by exactly
                // one warp, so this is one atomic per element per block.
                if (kk16 + r < ck) {
                    const int krow = kv_offset + chunk + kk16 + r;
#    pragma unroll
                    for (int dc = 0; dc < ndq; dc++) {
                        if constexpr (StoreRowPartials) {
                            static_assert(dsplit);
                            auto* pk   = dk_float + (size_t(row) * score_stride + chunk + kk16 + r) * D + d0 + dc * 16;
                            pk[g]      = sm_scale * dkacc[dc].x[0];
                            pk[g + 4]  = sm_scale * dkacc[dc].x[1];
                            pk[g + 8]  = sm_scale * dkacc[dc].x[2];
                            pk[g + 12] = sm_scale * dkacc[dc].x[3];
                        } else {
                            float* pk = dk_float + (size_t)krow * D + d0 + dc * 16;
                            dm_atomic_add_mmac_row(pk,
                                                   g,
                                                   sm_scale * dkacc[dc].x[0],
                                                   sm_scale * dkacc[dc].x[1],
                                                   sm_scale * dkacc[dc].x[2],
                                                   sm_scale * dkacc[dc].x[3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- dq epilogue (all heads / d columns written exactly once). ----
    if (h < Hq) {
        bf16* dqbase = dq + ((size_t)row * Hq + h) * D;
        if constexpr (PACK_DQ) {
// A 32-bit word carries two BF16 payloads; no FP32 arithmetic is
// replaced by BF16, and sm_scale is still evaluated in FP32.
#    pragma unroll
            for (int dc = 0; dc < nd; dc += 2) {
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    *(uint32_t*)(dqbase + (dc / 2) * 32 + g * 2 + j * 8) =
                        hip_dsa_numeric::bf16_pair(sm_scale * dqacc[dc].x[j], sm_scale * dqacc[dc + 1].x[j]);
                }
            }
        } else {
#    pragma unroll
            for (int dc = 0; dc < nd; dc++) {
                const int col    = dc * 16 + g;
                dqbase[col]      = float_to_bf16(sm_scale * dqacc[dc].x[0]);
                dqbase[col + 4]  = float_to_bf16(sm_scale * dqacc[dc].x[1]);
                dqbase[col + 8]  = float_to_bf16(sm_scale * dqacc[dc].x[2]);
                dqbase[col + 12] = float_to_bf16(sm_scale * dqacc[dc].x[3]);
            }
        }
    }

    // ---- dw epilogue ----
    my_dw += __shfl_xor(my_dw, 16);
    my_dw += __shfl_xor(my_dw, 32);
    if (g == 0 && h < Hq) dw[(size_t)row * Hq + h] = float_to_bf16(my_dw);

    if constexpr (Ordered || StoreRowPartials) return;

    // ---- Last-block cast: dk_float (fp32 atomics) -> bf16 dk. ----
    __threadfence();
    __syncthreads();
    __shared__ int fused_last;
    if (threadIdx.x == 0) fused_last = (atomicAdd(done_count, 1) == gridDim.x - 1);
    __syncthreads();
    if (fused_last) {
        const long n = (long)dk_rows_total * D;
        // Only this block runs the cast, so cover the whole buffer with a
        // plain thread-stride loop (starting at threadIdx.x, not blockIdx.x).
        for (long i = threadIdx.x; i < n / 4; i += IDXB_THREADS) {
            const float4 v   = ((const float4*)dk_float)[i];
            const uint64_t a = float_to_bf16(v.x), b = float_to_bf16(v.y);
            const uint64_t c = float_to_bf16(v.z), d = float_to_bf16(v.w);
            ((uint64_t*)dk)[i] = a | (b << 16) | (c << 32) | (d << 48);
        }
    }
}

#else
template<int D, bool Ordered = false, bool NormFallback = false, bool StoreRowPartials = false>
static __global__ void __launch_bounds__(IDXB_THREADS)
    dense_indexer_bwd_fused_kernel(const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ k,
                                   const float* __restrict__ attn_score, const float* __restrict__ attn_l1norm,
                                   float* __restrict__ index_score, const float* __restrict__ index_lse,
                                   bf16* __restrict__ dq, bf16* __restrict__ dw, float* __restrict__ dk_float,
                                   bf16* __restrict__ dk, int* __restrict__ done_count, const int* __restrict__ cu_q,
                                   const int* __restrict__ cu_kv, const int* __restrict__ q_causal_offsets, int rows,
                                   int Sq, int Sk, int Hq, int D_rt, int n_seqs, int ratio, float sm_scale,
                                   float loss_coeff, DenseIndexerGradLoss grad_loss, int score_stride,
                                   int dk_rows_total) {}

#endif

// Adapted from fused_dsa/hip_dsa/kernels/indexer_bwd.hip.
// Included after the common dense backward device helpers.
typedef __hip_bfloat16 hbf16;
#if FTRAIN_DSA_SUPPORTED_DEVICE
using idxb_floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
#endif

// MMAC accumulator lanes g=0..3 own columns {g,g+4,g+8,g+12}.  Transpose
// four participating lanes into contiguous four-float groups before the
// native x4 global atomic on the supported gfx936/gfx938 targets.
__device__ __forceinline__ void idxb_atomic_add_mmac_row(float* row16, int g, float x0, float x1, float x2, float x3) {
#if FTRAIN_DSA_SUPPORTED_DEVICE && !defined(__gfx92a__)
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
    __builtin_amdgcn_global_atomic_fadd_v4f32((idxb_floatx4*)(row16 + 4 * g), v);
#else
    float* p = row16 + g;
    atomicAdd(&p[0], x0);
    atomicAdd(&p[4], x1);
    atomicAdd(&p[8], x2);
    atomicAdd(&p[12], x3);
#endif
}

template<bool SWIZZLED>
__device__ __forceinline__ void idxb_atomic_add_sparse(float* row16, int g, float x0, float x1, float x2, float x3) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if constexpr (SWIZZLED) {
        idxb_floatx4 v = {x0, x1, x2, x3};
#    if defined(__gfx92a__)
        idxb_atomic_add_contiguous(row16 + 4 * g, v);
#    else
        __builtin_amdgcn_global_atomic_fadd_v4f32((idxb_floatx4*)(row16 + 4 * g), v);
#    endif
        return;
    }
#endif
    idxb_atomic_add_mmac_row(row16, g, x0, x1, x2, x3);
}

// Exact HIP BF16 RNE, including NaN/Inf payload handling, without divergent branches.
__device__ __forceinline__ hbf16 idxb_rne(float f) { return __ushort_as_bfloat16(hip_dsa_numeric::bf16_rne(f)); }

template<bool SWIZZLED>
__device__ __forceinline__ float4 idxb_cast_load(const float4* src, size_t i) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if constexpr (SWIZZLED) {
        const float* p = (const float*)src + (i / 4) * 16 + (i % 4);
        return make_float4(p[0], p[4], p[8], p[12]);
    }
#endif
    return src[i];
}
template<bool SWIZZLED = false>
static __global__ void indexer_dk_cast_kernel(const float* src, bf16* dst, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v        = idxb_cast_load<SWIZZLED>((const float4*)src, i);
        const uint64_t packed = (uint64_t)float_to_bf16(v.x) | ((uint64_t)float_to_bf16(v.y) << 16) |
                                ((uint64_t)float_to_bf16(v.z) << 32) | ((uint64_t)float_to_bf16(v.w) << 48);
        ((uint64_t*)dst)[i] = packed;
    }
}

template<int D>
static __global__ void __launch_bounds__(IDXB_THREADS)
    dense_bwd_norm_fallback_kernel(const bf16* __restrict__ q,            // BSHD: (B, Sq, Hq, D); THD: (total_q, Hq, D)
                                   const bf16* __restrict__ w,            // (rows, Hq)
                                   const bf16* __restrict__ k,            // BSHD: (B, Sk, D);  THD: (total_k, D)
                                   const float* __restrict__ attn_score,  // (rows, score_stride), read-only
                                   const float* __restrict__ attn_l1norm,  // (rows,)
                                   float* __restrict__ index_score,        // (rows, score_stride) IN-PLACE:
                                                                           // overwritten with grad_signal (cuDNN
                                                                           // dense contract, PredictRaw).
                                   const float* __restrict__ index_lse,    // supplied FP32 normalization
                                   bf16* __restrict__ dq,                  // (rows, Hq, D)
                                   bf16* __restrict__ dw,                  // (rows, Hq)
                                   float* __restrict__ dk_float,           // (dk_rows_total, D) f32, zeroed by caller
                                   bf16* __restrict__ dk,                  // (dk_rows_total, D) bf16 output
                                   int* __restrict__ done_count,           // zeroed by caller; last-block cast sync
                                   const int* __restrict__ cu_q,           // THD: (n_seqs + 1); NULL for BSHD
                                   const int* __restrict__ cu_kv,          // THD: (n_seqs + 1); NULL for BSHD
                                   const int* __restrict__ q_causal_offsets,  // THD: (n_seqs), optional
                                   int rows, int Sq, int Sk, int Hq, int D_rt, int n_seqs, int ratio, float sm_scale,
                                   float loss_coeff, DenseIndexerGradLoss grad_loss, int score_stride,
                                   int dk_rows_total) {
#if FTRAIN_DSA_SUPPORTED_DEVICE

    constexpr bool PACK_DQ = D % 32 == 0;
    constexpr int nd       = D / 16;  // d-tiles (8 for D=128)
    constexpr int KLD      = D + 8;
    constexpr int ALDS     = IDXB_CHUNK + 2;
    // dk d-column split: when D divides into four 16-col tile groups
    // (D=64/128), each warp owns D/4 columns, so every (k, d) element is
    // flushed to the global dk accumulator exactly once per block instead
    // of once per head-warp (4x fewer global dk atomics).  dq keeps the
    // full D per warp (see pass 2).
    constexpr bool dsplit = (nd % 4) == 0;
    constexpr int ndq     = dsplit ? nd / 4 : nd;  // d-tiles per warp for dk
    (void)D_rt;
    const int row = blockIdx.x;
    if (isfinite(attn_l1norm[row]) && attn_l1norm[row] > 1e-10f) return;
    const int lane   = threadIdx.x & 63;
    const int warp   = threadIdx.x >> 6;
    const int g      = lane >> 4;
    const int r      = lane & 15;
    const int Hq_pad = (Hq + 15) & ~15;
    const int r0     = warp * 16;
    const int h      = r0 + r;
    const int d0     = dsplit ? (warp * ndq) * 16 : 0;  // this warp's d-column base

    int kv_offset = 0;
    int col_limit = 0;
    if (cu_q != nullptr) {
        ThdRowMeta m = thd_row_meta(cu_q, cu_kv, n_seqs, row, dk_rows_total);
        kv_offset    = m.kv_offset;
        col_limit    = thd_col_limit(m, ratio, q_causal_offsets);
    } else {
        const int sq = row % Sq;
        kv_offset    = (row / Sq) * Sk;
        col_limit    = (sq + 1) / ratio;
        if (col_limit > Sk) col_limit = Sk;
    }
    if (col_limit > score_stride) col_limit = score_stride;
    const int n_valid = col_limit;
    const bf16* krow  = k + (size_t)kv_offset * D;

    extern __shared__ char smem_raw[];
    hbf16* k_lds = (hbf16*)smem_raw;                            // [IDXB_CHUNK][KLD]
    float* score = (float*)(k_lds + (size_t)IDXB_CHUNK * KLD);  // [Sk]
    float* red   = score + Sk;                                  // [IDXB_THREADS]
    hbf16* a_lds = (hbf16*)(red + IDXB_THREADS);                // [Hq_pad][ALDS]

    const float w_h = (h < Hq) ? bf16_to_float(w[(size_t)row * Hq + h]) : 0.0f;

    // Cache Q fragments for the per-head scores and this warp's dK slice.
    constexpr int hgmax = dsplit ? 4 : 1;  // head-groups contracted by dk
    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> af[nd];
    // bf[hg][dc]: Q fragments (head-group hg, this warp's d-tile dc) for the
    // dk MMAs.  With the d-split every warp must contract ALL head groups
    // (dk[k, d] sums over every h), so all valid groups are hoisted.
    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bf[hgmax][ndq];
    // Q fragments are loaded per-lane with rows past Hq clamped to row Hq-1
    // and zeroed: a plain du_load_matrix_sync of a 16-row fragment would
    // read past the head block (out-of-bounds at the last query row) and
    // feed stale/NaN data into the dk contraction (0 * stale = NaN).
    const int h_lane = r0 + (lane & 15);
    const int qrow_h = (h_lane < Hq) ? h_lane : (Hq - 1);
    if (r0 < Hq) {
        const hbf16* qrow = (const hbf16*)(q + (size_t)row * Hq * D + (size_t)qrow_h * D);
#    pragma unroll
        for (int kk = 0; kk < nd; kk++) {
            *(uint64_t*)&af[kk].x[0] = *(const uint64_t*)(qrow + kk * 16 + (g << 2));
            if (h_lane >= Hq) af[kk].x[0] = af[kk].x[1] = af[kk].x[2] = af[kk].x[3] = hbf16(0);
        }
    }
// bf[] is consumed by the dk MMAs of EVERY warp (each warp owns a d
// slice), including phantom-head warps, so hoist it unconditionally
// (rows past Hq clamped + zeroed, same as af[]).
#    pragma unroll
    for (int hg = 0; hg < hgmax; hg++) {
        const int hrow = dsplit ? hg * 16 : r0;
        if (hrow < Hq) {
            const int fr    = hrow + (g << 2);
            const hbf16* qh = (const hbf16*)(q + ((size_t)row * Hq + (size_t)hrow) * D + (size_t)(d0 + r));
#    pragma unroll
            for (int kk = 0; kk < ndq; kk++) {
                const hbf16* qc = qh + kk * 16;
                bf[hg][kk].x[0] = (fr < Hq) ? qc[(size_t)(g << 2) * D] : hbf16(0);
                bf[hg][kk].x[1] = (fr + 1 < Hq) ? qc[((size_t)(g << 2) + 1) * D] : hbf16(0);
                bf[hg][kk].x[2] = (fr + 2 < Hq) ? qc[((size_t)(g << 2) + 2) * D] : hbf16(0);
                bf[hg][kk].x[3] = (fr + 3 < Hq) ? qc[((size_t)(g << 2) + 3) * D] : hbf16(0);
            }
        }
    }

    for (int i = threadIdx.x; i < Sk; i += IDXB_THREADS) score[i] = 0.0f;
    // Zero k_lds once at kernel start: partial tail chunks leave rows beyond
    // ck untouched, and both MMA passes read all 16 rows of a B fragment.
    // Stale LDS (e.g. an INF/NaN bit pattern left by a previous kernel)
    // would turn 0 * stale into NaN and poison dq/dk accumulators.
    for (int i = threadIdx.x; i < IDXB_CHUNK * KLD; i += IDXB_THREADS) k_lds[i] = hbf16(0);
    // Zero a_lds with ALL threads: phantom-head rows (h >= Hq, e.g. H=8 with
    // Hq_pad=16) are never written by the per-chunk A build, but the dk MMAs
    // contract over all 16 rows of the A fragment.  Stale phantom rows (an
    // INF/NaN bit pattern left by a previous kernel) would corrupt every dk
    // column; dq is row-independent and would stay clean, masking the bug.
    for (int i = threadIdx.x; i < Hq_pad * ALDS; i += IDXB_THREADS) a_lds[i] = hbf16(0);
    __syncthreads();

    dsa_dense_score_grad(attn_score + (size_t)row * score_stride,
                         attn_l1norm[row],
                         index_score + (size_t)row * score_stride,
                         index_lse[row],
                         score,
                         red,
                         Sk,
                         n_valid,
                         (loss_coeff / (float)rows) * (grad_loss.device ? *grad_loss.device : grad_loss.host));

    // ---- Per-head ReLU derivative, dW, dQ and dK per K chunk.
    // dq keeps the full D per warp (each (h, d) element belongs to the warp
    // owning head h); only dk is d-split across warps (its partials over
    // disjoint d-slices are flushed once per (k, d) element).
    DUFragment<accumulator, 16, 16, 16, float> dqacc[nd];
    DUFragment<accumulator, 16, 16, 16, float> dkacc[ndq];
#    pragma unroll
    for (int dc = 0; dc < nd; dc++) du_fill_fragment(dqacc[dc], 0.0f);
#    pragma unroll
    for (int dc = 0; dc < ndq; dc++) du_fill_fragment(dkacc[dc], 0.0f);
    float my_dw = 0.0f;

    for (int chunk = 0; chunk < col_limit; chunk += IDXB_CHUNK) {
        int ck = col_limit - chunk;
        if (ck > IDXB_CHUNK) ck = IDXB_CHUNK;
        const int ntiles = (ck + 15) >> 4;

        dm_load_k_from(k_lds, krow, chunk, ck, D, KLD);
        __syncthreads();

        // Recompute the per-head scores for this chunk.
        constexpr int MAXT2 = IDXB_CHUNK / 16;
        DUFragment<accumulator, 16, 16, 16, float> acc[MAXT2];
#    pragma unroll
        for (int nt = 0; nt < MAXT2; nt++) {
            if (nt < ntiles) du_fill_fragment(acc[nt], 0.0f);
        }
        for (int kk = 0; kk < nd; kk++) {
#    pragma unroll
            for (int nt = 0; nt < MAXT2; nt++) {
                if (nt < ntiles) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr;
                    du_load_matrix_sync(bfr, k_lds + (size_t)(nt * 16) * KLD + kk * 16, KLD);
                    if (r0 < Hq) du_mma_sync(acc[nt], af[kk], bfr, acc[nt]);
                }
            }
        }

        // Build the bf16 A tile (head-major LDS: a_lds[h * ALDS + k]) and
        // accumulate the dw partial.  acc.x[i] = C[r][g + 4*i]: (h, k),
        // i.e. lane group g owns K columns g, g+4, g+8, g+12 of the tile
        // (same mapping as dm_score_chunk_epilogue and the dq/dk K tiles).
        if (r0 < Hq) {
            if (h < Hq) {
#    pragma unroll
                for (int nt = 0; nt < MAXT2; nt++) {
                    if (nt < ntiles) {
#    pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const int kk = nt * 16 + g + 4 * i;
                            if (kk < ck) {
                                const float s                = acc[nt].x[i] * sm_scale;
                                const float pre              = (s < 0.0f) ? 0.0f : s;
                                const float dsc              = score[chunk + kk];
                                a_lds[(size_t)h * ALDS + kk] = float_to_bf16((dsc * w_h) * (pre > 0.0f ? 1.0f : 0.0f));
                                // CuTe keeps the ReLU score and dW product in FP32.
                                my_dw += dsc * pre;
                            }
                        }
                    }
                }
            }
            // Zero the tail columns [ck, ALDS) so partial-tile MMACs in dq/dk
            // never multiply stale A from the previous chunk.
            for (int kk = ck + g; kk < ALDS; kk += 4) a_lds[(size_t)h * ALDS + kk] = hbf16(0);
        }
        // Block-wide sync: every warp's A rows (and the zeroed phantom rows)
        // are visible before dq/dk contract over a_lds.  Must be outside the
        // r0 < Hq guard -- a conditional __syncthreads__ is UB.
        __syncthreads();

        // dq: dqacc[h, d] += A'[h, k] @ K[k, d]  (A head-major, rows h) --
        // only the warp owning head h touches (h, :), so valid warps only.
        // dk: dkacc[k, d] += A[k, h] @ Q[h, d]  (A col-major, rows k).
        //      The d-split makes each warp the sole writer of its d slice,
        //      so ALL warps (even phantom-head ones) must run the dk MMAs
        //      and contract every valid head group of a_lds.
        const int nksub = (ck + 15) >> 4;
        for (int ksub = 0; ksub < nksub; ksub++) {
            const int kk16 = ksub * 16;
#    pragma unroll
            for (int dc = 0; dc < ndq; dc++) du_fill_fragment(dkacc[dc], 0.0f);
            if (r0 < Hq) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> afr;
                du_load_matrix_sync(afr, a_lds + (size_t)r0 * ALDS + kk16, ALDS);
                if constexpr (PACK_DQ) {
                    typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
                    for (int dc = 0; dc < nd; dc += 2) {
                        const unsigned addr = (unsigned)(size_t)(k_lds + (size_t)kk16 * KLD + dc * 16 +
                                                                 (lane / 4) * KLD + (lane % 4) * 8);
                        mat4 packed;
                        asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed) : "v"(addr) : "memory");
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                        *(uint64_t*)&b0.x[0] = ((uint64_t*)&packed)[0];
                        *(uint64_t*)&b1.x[0] = ((uint64_t*)&packed)[1];
                        du_mma_sync(dqacc[dc], afr, b0, dqacc[dc]);
                        du_mma_sync(dqacc[dc + 1], afr, b1, dqacc[dc + 1]);
                    }
                } else {
#    pragma unroll
                    for (int dc = 0; dc < nd; dc++) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bfr;
                        du_load_matrix_sync(bfr, k_lds + (size_t)kk16 * KLD + dc * 16, KLD);
                        du_mma_sync(dqacc[dc], afr, bfr, dqacc[dc]);
                    }
                }
            }
#    pragma unroll
            for (int hg = 0; hg < hgmax; hg++) {
                const int hrow = dsplit ? hg * 16 : r0;
                if (hrow < Hq) {
                    DUFragment<matrix_a, 16, 16, 16, hbf16, col_major> afc;
                    du_load_matrix_sync(afc, a_lds + (size_t)hrow * ALDS + kk16, ALDS);
#    pragma unroll
                    for (int dc = 0; dc < ndq; dc++) { du_mma_sync(dkacc[dc], afc, bf[hg][dc], dkacc[dc]); }
                }
            }
            // Flush this k-subtile's 16 k rows to the f32 accumulator.
            // With the d-split each (k, d) element is owned by exactly
            // one warp, so this is one atomic per element per block.
            if (kk16 + r < ck) {
                const int krow = kv_offset + chunk + kk16 + r;
#    pragma unroll
                for (int dc = 0; dc < ndq; dc++) {
                    float* pk = dk_float + (size_t)krow * D + d0 + dc * 16;
                    idxb_atomic_add_sparse<true>(pk,
                                                 g,
                                                 sm_scale * dkacc[dc].x[0],
                                                 sm_scale * dkacc[dc].x[1],
                                                 sm_scale * dkacc[dc].x[2],
                                                 sm_scale * dkacc[dc].x[3]);
                }
            }
        }
        __syncthreads();
    }

    // ---- dq epilogue (all heads / d columns written exactly once). ----
    if (h < Hq) {
        bf16* dqbase = dq + ((size_t)row * Hq + h) * D;
        if constexpr (PACK_DQ) {
// A 32-bit word carries two BF16 payloads; no FP32 arithmetic is
// replaced by BF16, and sm_scale is still evaluated in FP32.
#    pragma unroll
            for (int dc = 0; dc < nd; dc += 2) {
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    *(uint32_t*)(dqbase + (dc / 2) * 32 + g * 2 + j * 8) =
                        hip_dsa_numeric::bf16_pair(sm_scale * dqacc[dc].x[j], sm_scale * dqacc[dc + 1].x[j]);
                }
            }
        } else {
#    pragma unroll
            for (int dc = 0; dc < nd; dc++) {
                const int col    = dc * 16 + g;
                dqbase[col]      = float_to_bf16(sm_scale * dqacc[dc].x[0]);
                dqbase[col + 4]  = float_to_bf16(sm_scale * dqacc[dc].x[1]);
                dqbase[col + 8]  = float_to_bf16(sm_scale * dqacc[dc].x[2]);
                dqbase[col + 12] = float_to_bf16(sm_scale * dqacc[dc].x[3]);
            }
        }
    }

    // ---- dw epilogue ----
    my_dw += __shfl_xor(my_dw, 16);
    my_dw += __shfl_xor(my_dw, 32);
    if (g == 0 && h < Hq) dw[(size_t)row * Hq + h] = float_to_bf16(my_dw);

#endif
}

// Equal-prefix pair: every query retains its original K tail zeros, MMAC
// accumulation order and BF16 rounding. Only the final FP32 dK sum is local.
template<bool THD>
__device__ __forceinline__ bool dense_pair64_eligible(int row, int rows, int Sq, int Sk, int stride, int totalK,
                                                      int ratio, const int* cuq, const int* cuk, const int* offsets,
                                                      int nseq, const float* norm, int& kbase, int& valid) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    // Packed multi-segment layouts keep the established regular kernel.
    if constexpr (THD)
        if (nseq != 1) return false;
    if (ratio < 2 || (ratio & 1) || row < 0 || row + 1 >= rows) return false;
    if (!isfinite(norm[row]) || norm[row] <= 1e-10f || !isfinite(norm[row + 1]) || norm[row + 1] <= 1e-10f)
        return false;
    if constexpr (THD) {
        const ThdRowMeta m0 = thd_row_meta(cuq, cuk, nseq, row, totalK),
                         m1 = thd_row_meta(cuq, cuk, nseq, row + 1, totalK);
        if (!(m0.pos_in_seq & 1) || m0.batch_id != m1.batch_id || m1.pos_in_seq != m0.pos_in_seq + 1 ||
            m0.kv_offset != m1.kv_offset)
            return false;
        const int v0 = min(stride, thd_col_limit(m0, ratio, offsets)),
                  v1 = min(stride, thd_col_limit(m1, ratio, offsets));
        if (v0 != v1) return false;
        kbase = m0.kv_offset;
        valid = v0;
        return true;
    } else {
        if (!(row % Sq & 1) || row / Sq != (row + 1) / Sq) return false;
        const int v0 = min(Sk, int(((long long)(row % Sq) + 1) / ratio)),
                  v1 = min(Sk, int(((long long)((row + 1) % Sq) + 1) / ratio));
        if (v0 != v1) return false;
        kbase = row / Sq * Sk;
        valid = v0;
        return true;
    }
#else
    return false;
#endif
}
template<bool THD = false>
__device__ __forceinline__ bool dense_single64_eligible(int row, int rows, int Sq, int Sk, int stride, int totalK,
                                                        int ratio, const int* cuq, const int* cuk, const int* offsets,
                                                        int nseq, const float* norm, int& kbase, int& valid) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (ratio < 2 || (ratio & 1) || row < 0 || row >= rows) return false;
    if (!isfinite(norm[row]) || norm[row] <= 1e-10f) return false;
    if constexpr (THD) {
        if (nseq != 1) return false;
        const int qs = cuq[0], qe = cuq[1];
        if (qs < 0 || qe < qs || qe > rows || row < qs || row >= qe) return false;
        const int pos = row - qs;
        if (pos != 0 && !(row == qe - 1 && (pos & 1))) return false;
        const ThdRowMeta m = thd_row_meta(cuq, cuk, nseq, row, totalK);
        kbase              = m.kv_offset;
        valid              = min(stride, thd_col_limit(m, ratio, offsets));
        return true;
    } else {
        const int pos = row % Sq;
        if (pos != 0 && !(pos == Sq - 1 && (pos & 1))) return false;
        kbase = row / Sq * Sk;
        valid = min(Sk, int(((long long)pos + 1) / ratio));
        return true;
    }
#else
    return false;
#endif
}
template<int Count>
struct DensePairRealQueryCount {
    static constexpr int value = Count;
};
template<bool THD = false>
__global__ __launch_bounds__(256, 1) void dense_bwd_pair64_equal_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ k, float* __restrict__ target,
    const float* __restrict__ predict, const int* __restrict__ idxs, bf16* __restrict__ dq, bf16* __restrict__ dw,
    float* __restrict__ dk_float, bf16* __restrict__ dk, int* done_count, int B, int Sq, int Sk, int Hq, int topk,
    float sm_scale, float loss_coeff, DenseIndexerGradLoss grad_loss, bool topk_indices_global, const int* cuq,
    const int* cuk, const int* offsets, int nseq, int rows, int totalK, int ratio, const int* flags, int kparts,
    const float* norm) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int D = 128, KLD = 136, ND = 8;
    // Slot0 handles the first singleton. Remaining odd pair starts include
    // an even-length final singleton. Never read/write a fictitious second row.
    const int slot = blockIdx.x, lane = threadIdx.x & 63, warp = threadIdx.x >> 6;
    int row;
    if constexpr (THD) {
        if (nseq != 1) return;
        const long long mapped = (long long)cuq[0] + (slot == 0 ? 0 : 2LL * slot - 1);
        row                    = (mapped >= 0 && mapped < rows) ? (int)mapped : -1;
    } else {
        const int np = Sq / 2 + 1;
        if (np <= 0) return;
        const int local = slot % np;
        row             = (slot / np) * Sq + (local == 0 ? 0 : 2 * local - 1);
    }

    const int r = lane & 15, g = lane >> 4;
    int kbase = 0, valid = 0;
    const bool singleton = dense_single64_eligible<THD>(
        row, rows, Sq, Sk, topk, totalK, ratio, cuq, cuk, offsets, nseq, norm, kbase, valid);
    if (!singleton && !dense_pair64_eligible<THD>(
                          row, rows, Sq, Sk, topk, totalK, ratio, cuq, cuk, offsets, nseq, norm, kbase, valid))
        return;
    auto compute = [&](auto mode) __attribute__((always_inline)) {
        constexpr int count = decltype(mode)::value;
        extern __shared__ char raw[];
        hbf16* klds            = (hbf16*)raw;
        float* red             = (float*)(klds + 16 * KLD);
        hbf16* mask            = (hbf16*)(red + 128);
        const int chunks       = (valid + 15) / 16;
        const float* signal[2] = {target + (size_t)row * topk, target + (size_t)(row + (count == 2)) * topk};
        uint64_t qa[2][ND];
        float wh[2];
#    pragma unroll
        for (int hs = 0; hs < 2; hs++) {
            const int h = warp * 16 + r;
            wh[hs]      = hs < count ? bf16_to_float(w[(size_t)(row + hs) * 64 + h]) : 0.f;
#    pragma unroll
            for (int dc = 0; dc < ND; dc++)
                qa[hs][dc] =
                    hs < count ? *(const uint64_t*)(q + ((size_t)(row + hs) * 64 + h) * D + dc * 16 + g * 4) : 0;
        }
        uint32_t qdk[2][2][4][2];
#    pragma unroll
        for (int qq = 0; qq < 2; qq++) {
// Same H64 BF16 Q coordinates, no conversion or contraction change.
// Keep a group of independent raw halfword reads live before packing;
// this removes the old one-word opaque dependency at each global read.
#    pragma unroll
            for (int dl = 0; dl < 2; dl++) {
                const int dc = warp + dl * 4;
#    pragma unroll
                for (int hb = 0; hb < 4; hb += 2) {
                    uint32_t lo[4], hi[4];
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        const int hc = hb + z / 2, e = z % 2, h = hc * 16 + g * 4;
                        const bf16* qp = q + ((size_t)(row + (qq < count ? qq : 0)) * 64 + h) * D + dc * 16 + r;
                        lo[z]          = qq < count ? (uint32_t)qp[(2 * e) * D] : 0;
                        hi[z]          = qq < count ? (uint32_t)qp[(2 * e + 1) * D] : 0;
                    }
                    asm volatile(""
                                 : "+v"(lo[0]),
                                   "+v"(hi[0]),
                                   "+v"(lo[1]),
                                   "+v"(hi[1]),
                                   "+v"(lo[2]),
                                   "+v"(hi[2]),
                                   "+v"(lo[3]),
                                   "+v"(hi[3]));
#    pragma unroll
                    for (int z = 0; z < 4; z++) qdk[qq][dl][hb + z / 2][z % 2] = lo[z] | (hi[z] << 16);
                }
            }
        }
        DUFragment<accumulator, 16, 16, 16, float> dqacc[2][ND];
        float dwacc[2][4];
#    pragma unroll
        for (int hs = 0; hs < 2; hs++) {
#    pragma unroll
            for (int dc = 0; dc < ND; dc++) du_fill_fragment(dqacc[hs][dc], 0.f);
#    pragma unroll
            for (int j = 0; j < 4; j++) dwacc[hs][j] = 0.f;
        }
        auto prefetch = [&](int shared_idx, uint4* regs) {
#    pragma unroll
            for (int j = 0; j < 1; j++) {
                const int u = threadIdx.x + j * 256, ix = __shfl(shared_idx, warp * 4 + g + j * 16, 64);
                regs[j] = (ix >= 0 && ix < totalK) ? *(const uint4*)(k + (size_t)ix * D + (u % 16) * 8)
                                                   : make_uint4(0, 0, 0, 0);
            }
        };
        auto commit = [&](const uint4* regs) {
#    pragma unroll
            for (int j = 0; j < 1; j++) {
                const int u                                     = threadIdx.x + j * 256;
                *(uint4*)(klds + (u / 16) * KLD + (u % 16) * 8) = regs[j];
            }
        };
        int current_idx = r < valid ? kbase + r : -1, future_idx = 16 + r < valid ? kbase + 16 + r : -1;
        float carried_score[2] = {r < valid ? signal[0][r] : 0.f, count == 2 && r < valid ? signal[1][r] : 0.f};
        uint4 initial[1];
        prefetch(current_idx, initial);
        commit(initial);
        __syncthreads();
        for (int chunk = 0; chunk < chunks; chunk++) {
            const int next_idx = future_idx, pos = (chunk + 2) * 16 + r;
            const int after_idx = pos < valid ? kbase + pos : -1;
            uint4 next_k[1];
            if (chunk + 1 < chunks) prefetch(next_idx, next_k);
            const float score[2]      = {carried_score[0], carried_score[1]};
            const float next_score[2] = {
                (chunk + 1) * 16 + r < valid ? signal[0][(chunk + 1) * 16 + r] : 0.f,
                count == 2 && (chunk + 1) * 16 + r < valid ? signal[1][(chunk + 1) * 16 + r] : 0.f};
            uint16_t grad[2][4];
            // K is read-only between commit barriers. Share each raw col-major
            // fragment across both head groups; each dot[hs] keeps ascending DC order.
            DUFragment<accumulator, 16, 16, 16, float> dot[2];
#    pragma unroll
            for (int hs = 0; hs < 2; hs++) du_fill_fragment(dot[hs], 0.f);
#    pragma unroll
            for (int dc = 0; dc < ND; dc++) {
                DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> kb;
                du_load_matrix_sync(kb, klds + dc * 16, KLD);
#    pragma unroll
                for (int hs = 0; hs < 2; hs++) {
                    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                    *(uint64_t*)a.x = qa[hs][dc];
                    du_mma_sync(dot[hs], a, kb, dot[hs]);
                }
            }
#    pragma unroll
            for (int hs = 0; hs < 2; hs++) {
                hbf16* mt = mask + (hs * 4 + warp) * 320;
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int col  = g + 4 * j;
                    const float ds = __shfl(score[hs], col, 64), v = dot[hs].x[j] * sm_scale;
                    hbf16 rounded     = idxb_rne(v > 0.f ? ds * wh[hs] : 0.f);
                    grad[hs][j]       = *(uint16_t*)&rounded;
                    mt[col * 20 + r]  = rounded;
                    dwacc[hs][j]     += ds * (v > 0.f ? v : 0.f);
                }
            }
            __syncthreads();
            DUFragment<accumulator, 16, 16, 16, float> dkacc[2][2];
#    pragma unroll
            for (int qq = 0; qq < 2; qq++) {
#    pragma unroll
                for (int dl = 0; dl < 2; dl++) du_fill_fragment(dkacc[qq][dl], 0.f);
#    pragma unroll
                for (int hc = 0; hc < 4; hc++) {
                    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                    *(uint64_t*)a.x = *(const uint64_t*)(mask + (qq * 4 + hc) * 320 + r * 20 + g * 4);
#    pragma unroll
                    for (int dl = 0; dl < 2; dl++) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb;
                        ((uint32_t*)qb.x)[0] = qdk[qq][dl][hc][0];
                        ((uint32_t*)qb.x)[1] = qdk[qq][dl][hc][1];
                        du_mma_sync(dkacc[qq][dl], a, qb, dkacc[qq][dl]);
                    }
                }
            }
            idxb_floatx4 av[2];
#    pragma unroll
            for (int dl = 0; dl < 2; dl++) {
                idxb_floatx4 v0 = {sm_scale * dkacc[0][dl].x[0],
                                   sm_scale * dkacc[0][dl].x[1],
                                   sm_scale * dkacc[0][dl].x[2],
                                   sm_scale * dkacc[0][dl].x[3]};
                idxb_floatx4 v1 = {sm_scale * dkacc[1][dl].x[0],
                                   sm_scale * dkacc[1][dl].x[1],
                                   sm_scale * dkacc[1][dl].x[2],
                                   sm_scale * dkacc[1][dl].x[3]};
                asm volatile("" : "+v"(v0), "+v"(v1));
                av[dl] = count == 1 ? v0 : v0 + v1;
            }
            uint64_t address =
                (uint64_t)dk_float + (((uint64_t)(uint32_t)current_idx) * D + warp * 16 + 4 * g) * sizeof(float);
            const uint64_t live = __ballot(current_idx >= 0 && current_idx < totalK);
            uint64_t saved;
            // Source-backed no-return x4 atomic, probed on gfx936; no global-load
            // consumer follows until the explicit vmcnt(0) below.
#    if defined(__gfx92a__)
            if ((live >> (threadIdx.x & 63)) & 1u) {
                auto* dst = reinterpret_cast<float*>(address);
                idxb_atomic_add_contiguous(dst, av[0]);
                idxb_atomic_add_contiguous(dst + 64, av[1]);
            }
#    else
            asm volatile("s_and_saveexec_b64 %[saved], %[live]\n\t"
               "global_atomic_add_f32_x4 %[addr], %[v0], off\n\t"
               "global_atomic_add_f32_x4 %[addr], %[v1], off offset:256\n\t"
               "s_mov_b64 exec, %[saved]"
      :[saved] "=&s"(saved)
      :[v0] "v"(av[0]),[v1] "v"(av[1]),[addr] "v"(address),[live] "s"(live):"exec","memory");
#    endif
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq[2];
#    pragma unroll
            for (int hs = 0; hs < 2; hs++) {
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
                ((unsigned*)adq[hs].x)[0] = lo;
                ((unsigned*)adq[hs].x)[1] = hi;
            }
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
                // Existing source-backed vector-output wait retains every physical
                // return until both matrix reads complete. No guessed nonzero wait.
                asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(packed[0]), "+v"(packed[1])::"memory");
#    pragma unroll
                for (int hs = 0; hs < 2; hs++) {
#    pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int z = zb + j;
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                        ((uint32_t*)b0.x)[0] = packed[j][0];
                        ((uint32_t*)b0.x)[1] = packed[j][1];
                        ((uint32_t*)b1.x)[0] = packed[j][2];
                        ((uint32_t*)b1.x)[1] = packed[j][3];
                        du_mma_sync(dqacc[hs][2 * z], adq[hs], b0, dqacc[hs][2 * z]);
                        du_mma_sync(dqacc[hs][2 * z + 1], adq[hs], b1, dqacc[hs][2 * z + 1]);
                    }
                }
            }

            asm volatile("s_waitcnt vmcnt(0)" : "+v"(av[0]), "+v"(av[1]), "+v"(address)::"memory");
            __syncthreads();
            if (chunk + 1 < chunks) commit(next_k);
            __syncthreads();
            current_idx      = next_idx;
            future_idx       = after_idx;
            carried_score[0] = next_score[0];
            carried_score[1] = next_score[1];
        }
#    pragma unroll
        for (int hs = 0; hs < 2; hs++)
            if (hs < count) {
                const int h = warp * 16 + r;
                bf16* dest  = dq + ((size_t)(row + hs) * 64 + h) * D;
#    pragma unroll
                for (int dc = 0; dc < ND; dc += 2) {
                    uint32_t v[4], x[4], y[4];
#    pragma unroll
                    for (int z = 0; z < 4; z++)
                        v[z] = hip_dsa_numeric::bf16_pair(sm_scale * dqacc[hs][dc].x[z],
                                                          sm_scale * dqacc[hs][dc + 1].x[z]);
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
                if (g == 0) dw[(size_t)(row + hs) * 64 + h] = float_to_bf16(v);
            }
    };
    if (singleton)
        compute(DensePairRealQueryCount<1>{});
    else
        compute(DensePairRealQueryCount<2>{});

#endif
}

template<bool THD = false, bool Ordered = false, bool DirectK = false>
__global__ __launch_bounds__(128, 1) void dense_bwd_two_wave_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ k, float* __restrict__ target,
    const float* __restrict__ predict, const int* __restrict__ idxs, bf16* __restrict__ dq, bf16* __restrict__ dw,
    float* __restrict__ dk_float, bf16* __restrict__ dk, int* done_count, int B, int Sq, int Sk, int Hq, int topk,
    float sm_scale, float loss_coeff, DenseIndexerGradLoss grad_loss, bool topk_indices_global, const int* cuq,
    const int* cuk, const int* offsets, int nseq, int rows, int totalK, int ratio, const int* flags, int kparts,
    const float* norm) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
#    if defined(__gfx938__)
    constexpr bool direct_k = DirectK;
#    else
    constexpr bool direct_k = false;
#    endif
    constexpr int D = 128, KLD = direct_k ? 128 : 136, ND = 8;

    // Give the longest causal rows an earlier start in the fixed one-sequence path.
    const int row  = direct_k ? rows - 1 - int(blockIdx.x) : int(blockIdx.x);
    const int lane = threadIdx.x & 63, warp = threadIdx.x >> 6;
    const int r = lane & 15, g = lane >> 4;
    if constexpr (!Ordered) {
        int pairbase = 0, pairvalid = 0;
        if (dense_single64_eligible<THD>(
                row, rows, Sq, Sk, topk, totalK, ratio, cuq, cuk, offsets, nseq, norm, pairbase, pairvalid) ||
            dense_pair64_eligible<THD>(
                row, rows, Sq, Sk, topk, totalK, ratio, cuq, cuk, offsets, nseq, norm, pairbase, pairvalid) ||
            dense_pair64_eligible<THD>(
                row - 1, rows, Sq, Sk, topk, totalK, ratio, cuq, cuk, offsets, nseq, norm, pairbase, pairvalid))
            return;
    }
    if (!isfinite(norm[row]) || norm[row] <= 1e-10f) return;
    bool safe = false;
    int pair  = row & ~1;
    if (flags && pair + 1 < rows && pair / Sq == (pair + 1) / Sq && flags[16 + pair] == 0 && flags[17 + pair] == 0) {
        safe = true;
        for (int part = 0; part < kparts; part++) safe &= flags[part] == 0;
    }
    if (safe) return;
    extern __shared__ char raw[];
    auto* klds  = reinterpret_cast<hbf16*>(raw);
    auto* red   = reinterpret_cast<float*>(klds + 16 * KLD);
    hbf16* mask = (hbf16*)(red + 128);
    int kbase = 0, valid = 0;
    if constexpr (THD) {
        ThdRowMeta meta = thd_row_meta(cuq, cuk, nseq, row, totalK);
        kbase           = meta.kv_offset;
        valid           = min(topk, thd_col_limit(meta, ratio, offsets));
    } else {
        kbase = (row / Sq) * Sk;
        valid = min(Sk, int(((long long)(row % Sq) + 1) / ratio));
    }
    const int chunks    = (valid + 15) / 16;
    const float* signal = target + (size_t)row * topk;
    uint64_t qa[2][ND];
    float wh[2];
#    pragma unroll
    for (int hs = 0; hs < 2; hs++) {
        const int h = hs * 32 + warp * 16 + r;
        wh[hs]      = bf16_to_float(w[(size_t)row * 64 + h]);
#    pragma unroll
        for (int dc = 0; dc < ND; dc++)
            qa[hs][dc] = *(const uint64_t*)(q + ((size_t)row * 64 + h) * D + dc * 16 + g * 4);
    }
    uint32_t qdk[4][4][2];
    if constexpr (!Ordered) {
        // Same H64 BF16 Q coordinates, no conversion or contraction change.
        // Keep a group of independent raw halfword reads live before packing;
        // this removes the old one-word opaque dependency at each global read.
#    pragma unroll
        for (int dl = 0; dl < 4; dl++) {
            const int dc = warp + dl * 2;
#    pragma unroll
            for (int hb = 0; hb < 4; hb += 2) {
                uint32_t lo[4], hi[4];
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const int hc = hb + z / 2, e = z % 2, h = hc * 16 + g * 4;
                    const bf16* qp = q + ((size_t)row * 64 + h) * D + dc * 16 + r;
                    lo[z]          = (uint32_t)qp[(2 * e) * D];
                    hi[z]          = (uint32_t)qp[(2 * e + 1) * D];
                }
                asm volatile(""
                             : "+v"(lo[0]),
                               "+v"(hi[0]),
                               "+v"(lo[1]),
                               "+v"(hi[1]),
                               "+v"(lo[2]),
                               "+v"(hi[2]),
                               "+v"(lo[3]),
                               "+v"(hi[3]));
#    pragma unroll
                for (int z = 0; z < 4; z++) qdk[dl][hb + z / 2][z % 2] = lo[z] | (hi[z] << 16);
            }
        }
    }
    DUFragment<accumulator, 16, 16, 16, float> dqacc[2][ND];
    float dwacc[2][4];
#    pragma unroll
    for (int hs = 0; hs < 2; hs++) {
#    pragma unroll
        for (int dc = 0; dc < ND; dc++) du_fill_fragment(dqacc[hs][dc], 0.f);
#    pragma unroll
        for (int j = 0; j < 4; j++) dwacc[hs][j] = 0.f;
    }
    auto prefetch = [&](int shared_idx, uint4* regs) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const int u = threadIdx.x + j * 128, ix = __shfl(shared_idx, warp * 4 + g + j * 8, 64);
            regs[j] =
                (ix >= 0 && ix < totalK) ? *(const uint4*)(k + (size_t)ix * D + (u % 16) * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    auto commit = [&](const uint4* regs) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const int u                                     = threadIdx.x + j * 128;
            *(uint4*)(klds + (u / 16) * KLD + (u % 16) * 8) = regs[j];
        }
    };
    int current_idx = r < valid ? kbase + r : -1, future_idx = 16 + r < valid ? kbase + 16 + r : -1;
    float carried_score = r < valid ? signal[r] : 0.f;
#    if defined(__gfx938__)
    const auto stage_direct = [&](int offset, hbf16* destination) {
        using Descriptor    = unsigned __attribute__((ext_vector_type(4)));
        const int first_key = kbase + offset;
        const int live_keys = max(0, min(16, min(valid - offset, totalK - first_key)));
        // The descriptor keeps padding in the final causal tile zero.
        const auto base             = reinterpret_cast<uint64_t>(k + static_cast<size_t>(first_key) * D);
        const Descriptor descriptor = {
            unsigned(__builtin_amdgcn_readfirstlane(unsigned(base))),
            unsigned(__builtin_amdgcn_readfirstlane(unsigned(base >> 32))) | 0x40000000u,
            unsigned(__builtin_amdgcn_readfirstlane(unsigned(live_keys))) * D * unsigned(sizeof(bf16)),
            0x00020000u};
#        pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int packet   = threadIdx.x + part * 128;
            const unsigned lds = __builtin_amdgcn_readfirstlane(
                unsigned(reinterpret_cast<uint64_t>(destination + (warp + part * 2) * 512)));
            // Keep each 16-byte vector contiguous and distribute key rows across LDS banks.
            const int key                = packet / 16;
            const int column_packet      = (packet & 15) ^ (key & 7);
            const unsigned global_offset = (key * 16 + column_packet) * 16;
            asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds" ::"v"(global_offset),
                         "s"(lds),
                         "s"(descriptor)
                         : "m0", "memory");
        }
    };
    if constexpr (direct_k) {
        if (chunks != 0) stage_direct(0, klds);
    } else
#    endif
    {
        uint4 initial[2];
        prefetch(current_idx, initial);
        commit(initial);
        __syncthreads();
    }
    for (int chunk = 0; chunk < chunks; chunk++) {
        const int next_idx = future_idx, pos = (chunk + 2) * 16 + r;
        const int after_idx = pos < valid ? kbase + pos : -1;
        uint4 next_k[2];
#    if defined(__gfx938__)
        if constexpr (direct_k) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();

        } else
#    endif
            if (chunk + 1 < chunks)
            prefetch(next_idx, next_k);
        const float score      = carried_score;
        const float next_score = (chunk + 1) * 16 + r < valid ? signal[(chunk + 1) * 16 + r] : 0.f;
        uint16_t grad[2][4];
        // K is read-only between commit barriers. Share each raw col-major
        // fragment across both head groups; each dot[hs] keeps ascending DC order.
        DUFragment<accumulator, 16, 16, 16, float> dot[2];
#    pragma unroll
        for (int hs = 0; hs < 2; hs++) du_fill_fragment(dot[hs], 0.f);
#    pragma unroll
        for (int dc = 0; dc < ND; dc++) {
            DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> kb;
            if constexpr (direct_k) {
                const int column                   = (dc * 16 + g * 4) ^ ((r & 7) * 8);
                *reinterpret_cast<uint64_t*>(kb.x) = *reinterpret_cast<const uint64_t*>(klds + r * KLD + column);
            } else {
                du_load_matrix_sync(kb, klds + dc * 16, KLD);
            }
#    pragma unroll
            for (int hs = 0; hs < 2; hs++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                *(uint64_t*)a.x = qa[hs][dc];
                du_mma_sync(dot[hs], a, kb, dot[hs]);
            }
        }
#    pragma unroll
        for (int hs = 0; hs < 2; hs++) {
            hbf16* mt = mask + (hs * 2 + warp) * 320;
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                const int col  = g + 4 * j;
                const float ds = __shfl(score, col, 64), v = dot[hs].x[j] * sm_scale;
                hbf16 rounded = idxb_rne(v > 0.f ? ds * wh[hs] : 0.f);
                grad[hs][j]   = *(uint16_t*)&rounded;
                if constexpr (!direct_k) mt[col * 20 + r] = rounded;
                dwacc[hs][j] += ds * (v > 0.f ? v : 0.f);
            }
        }
#    if defined(__gfx938__)
        if constexpr (Ordered && !direct_k) {
            // Each wave reads its own dS tile. No other wave writes these
            // LDS addresses, and waiting on LDS orders the intra-wave exchange.
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            const int key  = lane / 4;
            const int head = (lane % 4) * 4;
            if (chunk * 16 + key < valid) {
                auto* dst = reinterpret_cast<bf16*>(dk_float) + (size_t(row) * topk + chunk * 16 + key) * 64 + head;
#        pragma unroll
                for (int hg = 0; hg < 2; ++hg) {
                    const int tile                                = hg * 2 + warp;
                    const auto* src                               = mask + tile * 320 + key * 20 + head;
                    *reinterpret_cast<uint64_t*>(dst + tile * 16) = *reinterpret_cast<const uint64_t*>(src);
                }
            }
        } else if constexpr (!direct_k) {
            __syncthreads();
        }
#    else
        __syncthreads();
        if constexpr (Ordered) {
            // Keep the established 64-head per-slot layout for ordered dK.
            auto* ds      = reinterpret_cast<bf16*>(dk_float) + (size_t(row) * topk + chunk * 16) * 64;
            const int key = threadIdx.x / 8, head = threadIdx.x % 8 * 8;
            if (chunk * 16 + key < valid) {
                auto* dst       = reinterpret_cast<uint64_t*>(ds + key * 64 + head);
                const auto* src = reinterpret_cast<const uint64_t*>(mask + head / 16 * 320 + key * 20 + head % 16);
                dst[0]          = src[0];
                dst[1]          = src[1];
            }
        }
#    endif
        if constexpr (!Ordered) {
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
            idxb_floatx4 av[4];
#    pragma unroll
            for (int dl = 0; dl < 4; dl++)
                av[dl] = {sm_scale * dkacc[dl].x[0],
                          sm_scale * dkacc[dl].x[1],
                          sm_scale * dkacc[dl].x[2],
                          sm_scale * dkacc[dl].x[3]};
            uint64_t address =
                (uint64_t)dk_float + (((uint64_t)(uint32_t)current_idx) * D + warp * 16 + 4 * g) * sizeof(float);
            const uint64_t live = __ballot(current_idx >= 0 && current_idx < totalK);
            uint64_t saved;
            // Source-backed no-return x4 atomic, probed on gfx936; no global-load
            // consumer follows until the explicit vmcnt(0) below.
#    if defined(__gfx92a__)
            if ((live >> (threadIdx.x & 63)) & 1u) {
                auto* dst = reinterpret_cast<float*>(address);
                idxb_atomic_add_contiguous(dst, av[0]);
                idxb_atomic_add_contiguous(dst + 32, av[1]);
                idxb_atomic_add_contiguous(dst + 64, av[2]);
                idxb_atomic_add_contiguous(dst + 96, av[3]);
            }
#    else
            asm volatile("s_and_saveexec_b64 %[saved], %[live]\n\t"
                   "global_atomic_add_f32_x4 %[addr], %[v0], off\n\t"
                   "global_atomic_add_f32_x4 %[addr], %[v1], off offset:128\n\t"
                   "global_atomic_add_f32_x4 %[addr], %[v2], off offset:256\n\t"
                   "global_atomic_add_f32_x4 %[addr], %[v3], off offset:384\n\t"
                   "s_mov_b64 exec, %[saved]"
          :[saved] "=&s"(saved)
          :[v0] "v"(av[0]),[v1] "v"(av[1]),[v2] "v"(av[2]),[v3] "v"(av[3]),[addr] "v"(address),[live] "s"(live):"exec","memory");
#    endif
        }
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq[2];
        typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
        if constexpr (direct_k) {
            constexpr int pitch = 40;
            auto* wave_ds       = mask + warp * 16 * pitch;
            const unsigned base = unsigned(size_t(wave_ds + (r % 4) * pitch + (r / 4) * 2 + g * 8));
            const uint32_t key0 = uint32_t(grad[0][0]) | (uint32_t(grad[1][0]) << 16);
            const uint32_t key1 = uint32_t(grad[0][1]) | (uint32_t(grad[1][1]) << 16);
            const uint32_t key2 = uint32_t(grad[0][2]) | (uint32_t(grad[1][2]) << 16);
            const uint32_t key3 = uint32_t(grad[0][3]) | (uint32_t(grad[1][3]) << 16);
            // MMAC produces keys g+4*j. Write them directly into the tile shared
            // by the adjacent-key dQ fragments and the coalesced workspace store.
            asm volatile(
                "ds_write2_b32 %0, %1, %2 offset0:0 offset1:80\n\t" "ds_write2_b32 %0, %3, %4 offset0:160 "
                                                                    "offset1:240" ::"v"(base),
                "v"(key0),
                "v"(key1),
                "v"(key2),
                "v"(key3)
                : "memory");
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            using Pair                   = unsigned __attribute__((ext_vector_type(2)));
            const unsigned dq_address    = unsigned(size_t(wave_ds + (g * 4 + r % 4) * pitch + (r / 4) * 2));
            const unsigned store_address = unsigned(size_t(wave_ds + (lane / 4) * pitch + (lane % 4) * 8));
            Pair pair01, pair23;
            mat4 packed_ds;
            asm volatile("ds_read2_b32 %0, %3 offset0:0 offset1:4\n\t"
                         "ds_read2_b32 %1, %3 offset0:8 offset1:12\n\t"
                         "ds_read_m32x16_b16_alt %2, %4"
                         : "=&v"(pair01), "=&v"(pair23), "=v"(packed_ds)
                         : "v"(dq_address), "v"(store_address) : "memory");
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(pair01), "+v"(pair23), "+v"(packed_ds)::"memory");
            auto* lower   = reinterpret_cast<uint32_t*>(adq[0].x);
            auto* upper   = reinterpret_cast<uint32_t*>(adq[1].x);
            lower[0]      = (pair01[0] & 0xffffu) | (pair01[1] << 16);
            lower[1]      = (pair23[0] & 0xffffu) | (pair23[1] << 16);
            upper[0]      = (pair01[0] >> 16) | (pair01[1] & 0xffff0000u);
            upper[1]      = (pair23[0] >> 16) | (pair23[1] & 0xffff0000u);
            const int key = chunk * 16 + lane / 4;
            if (key < valid) {
                auto* dst =
                    reinterpret_cast<bf16*>(dk_float) + (size_t(row) * topk + key) * 64 + warp * 16 + (lane % 4) * 4;
                *reinterpret_cast<uint64_t*>(dst)      = uint64_t(packed_ds[0]) | (uint64_t(packed_ds[1]) << 32);
                *reinterpret_cast<uint64_t*>(dst + 32) = uint64_t(packed_ds[2]) | (uint64_t(packed_ds[3]) << 32);
            }
        } else {
#    pragma unroll
            for (int hs = 0; hs < 2; hs++) {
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
                ((unsigned*)adq[hs].x)[0] = lo;
                ((unsigned*)adq[hs].x)[1] = hi;
            }
        }
#    pragma unroll
        for (int zb = 0; zb < 4; zb += 2) {
            mat4 packed[2];
#    pragma unroll
            for (int j = 0; j < 2; j++) {
                const int z = zb + j, key = lane / 4;
                int column = z * 32 + (lane % 4) * 8;
                if constexpr (direct_k) column ^= (key & 7) * 8;
                const unsigned addr = unsigned(size_t(klds + key * KLD + column));
                asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed[j]) : "v"(addr) : "memory");
            }
            // Existing source-backed vector-output wait retains every physical
            // return until both matrix reads complete. No guessed nonzero wait.
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(packed[0]), "+v"(packed[1])::"memory");
#    pragma unroll
            for (int hs = 0; hs < 2; hs++) {
#    pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int z = zb + j;
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                    ((uint32_t*)b0.x)[0] = packed[j][0];
                    ((uint32_t*)b0.x)[1] = packed[j][1];
                    ((uint32_t*)b1.x)[0] = packed[j][2];
                    ((uint32_t*)b1.x)[1] = packed[j][3];
#    if defined(__gfx938__)
                    if constexpr (direct_k) {
                        const auto accumulate = [&](auto& acc, const auto& b) {
                            using S4          = short __attribute__((ext_vector_type(4)));
                            using F4          = float __attribute__((ext_vector_type(4)));
                            const auto a_regs = *reinterpret_cast<const S4*>(adq[hs].x);
                            const auto b_regs = *reinterpret_cast<const S4*>(b.x);
                            const auto c_regs = *reinterpret_cast<const F4*>(acc.x);
                            __DU_MMA_VOLATILE__ auto result =
                                __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a_regs, b_regs, c_regs, true, false);
                            *reinterpret_cast<F4*>(acc.x) = result;
                        };
                        accumulate(dqacc[hs][2 * z], b0);
                        accumulate(dqacc[hs][2 * z + 1], b1);
                    } else
#    endif
                    {
                        du_mma_sync(dqacc[hs][2 * z], adq[hs], b0, dqacc[hs][2 * z]);
                        du_mma_sync(dqacc[hs][2 * z + 1], adq[hs], b1, dqacc[hs][2 * z + 1]);
                    }
                }
            }
        }

#    if defined(__gfx938__)
        if constexpr (direct_k) {
            __syncthreads();
            if (chunk + 1 < chunks) stage_direct((chunk + 1) * 16, klds);
        } else
#    endif
            if constexpr (!direct_k) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            if (chunk + 1 < chunks) commit(next_k);
            __syncthreads();
        }
        current_idx   = next_idx;
        future_idx    = after_idx;
        carried_score = next_score;
    }
#    pragma unroll
    for (int hs = 0; hs < 2; hs++) {
        const int h = hs * 32 + warp * 16 + r;
        bf16* dest  = dq + ((size_t)row * 64 + h) * D;
#    pragma unroll
        for (int dc = 0; dc < ND; dc += 2) {
            uint32_t v[4], x[4], y[4];
#    pragma unroll
            for (int z = 0; z < 4; z++)
                v[z] = hip_dsa_numeric::bf16_pair(sm_scale * dqacc[hs][dc].x[z], sm_scale * dqacc[hs][dc + 1].x[z]);
            if constexpr (direct_k) {
                // LIT already places adjacent even/odd pairs in output order.
                *(uint4*)(dest + (dc / 2) * 32 + g * 8) = make_uint4(v[0], v[1], v[2], v[3]);
            } else {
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
        }
        float v  = (dwacc[hs][0] + dwacc[hs][1] + dwacc[hs][2] + dwacc[hs][3]);
        v       += __shfl_xor(v, 16);
        v       += __shfl_xor(v, 32);
        if (g == 0) dw[(size_t)row * 64 + h] = float_to_bf16(v);
    }
#endif
}

template<bool THD = false, bool OrderedDs = false>
__global__ __launch_bounds__(128, 1) void dense_bwd_pair32_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ k, float* __restrict__ target,
    const float* __restrict__ predict, const int* __restrict__ idxs, bf16* __restrict__ dq, bf16* __restrict__ dw,
    float* __restrict__ dk_float, bf16* __restrict__ dk, int* done_count, int B, int Sq, int Sk, int Hq, int topk,
    float sm_scale, float loss_coeff, DenseIndexerGradLoss grad_loss, bool topk_indices_global, const int* cuq,
    const int* cuk, const int* offsets, int nseq, int rows, int totalK, int ratio, const int* flags, int kparts) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int D = 128, KLD = 136, ND = 8;
    const int row = blockIdx.x * 2, lane = threadIdx.x & 63, warp = threadIdx.x >> 6;
    const int r = lane & 15, g = lane >> 4;
    bool safe = false;
    if (flags && row + 1 < rows && row / Sq == (row + 1) / Sq && flags[16 + row] == 0 && flags[17 + row] == 0) {
        safe = true;
        for (int part = 0; part < kparts; part++) safe &= flags[part] == 0;
    }
    if (!safe) return;
    extern __shared__ char raw[];
    hbf16* klds            = (hbf16*)raw;
    float* red             = (float*)(klds + 16 * KLD);
    hbf16* mask            = (hbf16*)(red + 128);
    const int kbase        = (row / Sq) * Sk;
    const int valid[2]     = {min(Sk, int(((long long)(row % Sq) + 1) / ratio)),
                              min(Sk, int(((long long)((row + 1) % Sq) + 1) / ratio))};
    const int chunks       = (valid[1] + 15) / 16;
    const float* signal[2] = {target + (size_t)row * topk, target + (size_t)(row + 1) * topk};
    uint64_t qa[2][ND];
    float wh[2];
#    pragma unroll
    for (int hs = 0; hs < 2; hs++) {
        const int h = warp * 16 + r;
        wh[hs]      = bf16_to_float(w[(size_t)(row + hs) * 64 + h]);
#    pragma unroll
        for (int dc = 0; dc < ND; dc++)
            qa[hs][dc] = *(const uint64_t*)(q + ((size_t)(row + hs) * 64 + h) * D + dc * 16 + g * 4);
    }
    uint32_t qdk[2][4][2][2];
    if constexpr (!OrderedDs) {
#    pragma unroll
        for (int qq = 0; qq < 2; qq++) {
#    pragma unroll
            for (int dl = 0; dl < 4; dl++) {
                const int dc = warp + dl * 2;
#    pragma unroll
                for (int hc = 0; hc < 2; hc++) {
                    const int h    = hc * 16 + g * 4;
                    const bf16* qp = q + ((size_t)(row + qq) * 64 + h) * D + dc * 16 + r;
#    pragma unroll
                    for (int e = 0; e < 2; e++) {
                        uint32_t v = (uint32_t)qp[(2 * e) * D] | ((uint32_t)qp[(2 * e + 1) * D] << 16);
                        asm volatile("" : "+v"(v));
                        qdk[qq][dl][hc][e] = v;
                    }
                }
            }
        }
    }
    DUFragment<accumulator, 16, 16, 16, float> dqacc[2][ND];
    float dwacc[2][4];
#    pragma unroll
    for (int hs = 0; hs < 2; hs++) {
#    pragma unroll
        for (int dc = 0; dc < ND; dc++) du_fill_fragment(dqacc[hs][dc], 0.f);
#    pragma unroll
        for (int j = 0; j < 4; j++) dwacc[hs][j] = 0.f;
    }
    auto prefetch = [&](int shared_idx, uint4* regs) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const int u = threadIdx.x + j * 128, ix = __shfl(shared_idx, warp * 4 + g + j * 8, 64);
            regs[j] =
                (ix >= 0 && ix < totalK) ? *(const uint4*)(k + (size_t)ix * D + (u % 16) * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    auto commit = [&](const uint4* regs) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const int u                                     = threadIdx.x + j * 128;
            *(uint4*)(klds + (u / 16) * KLD + (u % 16) * 8) = regs[j];
        }
    };
    int current_idx = r < valid[1] ? kbase + r : -1, future_idx = 16 + r < valid[1] ? kbase + 16 + r : -1;
    float carried_score[2] = {r < valid[0] ? signal[0][r] : 0.f, r < valid[1] ? signal[1][r] : 0.f};
    uint4 initial[2];
    prefetch(current_idx, initial);
    commit(initial);
    __syncthreads();
    for (int chunk = 0; chunk < chunks; chunk++) {
        const int next_idx = future_idx, pos = (chunk + 2) * 16 + r;
        const int after_idx = pos < valid[1] ? kbase + pos : -1;
        uint4 next_k[2];
        if (chunk + 1 < chunks) prefetch(next_idx, next_k);
        const float next_score[2] = {(chunk + 1) * 16 + r < valid[0] ? signal[0][(chunk + 1) * 16 + r] : 0.f,
                                     (chunk + 1) * 16 + r < valid[1] ? signal[1][(chunk + 1) * 16 + r] : 0.f};
        uint16_t grad[2][4];
        // K is read-only between commit barriers. Share each raw col-major
        // fragment across both queries; each dot keeps ascending DC order.
        DUFragment<accumulator, 16, 16, 16, float> dot[2];
#    pragma unroll
        for (int hs = 0; hs < 2; hs++) du_fill_fragment(dot[hs], 0.f);
#    pragma unroll
        for (int dc = 0; dc < ND; dc++) {
            DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> kb;
            du_load_matrix_sync(kb, klds + dc * 16, KLD);
#    pragma unroll
            for (int hs = 0; hs < 2; hs++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                *(uint64_t*)a.x = qa[hs][dc];
                du_mma_sync(dot[hs], a, kb, dot[hs]);
            }
        }
#    pragma unroll
        for (int hs = 0; hs < 2; hs++) {
            hbf16* mt = mask + (hs * 2 + warp) * 320;
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                const int col  = g + 4 * j;
                const float ds = __shfl(carried_score[hs], col, 64), v = dot[hs].x[j] * sm_scale;
                const bool live   = chunk * 16 + col < valid[hs];
                hbf16 rounded     = idxb_rne(live && v > 0.f ? ds * wh[hs] : 0.f);
                grad[hs][j]       = *(uint16_t*)&rounded;
                mt[col * 20 + r]  = rounded;
                dwacc[hs][j]     += live ? ds * (v > 0.f ? v : 0.f) : 0.f;
            }
        }
        if constexpr (OrderedDs) {
            // The proof rejects any live upper Q head. The ordered dK owner
            // reads only the lower 32 entries of each slot for these rows.
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const int key  = lane / 4;
            const int head = (lane % 4) * 4;
#    pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                if (chunk * 16 + key < valid[qq]) {
                    auto* dest = reinterpret_cast<bf16*>(dk_float) + (size_t(row + qq) * topk + chunk * 16 + key) * 64 +
                                 warp * 16 + head;
                    const auto* src = reinterpret_cast<const uint64_t*>(mask + (qq * 2 + warp) * 320 + key * 20 + head);
                    *reinterpret_cast<uint64_t*>(dest) = *src;
                }
            }
        } else {
            __syncthreads();
            DUFragment<accumulator, 16, 16, 16, float> dkacc[4];
#    pragma unroll
            for (int dl = 0; dl < 4; dl++) du_fill_fragment(dkacc[dl], 0.f);
#    pragma unroll
            for (int qq = 0; qq < 2; qq++) {
#    pragma unroll
                for (int hc = 0; hc < 2; hc++) {
                    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                    *(uint64_t*)a.x = *(const uint64_t*)(mask + (qq * 2 + hc) * 320 + r * 20 + g * 4);
#    pragma unroll
                    for (int dl = 0; dl < 4; dl++) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb;
                        ((uint32_t*)qb.x)[0] = qdk[qq][dl][hc][0];
                        ((uint32_t*)qb.x)[1] = qdk[qq][dl][hc][1];
                        du_mma_sync(dkacc[dl], a, qb, dkacc[dl]);
                    }
                }
            }
            idxb_floatx4 av[4];
#    pragma unroll
            for (int dl = 0; dl < 4; dl++) av[dl] = {dkacc[dl].x[0], dkacc[dl].x[1], dkacc[dl].x[2], dkacc[dl].x[3]};
            uint64_t address =
                (uint64_t)dk_float + (((uint64_t)(uint32_t)current_idx) * D + warp * 16 + 4 * g) * sizeof(float);
            const uint64_t live = __ballot(current_idx >= 0 && current_idx < totalK);
            uint64_t saved;
            // Source-backed no-return x4 atomic, probed on gfx936; no global-load
            // consumer follows until the explicit vmcnt(0) below.
#    if defined(__gfx92a__)
            if ((live >> (threadIdx.x & 63)) & 1u) {
                auto* dst = reinterpret_cast<float*>(address);
                idxb_atomic_add_contiguous(dst, av[0]);
                idxb_atomic_add_contiguous(dst + 32, av[1]);
                idxb_atomic_add_contiguous(dst + 64, av[2]);
                idxb_atomic_add_contiguous(dst + 96, av[3]);
            }
#    else
            asm volatile("s_and_saveexec_b64 %[saved], %[live]\n\t"
                   "global_atomic_add_f32_x4 %[addr], %[v0], off\n\t"
                   "global_atomic_add_f32_x4 %[addr], %[v1], off offset:128\n\t"
                   "global_atomic_add_f32_x4 %[addr], %[v2], off offset:256\n\t"
                   "global_atomic_add_f32_x4 %[addr], %[v3], off offset:384\n\t"
                   "s_mov_b64 exec, %[saved]"
          :[saved] "=&s"(saved)
          :[v0] "v"(av[0]),[v1] "v"(av[1]),[v2] "v"(av[2]),[v3] "v"(av[3]),[addr] "v"(address),[live] "s"(live):"exec","memory");
#    endif
        }
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> adq[2];
#    pragma unroll
        for (int hs = 0; hs < 2; hs++) {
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
            ((unsigned*)adq[hs].x)[0] = lo;
            ((unsigned*)adq[hs].x)[1] = hi;
        }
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
            // Existing source-backed vector-output wait retains every physical
            // return until both matrix reads complete. No guessed nonzero wait.
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(packed[0]), "+v"(packed[1])::"memory");
#    pragma unroll
            for (int hs = 0; hs < 2; hs++) {
#    pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int z = zb + j;
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                    ((uint32_t*)b0.x)[0] = packed[j][0];
                    ((uint32_t*)b0.x)[1] = packed[j][1];
                    ((uint32_t*)b1.x)[0] = packed[j][2];
                    ((uint32_t*)b1.x)[1] = packed[j][3];
                    du_mma_sync(dqacc[hs][2 * z], adq[hs], b0, dqacc[hs][2 * z]);
                    du_mma_sync(dqacc[hs][2 * z + 1], adq[hs], b1, dqacc[hs][2 * z + 1]);
                }
            }
        }

        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (chunk + 1 < chunks) commit(next_k);
        __syncthreads();
        current_idx      = next_idx;
        future_idx       = after_idx;
        carried_score[0] = next_score[0];
        carried_score[1] = next_score[1];
    }
#    pragma unroll
    for (int hs = 0; hs < 2; hs++) {
        const int h = warp * 16 + r;
        bf16* dest  = dq + ((size_t)(row + hs) * 64 + h) * D;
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
        if (g == 0) dw[(size_t)(row + hs) * 64 + h] = float_to_bf16(v);
    }
    const bf16 z = float_to_bf16(sm_scale * 0.f);
#    pragma unroll
    for (int qq = 0; qq < 2; qq++) {
        for (int u = threadIdx.x; u < 32 * 128; u += 128) dq[(size_t)(row + qq) * 64 * 128 + 32 * 128 + u] = z;
        if (threadIdx.x < 32) dw[(size_t)(row + qq) * 64 + 32 + threadIdx.x] = float_to_bf16(0.f);
    }
#endif
}

template<bool THD = false, bool QProof = false>
static __global__ void dense_score_grad_prepass(const float* target, const float* norm, float* logits, const float* lse,
                                                const int* cuq, const int* cuk, const int* offsets, int nseq, int Sq,
                                                int Sk, int stride, int totalK, int rows, int ratio, float loss,
                                                DenseIndexerGradLoss grad, const bf16* q, const bf16* w, const bf16* k,
                                                float scale, int* flags, int kparts) {
    __shared__ float red[4];
    int row = blockIdx.x, valid;
    if constexpr (THD) {
        ThdRowMeta meta = thd_row_meta(cuq, cuk, nseq, row, totalK);
        valid           = min(stride, thd_col_limit(meta, ratio, offsets));
    } else
        valid = min(Sk, int(((long long)(row % Sq) + 1) / ratio));
    float* signal   = logits + (size_t)row * stride;
    bool bad_signal = false;
    if (isfinite(norm[row]) && norm[row] > 1e-10f) {
        if constexpr (QProof) {
            if (flags) {
                bad_signal =
                    dsa_dense_score_grad<true>(target + size_t(row) * stride,
                                               norm[row],
                                               signal,
                                               lse[row],
                                               signal,
                                               red,
                                               stride,
                                               valid,
                                               (loss / float(rows)) * (grad.device ? *grad.device : grad.host));
            } else {
                dsa_dense_score_grad(target + size_t(row) * stride,
                                     norm[row],
                                     signal,
                                     lse[row],
                                     signal,
                                     red,
                                     stride,
                                     valid,
                                     (loss / float(rows)) * (grad.device ? *grad.device : grad.host));
            }
        } else {
            dsa_dense_score_grad(target + size_t(row) * stride,
                                 norm[row],
                                 signal,
                                 lse[row],
                                 signal,
                                 red,
                                 stride,
                                 valid,
                                 (loss / float(rows)) * (grad.device ? *grad.device : grad.host));
        }
    }
    if (flags) {
        bool bad = scale != 1.f || !isfinite(norm[row]) || norm[row] <= 1e-10f;
        if constexpr (QProof)
            bad |= flags[16 + row] != 0;
        else {
            const auto* qp = reinterpret_cast<const uint64_t*>(q + ((size_t)row * 64 + 32) * 128);
            for (int i = threadIdx.x; i < 32 * 128 / 4; i += 256) bad |= (qp[i] & 0x7fff7fff7fff7fffULL) != 0;
        }
        if (threadIdx.x < 32) {
            bad |= (w[(size_t)row * 64 + 32 + threadIdx.x] & 0x7fff) != 0;
            bad |= (w[(size_t)row * 64 + threadIdx.x] & 0x7fff) > 0x4100;
        }
        if constexpr (!QProof) {
            const unsigned* lowerq = (const unsigned*)(q + (size_t)row * 64 * 128);
            for (int i = threadIdx.x; i < 32 * 128 / 2; i += 256) {
                unsigned x  = lowerq[i];
                bad        |= (x & 0x7fffu) > 0x4100u || ((x >> 16) & 0x7fffu) > 0x4100u;
            }
        }
        if constexpr (QProof)
            bad |= bad_signal;
        else {
            for (int i = threadIdx.x; i < stride; i += 256) bad |= !isfinite(signal[i]) || fabsf(signal[i]) > .01f;
        }
        __shared__ int proof[4];
        int wb = __ballot(bad) != 0;
        if ((threadIdx.x & 63) == 0) proof[threadIdx.x >> 6] = wb;
        __syncthreads();
        if (threadIdx.x == 0) flags[16 + row] = proof[0] | proof[1] | proof[2] | proof[3];
        if constexpr (!QProof) {
            if (blockIdx.x < kparts) {
                bool badk          = false;
                const unsigned* kp = (const unsigned*)k;
                for (size_t i  = (size_t)blockIdx.x * 256 + threadIdx.x; i < (size_t)totalK * 64;
                     i        += (size_t)kparts * 256) {
                    unsigned x  = kp[i];
                    badk       |= (x & 0x7fffu) > 0x4100u || ((x >> 16) & 0x7fffu) > 0x4100u;
                }
                __syncthreads();
                wb = __ballot(badk) != 0;
                if ((threadIdx.x & 63) == 0) proof[threadIdx.x >> 6] = wb;
                __syncthreads();
                if (threadIdx.x == 0) flags[blockIdx.x] = proof[0] | proof[1] | proof[2] | proof[3];
            }
        }
    }
}
// Use the existing loss-reduction barrier to publish the packed Q head mask.
template<bool THD>
static __global__ void idxb_dense_prepare_pairs(const float* target, const float* norm, float* logits, const float* lse,
                                                const int* cuq, const int* cuk, const int* offsets, int nseq, int Sq,
                                                int Sk, int stride, int totalK, int rows, int ratio, float loss,
                                                DenseIndexerGradLoss grad, const bf16* q, uint64_t* packed) {
#if defined(__gfx938__)
    const int row = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(row) * stride;
    int valid;
    if constexpr (THD) {
        const ThdRowMeta meta = thd_row_meta(cuq, cuk, nseq, row, totalK);
        valid                 = min(stride, thd_col_limit(meta, ratio, offsets));
    } else {
        valid = min(Sk, int(((long long)(row % Sq) + 1) / ratio));
    }
    __shared__ float reduction[4];
    __shared__ int upper[4];
    {
        const bf16* query        = q + size_t(row) * 64 * 128;
        auto* pairs              = reinterpret_cast<uint4*>(packed + size_t(row) * 8 * 4 * 64);
        const auto read_fragment = [&](int tile, int head_group, int lane) {
            const int col   = tile * 16 + (lane & 15);
            const int head  = head_group * 16 + (lane >> 4) * 4;
            const auto* src = query + head * 128 + col;
            return uint64_t(src[0]) | (uint64_t(src[128]) << 16) | (uint64_t(src[256]) << 32) |
                   (uint64_t(src[384]) << 48);
        };
        bool has_upper = false;
        for (int i = tid; i < 4 * 4 * 64; i += 256) {
            const int tile = 2 * (i / 256), lane = i & 63, head_group = (i / 64) % 4;
            const uint64_t left  = read_fragment(tile, head_group, lane);
            const uint64_t right = read_fragment(tile + 1, head_group, lane);
            pairs[i]   = make_uint4(unsigned(left), unsigned(left >> 32), unsigned(right), unsigned(right >> 32));
            has_upper |= head_group >= 2 && ((left | right) & 0x7fff7fff7fff7fffULL) != 0;
        }
        const int live = __any(has_upper);
        if ((tid & 63) == 0) upper[tid / 64] = live;
    }
    const float scale     = (loss / float(rows)) * (grad.device ? *grad.device : grad.host);
    const float logsumexp = lse[row], target_norm = norm[row];
    float* signal        = logits + base;
    const bool live_norm = isfinite(target_norm) && target_norm > 1e-10f;
    const float sum =
        idxb_dense_loss_sum(target + base, target_norm, signal, logsumexp, reduction, live_norm ? valid : 0, scale);
    if (tid == 0)
        reinterpret_cast<int*>(packed + size_t(rows) * 8 * 4 * 64)[row] = upper[0] | upper[1] | upper[2] | upper[3];
    if (!live_norm) return;
    for (int i = tid; i < stride; i += 256)
        signal[i] =
            i < valid ? idxb_dense_loss_cell(target[base + i], target_norm, signal[i] - logsumexp, sum, scale) : 0.0f;
#endif
}

template<bool ProveRows = false>
static __global__ void idxb_pack_ordered_q(const bf16* q, uint64_t* packed, int rows, int* flags = nullptr,
                                           const bf16* k = nullptr, int key_rows = 0, int key_parts = 0) {
    const size_t row         = blockIdx.x;
    const bf16* query        = q + size_t(row) * 64 * 128;
    auto* fragments          = packed + size_t(row) * 8 * 4 * 64;
    const auto read_fragment = [&](int tile, int head_group, int lane) {
        const int col   = tile * 16 + (lane & 15);
        const int head  = head_group * 16 + (lane >> 4) * 4;
        const auto* src = query + head * 128 + col;
        return uint64_t(src[0]) | (uint64_t(src[128]) << 16) | (uint64_t(src[256]) << 32) | (uint64_t(src[384]) << 48);
    };
#if defined(__gfx938__)
    bool has_upper = false;
    bool bad_lower = false;
    if constexpr (ProveRows) {
        // The compact dK path never reads an all-zero row's upper Q heads.
        // Test those payloads coalesced and only pack them when needed.
        const auto* upper_q = reinterpret_cast<const uint64_t*>(query + 32 * 128);
        for (int i = threadIdx.x; i < 32 * 128 / 4; i += blockDim.x)
            has_upper |= (upper_q[i] & 0x7fff7fff7fff7fffULL) != 0;
        for (int i = threadIdx.x; i < 8 * 2 * 64; i += blockDim.x) {
            const int tile = i / 128, lane = i & 63, head_group = (i / 64) % 2;
            const uint64_t bits                            = read_fragment(tile, head_group, lane);
            fragments[tile * 256 + head_group * 64 + lane] = bits;
            const uint64_t magnitude                       = bits & 0x7fff7fff7fff7fffULL;
            bad_lower |= ((magnitude + 0x3eff3eff3eff3effULL) & 0x8000800080008000ULL) != 0;
        }
    } else
#endif
    {
        for (int i = threadIdx.x; i < 8 * 4 * 64; i += blockDim.x) {
            const int tile = i / 256, lane = i & 63, head_group = (i / 64) % 4;
            const uint64_t bits = read_fragment(tile, head_group, lane);
            fragments[i]        = bits;
#if defined(__gfx938__)
            has_upper |= head_group >= 2 && (bits & 0x7fff7fff7fff7fffULL) != 0;
#endif
        }
    }
#if defined(__gfx938__)
    auto* upper = reinterpret_cast<int*>(packed + size_t(rows) * 8 * 4 * 64);
    if constexpr (ProveRows) {
        // Q packing runs before the score gradient. Reserve its first
        // key_parts CTAs for independent coalesced K proof scans as well.
        bool bad_key = false;
        if (blockIdx.x < key_parts) {
            const auto* words = reinterpret_cast<const unsigned*>(k);
            for (size_t i  = size_t(blockIdx.x) * 256 + threadIdx.x; i < size_t(key_rows) * 64;
                 i        += size_t(key_parts) * 256) {
                const unsigned magnitude  = words[i] & 0x7fff7fffu;
                bad_key                  |= ((magnitude + 0x3eff3effu) & 0x80008000u) != 0;
            }
        }
        const unsigned status =
            unsigned(__any(has_upper)) | (unsigned(__any(bad_lower)) << 1) | (unsigned(__any(bad_key)) << 2);
        __shared__ unsigned wave_status[4];
        if ((threadIdx.x & 63) == 0) wave_status[threadIdx.x >> 6] = status;
        __syncthreads();
        const unsigned combined = wave_status[0] | wave_status[1] | wave_status[2] | wave_status[3];
        if (threadIdx.x == 0) {
            upper[row]      = combined & 1u;
            flags[16 + row] = (combined & 3u) != 0;
            if (blockIdx.x < key_parts) flags[blockIdx.x] = (combined & 4u) != 0;
        }
        if ((combined & 1u) != 0) {
            for (int i = threadIdx.x; i < 8 * 2 * 64; i += blockDim.x) {
                const int tile = i / 128, lane = i & 63, head_group = (i / 64) % 2 + 2;
                fragments[tile * 256 + head_group * 64 + lane] = read_fragment(tile, head_group, lane);
            }
        }
    } else {
        const bool full = __syncthreads_or(has_upper);
        if (threadIdx.x == 0) upper[row] = full;
    }
#endif
}

// In a single unshifted causal sequence the first query for key k is k.
// Earlier 128-query groups contain only +0 for that key. Keep the original
// FP32 addition order across the remaining groups and round only at output.
__global__ void idxb_dense_causal_group_cast(const float4* partial, uint2* output, size_t vectors, int groups,
                                             float scale) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors; i += size_t(gridDim.x) * blockDim.x) {
        float4 sum            = {0.f, 0.f, 0.f, 0.f};
        const int first_group = int(i / (128 * 128 / 4));
        for (int group = first_group; group < groups; ++group) {
            const auto v  = partial[size_t(group) * vectors + i];
            sum.x        += v.x;
            sum.y        += v.y;
            sum.z        += v.z;
            sum.w        += v.w;
        }
        output[i] = make_uint2(unsigned(float_to_bf16(sum.x * scale)) | (unsigned(float_to_bf16(sum.y * scale)) << 16),
                               unsigned(float_to_bf16(sum.z * scale)) | (unsigned(float_to_bf16(sum.w * scale)) << 16));
    }
}

static __global__ void idxb_reduce_ordered_dk(const float* partial, bf16* dk, size_t count, int groups, float scale) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value = 0.f;
    for (int group = 0; group < groups; ++group) value += partial[size_t(group) * count + i];
    dk[i] = float_to_bf16(value * scale);
}

// The key tile has one writer even when it crosses a packed sequence boundary.
template<bool SINGLE_CAUSAL = false, bool CHECK_THD_CAUSAL = false, bool Pipeline = false, bool DirectLds = false,
         bool PairTiles = false>
static __global__ __launch_bounds__(256, 1) void idxb_ordered_dense_dk(const uint64_t* packed, const bf16* ds,
                                                                       float* partial, int rows, int Sq, int Sk,
                                                                       int totalK, const int* cuq, const int* cuk,
                                                                       const int* offsets, int sequences, int ratio,
                                                                       int chunk) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int tiles = 4, keys = tiles * 16, pitch = 68;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const int r = lane % 16, g = lane / 16;
    const int key_base = blockIdx.x * keys;
    const int first = blockIdx.y * chunk, last = min(first + chunk, rows);
#    if defined(__gfx938__)
    const bool covers_all = CHECK_THD_CAUSAL && cuq && cuk && sequences == 1 && cuq[0] == 0 && cuq[1] == rows &&
                            cuk[0] == 0 && cuk[1] == totalK;
#    endif
#    if defined(__gfx938__)
    const int* has_upper_q = reinterpret_cast<const int*>(packed + size_t(rows) * 8 * 4 * 64);
#    endif
    __shared__ __align__(16) hbf16 stage[keys * pitch];
    DUFragment<accumulator, 16, 16, 16, float> acc[tiles][2];
#    pragma unroll
    for (int tile = 0; tile < tiles; ++tile)
        for (int d = 0; d < 2; ++d) du_fill_fragment(acc[tile][d], 0.f);
    auto accumulate = [&](auto layout, auto schedule) {
        constexpr bool monotonic = decltype(layout)::value;
        int begin                = first;
        int columns = 0, remainder = 0;
        const int limit = CHECK_THD_CAUSAL ? min(Sk, totalK) : Sk;
        if constexpr (monotonic) {
            const int64_t causal_offset = CHECK_THD_CAUSAL && offsets ? offsets[0] : 0;
            const int64_t first_live    = (int64_t(key_base) + 1) * ratio - 1 - causal_offset;
            begin = key_base >= limit ? last : int(min(int64_t(last), max(int64_t(first), first_live)));
            if (begin < last) {
                const int64_t position = causal_offset + begin + 1;
                columns                = int(min(int64_t(limit), position / ratio));
                remainder              = int(position % ratio);
            }
        }
#    if defined(__gfx938__)
        constexpr bool use_direct_lds = DirectLds && monotonic;
        constexpr bool use_pipeline   = decltype(schedule)::value && monotonic;
#    else
        constexpr bool use_direct_lds = false;
        constexpr bool use_pipeline   = false;
        const int* has_upper_q        = nullptr;
#    endif
        // A key outside the monotonic prefix has never received a contribution.
        constexpr bool clear_inactive = use_direct_lds && PairTiles;
        using DsWords                 = uint64_t[4];
        auto stage_words              = [&](DsWords& words, int row, int columns, bool compact) {
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i    = tid + j * 256;
                const int key  = key_base + (compact ? i >> 3 : i >> 4);
                const int head = (compact ? i & 7 : i & 15) * 4;
                if ((!compact || j < 2) && key < columns) {
                    const auto* src = reinterpret_cast<const uint64_t*>(ds + (size_t(row) * Sk + key) * 64 + head);
                    words[j]        = *src;
                } else {
                    words[j] = 0;
                }
            }
        };
#    if defined(__gfx938__)
        const auto stage_direct = [&](int row, int columns, hbf16* dest) {
            using Desc      = unsigned __attribute__((ext_vector_type(4)));
            const auto base = reinterpret_cast<uint64_t>(ds + size_t(row) * Sk * 64);
            const Desc desc = {
                unsigned(base), unsigned(base >> 32) | 0x40000000u, unsigned(columns) * 128u, 0x00020000u};
            // Each wave writes contiguous packets into LDS. The source address
            // applies a key-local XOR so groups of 4-head reads spread over banks.
#        pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int packet      = tid + part * 256;
                const int key         = packet / 8;
                const int head_packet = (packet & 7) ^ (key & 7);
                const unsigned off    = (key_base + key) * 128u + head_packet * 16u;
                const auto lds        = __builtin_amdgcn_readfirstlane(
                    unsigned(reinterpret_cast<uint64_t>(dest + (wave + part * 4) * 512)));
                asm volatile(
                    "s_mov_b32 m0, %1\n\ts_nop 0\n\t" "buffer_load_dwordx4 %0, %2, 0 offen lds" ::"v"(off),
                    "s"(lds),
                    "s"(desc)
                    : "m0", "memory");
            }
        };
#    endif
        DsWords live_words;
#    if defined(__gfx938__)
        if constexpr (use_direct_lds) {
            if (begin < last) stage_direct(begin, columns, stage);
        } else
#    endif
            if constexpr (use_pipeline) {
            if (begin < last) stage_words(live_words, begin, columns, has_upper_q[begin] == 0);
        }
        for (int row = begin; row < last; ++row) {
            int offset = 0, valid = columns;
            if constexpr (monotonic) {
                if (++remainder == ratio) {
                    remainder = 0;
                    if (columns < limit) ++columns;
                }
            } else {
                offset = row / Sq * Sk;
                valid  = min(Sk, (row % Sq + 1) / ratio);
                if (cuq) {
                    const auto meta = thd_row_meta(cuq, cuk, sequences, row, totalK);
                    offset          = meta.kv_offset;
                    valid           = min(Sk, thd_col_limit(meta, ratio, offsets));
                }
                if (valid == 0 || key_base + keys <= offset || key_base >= offset + valid) continue;
            }
            const bool full_tile = monotonic && key_base + keys <= valid;
#    if defined(__gfx938__)
            const bool compact = has_upper_q[row] == 0;
#    else
            constexpr bool compact = false;
#    endif
#    if defined(__gfx938__)
            if constexpr (use_direct_lds) {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            } else
#    endif
                if constexpr (use_pipeline) {
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (compact && j >= 2) break;
                    const int i                                              = tid + j * 256;
                    const int key                                            = compact ? i >> 3 : i >> 4;
                    const int head                                           = (compact ? i & 7 : i & 15) * 4;
                    *reinterpret_cast<uint64_t*>(stage + key * pitch + head) = live_words[j];
                }
            } else {
                const int head_words = compact ? 8 : 16;
                for (int i = tid; i < keys * head_words; i += blockDim.x) {
                    const int key       = monotonic ? (compact ? i >> 3 : i >> 4) : i / head_words;
                    const int col       = key_base + key - offset,
                              head      = (monotonic ? (compact ? i & 7 : i & 15) : i % head_words) * 4;
                    const auto* src     = reinterpret_cast<const uint64_t*>(ds + size_t(row) * Sk * 64 + head);
                    const uint64_t bits = (full_tile || (col >= 0 && col < valid)) ? src[col * 16] : 0;
                    *reinterpret_cast<uint64_t*>(stage + key * pitch + head) = bits;
                }
            }
            __syncthreads();
            if constexpr (use_pipeline && !use_direct_lds) {
                if (row + 1 < last) {
                    const int next_columns = columns;
                    stage_words(live_words, row + 1, next_columns, has_upper_q[row + 1] == 0);
                }
            }
            DUFragment<accumulator, 16, 16, 16, float> saved[tiles][2];
            if constexpr (!clear_inactive) {
                if (!full_tile) {
#    pragma unroll
                    for (int tile = 0; tile < tiles; ++tile)
                        for (int d = 0; d < 2; ++d) saved[tile][d] = acc[tile][d];
                }
            }
#    pragma unroll
            for (int h = 0; h < (compact ? 2 : 4); ++h) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a[tiles];
#    pragma unroll
                for (int tile = 0; tile < tiles; ++tile)
                    if constexpr (use_direct_lds) {
                        const int key = tile * 16 + r;
                        const int col = (h * 16 + g * 4) ^ ((key & 7) * 8);
                        *reinterpret_cast<uint64_t*>(a[tile].x) =
                            *reinterpret_cast<const uint64_t*>(stage + key * 64 + col);
                    } else {
                        du_load_matrix_sync(a[tile], stage + tile * 16 * pitch + h * 16, pitch);
                    }
                uint4 q_pair;
                if constexpr (PairTiles)
                    q_pair = reinterpret_cast<const uint4*>(packed)[((size_t(row) * 4 + wave) * 4 + h) * 64 + lane];
#    pragma unroll
                for (int d = 0; d < 2; ++d) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b;
                    if constexpr (PairTiles)
                        *reinterpret_cast<uint64_t*>(b.x) = d == 0 ? uint64_t(q_pair.x) | (uint64_t(q_pair.y) << 32)
                                                                   : uint64_t(q_pair.z) | (uint64_t(q_pair.w) << 32);
                    else
                        *reinterpret_cast<uint64_t*>(b.x) =
                            packed[((size_t(row) * 8 + wave * 2 + d) * 4 + h) * 64 + lane];
#    pragma unroll
                    for (int tile = 0; tile < tiles; ++tile) du_mma_sync(acc[tile][d], a[tile], b, acc[tile][d]);
                }
            }
            if (!full_tile) {
#    pragma unroll
                for (int tile = 0; tile < tiles; ++tile) {
                    const int col = key_base + tile * 16 + r - offset;
                    if (col < 0 || col >= valid) {
                        for (int d = 0; d < 2; ++d) {
                            if constexpr (clear_inactive)
                                du_fill_fragment(acc[tile][d], 0.f);
                            else
                                acc[tile][d] = saved[tile][d];
                        }
                    }
                }
            }
            __syncthreads();
#    if defined(__gfx938__)
            if constexpr (use_direct_lds) {
                if (row + 1 < last) stage_direct(row + 1, columns, stage);
            }
#    endif
        }
    };
#    if defined(__gfx938__)
    if constexpr (SINGLE_CAUSAL) {
        accumulate(std::true_type{}, std::bool_constant<Pipeline>{});
    } else if constexpr (CHECK_THD_CAUSAL) {
        if (covers_all)
            accumulate(std::true_type{}, std::bool_constant<Pipeline>{});
        else
            accumulate(std::false_type{}, std::false_type{});
    } else {
        accumulate(std::false_type{}, std::false_type{});
    }
#    else
    accumulate(std::false_type{}, std::false_type{});
#    endif
#    pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        const int key = key_base + tile * 16 + r;
        if (key >= totalK) continue;
        float* result = partial + (size_t(blockIdx.y) * totalK + key) * 128;
#    pragma unroll
        for (int d = 0; d < 2; ++d)
            for (int e = 0; e < 4; ++e) result[(wave * 2 + d) * 16 + g + 4 * e] = acc[tile][d].x[e];
    }
#endif
}

// File-local launch check: observe each stage before a later HIP call can clear its error.
#define INDEXER_BWD_DENSE_CHECKED_LAUNCH(kernel, ...)                   \
    do {                                                                \
        hipLaunchKernelGGL(kernel, __VA_ARGS__);                        \
        const hipError_t launch_status = hipGetLastError();             \
        if (launch_status != hipSuccess) {                              \
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,                  \
                         "bf16_indexer_bwd_dense %s launch failed: %s", \
                         #kernel,                                       \
                         hipGetErrorString(launch_status));             \
        }                                                               \
    } while (0)

template<bool HAS_PAIR, bool HAS_PROOF>
static bool launch_dense_two_wave(hipStream_t stream, const void* q, const void* w, const void* k, const float* target,
                                  const float* norm, float* score, const float* lse, void* dq, void* dw, void* dk,
                                  float* dkf, const int* cuq, const int* cuk, const int* offsets, int nseq, int rows,
                                  int Sq, int Sk, int totalK, int stride, int ratio, float scale, float loss,
                                  DenseIndexerGradLoss grad) {
    const int shm       = 16 * 136 * 2 + 128 * 4 + 4 * 320 * 2;
    const int pair64shm = 16 * 136 * 2 + 128 * 4 + 8 * 320 * 2;
    const int lds32     = 16 * 136 * 2 + 128 * 4 + 4 * 320 * 2;
    // DK output is dead until the stream-ordered final cast. Its storage is
    // temporary proof flags, with no extra allocation and no initialization race.
    int* flags = HAS_PROOF ? (int*)dk : nullptr;
    int kparts = min(rows, 16);
    {
#define PRE(T)                                                      \
    INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_score_grad_prepass<T>), \
                                     dim3(rows),                    \
                                     dim3(256),                     \
                                     0,                             \
                                     stream,                        \
                                     target,                        \
                                     norm,                          \
                                     score,                         \
                                     lse,                           \
                                     cuq,                           \
                                     cuk,                           \
                                     offsets,                       \
                                     nseq,                          \
                                     Sq,                            \
                                     Sk,                            \
                                     stride,                        \
                                     totalK,                        \
                                     rows,                          \
                                     ratio,                         \
                                     loss,                          \
                                     grad,                          \
                                     (const bf16*)q,                \
                                     (const bf16*)w,                \
                                     (const bf16*)k,                \
                                     scale,                         \
                                     flags,                         \
                                     kparts)
#define MM(T)                                                        \
    INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_bwd_two_wave_kernel<T>), \
                                     dim3(rows),                     \
                                     dim3(128),                      \
                                     shm,                            \
                                     stream,                         \
                                     (const bf16*)q,                 \
                                     (const bf16*)w,                 \
                                     (const bf16*)k,                 \
                                     score,                          \
                                     (const float*)nullptr,          \
                                     (const int*)nullptr,            \
                                     (bf16*)dq,                      \
                                     (bf16*)dw,                      \
                                     dkf,                            \
                                     (bf16*)dk,                      \
                                     (int*)nullptr,                  \
                                     1,                              \
                                     Sq,                             \
                                     Sk,                             \
                                     64,                             \
                                     stride,                         \
                                     scale,                          \
                                     loss,                           \
                                     grad,                           \
                                     true,                           \
                                     cuq,                            \
                                     cuk,                            \
                                     offsets,                        \
                                     nseq,                           \
                                     rows,                           \
                                     totalK,                         \
                                     ratio,                          \
                                     flags,                          \
                                     kparts,                         \
                                     norm)
#define PAIR64(T)                                                                           \
    if constexpr (HAS_PAIR)                                                                 \
    INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_bwd_pair64_equal_kernel<T>),                    \
                                     dim3((T) ? rows / 2 + 1 : (rows / Sq) * (Sq / 2 + 1)), \
                                     dim3(256),                                             \
                                     pair64shm,                                             \
                                     stream,                                                \
                                     (const bf16*)q,                                        \
                                     (const bf16*)w,                                        \
                                     (const bf16*)k,                                        \
                                     score,                                                 \
                                     (const float*)nullptr,                                 \
                                     (const int*)nullptr,                                   \
                                     (bf16*)dq,                                             \
                                     (bf16*)dw,                                             \
                                     dkf,                                                   \
                                     (bf16*)dk,                                             \
                                     (int*)nullptr,                                         \
                                     1,                                                     \
                                     Sq,                                                    \
                                     Sk,                                                    \
                                     64,                                                    \
                                     stride,                                                \
                                     scale,                                                 \
                                     loss,                                                  \
                                     grad,                                                  \
                                     true,                                                  \
                                     cuq,                                                   \
                                     cuk,                                                   \
                                     offsets,                                               \
                                     nseq,                                                  \
                                     rows,                                                  \
                                     totalK,                                                \
                                     ratio,                                                 \
                                     flags,                                                 \
                                     kparts,                                                \
                                     norm)
#define FAST(T)                                                    \
    INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_bwd_pair32_kernel<T>), \
                                     dim3((rows + 1) / 2),         \
                                     dim3(128),                    \
                                     lds32,                        \
                                     stream,                       \
                                     (const bf16*)q,               \
                                     (const bf16*)w,               \
                                     (const bf16*)k,               \
                                     score,                        \
                                     (const float*)nullptr,        \
                                     (const int*)nullptr,          \
                                     (bf16*)dq,                    \
                                     (bf16*)dw,                    \
                                     dkf,                          \
                                     (bf16*)dk,                    \
                                     (int*)nullptr,                \
                                     1,                            \
                                     Sq,                           \
                                     Sk,                           \
                                     64,                           \
                                     stride,                       \
                                     scale,                        \
                                     loss,                         \
                                     grad,                         \
                                     true,                         \
                                     cuq,                          \
                                     cuk,                          \
                                     offsets,                      \
                                     nseq,                         \
                                     rows,                         \
                                     totalK,                       \
                                     ratio,                        \
                                     flags,                        \
                                     kparts)
        if constexpr (false) {
            PRE(true);
            PAIR64(true);
            MM(true);
        } else {
            PRE(false);
            if constexpr (HAS_PROOF) { FAST(false); }
            PAIR64(false);
            MM(false);
        }
#undef PRE
#undef MM
#undef PAIR64
#undef FAST
        const size_t fallback_shm = (size_t)IDXB_CHUNK * 136 * sizeof(bf16) +
                                    (size_t)(Sk + IDXB_THREADS) * sizeof(float) +
                                    (size_t)64 * (IDXB_CHUNK + 2) * sizeof(bf16);
        {
            const auto err = hipFuncSetAttribute((const void*)dense_bwd_norm_fallback_kernel<128>,
                                                 hipFuncAttributeMaxDynamicSharedMemorySize,
                                                 (int)fallback_shm);
            if (err != hipSuccess)
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "dense backward LDS: %s", hipGetErrorString(err));
        }
        INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_bwd_norm_fallback_kernel<128>),
                                         dim3(rows),
                                         dim3(IDXB_THREADS),
                                         fallback_shm,
                                         stream,
                                         (const bf16*)q,
                                         (const bf16*)w,
                                         (const bf16*)k,
                                         target,
                                         norm,
                                         score,
                                         lse,
                                         (bf16*)dq,
                                         (bf16*)dw,
                                         dkf,
                                         (bf16*)dk,
                                         (int*)nullptr,
                                         cuq,
                                         cuk,
                                         offsets,
                                         rows,
                                         Sq,
                                         Sk,
                                         64,
                                         128,
                                         nseq,
                                         ratio,
                                         scale,
                                         loss,
                                         grad,
                                         stride,
                                         totalK);
    }
    size_t n4 = (size_t)totalK * 128 / 4;
    INDEXER_BWD_DENSE_CHECKED_LAUNCH(
        (indexer_dk_cast_kernel<true>), dim3((n4 + 255) / 256), dim3(256), 0, stream, dkf, (bf16*)dk, n4);

    return true;
}
static bool dense_ordered_direct_lds_available() { return (ftrain::currentDevice().arch == "gfx938"); }
// One block owns a key and a fixed query chunk. Causal masking excludes
// unwritten row partials, and the final cast reduces chunks in order.
static __global__ void reduce_dense_row_partials(const float* rows, float* groups, int queries, int keys, int ratio) {
    constexpr int width        = 128;
    constexpr int chunk        = ftrain::dsa::kBf16IndexerBwdDenseOrderedQueryChunk;
    const int key              = blockIdx.x;
    const int col              = threadIdx.x;
    const int begin            = blockIdx.y * chunk;
    const int end              = min(begin + chunk, queries);
    const int64_t causal_start = (static_cast<int64_t>(key) + 1) * ratio - 1;
    float sum                  = 0.0f;
    for (int64_t row = max(int64_t(begin), causal_start); row < end; ++row) {
        sum += rows[(size_t(row) * keys + key) * width + col];
    }
    groups[(size_t(blockIdx.y) * keys + key) * width + col] = sum;
}

static bool launch_ordered_dense_rows(hipStream_t stream, const void* q, const void* weights, const void* k,
                                      const float* target, const float* norm, float* score, const float* lse, void* dq,
                                      void* dw, void* dk, float* partial, float* group_storage, int rows, int keys,
                                      int heads, int ratio, float scale, float loss, DenseIndexerGradLoss grad) {
    constexpr int width = 128;
    constexpr int chunk = ftrain::dsa::kBf16IndexerBwdDenseOrderedQueryChunk;
    const int groups    = (rows + chunk - 1) / chunk;
    const size_t shared = size_t(IDXB_CHUNK) * (width + 8) * sizeof(bf16) +
                          (size_t(keys) + IDXB_THREADS) * sizeof(float) +
                          ((heads + 15) & ~15) * (IDXB_CHUNK + 2) * sizeof(bf16);
    INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_indexer_bwd_fused_kernel<width, false, false, true>),
                                     dim3(rows),
                                     IDXB_THREADS,
                                     shared,
                                     stream,
                                     static_cast<const bf16*>(q),
                                     static_cast<const bf16*>(weights),
                                     static_cast<const bf16*>(k),
                                     target,
                                     norm,
                                     score,
                                     lse,
                                     static_cast<bf16*>(dq),
                                     static_cast<bf16*>(dw),
                                     partial,
                                     static_cast<bf16*>(dk),
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     rows,
                                     rows,
                                     keys,
                                     heads,
                                     width,
                                     0,
                                     ratio,
                                     scale,
                                     loss,
                                     grad,
                                     keys,
                                     keys);
    INDEXER_BWD_DENSE_CHECKED_LAUNCH(
        reduce_dense_row_partials, dim3(keys, groups), width, 0, stream, partial, group_storage, rows, keys, ratio);
    const size_t count = size_t(keys) * width;
    INDEXER_BWD_DENSE_CHECKED_LAUNCH(idxb_reduce_ordered_dk,
                                     dim3((count + 255) / 256),
                                     256,
                                     0,
                                     stream,
                                     group_storage,
                                     static_cast<bf16*>(dk),
                                     count,
                                     groups,
                                     1.0f);
    return true;
}

static bool launch_ordered_dense(hipStream_t stream, const void* q, const void* weights, const void* k,
                                 const float* target, const float* norm, float* score, const float* lse, void* dq,
                                 void* dw, void* dk, float* scratch, int* group_storage, const int* cuq, const int* cuk,
                                 const int* offsets, int sequences, int rows, int Sq, int Sk, int totalK, int ratio,
                                 float scale, float loss, DenseIndexerGradLoss grad) {
    constexpr int chunk = ftrain::dsa::kBf16IndexerBwdDenseOrderedQueryChunk;
    const int groups    = (rows + chunk - 1) / chunk;
    auto* ds            = reinterpret_cast<bf16*>(scratch);
    auto* packed        = reinterpret_cast<uint64_t*>(ds + size_t(rows) * Sk * 64);
    auto* partial       = reinterpret_cast<float*>(group_storage);
    const bool gfx938   = !cuq && ratio == 1 && Sk >= 2048 && scale == 1.f &&
                        size_t(totalK) * 128 * sizeof(bf16) >= (size_t(rows) + 16) * sizeof(int) &&
                        (ftrain::currentDevice().arch == "gfx938");
    // The final dK cast overwrites this temporary H32 proof.
    auto* flags             = gfx938 ? reinterpret_cast<int*>(dk) : nullptr;
    const bool direct_shape = ratio == 4 && rows == 4096 && Sk == 1024 && totalK == 1024 && !cuq && Sq == rows &&
                              dense_ordered_direct_lds_available();
    const int key_parts = min(rows, 16);
    if (flags) {
        INDEXER_BWD_DENSE_CHECKED_LAUNCH((idxb_pack_ordered_q<true>),
                                         dim3(rows),
                                         256,
                                         0,
                                         stream,
                                         static_cast<const bf16*>(q),
                                         packed,
                                         rows,
                                         flags,
                                         static_cast<const bf16*>(k),
                                         totalK,
                                         key_parts);
    } else if (!direct_shape) {
        INDEXER_BWD_DENSE_CHECKED_LAUNCH(
            (idxb_pack_ordered_q<>), dim3(rows), 256, 0, stream, static_cast<const bf16*>(q), packed, rows, nullptr);
    }
    const auto launch_two_wave = [&](auto layout) {
        constexpr bool THD       = decltype(layout)::value;
        constexpr size_t row_lds = 16 * 136 * 2 + 128 * 4 + 4 * 320 * 2;
        if (direct_shape) {
            INDEXER_BWD_DENSE_CHECKED_LAUNCH((idxb_dense_prepare_pairs<THD>),
                                             dim3(rows),
                                             256,
                                             0,
                                             stream,
                                             target,
                                             norm,
                                             score,
                                             lse,
                                             cuq,
                                             cuk,
                                             offsets,
                                             sequences,
                                             Sq,
                                             Sk,
                                             Sk,
                                             totalK,
                                             rows,
                                             ratio,
                                             loss,
                                             grad,
                                             static_cast<const bf16*>(q),
                                             packed);
        } else {
            INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_score_grad_prepass<THD, true>),
                                             dim3(rows),
                                             256,
                                             0,
                                             stream,
                                             target,
                                             norm,
                                             score,
                                             lse,
                                             cuq,
                                             cuk,
                                             offsets,
                                             sequences,
                                             Sq,
                                             Sk,
                                             Sk,
                                             totalK,
                                             rows,
                                             ratio,
                                             loss,
                                             grad,
                                             static_cast<const bf16*>(q),
                                             static_cast<const bf16*>(weights),
                                             static_cast<const bf16*>(k),
                                             scale,
                                             flags,
                                             key_parts);
        }
        if (flags) {
            INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_bwd_pair32_kernel<THD, true>),
                                             dim3((rows + 1) / 2),
                                             128,
                                             row_lds,
                                             stream,
                                             static_cast<const bf16*>(q),
                                             static_cast<const bf16*>(weights),
                                             static_cast<const bf16*>(k),
                                             score,
                                             nullptr,
                                             nullptr,
                                             static_cast<bf16*>(dq),
                                             static_cast<bf16*>(dw),
                                             scratch,
                                             static_cast<bf16*>(dk),
                                             nullptr,
                                             1,
                                             Sq,
                                             Sk,
                                             64,
                                             Sk,
                                             scale,
                                             loss,
                                             grad,
                                             true,
                                             cuq,
                                             cuk,
                                             offsets,
                                             sequences,
                                             rows,
                                             totalK,
                                             ratio,
                                             flags,
                                             key_parts);
        }
        if (direct_shape) {
            constexpr size_t transfer_lds = 1 * 16 * 128 * 2 + 128 * 4 + 4 * 320 * 2;
            INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_bwd_two_wave_kernel<THD, true, true>),
                                             dim3(rows),
                                             128,
                                             transfer_lds,
                                             stream,
                                             static_cast<const bf16*>(q),
                                             static_cast<const bf16*>(weights),
                                             static_cast<const bf16*>(k),
                                             score,
                                             nullptr,
                                             nullptr,
                                             static_cast<bf16*>(dq),
                                             static_cast<bf16*>(dw),
                                             scratch,
                                             static_cast<bf16*>(dk),
                                             nullptr,
                                             1,
                                             Sq,
                                             Sk,
                                             64,
                                             Sk,
                                             scale,
                                             loss,
                                             grad,
                                             true,
                                             cuq,
                                             cuk,
                                             offsets,
                                             sequences,
                                             rows,
                                             totalK,
                                             ratio,
                                             flags,
                                             key_parts,
                                             norm);
        } else {
            INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_bwd_two_wave_kernel<THD, true>),
                                             dim3(rows),
                                             128,
                                             row_lds,
                                             stream,
                                             static_cast<const bf16*>(q),
                                             static_cast<const bf16*>(weights),
                                             static_cast<const bf16*>(k),
                                             score,
                                             nullptr,
                                             nullptr,
                                             static_cast<bf16*>(dq),
                                             static_cast<bf16*>(dw),
                                             scratch,
                                             static_cast<bf16*>(dk),
                                             nullptr,
                                             1,
                                             Sq,
                                             Sk,
                                             64,
                                             Sk,
                                             scale,
                                             loss,
                                             grad,
                                             true,
                                             cuq,
                                             cuk,
                                             offsets,
                                             sequences,
                                             rows,
                                             totalK,
                                             ratio,
                                             flags,
                                             key_parts,
                                             norm);
        }
    };
    if (cuq)
        launch_two_wave(std::true_type{});
    else
        launch_two_wave(std::false_type{});
    const size_t shared = size_t(IDXB_CHUNK) * (128 + 8) * sizeof(bf16) + (size_t(Sk) + IDXB_THREADS) * sizeof(float) +
                          64 * (IDXB_CHUNK + 2) * sizeof(bf16);
    INDEXER_BWD_DENSE_CHECKED_LAUNCH((dense_indexer_bwd_fused_kernel<128, true, true>),
                                     dim3(rows),
                                     IDXB_THREADS,
                                     shared,
                                     stream,
                                     static_cast<const bf16*>(q),
                                     static_cast<const bf16*>(weights),
                                     static_cast<const bf16*>(k),
                                     target,
                                     norm,
                                     score,
                                     lse,
                                     static_cast<bf16*>(dq),
                                     static_cast<bf16*>(dw),
                                     scratch,
                                     static_cast<bf16*>(dk),
                                     nullptr,
                                     cuq,
                                     cuk,
                                     offsets,
                                     rows,
                                     Sq,
                                     Sk,
                                     64,
                                     128,
                                     sequences,
                                     ratio,
                                     scale,
                                     loss,
                                     grad,
                                     Sk,
                                     totalK);
    const dim3 dk_grid((totalK + 63) / 64, groups);
    if (!cuq && rows == Sq && totalK == Sk) {
        if (direct_shape) {
            INDEXER_BWD_DENSE_CHECKED_LAUNCH((idxb_ordered_dense_dk<true, false, true, true, true>),
                                             dk_grid,
                                             256,
                                             0,
                                             stream,
                                             packed,
                                             ds,
                                             partial,
                                             rows,
                                             Sq,
                                             Sk,
                                             totalK,
                                             cuq,
                                             cuk,
                                             offsets,
                                             sequences,
                                             ratio,
                                             chunk);
        } else if (ratio == 4 && Sk <= 1024) {
            INDEXER_BWD_DENSE_CHECKED_LAUNCH((idxb_ordered_dense_dk<true, false, true>),
                                             dk_grid,
                                             256,
                                             0,
                                             stream,
                                             packed,
                                             ds,
                                             partial,
                                             rows,
                                             Sq,
                                             Sk,
                                             totalK,
                                             cuq,
                                             cuk,
                                             offsets,
                                             sequences,
                                             ratio,
                                             chunk);
        } else {
            INDEXER_BWD_DENSE_CHECKED_LAUNCH((idxb_ordered_dense_dk<true>),
                                             dk_grid,
                                             256,
                                             0,
                                             stream,
                                             packed,
                                             ds,
                                             partial,
                                             rows,
                                             Sq,
                                             Sk,
                                             totalK,
                                             cuq,
                                             cuk,
                                             offsets,
                                             sequences,
                                             ratio,
                                             chunk);
        }
    } else {
        INDEXER_BWD_DENSE_CHECKED_LAUNCH((idxb_ordered_dense_dk<>),
                                         dk_grid,
                                         256,
                                         0,
                                         stream,
                                         packed,
                                         ds,
                                         partial,
                                         rows,
                                         Sq,
                                         Sk,
                                         totalK,
                                         cuq,
                                         cuk,
                                         offsets,
                                         sequences,
                                         ratio,
                                         chunk);
    }
    const size_t count = size_t(totalK) * 128;
    if (gfx938 && rows == Sq && totalK == Sk && Sq == Sk && chunk == 128 &&
        ((reinterpret_cast<uintptr_t>(partial) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(dk) & 7u) == 0)) {
        const size_t vectors = count / 4;
        INDEXER_BWD_DENSE_CHECKED_LAUNCH(idxb_dense_causal_group_cast,
                                         dim3((vectors + 255) / 256),
                                         256,
                                         0,
                                         stream,
                                         reinterpret_cast<const float4*>(partial),
                                         reinterpret_cast<uint2*>(dk),
                                         vectors,
                                         groups,
                                         scale);
    } else {
        INDEXER_BWD_DENSE_CHECKED_LAUNCH(idxb_reduce_ordered_dk,
                                         dim3((count + 255) / 256),
                                         256,
                                         0,
                                         stream,
                                         partial,
                                         static_cast<bf16*>(dk),
                                         count,
                                         groups,
                                         scale);
    }
    return true;
}
#undef INDEXER_BWD_DENSE_CHECKED_LAUNCH

namespace ftrain {
namespace dsa {
namespace {
template<int WIDTH>
static bool launch_indexer_bwd_dense_mmac_full(hipStream_t stream, const void* q, const void* w, const void* k,
                                               const float* attn_score, const float* attn_l1norm, float* index_score,
                                               const float* index_lse, void* dq, void* dw, void* dk, float* dk_float,
                                               int* done_count, const int* cu_q, const int* cu_kv,
                                               const int* q_causal_offsets, int rows, int Sq, int Sk, int Hq, int D,
                                               int n_seqs, int ratio, float sm_scale, float loss_coeff,
                                               DenseIndexerGradLoss grad_loss, int score_stride, int dk_rows_total);

template<int WIDTH>
static bool launch_indexer_bwd_dense_mmac_full(hipStream_t stream, const void* q, const void* w, const void* k,
                                               const float* attn_score, const float* attn_l1norm, float* index_score,
                                               const float* index_lse, void* dq, void* dw, void* dk, float* dk_float,
                                               int* done_count, const int* cu_q, const int* cu_kv,
                                               const int* q_causal_offsets, int rows, int Sq, int Sk, int Hq, int D,
                                               int n_seqs, int ratio, float sm_scale, float loss_coeff,
                                               DenseIndexerGradLoss grad_loss, int score_stride, int dk_rows_total) {
    // This implementation has BF16 pointer types and BF16 MMAC fragments.
    // Never reinterpret FP32/FP16 storage, even if called without the binding.

    if (score_stride <= 0) score_stride = Sk;
    const int Hq_pad = (Hq + 15) & ~15;
    const size_t shm = (size_t)IDXB_CHUNK * (D + 8) * sizeof(bf16) + (size_t)(Sk + IDXB_THREADS) * sizeof(float) +
                       (size_t)Hq_pad * (IDXB_CHUNK + 2) * sizeof(bf16);
    {
        const hipError_t status = hipFuncSetAttribute(
            (const void*)dense_indexer_bwd_fused_kernel<WIDTH>, hipFuncAttributeMaxDynamicSharedMemorySize, (int)shm);
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status));
        }
    }
    hipLaunchKernelGGL((dense_indexer_bwd_fused_kernel<WIDTH>),
                       rows,
                       IDXB_THREADS,
                       shm,
                       stream,
                       (const bf16*)q,
                       (const bf16*)w,
                       (const bf16*)k,
                       attn_score,
                       attn_l1norm,
                       index_score,
                       index_lse,
                       (bf16*)dq,
                       (bf16*)dw,
                       dk_float,
                       (bf16*)dk,
                       done_count,
                       cu_q,
                       cu_kv,
                       q_causal_offsets,
                       rows,
                       Sq,
                       Sk,
                       Hq,
                       D,
                       n_seqs,
                       ratio,
                       sm_scale,
                       loss_coeff,
                       grad_loss,
                       score_stride,
                       dk_rows_total);
    // hipLaunchKernelGGL is a void launch macro; check the selected case here
    // before returning success. Execution stays asynchronous on this stream.
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(
                FTRAIN_STATUS_INTERNAL_ERROR, "bf16_indexer_bwd_dense HIP call failed: %s", hipGetErrorString(status));
        }
    }
    return true;
}

template<int WIDTH>
static bool launch_indexer_bwd_dense(hipStream_t stream, const void* index_q, const void* weights, const void* index_k,
                                     const float* attn_score, const float* attn_l1norm, float* index_score,
                                     const float* index_lse, void* dq, void* dw, void* dk, float* dk_float,
                                     int* done_count, int B, int Sq, int Sk, int H, int D, int ratio, float sm_scale,
                                     float loss_coeff, DenseIndexerGradLoss grad_loss) {
    // Fused single-kernel path (MMAC tensor core): score + softmax + A +
    // dq + dk in ONE launch.  No hipblas/hipblaslt GEMM and no non-fused
    // fallback anywhere in this operator.
    if (!launch_indexer_bwd_dense_mmac_full<WIDTH>(stream,
                                                   index_q,
                                                   weights,
                                                   index_k,
                                                   attn_score,
                                                   attn_l1norm,
                                                   index_score,
                                                   index_lse,
                                                   dq,
                                                   dw,
                                                   dk,
                                                   dk_float,
                                                   done_count,
                                                   /*cu_q=*/nullptr,
                                                   /*cu_kv=*/nullptr,
                                                   /*q_causal_offsets=*/nullptr,
                                                   /*rows=*/B * Sq,
                                                   Sq,
                                                   Sk,
                                                   H,
                                                   D,
                                                   /*n_seqs=*/0,
                                                   ratio,
                                                   sm_scale,
                                                   loss_coeff,
                                                   grad_loss,
                                                   /*score_stride=*/0,
                                                   /*dk_rows_total=*/B * Sk))
        return false;
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(
                FTRAIN_STATUS_INTERNAL_ERROR, "bf16_indexer_bwd_dense HIP call failed: %s", hipGetErrorString(status));
        }
    }
    return true;
}
}  // namespace

void bf16IndexerBwdDenseZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes) {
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

template<class Implementation, int WIDTH, bool HAS_PAIR, bool HAS_PROOF>
bool launchBf16IndexerBwdDense(hipStream_t stream, const void* index_q, const void* weights, const void* index_k,
                               const float* attn_score, const float* attn_l1norm, float* index_score,
                               const float* index_lse, void* dq, void* dw, void* dk, float* dk_float, int* done_count,
                               int batch, int query_length, int key_length, int heads, int head_dim, int ratio,
                               float sm_scale, float loss_coeff, DenseIndexerGradLoss grad_loss) {
    if constexpr (Implementation::kOrdered) {
        if (heads <= 32) {
            return launch_ordered_dense_rows(stream,
                                             index_q,
                                             weights,
                                             index_k,
                                             attn_score,
                                             attn_l1norm,
                                             index_score,
                                             index_lse,
                                             dq,
                                             dw,
                                             dk,
                                             dk_float,
                                             reinterpret_cast<float*>(done_count),
                                             query_length,
                                             key_length,
                                             heads,
                                             ratio,
                                             sm_scale,
                                             loss_coeff,
                                             grad_loss);
        }
        return launch_ordered_dense(stream,
                                    index_q,
                                    weights,
                                    index_k,
                                    attn_score,
                                    attn_l1norm,
                                    index_score,
                                    index_lse,
                                    dq,
                                    dw,
                                    dk,
                                    dk_float,
                                    done_count,
                                    nullptr,
                                    nullptr,
                                    nullptr,
                                    0,
                                    batch * query_length,
                                    query_length,
                                    key_length,
                                    batch * key_length,
                                    ratio,
                                    sm_scale,
                                    loss_coeff,
                                    grad_loss);
    } else if constexpr (Implementation::kTwoWave) {
        return launch_dense_two_wave<HAS_PAIR, HAS_PROOF>(stream,
                                                          index_q,
                                                          weights,
                                                          index_k,
                                                          attn_score,
                                                          attn_l1norm,
                                                          index_score,
                                                          index_lse,
                                                          dq,
                                                          dw,
                                                          dk,
                                                          dk_float,
                                                          nullptr,
                                                          nullptr,
                                                          nullptr,
                                                          0,
                                                          batch * query_length,
                                                          query_length,
                                                          key_length,
                                                          batch * key_length,
                                                          key_length,
                                                          ratio,
                                                          sm_scale,
                                                          loss_coeff,
                                                          grad_loss);
    }
    return launch_indexer_bwd_dense<WIDTH>(stream,
                                           index_q,
                                           weights,
                                           index_k,
                                           attn_score,
                                           attn_l1norm,
                                           index_score,
                                           index_lse,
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
                                           ratio,
                                           sm_scale,
                                           loss_coeff,
                                           grad_loss);
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, WIDTH, HAS_PAIR, HAS_PROOF)            \
    template bool launchBf16IndexerBwdDense<Implementation, WIDTH, HAS_PAIR, HAS_PROOF>( \
        hipStream_t stream,                                                              \
        const void* index_q,                                                             \
        const void* weights,                                                             \
        const void* index_k,                                                             \
        const float* attn_score,                                                         \
        const float* attn_l1norm,                                                        \
        float* index_score,                                                              \
        const float* index_lse,                                                          \
        void* dq,                                                                        \
        void* dw,                                                                        \
        void* dk,                                                                        \
        float* dk_float,                                                                 \
        int* done_count,                                                                 \
        int batch,                                                                       \
        int query_length,                                                                \
        int key_length,                                                                  \
        int heads,                                                                       \
        int head_dim,                                                                    \
        int ratio,                                                                       \
        float sm_scale,                                                                  \
        float loss_coeff,                                                                \
        DenseIndexerGradLoss grad_loss);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDense, 112, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDense, 128, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDense, 16, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDense, 32, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDense, 48, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDense, 64, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDense, 80, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDense, 96, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDenseOrdered, 128, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDenseTwoWave, 128, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDenseTwoWavePair, 128, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16IndexerBwdDenseTwoWaveProof, 128, false, true);
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {

template<typename T>
__device__ __forceinline__ float dsa_to_float(T value) {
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
__device__ __forceinline__ T dsa_from_float(float value) {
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
};

template<typename Compute>
__device__ __forceinline__ Compute dsa_load_as(const void* data, size_t index) {
    return reinterpret_cast<const Compute*>(data)[index];
}

template<typename Compute>
__device__ __forceinline__ float dsa_load_compute_float(const void* data, size_t index) {
    return dsa_to_float(dsa_load_as<Compute>(data, index));
}

template<typename Compute, int Count>
__device__ __forceinline__ void dsa_copy_as(Compute* dst, const void* src, size_t index) {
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

template<typename Native>
__device__ __forceinline__ void dsa_store_from_float(void* data, size_t index, float value) {
    static_cast<Native*>(data)[index] = dsa_from_float<Native>(value);
}

struct ThdRowMeta {
    int batch_id;    // segment (batch) index owning this row
    int pos_in_seq;  // row position inside its segment
    int kv_offset;   // first packed KV row of the segment
    int seqlen_kv;   // number of packed KV rows of the segment
};

// Output-owned contractions index by segment rather than by query row.
// Validate the complete current metadata on device, including graph replay:
// local interval checks alone cannot exclude overlapping K output owners
// when a cumulative array decreases between nonadjacent valid intervals.
__device__ __forceinline__ bool thd_segments_bounded(const int* cuq, const int* cuk, int nseq, int total_q,
                                                     int total_k) {
    int q = cuq[0], k = cuk[0];
    if (q < 0 || q > total_q || k < 0 || k > total_k) return false;
    for (int i = 1; i <= nseq; ++i) {
        const int qnext = cuq[i], knext = cuk[i];
        if (qnext < q || qnext > total_q || knext < k || knext > total_k) return false;
        q = qnext;
        k = knext;
    }
    return true;
}

// Binary search over cu_seqlens (n_seqs+1 entries) for the segment owning row.
__device__ __forceinline__ int thd_batch_of_row(const int* __restrict__ cu_seqlens_q, int n_seqs, int row) {
    int lo = 0, hi = n_seqs;  // invariant: cu[lo] <= row < cu[hi]
    while (lo + 1 < hi) {
        int mid = lo + (hi - lo) / 2;
        if (cu_seqlens_q[mid] <= row)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

__device__ __forceinline__ ThdRowMeta thd_row_meta(const int* __restrict__ cu_seqlens_q,
                                                   const int* __restrict__ cu_seqlens_kv, int n_seqs, int row,
                                                   int total_k) {
    ThdRowMeta m;
    m.batch_id   = thd_batch_of_row(cu_seqlens_q, n_seqs, row);
    const int qs = cu_seqlens_q[m.batch_id], qe = cu_seqlens_q[m.batch_id + 1];
    const int ks = cu_seqlens_kv[m.batch_id], ke = cu_seqlens_kv[m.batch_id + 1];
    const bool valid = qs >= 0 && qs <= row && row < qe && ks >= 0 && ks <= ke && ke <= total_k;
    m.pos_in_seq     = valid ? row - qs : 0;
    m.kv_offset      = valid ? ks : 0;
    m.seqlen_kv      = valid ? ke - ks : 0;
    return m;
}

__device__ __forceinline__ int thd_col_limit(const ThdRowMeta& m, int ratio, const int* __restrict__ q_causal_offsets) {
    const int offset = q_causal_offsets == nullptr ? 0 : q_causal_offsets[m.batch_id];
    int64_t lim      = ((int64_t)offset + m.pos_in_seq + 1) / ratio;
    if (lim < 0) lim = 0;
    if (lim > m.seqlen_kv) lim = m.seqlen_kv;
    return lim;
}

#if FTRAIN_DSA_SUPPORTED_DEVICE
using namespace du::dumma;

using idxb_floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;

// MMAC accumulator lanes g=0..3 own columns {g,g+4,g+8,g+12}.  Transpose
// four participating lanes into contiguous four-float groups before the
// native x4 global atomic.  gfx928 retains the scalar path.
__device__ __forceinline__ void idxb_atomic_add_mmac_row(float* row16, int g, float x0, float x1, float x2, float x3) {
#    if defined(__gfx92a__)
    float* dst = row16 + g;
    atomicAdd(dst, x0);
    atomicAdd(dst + 4, x1);
    atomicAdd(dst + 8, x2);
    atomicAdd(dst + 12, x3);
#    else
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
    __builtin_amdgcn_global_atomic_fadd_v4f32((idxb_floatx4*)(row16 + 4 * g), v);
#    endif
}

// cuDNN ScoreGradDenseSm90: consume the supplied FP32 logits and LSE.
// The 128 logical reduction lanes match its strided score-gradient pass;
// all 256 HIP threads participate in the barriers and output initialization.
__device__ __forceinline__ float idxb_dense_loss_lane_sum(const float* target, float target_norm, const float* logits,
                                                          float logsumexp, int valid, float scale, int lane) {
    const float eps = expf(-100.0f);
    float sum       = 0.0f;
    for (int i = lane; i < valid; i += 128) {
        const float t          = target[i] / (target_norm + 1e-10f);
        const float effective  = t < eps ? eps : t;
        const float gate       = logits[i] - logsumexp >= -100.0f ? 1.0f : 0.0f;
        sum                   += -effective * gate * scale;
    }
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_down(sum, offset, 32);
    return sum;
}

__device__ __forceinline__ float idxb_dense_loss_sum(const float* target, float target_norm, const float* logits,
                                                     float logsumexp, float* reduction, int valid, float scale) {
    if (threadIdx.x < 128) {
        const float sum = idxb_dense_loss_lane_sum(target, target_norm, logits, logsumexp, valid, scale, threadIdx.x);
        if ((threadIdx.x & 31) == 0) reduction[threadIdx.x >> 5] = sum;
    }
    __syncthreads();
    return reduction[0] + reduction[1] + reduction[2] + reduction[3];
}

__device__ __forceinline__ float idxb_dense_loss_cell(float target, float target_norm, float log_p, float sum,
                                                      float scale) {
    const float t         = target / (target_norm + 1e-10f);
    const float eps       = expf(-100.0f);
    const float effective = t < eps ? eps : t;
    const float gate      = log_p >= -100.0f ? 1.0f : 0.0f;
    return -effective * gate * scale - expf(log_p) * sum;
}

__device__ __forceinline__ void updateScoreGradient(const float* target, float target_norm, float* logits,
                                                    float logsumexp, float* reduction, int columns, int valid,
                                                    float scale) {
    const float sum = idxb_dense_loss_sum(target, target_norm, logits, logsumexp, reduction, valid, scale);
    for (size_t i = threadIdx.x; i < static_cast<size_t>(columns); i += blockDim.x) {
        float value = 0.0f;
        if (i < static_cast<size_t>(valid)) {
            value = idxb_dense_loss_cell(target[i], target_norm, logits[i] - logsumexp, sum, scale);
        }
        logits[i] = value;
    }
    __syncthreads();
}

template<typename C, int NK, bool Ordered>
__global__ void __launch_bounds__(IDXB_THREADS, 1)
    indexerBwdDenseWide(const void* __restrict__ q, const void* __restrict__ w, const void* __restrict__ k,
                        const float* __restrict__ target, const float* __restrict__ target_norm,
                        const float* __restrict__ predict, float* __restrict__ grad_out, void* __restrict__ dq,
                        void* __restrict__ dw, float* __restrict__ dk_float, const int* __restrict__ cu_q,
                        const int* __restrict__ cu_kv, const int* __restrict__ q_causal_offsets, int n_seqs, int rows,
                        int Sq, int width, int Hq, int ratio, int dk_rows, float sm_scale, float loss_coeff,
                        DenseIndexerGradLoss grad_loss, int first) {
    constexpr bool bf16_compute = std::is_same_v<C, __hip_bfloat16>;
    const float operand_scale   = bf16_compute ? 1.f : sm_scale;
    const float output_scale    = bf16_compute ? sm_scale : 1.f;
    constexpr int KFRAG         = DsaMmacTraits<C>::device_k;
    constexpr int FRAG_ELEMS    = KFRAG / 4;
    constexpr int D             = NK * DsaMmacTraits<C>::k;
    constexpr int NOUT          = D / 16;
    constexpr int VEC           = DsaMmacTraits<C>::vector_elements;
    constexpr int PAD           = sizeof(C) == 4 ? 10 : 8;
    constexpr int KLD           = D + PAD;

    const int row      = first + int(blockIdx.x);
    const int b        = row / Sq;
    const int lane     = threadIdx.x & 63;
    const int warp     = threadIdx.x >> 6;
    const int r        = lane & 15;
    const int g        = lane >> 4;
    const int local_h  = warp * 16 + r;
    const bool lane_ok = local_h < Hq;

    int kv_offset = b * width;
    int col_limit = min(width, ((row % Sq) + 1) / ratio);
    if (cu_q != nullptr) {
        const ThdRowMeta m = thd_row_meta(cu_q, cu_kv, n_seqs, row, dk_rows);
        kv_offset          = m.kv_offset;
        col_limit          = min(width, thd_col_limit(m, ratio, q_causal_offsets));
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    C* k_lds     = reinterpret_cast<C*>(smem_raw);
    float* red   = reinterpret_cast<float*>(k_lds + size_t(IDXB_CHUNK) * KLD);
    float* score = grad_out + size_t(row) * width;
    C* a_lds     = reinterpret_cast<C*>(red + IDXB_THREADS);  // [4][16][32]
    C* at_lds    = a_lds + 4 * 16 * IDXB_CHUNK;               // [32][64]
    C* q_lds     = at_lds + IDXB_CHUNK * 64;                  // [4][16][16]

    const float w_h   = lane_ok ? dsa_load_compute_float<C>(w, size_t(row) * Hq + local_h) : 0.0f;
    const int nchunks = col_limit / IDXB_CHUNK + (col_limit % IDXB_CHUNK != 0);
    updateScoreGradient(target + size_t(row) * width,
                        target_norm[row],
                        score,
                        predict[row],
                        red,
                        width,
                        col_limit,
                        (loss_coeff / float(rows)) * (grad_loss.device ? *grad_loss.device : grad_loss.host));

    DUFragment<accumulator, 16, 16, KFRAG, float> dqacc[NOUT];
#    pragma unroll
    for (int dc = 0; dc < NOUT; ++dc) du_fill_fragment(dqacc[dc], 0.0f);
    float dwacc = 0.0f;

    for (int ch = 0; ch < nchunks; ++ch) {
        int ck = width - ch * IDXB_CHUNK;
        if (ck > IDXB_CHUNK) ck = IDXB_CHUNK;
        for (int i = threadIdx.x; i < IDXB_CHUNK * KLD; i += IDXB_THREADS) k_lds[i] = dsa_from_float<C>(0.0f);
        __syncthreads();
        constexpr int vecs = D / VEC;
        for (int u = threadIdx.x; u < ck * vecs; u += IDXB_THREADS) {
            const int kr = u / vecs, dv = (u % vecs) * VEC;
            const int idx = ch * IDXB_CHUNK + kr;
            if (idx >= col_limit) continue;
            const size_t src = (size_t(kv_offset) + idx) * D + dv;
            dsa_copy_as<C, VEC>(k_lds + size_t(kr) * KLD + dv, k, src);
        }
        __syncthreads();

        const int ntiles = (ck + 15) / 16;
        DUFragment<accumulator, 16, 16, KFRAG, float> dot[2];
#    pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            if (nt < ntiles) du_fill_fragment(dot[nt], 0.0f);
#    pragma unroll
        for (int kk = 0; kk < D / KFRAG; ++kk) {
            DUFragment<matrix_a, 16, 16, KFRAG, C, row_major> qf;
#    pragma unroll
            for (int e = 0; e < FRAG_ELEMS; ++e) {
                const size_t at =
                    ((size_t)row * Hq + (lane_ok ? local_h : Hq - 1)) * D + kk * KFRAG + g * FRAG_ELEMS + e;
                qf.x[e] = lane_ok ? dsa_load_as<C>(q, at) : dsa_from_float<C>(0.0f);
            }
#    pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                if (nt < ntiles) {
                    DUFragment<matrix_b, 16, 16, KFRAG, C, col_major> kf;
                    du_load_matrix_sync(kf, k_lds + (size_t)(nt * 16) * KLD + kk * KFRAG, KLD);
                    du_mma_sync(dot[nt], qf, kf, dot[nt]);
                }
        }

        C* aw = a_lds + (size_t)warp * 16 * IDXB_CHUNK;
#    pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            if (nt < ntiles) {
                const int score_base = ch * IDXB_CHUNK + nt * 16 + g;
                // The final tile can end inside the score row.
                const float ds0 = nt * 16 + g < ck ? score[score_base] : 0.0f;
                const float ds1 = nt * 16 + g + 4 < ck ? score[score_base + 4] : 0.0f;
                const float ds2 = nt * 16 + g + 8 < ck ? score[score_base + 8] : 0.0f;
                const float ds3 = nt * 16 + g + 12 < ck ? score[score_base + 12] : 0.0f;
                const float rv0 = (dot[nt].x[0] * sm_scale < 0.0f ? 0.0f : dot[nt].x[0] * sm_scale);
                const float rv1 = (dot[nt].x[1] * sm_scale < 0.0f ? 0.0f : dot[nt].x[1] * sm_scale);
                const float rv2 = (dot[nt].x[2] * sm_scale < 0.0f ? 0.0f : dot[nt].x[2] * sm_scale);
                const float rv3 = (dot[nt].x[3] * sm_scale < 0.0f ? 0.0f : dot[nt].x[3] * sm_scale);
                const float a0  = (ds0 * operand_scale * w_h) * (dot[nt].x[0] * sm_scale > 0.0f ? 1.0f : 0.0f);
                const float a1  = (ds1 * operand_scale * w_h) * (dot[nt].x[1] * sm_scale > 0.0f ? 1.0f : 0.0f);
                const float a2  = (ds2 * operand_scale * w_h) * (dot[nt].x[2] * sm_scale > 0.0f ? 1.0f : 0.0f);
                const float a3  = (ds3 * operand_scale * w_h) * (dot[nt].x[3] * sm_scale > 0.0f ? 1.0f : 0.0f);
                aw[(size_t)r * IDXB_CHUNK + nt * 16 + g]           = dsa_from_float<C>(a0);
                aw[(size_t)r * IDXB_CHUNK + nt * 16 + g + 4]       = dsa_from_float<C>(a1);
                aw[(size_t)r * IDXB_CHUNK + nt * 16 + g + 8]       = dsa_from_float<C>(a2);
                aw[(size_t)r * IDXB_CHUNK + nt * 16 + g + 12]      = dsa_from_float<C>(a3);
                at_lds[(size_t)(nt * 16 + g) * 64 + local_h]       = dsa_from_float<C>(a0);
                at_lds[(size_t)(nt * 16 + g + 4) * 64 + local_h]   = dsa_from_float<C>(a1);
                at_lds[(size_t)(nt * 16 + g + 8) * 64 + local_h]   = dsa_from_float<C>(a2);
                at_lds[(size_t)(nt * 16 + g + 12) * 64 + local_h]  = dsa_from_float<C>(a3);
                dwacc                                             += ds0 * rv0 + ds1 * rv1 + ds2 * rv2 + ds3 * rv3;
            }
        __syncthreads();

#    pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            if (nt < ntiles) {
#    pragma unroll
                for (int pk = 0; pk < 16; pk += KFRAG) {
                    DUFragment<matrix_a, 16, 16, KFRAG, C, row_major> af;
                    du_load_matrix_sync(af, aw + nt * 16 + pk, IDXB_CHUNK);
#    pragma unroll
                    for (int dc = 0; dc < NOUT; ++dc) {
                        DUFragment<matrix_b, 16, 16, KFRAG, C, row_major> kf;
                        du_load_matrix_sync(kf, k_lds + (size_t)(nt * 16 + pk) * KLD + dc * 16, KLD);
                        du_mma_sync(dqacc[dc], af, kf, dqacc[dc]);
                    }
                }
            }

        constexpr int rounds = (NOUT + 3) / 4;
        for (int rd = 0; rd < rounds; ++rd) {
            const int dc = rd * 4 + warp;
            DUFragment<accumulator, 16, 16, KFRAG, float> dkacc[2];
            du_fill_fragment(dkacc[0], 0.0f);
            du_fill_fragment(dkacc[1], 0.0f);
            for (int hg = 0; hg < 64; hg += KFRAG) {
                C* qt = q_lds + (size_t)warp * 256;
                for (int u = lane; u < KFRAG * 16; u += 64) {
                    const int hr = u / 16, col = u % 16;
                    const int gh = hg + hr;
                    if (dc < NOUT && gh < Hq)
                        qt[(size_t)hr * 16 + col] = dsa_load_as<C>(q, ((size_t)row * Hq + gh) * D + dc * 16 + col);
                    else
                        qt[(size_t)hr * 16 + col] = dsa_from_float<C>(0.0f);
                }
                __syncwarp();
                if (dc < NOUT) {
                    DUFragment<matrix_b, 16, 16, KFRAG, C, row_major> qf;
                    du_load_matrix_sync(qf, qt, 16);
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        if (nt < ntiles) {
                            DUFragment<matrix_a, 16, 16, KFRAG, C, row_major> atf;
                            du_load_matrix_sync(atf, at_lds + (size_t)(nt * 16) * 64 + hg, 64);
                            du_mma_sync(dkacc[nt], atf, qf, dkacc[nt]);
                        }
                }
                __syncwarp();
            }
            if (dc < NOUT) {
#    pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                    if (nt < ntiles && r < ck - nt * 16) {
                        const int idx = ch * IDXB_CHUNK + nt * 16 + r;
                        if (idx < col_limit) {
                            const size_t krow = size_t(kv_offset) + idx;
                            if constexpr (Ordered) {
                                float* p = dk_float + (size_t(blockIdx.x) * width + idx) * D + dc * 16 + g;
#    pragma unroll
                                for (int e = 0; e < 4; ++e) p[e * 4] = output_scale * dkacc[nt].x[e];
                            } else {
                                float* dst = dk_float + krow * D + dc * 16;
                                idxb_atomic_add_mmac_row(dst,
                                                         g,
                                                         output_scale * dkacc[nt].x[0],
                                                         output_scale * dkacc[nt].x[1],
                                                         output_scale * dkacc[nt].x[2],
                                                         output_scale * dkacc[nt].x[3]);
                            }
                        }
                    }
            }
        }
        __syncthreads();
    }

    if (lane_ok) {
#    pragma unroll
        for (int dc = 0; dc < NOUT; ++dc) {
            const int col     = dc * 16 + g;
            const size_t base = ((size_t)row * Hq + local_h) * D + col;
            dsa_store_from_float<C>(dq, base, output_scale * dqacc[dc].x[0]);
            dsa_store_from_float<C>(dq, base + 4, output_scale * dqacc[dc].x[1]);
            dsa_store_from_float<C>(dq, base + 8, output_scale * dqacc[dc].x[2]);
            dsa_store_from_float<C>(dq, base + 12, output_scale * dqacc[dc].x[3]);
        }
        dwacc += __shfl_xor(dwacc, 16);
        dwacc += __shfl_xor(dwacc, 32);
        if (g == 0) dsa_store_from_float<C>(dw, (size_t)row * Hq + local_h, dwacc);
    }
}
#else
template<typename C, int NK, bool Ordered>
__global__ void __launch_bounds__(IDXB_THREADS, 1)
    indexerBwdDenseWide(const void* __restrict__ q, const void* __restrict__ w, const void* __restrict__ k,
                        const float* __restrict__ target, const float* __restrict__ target_norm,
                        const float* __restrict__ predict, float* __restrict__ grad_out, void* __restrict__ dq,
                        void* __restrict__ dw, float* __restrict__ dk_float, const int* __restrict__ cu_q,
                        const int* __restrict__ cu_kv, const int* __restrict__ q_causal_offsets, int n_seqs, int rows,
                        int Sq, int width, int Hq, int ratio, int dk_rows, float sm_scale, float loss_coeff,
                        DenseIndexerGradLoss grad_loss, int first) {}
#endif

static __global__ void indexer_bwd_dense_validate_prefixes(const int* cuq, const int* cuk, int sequences, int rows,
                                                           int keys, float* valid) {
    *valid = thd_segments_bounded(cuq, cuk, sequences, rows, keys) ? 1.0f : 0.0f;
}

// One block owns a physical dK row. Consume each batch's edge partials in
// query order and keep the running sum in FP32 across batch boundaries.
static __global__ void indexer_bwd_dense_accumulate_keys(const float* partial, float* accum, const int* cuq,
                                                         const int* cuk, const int* offsets, const float* valid,
                                                         int first, int last, int sequences, int sq, int width, int dim,
                                                         int keys, int ratio) {
    const int key = blockIdx.x, col = threadIdx.x;
    if (col >= dim || (valid && *valid == 0.0f)) return;

    int query_base, segment_end, local_key;
    int offset = 0;
    if (cuq) {
        const int segment = thd_batch_of_row(cuk, sequences, key);
        const int ks = cuk[segment], ke = cuk[segment + 1];
        if (ks < 0 || key < ks || key >= ke || ke > keys) return;
        query_base  = cuq[segment];
        segment_end = cuq[segment + 1];
        if (query_base < 0) return;
        local_key = key - ks;
        if (offsets) offset = offsets[segment];
    } else {
        query_base  = (key / width) * sq;
        segment_end = query_base + sq;
        local_key   = key % width;
    }
    if (local_key >= width) return;

    const int64_t causal_start  = (int64_t(local_key) + 1) * ratio - 1 - offset;
    const int64_t first_visible = int64_t(query_base) + (causal_start > 0 ? causal_start : 0);
    const int end               = min(last, segment_end);
    if (first >= end || first_visible >= end) return;
    const int begin      = max(first, int(first_visible));
    const size_t element = size_t(key) * dim + col;
    float value          = accum[element];
    for (int q_row = begin; q_row < end; ++q_row) {
        value += partial[(size_t(q_row - first) * width + local_key) * dim + col];
    }
    accum[element] = value;
}

template<typename C>
static __global__ void indexer_bwd_dense_cast_keys(const float* accum, void* dk, size_t elements) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements; i += size_t(gridDim.x) * blockDim.x) {
        dsa_store_from_float<C>(dk, i, accum[i]);
    }
}

void checkHip(hipError_t status) {
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "typed dense indexer backward HIP call failed: %s",
                     hipGetErrorString(status));
    }
}

template<typename C, int Width, bool Ordered>
void launchDenseWide(hipStream_t stream_handle, const DenseIndexerWideArgs& args, void* workspace, int batch_rows,
                     size_t shared_bytes) {
    constexpr int fragments = Width / DsaMmacTraits<C>::k;
    auto stream             = reinterpret_cast<hipStream_t>(stream_handle);
    auto* accumulator       = static_cast<float*>(workspace);
    const size_t elements   = size_t(args.keys) * Width;
    checkHip(hipMemsetAsync(accumulator, 0, elements * sizeof(float), stream));

    float* valid   = nullptr;
    float* partial = accumulator + elements;
    if constexpr (Ordered) {
        if (args.cuq) {
            valid = partial++;
            hipLaunchKernelGGL(indexer_bwd_dense_validate_prefixes,
                               dim3(1),
                               dim3(1),
                               0,
                               stream,
                               args.cuq,
                               args.cuk,
                               args.sequences,
                               args.rows,
                               args.keys,
                               valid);
        }
    }

    for (int first = 0; first < args.rows;) {
        const int count = std::min(batch_rows, args.rows - first);
        hipLaunchKernelGGL((indexerBwdDenseWide<C, fragments, Ordered>),
                           dim3(count),
                           dim3(IDXB_THREADS),
                           shared_bytes,
                           stream,
                           args.q,
                           args.weights,
                           args.k,
                           args.target,
                           args.norm,
                           args.lse,
                           args.signal,
                           args.dq,
                           args.dw,
                           Ordered ? partial : accumulator,
                           args.cuq,
                           args.cuk,
                           args.offsets,
                           args.sequences,
                           args.rows,
                           args.sq,
                           args.width,
                           args.heads,
                           args.ratio,
                           args.keys,
                           args.scale,
                           args.loss,
                           args.grad,
                           first);
        if constexpr (Ordered) {
            hipLaunchKernelGGL(indexer_bwd_dense_accumulate_keys,
                               dim3(args.keys),
                               dim3(Width),
                               0,
                               stream,
                               partial,
                               accumulator,
                               args.cuq,
                               args.cuk,
                               args.offsets,
                               valid,
                               first,
                               first + count,
                               args.sequences,
                               args.sq,
                               args.width,
                               Width,
                               args.keys,
                               args.ratio);
        }
        first += count;
    }
    hipLaunchKernelGGL((indexer_bwd_dense_cast_keys<C>),
                       dim3(std::min<size_t>(4096, (elements + 255) / 256)),
                       dim3(256),
                       0,
                       stream,
                       accumulator,
                       args.dk,
                       elements);
    checkHip(hipGetLastError());
}

template<typename C>
DenseIndexerWideLaunch bindDenseWideWidth(int dim, bool ordered) {
#define INDEXER_WIDE_DIM(N) \
    case N: return ordered ? &launchDenseWide<C, N, true> : &launchDenseWide<C, N, false>
    switch (dim) {
        INDEXER_WIDE_DIM(16);
        INDEXER_WIDE_DIM(32);
        INDEXER_WIDE_DIM(48);
        INDEXER_WIDE_DIM(64);
        INDEXER_WIDE_DIM(80);
        INDEXER_WIDE_DIM(96);
        INDEXER_WIDE_DIM(112);
        INDEXER_WIDE_DIM(128);
    }
#undef INDEXER_WIDE_DIM
    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "invalid typed dense indexer head width");
}

}  // namespace

DenseIndexerWideLaunch bindDenseIndexerWide(FTrainDataType dtype, int dim, bool ordered) {
    switch (dtype) {
        case FTRAIN_DATA_TYPE_BF16: return bindDenseWideWidth<__hip_bfloat16>(dim, ordered);
        case FTRAIN_DATA_TYPE_FP16: return bindDenseWideWidth<__half>(dim, ordered);
        case FTRAIN_DATA_TYPE_FP32: return bindDenseWideWidth<float>(dim, ordered);
        default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "invalid typed dense indexer operand type");
    }
}

}  // namespace dsa
}  // namespace ftrain
