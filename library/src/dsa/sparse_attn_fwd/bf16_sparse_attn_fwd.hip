// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/sparse_attn_fwd/bf16_sparse_attn_fwd.hpp"

// DTK du_mma.h defines a non-inline host function; keep vendor fragments local.
namespace {
#include <du_mma.h>
}

static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

#define SAF_THREADS 256
#define SAF_HBLK 64
#define SAF_MAX_D 576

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

namespace hip_dsa_numeric {

__device__ __forceinline__ static float softmax_exp(float x) {
#pragma clang fp contract(off)
#if FTRAIN_DSA_SUPPORTED_DEVICE
    // Keep DTK's rounded two-part log2(e) reduction. The reduced exp2
    // argument is near [-0.5,0.5] whenever expf has a finite nonzero result,
    // so its generic exp2 underflow adjustment is redundant. The original
    // final expf underflow/overflow cuts remain below. Implicit contraction
    // of (x*hi)-n would change last bits; explicit compensation FMAs remain.
    const float hi = __uint_as_float(0x3fb8aa3bu);
    const float lo = __uint_as_float(0x32a5705fu);
    const float y  = x * hi;
    const float n  = __builtin_rintf(y);
    float r        = __builtin_fmaf(x, hi, -y);
    r              = __builtin_fmaf(x, lo, r);
    const float f  = (y - n) + r;
    int exponent;
    // Match the native conversion used by DTK without an out-of-range C++
    // float-to-int conversion for nonfinite inputs (final cuts below handle them).
    asm("v_cvt_i32_f32 %0, %1" : "=v"(exponent) : "v"(n));
    float z = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(f), exponent);
    // Preserve DTK's exact final range cuts; only the redundant exp2-input
    // correction is removed. Outside the finite output range, these cuts
    // determine the result. NaNs pass through the same arithmetic path.
    if (x < __uint_as_float(0xc2ce8ed0u)) z = 0.0f;
    if (x > __uint_as_float(0x42b17218u)) z = INFINITY;
    return z;
#else
    return expf(x);
#endif
}
}  // namespace hip_dsa_numeric

namespace hip_dsa_mla64 {
using bf = __hip_bfloat16;
#if FTRAIN_DSA_SUPPORTED_DEVICE
using namespace du::dumma;
using AF   = DUFragment<matrix_a, 16, 16, 16, bf, row_major>;
using BC   = DUFragment<matrix_b, 16, 16, 16, bf, col_major>;
using BR   = DUFragment<matrix_b, 16, 16, 16, bf, row_major>;
using CF   = DUFragment<accumulator, 16, 16, 16, float>;
using Desc = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ static void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ static void waitn(int n) {
    if (n == 3) asm volatile("s_waitcnt vmcnt(3)" ::: "memory");
    if (n == 2) asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
    if (n == 1) asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
    if (n == 0) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
}
__device__ __forceinline__ static void ld(Desc desc, int off, bf* dst) {
    asm volatile(
        "s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 " "offen lds" ::"v"(off),
        "s"((unsigned)(size_t)dst),
        "s"(desc)
        : "m0", "memory");
}
#endif
}  // namespace hip_dsa_mla64

// Adapted from fused_dsa/hip_dsa/kernels/sparse_attn_fwd.hip.

typedef uint16_t bf16;

#if FTRAIN_DSA_SUPPORTED_DEVICE

using namespace du::dumma;
typedef __hip_bfloat16 hbf16;
// Large-D QK dots otherwise form one dependency chain of 32+ fp32 MMAC
// updates.  Splitting that chain and merging the partials in double mirrors
// the large-D dense-attention fix: it keeps the score handed to softmax within
// one fp32 rounding even when cancellation makes the serial sum drift.
template<int NACC>
__device__ __forceinline__ static float saf_scaled_score(const DUFragment<accumulator, 16, 16, 16, float>* acc,
                                                         int element, float scale) {
    if constexpr (NACC == 1) {
        return acc[0].x[element] * scale;
    } else {
        double sum = 0.0;
#    pragma unroll
        for (int i = 0; i < NACC; ++i) sum += (double)acc[i].x[element];
        return (float)(sum * (double)scale);
    }
}

// TOPK > 0: topk is a compile-time constant (the inner loops, LDS strides and
// MMAC chains are then fully unrolled / strength-reduced; runtime shape params
// cost ~5x here).  TOPK == 0: runtime topk fallback.  D is always ND*16.

#endif  // supported gfx archs

#if FTRAIN_DSA_SUPPORTED_DEVICE
template<int ND, int NT, int TOPK = 0>
__global__ static void __launch_bounds__(SAF_THREADS, 1)
    sparse_attn_fwd_fused_kernel(const bf16* __restrict__ q,           // (T, H, D)
                                 const bf16* __restrict__ kv,          // (T_kv, D)
                                 const float* __restrict__ attn_sink,  // (H,)
                                 const int* __restrict__ idxs,         // (T, topk)
                                 const int* __restrict__ topk_length,  // (T,) or NULL
                                 bf16* __restrict__ out,               // (T, H, D_v)
                                 float* __restrict__ lse,              // (T, H)
                                 int T, int H, int D_rt, int D_v_rt, int T_kv, int topk_rt, float softmax_scale) {
    // The launcher guarantees V=KV[..., :512]. Keep the accumulator width
    // static so runtime bounds do not force the register array into scratch.
    constexpr int D_v         = 512;
    constexpr bool TILE_INDEX = (ND == 32 || ND == 36) && NT == 1 && TOPK >= 1024;
    (void)D_v_rt;
    constexpr int D = ND * 16;                      // compile-time head dim
    const int topk  = (TOPK > 0) ? TOPK : topk_rt;  // folds to a constant for TOPK > 0
    (void)D_rt;
    const int t        = blockIdx.x;
    const int hb       = blockIdx.y * SAF_HBLK;
    const int lane     = threadIdx.x & 63;
    const int warp     = ((ND == 32 || ND == 36) && NT == 1 && !(ND == 32 && TOPK == 512))
                             ? __builtin_amdgcn_readfirstlane(threadIdx.x >> 6)
                             : threadIdx.x >> 6;  // four wave64 groups
    const int r0       = warp * 16;
    const int h        = hb + r0 + (lane & 15);
    const bool lane_ok = (h < H);
    const int QLD = D + 8, KLD = D + 8;
    constexpr int nd = ND;
    const int g      = lane >> 4;

    extern __shared__ char smem_raw[];
    hbf16* k_lds = (hbf16*)smem_raw;  // (16*NT) x KLD K/V stage
    int* idx_lds = (int*)(k_lds + 16 * NT * KLD);
    hbf16* p_lds = (hbf16*)(idx_lds + (TILE_INDEX ? 32 : topk));  // 4 warps x 256 bf16

    int n_valid_t = topk;
    if (topk_length != NULL) {
        int tl = topk_length[t];
        if (tl < n_valid_t) n_valid_t = tl > 0 ? tl : 0;
    }

    bool keys_all_valid;
    if constexpr (TILE_INDEX) {
        bool bad_key = n_valid_t != topk;
        for (int i = threadIdx.x; i < topk; i += SAF_THREADS) {
            const int key = idxs[(size_t)t * topk + i];
            if (i < 16) idx_lds[i] = key;
            bad_key |= key < 0 || key >= T_kv;
        }
        keys_all_valid = __syncthreads_count(bad_key) == 0;
    } else {
        __shared__ int all_valid_lds;
        if (threadIdx.x == 0) all_valid_lds = (n_valid_t == topk);
        __syncthreads();
        for (int i = threadIdx.x; i < topk; i += SAF_THREADS) {
            const int idx = idxs[(size_t)t * topk + i];
            idx_lds[i]    = idx;
            if (idx < 0 || idx >= T_kv) atomicExch(&all_valid_lds, 0);
        }
        // idx_lds is read by the first K-gather below; without a barrier the
        // gather can race ahead and see uninitialized LDS (idx 0 for every slot).
        __syncthreads();

        keys_all_valid = all_valid_lds;
    }

    DUFragment<accumulator, 16, 16, 16, float> outacc[ND];
#    pragma unroll
    for (int dc = 0; dc < ND; dc++) du_fill_fragment(outacc[dc], 0.0f);

    float sink_val = -INFINITY;
    float m        = -INFINITY;
    float l        = 0.0f;
    if (lane_ok) { sink_val = attn_sink[h]; }

    const int hq = hb + r0;  // first global Q row of this warp
    // Cache this warp's Q rows (16 heads x D) in registers once per block.
    // The S-tile MMAC loop re-reads the same Q fragment every 16-key round;
    // loading it from global each round makes Q the dominant VMEM read
    // (~89% of VMEM_RD instructions in the dsv4_pro profile, TCC_MISS 22x
    // FlashMLA).  With the fragment cached, Q touches global memory once.
    hbf16 qreg[ND][4];
    if (hq < H) {
        const int qrow_h   = hq + (lane & 15);
        const int qrow     = qrow_h < H ? qrow_h : (H - 1);
        const hbf16* qbase = (const hbf16*)(q + ((size_t)t * H + qrow) * D);
#    pragma unroll
        for (int kk = 0; kk < ND; kk++) {
            *(uint64_t*)&qreg[kk][0] = *(const uint64_t*)(qbase + kk * 16 + ((lane >> 4) << 2));
            if (qrow_h >= H) qreg[kk][0] = qreg[kk][1] = qreg[kk][2] = qreg[kk][3] = hbf16(0);
        }
    } else {
#    pragma unroll
        for (int kk = 0; kk < ND; kk++) qreg[kk][0] = qreg[kk][1] = qreg[kk][2] = qreg[kk][3] = hbf16(0);
    }
    // Direct global->LDS K/V gather descriptor for gfx936/gfx938.
    // buffer_load_dwordx4 .. lds writes 16B per active lane to LDS at
    // (m0 + vaddr); the same vaddr is the byte offset inside the global
    // K/V row, so the lane's 16B chunk lands at the matching LDS chunk.
    typedef int v4i __attribute__((ext_vector_type(4)));
    const uint64_t kv_addr = (uint64_t)kv;
    v4i kv_desc;
    kv_desc[0] = (int)(uint32_t)(kv_addr & 0xffffffffu);
    kv_desc[1] = (int)((uint32_t)(kv_addr >> 32) | 0x40000000u);
    kv_desc[2] = (int)0x80000000u;
    kv_desc[3] = (int)0x00020000u;
    // Compact short rows otherwise execute full MMAC tiles for their padded
    // suffix. Large rows already skip empty tiles and benefit from retaining
    // the compile-time traversal bound. Keep physical index/LDS strides.
    const int traversal_topk = ((ND == 32 || ND == 36) && topk < 1024) ? n_valid_t : topk;
    const int ntiles         = (traversal_topk + 15) >> 4;

    auto gather_tile = [&](int kt0, const int ck[NT], int ck_tot, hbf16* region) {
        // Gather the tile's K/V rows into LDS via direct global->LDS loads.
        // The intrinsic writes 16B per active lane at (dst + lane*16), so
        // one 64-lane warp stages one row per iteration: lane l reads the
        // l-th 16B chunk of the global row and lands it at the same chunk
        // offset of LDS row n.  n must be warp-uniform (m0 is scalar), which
        // fixes the row stride across all head dims (D/8 <= 64 lanes/row).
        // D512/K512 retains the original schedule: batched gathering is
        // neutral for full rows but regresses short causal rows by about 2%.
        if constexpr (NT == 1 && (ND == 32 || ND == 36) && !(ND == 32 && TOPK == 512)) {
            // Load every index before issuing global-to-LDS transfers. A
            // later index load would otherwise wait for an earlier K transfer.
            int keys[4];
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                const int n = warp + j * 4;
                keys[j]     = n < ck_tot ? idx_lds[TILE_INDEX ? ((kt0 & 1) * 16 + n) : kt0 * 16 + n] : -1;
            }
            asm volatile("" ::"v"(keys[0]), "v"(keys[1]), "v"(keys[2]), "v"(keys[3]) : "memory");
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                const int n = warp + j * 4;
                if (n < ck_tot) {
                    const int idx    = keys[j];
                    const bool valid = idx >= 0 && idx < T_kv && kt0 * 16 + n < n_valid_t;
#    pragma unroll
                    for (int dc = 0; dc < D; dc += 512) {
                        if (dc + lane * 8 < D) {
                            if (valid) {
                                __builtin_amdgcn_raw_buffer_load_lds(
                                    kv_desc,
                                    (__attribute__((address_space(3))) int*)(region + n * KLD + dc),
                                    16,
                                    idx * (D * 2) + dc * 2 + lane * 16,
                                    0,
                                    0,
                                    0);
                            } else {
                                uint64_t* dst = (uint64_t*)(region + n * KLD + dc + lane * 8);
                                dst[0] = dst[1] = 0;
                            }
                        }
                    }
                }
            }
        } else {
            constexpr int CHUNKS = D / 8;
            if constexpr (CHUNKS <= 64) {
                for (int n = warp; n < ck_tot; n += 4) {
                    int ti = 0, rem = n;
#    pragma unroll
                    for (int i = 0; i < NT; i++) {
                        if (rem < ck[i]) break;  // n lives in tile i at offset rem
                        rem -= ck[i];
                        ti++;
                    }
                    int gidx = (kt0 + ti) * 16 + rem;
                    int idx  = idx_lds[TILE_INDEX ? ((kt0 & 1) * 16 + rem) : gidx];
                    if (lane < CHUNKS) {
                        if (keys_all_valid) {
                            __builtin_amdgcn_raw_buffer_load_lds(
                                kv_desc,
                                (__attribute__((address_space(3))) int*)(region + (size_t)n * KLD),
                                16,
                                idx * (D * 2) + lane * 16,
                                0,
                                0,
                                0);
                        } else {
                            hbf16* dst       = region + (size_t)n * KLD + lane * 8;
                            const bool valid = gidx < n_valid_t && idx >= 0 && idx < T_kv;
                            if (valid) {
                                __builtin_amdgcn_raw_buffer_load_lds(
                                    kv_desc,
                                    (__attribute__((address_space(3))) int*)(region + (size_t)n * KLD),
                                    16,
                                    idx * (D * 2) + lane * 16,
                                    0,
                                    0,
                                    0);
                            } else {
                                ((uint64_t*)dst)[0] = 0;
                                ((uint64_t*)dst)[1] = 0;
                            }
                        }
                    }
                }
            } else {
                for (int n = warp; n < ck_tot; n += 4) {
                    int ti = 0, rem = n;
#    pragma unroll
                    for (int i = 0; i < NT; i++) {
                        if (rem < ck[i]) break;
                        rem -= ck[i];
                        ti++;
                    }
                    const int gidx   = (kt0 + ti) * 16 + rem;
                    const int idx    = idx_lds[TILE_INDEX ? ((kt0 & 1) * 16 + rem) : gidx];
                    const bool valid = gidx < n_valid_t && idx >= 0 && idx < T_kv;
#    pragma unroll
                    for (int dc = 0; dc < D; dc += 512) {
                        if (dc + lane * 8 < D) {
                            if (valid) {
                                __builtin_amdgcn_raw_buffer_load_lds(
                                    kv_desc,
                                    (__attribute__((address_space(3))) int*)(region + n * KLD + dc),
                                    16,
                                    idx * (D * 2) + dc * 2 + lane * 16,
                                    0,
                                    0,
                                    0);
                            } else {
                                uint64_t* dst = (uint64_t*)(region + n * KLD + dc + lane * 8);
                                dst[0] = dst[1] = 0;
                            }
                        }
                    }
                }
            }
        }
        // Zero the region's rows that the partial tail tile did not stage.
        // The P@V MMA multiplies a zero P weight by every V row of the tile,
        // so a stale V row (e.g. an INF/NaN bit pattern left in LDS by a
        // previous kernel) would turn 0 * stale into NaN and poison the
        // valid heads' accumulator.
        if (ck_tot < 16 * NT) {
            for (int u = threadIdx.x; u < (16 * NT) * KLD; u += SAF_THREADS) {
                if (u / KLD >= ck_tot) region[u] = hbf16(0);
            }
        }
    };

    // A skipped tile must also publish the next index tile before the
    // CTA barrier, preserving traversal through holes and topk_length.
    auto queue_index = [&](int kt) {
        if constexpr (TILE_INDEX) {
            if (threadIdx.x < 16 && (kt + 1) * 16 + threadIdx.x < topk)
                idx_lds[((kt + 1) & 1) * 16 + threadIdx.x] = idxs[(size_t)t * topk + (kt + 1) * 16 + threadIdx.x];
        }
    };
    const bool test_empty_tiles = !keys_all_valid;
    for (int kt = 0; kt < ntiles; kt += NT) {
        if (NT == 1 && (TOPK == 0 || TOPK >= 1024) && topk >= 1024 && test_empty_tiles) {
            const int ki  = kt * 16 + (lane & 15);
            const int key = ki < n_valid_t ? idx_lds[TILE_INDEX ? ((kt & 1) * 16 + (lane & 15)) : ki] : -1;
            if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) {
                queue_index(kt);
                __syncthreads();
                continue;
            }
        }

        int ck[NT];
        int ck_tot = 0;
#    pragma unroll
        for (int i = 0; i < NT; i++) {
            int c   = topk - (kt + i) * 16;
            ck[i]   = (c > 16) ? 16 : (c < 0 ? 0 : c);
            ck_tot += ck[i];
        }
        gather_tile(kt, ck, ck_tot, k_lds);
        queue_index(kt);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        const hbf16* kbase = k_lds;

        // S tiles (16 heads x 16 keys) via MMAC over D; NT chains interleave.
        constexpr int SCORE_NACC = (D >= 512) ? 2 : 1;
        DUFragment<accumulator, 16, 16, 16, float> acc[NT * SCORE_NACC];
#    pragma unroll
        for (int i = 0; i < NT * SCORE_NACC; i++) du_fill_fragment(acc[i], 0.0f);
        if (hq < H) {
// Issue two independent LDS matrix reads before consuming either
// fragment.  On gfx936/gfx938 this lets the second ds_read_m* sit
// behind the first MMAC instead of rebuilding a load/MMAC wait
// chain for every 16 columns.
#    pragma unroll
            for (int kk = 0; kk < ND; kk += 2) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a0, a1;
                *(uint64_t*)&a0.x[0] = *(const uint64_t*)&qreg[kk][0];
                *(uint64_t*)&a1.x[0] = *(const uint64_t*)&qreg[kk + 1][0];
#    pragma unroll
                for (int i = 0; i < NT; i++) {
                    if (ck[i] > 0) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> b0, b1;
                        int koff = 0;
#    pragma unroll
                        for (int j = 0; j < i; j++) koff += ck[j];
                        du_load_matrix_sync(b0, kbase + (size_t)koff * KLD + kk * 16, KLD);
                        du_load_matrix_sync(b1, kbase + (size_t)koff * KLD + (kk + 1) * 16, KLD);
                        auto& acc0 = acc[i * SCORE_NACC + (kk % SCORE_NACC)];
                        auto& acc1 = acc[i * SCORE_NACC + ((kk + 1) % SCORE_NACC)];
                        du_mma_sync(acc0, a0, b0, acc0);
                        du_mma_sync(acc1, a1, b1, acc1);
                    }
                }
            }
        }

// Per-tile online-softmax epilogues: P tiles staged in LDS; when a
// later tile in this round raises the max, the earlier staged P tiles
// are rescaled in LDS so the P@V pass uses exp(S - m_new).
#    pragma unroll
        for (int i = 0; i < NT; i++) {
            if (ck[i] > 0) {
                const int c0 = (kt + i) * 16 + g;
                const int c1 = c0 + 4, c2 = c0 + 8, c3 = c0 + 12;
                const bool ok0 = (c0 < n_valid_t) && (idx_lds[TILE_INDEX ? ((kt & 1) * 16 + g + 0) : c0] >= 0) &&
                                 (idx_lds[TILE_INDEX ? ((kt & 1) * 16 + g + 0) : c0] < T_kv);
                const bool ok1 = (c1 < n_valid_t) && (idx_lds[TILE_INDEX ? ((kt & 1) * 16 + g + 4) : c1] >= 0) &&
                                 (idx_lds[TILE_INDEX ? ((kt & 1) * 16 + g + 4) : c1] < T_kv);
                const bool ok2 = (c2 < n_valid_t) && (idx_lds[TILE_INDEX ? ((kt & 1) * 16 + g + 8) : c2] >= 0) &&
                                 (idx_lds[TILE_INDEX ? ((kt & 1) * 16 + g + 8) : c2] < T_kv);
                const bool ok3 = (c3 < n_valid_t) && (idx_lds[TILE_INDEX ? ((kt & 1) * 16 + g + 12) : c3] >= 0) &&
                                 (idx_lds[TILE_INDEX ? ((kt & 1) * 16 + g + 12) : c3] < T_kv);
                // Phantom heads (h >= H): -inf scores so they never win the
                // max and their e = 0 (no pollution of the group reduction).
                const auto* score_acc = &acc[i * SCORE_NACC];
                const float s0        = lane_ok ? saf_scaled_score<SCORE_NACC>(score_acc, 0, softmax_scale) : -INFINITY;
                const float s1        = lane_ok ? saf_scaled_score<SCORE_NACC>(score_acc, 1, softmax_scale) : -INFINITY;
                const float s2        = lane_ok ? saf_scaled_score<SCORE_NACC>(score_acc, 2, softmax_scale) : -INFINITY;
                const float s3        = lane_ok ? saf_scaled_score<SCORE_NACC>(score_acc, 3, softmax_scale) : -INFINITY;
                float tmax            = -INFINITY;
                if (ok0) tmax = fmaxf(tmax, s0);
                if (ok1) tmax = fmaxf(tmax, s1);
                if (ok2) tmax = fmaxf(tmax, s2);
                if (ok3) tmax = fmaxf(tmax, s3);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 16));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 32));
                if (tmax > m) {
                    const float corr  = expf(m - tmax);
                    l                *= corr;
                    for (int dc = 0; dc < ND; dc++) {
                        if (dc * 16 >= D_v) continue;
                        outacc[dc].x[0] *= corr;
                        outacc[dc].x[1] *= corr;
                        outacc[dc].x[2] *= corr;
                        outacc[dc].x[3] *= corr;
                    }
                    m = tmax;
                    // Rescale this round's already-staged P tiles (j < i).
                    hbf16* pw0 = p_lds + (size_t)warp * (NT * 256);
#    pragma unroll
                    for (int j = 0; j < i; j++) {
                        const int pr           = (lane & 15) * 16 + g;
                        pw0[j * 256 + pr]      = __float2bfloat16(__bfloat162float(pw0[j * 256 + pr]) * corr);
                        pw0[j * 256 + pr + 4]  = __float2bfloat16(__bfloat162float(pw0[j * 256 + pr + 4]) * corr);
                        pw0[j * 256 + pr + 8]  = __float2bfloat16(__bfloat162float(pw0[j * 256 + pr + 8]) * corr);
                        pw0[j * 256 + pr + 12] = __float2bfloat16(__bfloat162float(pw0[j * 256 + pr + 12]) * corr);
                    }
                }
                const float e0                 = (ok0 && lane_ok) ? expf(s0 - m) : 0.0f;
                const float e1                 = (ok1 && lane_ok) ? expf(s1 - m) : 0.0f;
                const float e2                 = (ok2 && lane_ok) ? expf(s2 - m) : 0.0f;
                const float e3                 = (ok3 && lane_ok) ? expf(s3 - m) : 0.0f;
                float srow                     = e0 + e1 + e2 + e3;
                srow                          += __shfl_xor(srow, 16);
                srow                          += __shfl_xor(srow, 32);
                l                             += srow;
                hbf16* pw                      = p_lds + (size_t)warp * (NT * 256) + i * 256;
                pw[(lane & 15) * 16 + g]       = __float2bfloat16(e0);
                pw[(lane & 15) * 16 + g + 4]   = __float2bfloat16(e1);
                pw[(lane & 15) * 16 + g + 8]   = __float2bfloat16(e2);
                pw[(lane & 15) * 16 + g + 12]  = __float2bfloat16(e3);
            }
        }
        // No barrier here: each warp stages P in its own p_lds region and
        // only that warp reads it back, so the writes are warp-local.

        // QK uses all D channels; PV uses only V = K[..., :D_v].
        if (hq < H) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[NT];
#    pragma unroll
            for (int i = 0; i < NT; i++) {
                if (ck[i] > 0) du_load_matrix_sync(pa[i], p_lds + (size_t)warp * (NT * 256) + i * 256, 16);
            }
            // Reuse the indexer forward's verified normal matrix-read layout.
            // Each 128-bit LDS read supplies two contiguous-column fragments.
            if (NT == 1 && (ND == 32 || ND == 36) && D_v == 512) {
                typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
                for (int dc = 0; dc < D_v / 16; dc += 8) {
                    mat4 packed[4];
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        const unsigned addr =
                            (unsigned)(size_t)(kbase + (dc + 2 * z) * 16 + (lane / 4) * KLD + (lane % 4) * 8);
                        asm volatile("ds_read_m32x16_b16 %0, %1" : "=v"(packed[z]) : "v"(addr) : "memory");
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                        ((uint32_t*)&b0.x[0])[0] = packed[z][0];
                        ((uint32_t*)&b0.x[0])[1] = packed[z][1];
                        ((uint32_t*)&b1.x[0])[0] = packed[z][2];
                        ((uint32_t*)&b1.x[0])[1] = packed[z][3];
                        du_mma_sync(outacc[dc + 2 * z], pa[0], b0, outacc[dc + 2 * z]);
                        du_mma_sync(outacc[dc + 2 * z + 1], pa[0], b1, outacc[dc + 2 * z + 1]);
                    }
                }
            } else {
#    pragma unroll
                for (int dc = 0; dc < ND; dc += 2) {
                    if (dc * 16 >= D_v) continue;
#    pragma unroll
                    for (int i = 0; i < NT; i++) {
                        if (ck[i] > 0) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                            int koff = 0;
#    pragma unroll
                            for (int j = 0; j < i; j++) koff += ck[j];
                            du_load_matrix_sync(b0, kbase + (size_t)koff * KLD + dc * 16, KLD);
                            du_mma_sync(outacc[dc], pa[i], b0, outacc[dc]);
                            if ((dc + 1) * 16 < D_v) {
                                du_load_matrix_sync(b1, kbase + (size_t)koff * KLD + (dc + 1) * 16, KLD);
                                du_mma_sync(outacc[dc + 1], pa[i], b1, outacc[dc + 1]);
                            }
                        }
                    }
                }
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
    }

    // ---- Finalize KV-only LSE, then merge the sink only into output. ----
    // Keeping the online (m,l) state KV-only is important: deriving the
    // contract's KV-only LSE by subtracting exp(sink-m) from a sink-merged l
    // loses every KV contribution once the sink dominates by ~16 logits.
    if (lane_ok) {
        float out_scale = 0.0f;
        if (sink_val != sink_val || l != l) {
            out_scale = NAN;
        } else if (isinf(sink_val) && sink_val > 0.0f) {
            out_scale = 0.0f;
        } else if (l > 0.0f) {
            const float merged_m  = fmaxf(m, sink_val);
            const float kv_corr   = expf(m - merged_m);
            const float sink_mass = (sink_val > -INFINITY) ? expf(sink_val - merged_m) : 0.0f;
            out_scale             = kv_corr / (l * kv_corr + sink_mass + 1e-30f);
        }
        bf16* orow = out + ((size_t)t * H + h) * D_v;
        for (int dc = 0; dc < ND; dc++) {
            if (dc * 16 >= D_v) continue;
            const int col  = dc * 16 + g;
            const float p0 = outacc[dc].x[0] * out_scale;
            const float p1 = outacc[dc].x[1] * out_scale;
            const float p2 = outacc[dc].x[2] * out_scale;
            const float p3 = outacc[dc].x[3] * out_scale;
            // gfx938 quirk: after an MMAC the result register aliases the
            // bit-twiddling conversion's source, so saf(NaN) can read a
            // stale +0.0 bit pattern and flush NaN to zero.  A float
            // self-compare reads the live value; propagate a quiet NaN.
            if (col < D_v) orow[col] = (p0 != p0) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(p0);
            if (col + 4 < D_v) orow[col + 4] = (p1 != p1) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(p1);
            if (col + 8 < D_v) orow[col + 8] = (p2 != p2) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(p2);
            if (col + 12 < D_v) orow[col + 12] = (p3 != p3) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(p3);
        }
        if ((lane >> 4) == 0) {
            if (l > 0.0f) {
                lse[(size_t)t * H + h] = m + logf(l);
            } else if (l != l) {
                lse[(size_t)t * H + h] = NAN;  // degenerate NaN input: keep NaN
            } else {
                lse[(size_t)t * H + h] = -INFINITY;
            }
        }
    }
}
// Native dtype forward; the online-softmax scalar path remains fp32 exactly
// as in the optimized bf16 kernel above.

#else
template<int ND, int NT, int TOPK = 0>
__global__ static void __launch_bounds__(SAF_THREADS, 1)
    sparse_attn_fwd_fused_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                 const float* __restrict__ attn_sink, const int* __restrict__ idxs,
                                 const int* __restrict__ topk_length, bf16* __restrict__ out, float* __restrict__ lse,
                                 int T, int H, int D_rt, int D_v, int T_kv, int topk_rt, float softmax_scale) {}

#endif

// 64 heads x 64 keys. Each wave64 owns 16 heads and all 512 value channels.
// FlashMLA's NN32 layout pairs two MMACs with one 128-bit Q/K fragment.
// Four 4-KiB LDS slots carry three outstanding global-to-LDS transfers;
// the barrier before each consume also releases the previous slot.
// QK and PV reuse the same 16-KiB allocation. FP32 accumulation, BF16 RNE,
// KV-only LSE and sink-merged indexer LSE follow the hip_dsa contract.
// The host dispatch guarantees complete head groups and a 64-aligned prefix.

namespace hip_dsa_mla64 {
// Exact HIP round-to-nearest-even, including Inf and NaN payload handling.
__device__ __forceinline__ static uint16_t bf16_rne_bits(float f) { return hip_dsa_numeric::bf16_rne(f); }
__device__ __forceinline__ static __hip_bfloat16 bf16_rne(float f) { return __ushort_as_bfloat16(bf16_rne_bits(f)); }

#if FTRAIN_DSA_SUPPORTED_DEVICE
using mla_f2 = float __attribute__((ext_vector_type(2)));
__device__ __forceinline__ static mla_f2 mla_pk_mul(mla_f2 a, mla_f2 b) {
    mla_f2 c;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ static mla_f2 mla_pk_add(mla_f2 a, mla_f2 b) {
    mla_f2 c;
    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ static mla_f2 mla_pk_fma(mla_f2 a, mla_f2 b, mla_f2 c) {
    mla_f2 d;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}
template<bool PackedNegation = false>
__device__ __forceinline__ static mla_f2 mla_exp_pair(mla_f2 x) {
#    pragma clang fp contract(off)
    const float hi = __uint_as_float(0x3fb8aa3bu), lo = __uint_as_float(0x32a5705fu);
    const mla_f2 y = mla_pk_mul(x, (mla_f2){hi, hi});
    const mla_f2 n = {__builtin_rintf(y[0]), __builtin_rintf(y[1])};
    mla_f2 r;
    if constexpr (PackedNegation) {
        r = mla_pk_fma(x, (mla_f2){hi, hi}, mla_pk_mul(y, (mla_f2){-1.f, -1.f}));
    } else {
        r = (mla_f2){__builtin_fmaf(x[0], hi, -y[0]), __builtin_fmaf(x[1], hi, -y[1])};
    }
    r              = mla_pk_fma(x, (mla_f2){lo, lo}, r);
    const mla_f2 f = mla_pk_add((mla_f2){y[0] - n[0], y[1] - n[1]}, r);
    mla_f2 z;
#    pragma unroll
    for (int i = 0; i < 2; i++) {
        int exponent;
        asm("v_cvt_i32_f32 %0, %1" : "=v"(exponent) : "v"(n[i]));
        float v = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(f[i]), exponent);
        if (x[i] < __uint_as_float(0xc2ce8ed0u)) v = 0.f;
        // Online max ensures score-nm <= 0 or NaN; positive overflow is impossible.
        z[i] = v;
    }
    return z;
}
// Short sparse rows retain logits and probabilities in registers between
// QK and PV. Q fragments die before output accumulators become live.
template<int TOPK, int STRIDE = TOPK, bool HoistAddress = false, bool LdsOutputTranspose = false>
__global__ __launch_bounds__(256, 1) static void h64_short_two_pass(const bf* q, const bf* kv, const float* sink,
                                                                    const int* idx, const int* lens, bf* out, float* mx,
                                                                    float* lse, int H, int S, float scale) {
    constexpr int D = 512, NT = (TOPK + 63) / 64, NF = TOPK / 16;
    const int t = blockIdx.x, hb = blockIdx.y * 64, lane = threadIdx.x & 63;
    const int w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r = lane & 15, g = lane >> 4, h = hb + w * 16 + r;
    const int valid = lens ? max(0, min(TOPK, lens[t])) : TOPK;
    __shared__ bf sm[8192];
#    if defined(__gfx938__) && __clang_major__ >= 22
    constexpr bool RetainQkSlice = LdsOutputTranspose;
#    else
    constexpr bool RetainQkSlice = false;
#    endif
    static_assert(!RetainQkSlice || TOPK == 128);
    static_assert(!RetainQkSlice || HoistAddress);
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    static_assert(!HoistAddress || (TOPK == 128 && STRIDE == 128));
    const auto gather_base = [S](int key, unsigned col_bytes) {
        return static_cast<unsigned>(key) < static_cast<unsigned>(S) ? static_cast<unsigned>(key) * (D * 2u) + col_bytes
                                                                     : 0x80000000u;
    };
    // Scalar LDS and vector global addresses both receive the immediate.
    const auto load_stripe = [&](unsigned base, int offset, bool front_slot, bf* dest) {
        if (front_slot) {
            ld(kd, static_cast<int>(base + static_cast<unsigned>(offset)), dest);
        } else {
            asm volatile(
                "s_mov_b32 m0, %1\n\ts_nop 0\n\t" "buffer_load_dwordx4 %0, %2, 0 offen offset:%3 lds" ::"v"(base),
                "s"((unsigned)(size_t)dest - static_cast<unsigned>(offset)),
                "s"(kd),
                "n"(offset)
                : "m0", "memory");
        }
    };
    // The specialized prefix is legal only when every physical suffix key
    // is invalid. Each wave reads the same suffix; the early exit is uniform.
    if constexpr (STRIDE > TOPK) {
        bool tail_active = false;
#    pragma unroll
        for (int pos = TOPK + lane; pos < STRIDE; pos += 64) {
            const int ix  = idx[(size_t)t * STRIDE + pos];
            tail_active  |= ix >= 0 && ix < S;
        }
        if (__ballot(tail_active)) return;
    }
    // Exact lane-XOR16 mapping from FlashMLA gfx93 fwd/utils.h:100.
    // This permutes raw32 bits and preserves every arithmetic operation.
    auto swap16 = [&](auto value) {
        if constexpr (TOPK == 128) {
            int bits = __builtin_bit_cast(int, value);
            bits     = __builtin_amdgcn_ds_swizzle(bits, 0x401F);
            return __builtin_bit_cast(decltype(value), bits);
        } else
            return __shfl_xor(value, 16);
    };
    CF score[NF];
    int rowkeys[NT];
    int affine_keys[NT];
    bool active_tiles[NT];
    {
        AF qf[32];
        using U4 = unsigned int __attribute__((ext_vector_type(4)));
        // Same strided Q descriptor as FlashMLA gfx93 phase1.cuh:137-149.
        const unsigned long long qa = (unsigned long long)(q + ((size_t)t * H + hb) * D);
        const U4 qdesc = {(unsigned)qa, (unsigned)(qa >> 32) | ((D * 2) << 16) | 0x40000000u, 64u, 0x00020000u};
#    pragma unroll
        for (int j = 0; j < 16; j++) {
            U4 v;
            if constexpr (TOPK == 128) {
                using B8 = __bf16 __attribute__((ext_vector_type(8)));
                union {
                    B8 b;
                    U4 u;
                } loaded;
                loaded.b = __builtin_amdgcn_buffer_load_dwordx4(qdesc, w * 16 + r, (j * 32 + g * 8) * 2, false, false);
                v        = loaded.u;
            } else
                v = *(const U4*)(q + ((size_t)t * H + h) * D + j * 32 + g * 8);
            *(unsigned long long*)&qf[j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
#    pragma unroll
        for (int tile_index = 0; tile_index < NT; tile_index++) {
            // Score fragments are independent. Finish the first key tile last
            // so PV can consume its final four column stripes in place.
            const int tile = RetainQkSlice ? NT - 1 - tile_index : tile_index;
            const int BK   = tile * 64 + 64 <= TOPK ? 64 : 32;
            const int pos  = tile * 64 + lane;
            int tile_key   = pos < valid ? idx[(size_t)t * STRIDE + pos] : -1;
            rowkeys[tile]  = tile_key;
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) du_fill_fragment(score[tile * 4 + k], 0.f);
            unsigned long long valid_slots = 0;
            int affine_key                 = -1;
            bool active;
            if constexpr (RetainQkSlice) {
                valid_slots        = __ballot(static_cast<unsigned>(tile_key) < static_cast<unsigned>(S));
                active             = valid_slots != 0;
                active_tiles[tile] = active;
                if (valid_slots == ~0ull) {
                    // All 64 indices are already in bounds. A full wave
                    // verifies that its indices follow the first key in order.
                    const unsigned first = __builtin_amdgcn_readfirstlane(tile_key);
                    if (!__ballot(static_cast<unsigned>(tile_key) != first + static_cast<unsigned>(lane)))
                        affine_key = static_cast<int>(first);
                }
                affine_keys[tile] = affine_key;
            } else {
                active = __builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S));
            }
            if (active) {
                const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3);
                const int row = w * 16 + unsw / 32, col = unsw % 32;
                const int key     = RetainQkSlice ? 0 : __shfl(tile_key, row);
                unsigned key_base = 0;
                if constexpr (HoistAddress) {
                    if constexpr (RetainQkSlice) {
                        if (affine_key >= 0) {
                            key_base = (static_cast<unsigned>(affine_key) + row) * (D * 2u) + col * 2u;
                        } else {
                            key_base = gather_base(__shfl(tile_key, row), col * 2u);
                        }
                    } else {
                        key_base = gather_base(key, col * 2u);
                    }
                    asm volatile("" : "+v"(key_base));
                }
                auto fetch = [&](int j) {
                    auto* dest = sm + (j % 4) * (BK * 32) + w * 512;
                    if constexpr (HoistAddress) {
                        load_stripe(key_base, j * 64, j % 4 == 0, dest);
                    } else {
                        const int off = key >= 0 && key < S ? key * (D * 2) + (j * 32 + col) * 2 : -1;
                        if (w < BK / 16) ld(kd, off, dest);
                    }
                };
#    pragma unroll
                for (int j = 0; j < 3; j++) fetch(j);
#    pragma unroll
                for (int j = 0; j < 16; j++) {
                    waitn(min(2, 15 - j));
                    if (j + 3 < 16) fetch(j + 3);
                    const int raw = (lane & 15) * 32 + (lane >> 4) * 8;
                    const int kb  = raw ^ ((raw >> 6) << 3);
                    if constexpr (TOPK == 128) {
                        U4 packed_k[4];
#    pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const unsigned address = (unsigned)(size_t)(sm + (j % 4) * (BK * 32) + kb + 512 * k);
                            asm volatile("ds_read_b128 %0, %1" : "=v"(packed_k[k]) : "v"(address) : "memory");
                        }
#    pragma unroll
                        for (int k = 0; k < 4; k++) {
                            if (k == 0) asm volatile("s_waitcnt lgkmcnt(3)" ::: "memory");
                            if (k == 1) asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");
                            if (k == 2) asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
                            if (k == 3) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            U4 v = packed_k[k];
                            BC b0, b1;
                            *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                            *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                            du_mma_sync(score[tile * 4 + k], qf[j * 2], b0, score[tile * 4 + k]);
                            du_mma_sync(score[tile * 4 + k], qf[j * 2 + 1], b1, score[tile * 4 + k]);
                        }
                    } else {
#    pragma unroll
                        for (int k = 0; k < BK / 16; k++) {
                            U4 v = *(const U4*)(sm + (j % 4) * (BK * 32) + kb + 512 * k);
                            BC b0, b1;
                            *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                            *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                            du_mma_sync(score[tile * 4 + k], qf[j * 2], b0, score[tile * 4 + k]);
                            du_mma_sync(score[tile * 4 + k], qf[j * 2 + 1], b1, score[tile * 4 + k]);
                        }
                    }
                }
                bar();
            }
            if constexpr (RetainQkSlice) {
                if (valid_slots == ~0ull) {
#    pragma unroll
                    for (int k = 0; k < BK / 16; ++k) {
#    pragma unroll
                        for (int z = 0; z < 4; ++z) score[tile * 4 + k].x[z] *= scale;
                    }
                    continue;
                }
            } else if constexpr (HoistAddress) {
                asm volatile("" : "+v"(tile_key)::"memory");
                valid_slots = __ballot(static_cast<unsigned>(tile_key) < static_cast<unsigned>(S));
            }
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) {
                unsigned group_slots = 0;
                if constexpr (HoistAddress) { group_slots = static_cast<unsigned>(valid_slots >> (16 * k)) >> g; }
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    bool slot_valid;
                    if constexpr (HoistAddress) {
                        slot_valid = (group_slots >> (4 * z)) & 1u;
                    } else {
                        const int ix = __shfl(tile_key, k * 16 + g + 4 * z);
                        slot_valid   = ix >= 0 && ix < S;
                    }
                    score[tile * 4 + k].x[z] = slot_valid ? score[tile * 4 + k].x[z] * scale : -INFINITY;
                }
            }
        }
    }
    float m = -INFINITY;
#    pragma unroll
    for (int k = 0; k < NF; k++) {
#    pragma unroll
        for (int z = 0; z < 4; z++) m = fmaxf(m, score[k].x[z]);
    }
    m       = fmaxf(m, swap16(m));
    m       = fmaxf(m, __shfl_xor(m, 32));
    float l = 0.f;
    AF pa[NF];
#    if defined(__gfx938__) && __clang_major__ >= 22
    unsigned probability_selector;
    int cross_half_address;
    if constexpr (LdsOutputTranspose) {
        asm volatile("v_bfe_i32 %0, %1, 4, 1\n\t"
                     "v_and_b32_e32 %0, 0x06060606, %0\n\t"
                     "v_xor_b32_e32 %0, 0x05040100, %0"
                     : "=v"(probability_selector) : "v"(lane));
        unsigned physical_lane;
        asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\t" "v_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(physical_lane));
        cross_half_address = (physical_lane ^ 32u) * sizeof(unsigned);
    }
#    endif
#    pragma unroll
    for (int k = 0; k < NF; k++) {
        unsigned short eb[4];
#    pragma unroll
        for (int z = 0; z < 4; z += 2) {
            const mla_f2 delta = {score[k].x[z] - m, score[k].x[z + 1] - m};
            mla_f2 ex;
#    if defined(__gfx938__) && __clang_major__ >= 22
            if constexpr (LdsOutputTranspose) {
                // Shifting by 32 keeps the native intermediate normal when
                // a finite FP32 exponential can still be nonzero.
                const float log2_e   = __uint_as_float(0x3fb8aa3bu);
                const mla_f2 shifted = mla_pk_fma(delta, (mla_f2){log2_e, log2_e}, (mla_f2){32.f, 32.f});
                ex                   = {__builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(shifted[0]), -32),
                                        __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(shifted[1]), -32)};
            } else
#    endif
                ex = mla_exp_pair(delta);
            const float e0  = score[k].x[z] == -INFINITY ? 0.f : ex[0];
            const float e1  = score[k].x[z + 1] == -INFINITY ? 0.f : ex[1];
            l              += e0;
            l              += e1;
            eb[z]           = bf16_rne_bits(e0);
            eb[z + 1]       = bf16_rne_bits(e1);
        }
        unsigned a  = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
        unsigned b  = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
        unsigned ap = swap16(a), bp = swap16(b);
        unsigned lo, hi, other;
#    if defined(__gfx938__) && __clang_major__ >= 22
        if constexpr (LdsOutputTranspose) {
            lo    = __builtin_amdgcn_perm(ap, a, probability_selector);
            hi    = __builtin_amdgcn_perm(bp, b, probability_selector);
            other = __builtin_amdgcn_ds_bpermute(cross_half_address, (g & 2) ? lo : hi);
        } else
#    endif
        {
            lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
            hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
            other = __shfl_xor((g & 2) ? lo : hi, 32);
        }
        if (g & 2)
            lo = other;
        else
            hi = other;
        ((unsigned*)&pa[k].x[0])[0] = lo;
        ((unsigned*)&pa[k].x[0])[1] = hi;
    }
    l              += swap16(l);
    l              += __shfl_xor(l, 32);
    const float sk  = sink ? sink[h] : -INFINITY;
    float factor    = 0.f;
    if (isnan(sk) || isnan(l))
        factor = NAN;
    else if (!(isinf(sk) && sk > 0) && l > 0) {
        float mm = fmaxf(m, sk), c = hip_dsa_numeric::softmax_exp(m - mm);
        factor = c / (l * c + ((sk > -INFINITY) ? hip_dsa_numeric::softmax_exp(sk - mm) : 0.f) + 1e-30f);
    }
    if (g == 0) {
        if (mx) mx[(size_t)t * H + h] = m;
        lse[(size_t)t * H + h] = isnan(l) ? NAN : (l > 0 ? m + logf(l) : -INFINITY);
    }
    CF acc[32];
#    pragma unroll
    for (int j = 0; j < 32; j++) du_fill_fragment(acc[j], 0.f);
    if constexpr (RetainQkSlice) {
        if (active_tiles[0]) {
            using U4                  = unsigned __attribute__((ext_vector_type(4)));
            const int raw             = lane * 8;
            const int swizzled        = raw ^ ((raw >> 6 & 7) << 3);
            const unsigned plane_base = (unsigned)(size_t)(sm + swizzled);
            // QK slots are indexed by column, with one plane per key group.
            // Consume those planes in the baseline PV key order.
#    pragma unroll
            for (int k = 0; k < 4; ++k) {
                U4 values[4];
#    pragma unroll
                for (int dc = 0; dc < 4; ++dc) {
                    asm volatile("ds_read_m32x16_b16_alt %0, %1 offset:%2"
                                 : "=v"(values[dc])
                                 : "v"(plane_base), "n"(dc * 4096 + k * 1024)
                                 : "memory");
                }
#    pragma unroll
                for (int dc = 0; dc < 4; ++dc) {
                    if (dc == 0) asm volatile("s_waitcnt lgkmcnt(3)" ::: "memory");
                    if (dc == 1) asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");
                    if (dc == 2) asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
                    if (dc == 3) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    const U4 v = values[dc];
                    BR b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((const unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((const unsigned long long*)&v)[1];
                    du_mma_sync(acc[24 + dc * 2], pa[k], b0, acc[24 + dc * 2]);
                    du_mma_sync(acc[25 + dc * 2], pa[k], b1, acc[25 + dc * 2]);
                }
            }
            bar();
        }
    }
#    pragma unroll
    for (int tile = 0; tile < NT; tile++) {
        const int BK       = tile * 64 + 64 <= TOPK ? 64 : 32;
        const int tile_key = rowkeys[tile];
        if constexpr (RetainQkSlice) {
            if (!active_tiles[tile]) continue;
        } else {
            if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S))) continue;
        }
        int vk[4];
        if (RetainQkSlice && affine_keys[tile] >= 0) {
            const unsigned key  = static_cast<unsigned>(affine_keys[tile]) + lane / 4;
            const unsigned base = key * (D * 2u) + (w * 32u + (lane % 4) * 8u) * 2u;
#    pragma unroll
            for (int k = 0; k < BK / 16; ++k) vk[k] = static_cast<int>(base + k * 16 * (D * 2u));
        } else {
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) {
                const int key = __shfl(tile_key, k * 16 + lane / 4);
                if constexpr (HoistAddress) {
                    vk[k] = static_cast<int>(gather_base(key, (w * 32u + (lane % 4) * 8u) * 2u));
                } else {
                    vk[k] = key;
                }
            }
        }
#    pragma unroll
        for (int k = 0; k < BK / 16; k++) asm volatile("" : "+v"(vk[k])::"memory");
        auto fetch = [&](int j) {
            int k = j % (BK / 16), c = j / (BK / 16), ix = vk[k];
            auto* dest = sm + (j % 4) * 2048 + w * 512;
            if constexpr (HoistAddress) {
                load_stripe(static_cast<unsigned>(ix), c * 256, j % 4 == 0, dest);
            } else {
                const int off = ix >= 0 && ix < S ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
                ld(kd, off, dest);
            }
        };
#    pragma unroll
        for (int j = 0; j < 3; j++) fetch(j);
#    pragma unroll
        for (int j = 0; j < BK / 4 - (RetainQkSlice && tile == 0 ? 4 : 0); j++) {
            const int stripes = BK / 4 - (RetainQkSlice && tile == 0 ? 4 : 0);
            waitn(min(2, stripes - 1 - j));
            if (j + 3 < stripes) fetch(j + 3);
            int vl = lane;
            asm volatile("" : "+v"(vl));
            if constexpr (TOPK == 128) {
                using Read4 = unsigned __attribute__((ext_vector_type(4)));
                Read4 packed_v[4];
#    pragma unroll
                for (int dc = 0; dc < 4; dc++) {
                    const unsigned address = (unsigned)(size_t)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                    asm volatile("ds_read_m32x16_b16_alt %0, %1" : "=v"(packed_v[dc]) : "v"(address) : "memory");
                }
#    pragma unroll
                for (int dc = 0; dc < 4; dc++) {
                    if (dc == 0) asm volatile("s_waitcnt lgkmcnt(3)" ::: "memory");
                    if (dc == 1) asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");
                    if (dc == 2) asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
                    if (dc == 3) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    auto v = packed_v[dc];
                    BR b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2],
                                pa[tile * 4 + j % (BK / 16)],
                                b0,
                                acc[(j / (BK / 16)) * 8 + dc * 2]);
                    du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2 + 1],
                                pa[tile * 4 + j % (BK / 16)],
                                b1,
                                acc[(j / (BK / 16)) * 8 + dc * 2 + 1]);
                }
            } else {
#    pragma unroll
                for (int dc = 0; dc < 4; dc++) {
                    auto vp = (__attribute__((address_space(3))) __fp16*)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                    auto v  = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
                    BR b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2],
                                pa[tile * 4 + j % (BK / 16)],
                                b0,
                                acc[(j / (BK / 16)) * 8 + dc * 2]);
                    du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2 + 1],
                                pa[tile * 4 + j % (BK / 16)],
                                b1,
                                acc[(j / (BK / 16)) * 8 + dc * 2 + 1]);
                }
            }
        }
        bar();
    }
    const auto store = [&](int stripe, auto values) {
        __builtin_nontemporal_store(values, (decltype(values)*)(out + ((size_t)t * H + h) * D + stripe * 32 + g * 8));
    };
    using Store = unsigned __attribute__((ext_vector_type(4)));
#    if defined(__gfx938__) && __clang_major__ >= 22
    static_assert(!LdsOutputTranspose || HoistAddress);
    if constexpr (LdsOutputTranspose) {
        const auto wave_address = (unsigned)(size_t)sm + w * 4096;
        // Each wave transposes four independent 4x4 matrices per head
        // through its own 4 KiB slice of the drained PV ring.
#        pragma unroll
        for (int group = 0; group < 16; group += 4) {
#        pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                const int stripe = group + slot;
                Store values;
#        pragma unroll
                for (int z = 0; z < 4; ++z) {
                    values[z] =
                        hip_dsa_numeric::bf16_pair(acc[stripe * 2].x[z] * factor, acc[stripe * 2 + 1].x[z] * factor);
                }
                const unsigned address = wave_address + slot * 1024 + lane * 16;
                asm volatile("ds_write_b128 %0, %1" ::"v"(address), "v"(values) : "memory");
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#        pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                using Pair = unsigned __attribute__((ext_vector_type(2)));
                Pair lower, upper;
                const unsigned address = wave_address + slot * 1024 + r * 16 + g * 4;
                asm volatile("ds_read2_b32 %0, %2 offset0:0 offset1:64\n\t"
                             "ds_read2_b32 %1, %2 offset0:128 offset1:192\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=&v"(lower), "=v"(upper) : "v"(address) : "memory");
                store(group + slot, Store{lower[0], lower[1], upper[0], upper[1]});
            }
        }
        return;
    }
#    endif
#    pragma unroll
    for (int j = 0; j < 16; j++) {
        unsigned v[4], x[4], y[4];
#    pragma unroll
        for (int z = 0; z < 4; z++)
            v[z] = hip_dsa_numeric::bf16_pair(acc[j * 2].x[z] * factor, acc[j * 2 + 1].x[z] * factor);
#    pragma unroll
        for (int z = 0; z < 4; z++) {
            const unsigned peer = swap16(v[z ^ 1]);
            x[z]                = ((g ^ z) & 1) ? peer : v[z];
        }
#    pragma unroll
        for (int z = 0; z < 4; z++) {
            const unsigned peer = __shfl_xor(x[z ^ 2], 32);
            y[z]                = ((g ^ z) & 2) ? peer : x[z];
        }
        store(j, Store{y[0], y[1], y[2], y[3]});
    }
}

#    if defined(__gfx938__)
template<typename C, typename A, typename B>
__device__ __forceinline__ void pv_mmac_lit(C& d, const A& a, const B& b, const C& c) {
    using S4                      = short __attribute__((ext_vector_type(4)));
    using F4                      = float __attribute__((ext_vector_type(4)));
    const S4 ax                   = *reinterpret_cast<const S4*>(a.x);
    const S4 bx                   = *reinterpret_cast<const S4*>(b.x);
    const F4 cx                   = *reinterpret_cast<const F4*>(c.x);
    __DU_MMA_VOLATILE__ auto temp = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(ax, bx, cx, true, false);
    d.x[0]                        = temp[0];
    d.x[1]                        = temp[1];
    d.x[2]                        = temp[2];
    d.x[3]                        = temp[3];
}
#    endif

#    if FTRAIN_DSA_SUPPORTED_DEVICE
template<bool Enable, bool PackedNegation = false>
__device__ __forceinline__ static mla_f2 mla_bounded_exp_pair(mla_f2 x) {
    if constexpr (Enable) {
        const unsigned abs_x0 = __float_as_uint(x[0]) & 0x7fffffffu;
        const unsigned abs_x1 = __float_as_uint(x[1]) & 0x7fffffffu;
        if (__all(abs_x0 <= 0x42a00000u && abs_x1 <= 0x42a00000u)) {
            const float log2_e = __uint_as_float(0x3fb8aa3bu);
            return {__builtin_amdgcn_exp2f(x[0] * log2_e), __builtin_amdgcn_exp2f(x[1] * log2_e)};
        }
    }
    return mla_exp_pair<PackedNegation>(x);
}
#    endif

#    if defined(__gfx938__)
#        define DSA_BOUNDED_EXP_PAIR                                                   \
            mla_bounded_exp_pair<(D == 512 && MASK16 && !PARTIAL_HEADS && NT == 256 && \
                                  (!FLASH_FAST || KEEP_BOUNDED_EXP))>
#    else
#        define DSA_BOUNDED_EXP_PAIR mla_exp_pair
#    endif
__device__ __forceinline__ auto read_pv_offset(__attribute__((address_space(3))) __fp16* base, int offset) {
    // Offsets are uniform constants after unrolling the four PV planes.
    switch (offset) {
        case 0: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 0);
        case 512: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 1024);
        case 1024: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 2048);
        case 1536: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 3072);
        case 2048: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 4096);
        case 2560: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 5120);
        case 3072: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 6144);
        case 3584: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 7168);
        case 4096: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 8192);
        case 4608: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 9216);
        case 5120: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 10240);
        case 5632: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 11264);
        case 6144: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 12288);
        case 6656: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 13312);
        case 7168: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 14336);
        case 7680: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 15360);
        case 8192: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 16384);
        case 8704: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 17408);
        case 9216: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 18432);
        case 9728: return __builtin_amdgcn_ds_read_m32x16f16_alt(base, 19456);
    }
    return __builtin_amdgcn_ds_read_m32x16f16_alt(base + offset, 0);
}

template<int D, bool MASK16 = false, bool PARTIAL_HEADS = false, int NT = 256, bool FLASH_FAST = false,
         bool KEEP_BOUNDED_EXP = false, bool FULL_TILE_SCORES = false, bool REUSE_TAIL = false, bool CoherentK = false,
         bool PairedV = false, int FwdScheduleId = 0, bool SmallHeadTail = false, bool KCacheSwizzle = true,
         bool LegacyPartial = false>
__global__ __launch_bounds__(NT, 1) void h64(const bf* q, const bf* kv, const float* sink, const int* idx,
                                             const int* lens, bf* out, float* mx, float* lse, float* li, int T, int H,
                                             int S, int K, int IK, float scale) {
#    if defined(__gfx938__)
    // Schedule long causal rows first. Row ownership and all arithmetic stay local.
    const int t =
        D == 512 && MASK16 && !PARTIAL_HEADS && NT == 256 && FLASH_FAST ? T - 1 - (int)blockIdx.x : (int)blockIdx.x;
#    else
    const int t = blockIdx.x;
#    endif
    const int hb = blockIdx.y * 64, lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6),
              r = lane & 15, g = lane >> 4, h = hb + w * 16 + r;
    // Wave one still stages its half of K and V and joins every barrier.
    // Only wave zero has output heads on the small-head tail schedule.
    const bool execute_head_wave = !SmallHeadTail || w == 0;
    // Schedules 14 and 15 keep schedule 9's K/V pipeline and use byte selection.
    // Schedule 15 also uses exp2 on bounded score differences.
    // Schedule 16 keeps the narrow PV batches and uses bounded exp2.
    // Schedule 17 retains schedule 12 and specializes the probability exchange.
    // Schedule 18 applies the physical cross-half exchange to schedule 15.
    // Schedules 19 and 20 lay out QK scores in PV A operand order.
    constexpr bool TransposedKeyRows = FwdScheduleId == 19 || FwdScheduleId == 20;
    constexpr bool ShortPool4        = FwdScheduleId == 16 || FwdScheduleId == 20;
    constexpr bool PackedBoundedExp =
        FwdScheduleId == 15 || FwdScheduleId == 16 || FwdScheduleId == 18 || TransposedKeyRows;
    // The 4K Pool4 instance also uses physical lane exchange and BF16 byte selection.
    constexpr bool PhysicalProbabilityExchange =
        FwdScheduleId == 16 || FwdScheduleId == 17 || FwdScheduleId == 18 || TransposedKeyRows;
    // The short Pool4 schedules require a null indexer LSE output.
#    if defined(__gfx938__) && __clang_major__ >= 22
    // Swizzled schedule 19 also requires a null indexer LSE output.
    constexpr bool TrackIndexerLse = !ShortPool4 && !(D == 512 && KCacheSwizzle && FwdScheduleId == 19);
#    else
    constexpr bool TrackIndexerLse = !ShortPool4;
#    endif
    constexpr int FwdSchedule =
        FwdScheduleId == 17                                                                        ? 12
        : ShortPool4                                                                               ? 13
        : (FwdScheduleId == 14 || FwdScheduleId == 15 || FwdScheduleId == 18 || TransposedKeyRows) ? 9
                                                                                                   : FwdScheduleId;
#    if defined(__gfx938__) && __clang_major__ >= 22
    constexpr bool SkipUnusedSelector = KCacheSwizzle && FwdScheduleId == 19;
    constexpr bool PermuteProbabilities =
        !SkipUnusedSelector && (FwdScheduleId == 14 || FwdScheduleId == 15 || PhysicalProbabilityExchange);
#    endif
    constexpr bool reuse_key_strips = REUSE_TAIL || SmallHeadTail;
    constexpr bool batch_flash_lds  = SmallHeadTail || (D == 512 && FLASH_FAST && !PARTIAL_HEADS && MASK16 &&
                                                       NT == 256 && !REUSE_TAIL && !KEEP_BOUNDED_EXP && KCacheSwizzle);
#    if defined(__gfx936__) && __clang_major__ >= 22
    constexpr bool ShortGatherOffsets =
        D == 576 && NT == 256 && !MASK16 && !PARTIAL_HEADS && !FLASH_FAST && !KEEP_BOUNDED_EXP && !FULL_TILE_SCORES &&
        !REUSE_TAIL && !CoherentK && !PairedV && FwdSchedule == 0 && !SmallHeadTail && KCacheSwizzle && !LegacyPartial;
#    else
    constexpr bool ShortGatherOffsets = false;
#    endif
#    if defined(__gfx938__) && __clang_major__ >= 22
    constexpr bool ShuffleKeyRowOffset = D == 512 && KCacheSwizzle && FwdScheduleId == 19;
#    endif
    const int valid = lens ? max(0, min(K, lens[t])) : K;
#    if defined(__gfx938__)
    constexpr bool TP_ADDR = PARTIAL_HEADS && NT == 128;
#    elif defined(__gfx936__)
    // The short partial schedule can share the checked offsets across stripes.
    constexpr bool TP_ADDR = SmallHeadTail || LegacyPartial;
#    else
    constexpr bool TP_ADDR = SmallHeadTail;
#    endif
    constexpr bool USE_MASK = MASK16 || TP_ADDR || LegacyPartial;
#    if defined(__gfx938__)
    constexpr int RING_SLOTS = PARTIAL_HEADS && NT == 128 && !FLASH_FAST && !SmallHeadTail ? 3 : 4;
#    elif FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int RING_SLOTS = D == 576 && PARTIAL_HEADS && NT == 128 && !FLASH_FAST ? 3 : 4;
#    else
    constexpr int RING_SLOTS = 4;
#    endif
    static_assert(!REUSE_TAIL || (D == 512 && MASK16 && !PARTIAL_HEADS && NT == 256 && RING_SLOTS == 4 && FLASH_FAST));
    static_assert(!SmallHeadTail || (D == 512 && PARTIAL_HEADS && NT == 128 && RING_SLOTS == 4 && !FLASH_FAST));
    static_assert(!PairedV || REUSE_TAIL);
    static_assert(FwdSchedule == 0 || PairedV);
    constexpr int GATHER_AHEAD = RING_SLOTS - 1;
    // The two-fragment PV schedule retains the long-row K stripe reuse.
    constexpr bool NarrowPvBatch = FwdSchedule == 13;
    constexpr bool FifthStripe   = FwdSchedule == 9 || NarrowPvBatch;
    // C4 keeps each caller's exponent and BF16 probability conversion.
    constexpr bool TailExp    = REUSE_TAIL && FwdSchedule != 12;
    constexpr int ExtraSlot   = 4;
    constexpr int ExtraStripe = 11;
    __shared__ bf sm[(RING_SLOTS + FifthStripe) * 2048];
    const auto key_slot = [](int stripe) {
        return FifthStripe && stripe == ExtraStripe ? ExtraSlot : stripe % RING_SLOTS;
    };
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd = {(int)ka, (int)((ka >> 32) | (KCacheSwizzle ? 0x40000000u : 0u)), (int)0x80000000u, 0x00020000};
    auto swap16   = [&](auto value) {
        if constexpr (D == 576 || FLASH_FAST) {
            int bits = __builtin_bit_cast(int, value);
            bits     = __builtin_amdgcn_ds_swizzle(bits, 0x401F);
            return __builtin_bit_cast(decltype(value), bits);
        } else
            return __shfl_xor(value, 16);
    };
    AF qf[D / 16];
    // Adjacent NN32 Q fragments occupy one aligned 16-byte vector.
    // Load the pair together; preserve every BF16 bit and the MMAC order.
    using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
    for (int j = 0; j < D / 32; j++) {
        QVec v;
#    if defined(__gfx936__)
        // Load contiguous partial head rows through the bounded Q descriptor.
        constexpr bool BOUNDED_Q = LegacyPartial;
#    else
        constexpr bool BOUNDED_Q = false;
#    endif
#    if FTRAIN_DSA_SUPPORTED_DEVICE
        if constexpr (!FLASH_FAST && !PARTIAL_HEADS && NT == 256 && D == 512 && MASK16) {
            // Original Q BF16 payload and fragment order. Structured address uses
            // head stride D*2 and a complete 64-head tile, without per-load fences.
            const unsigned long long qa = (unsigned long long)(q + ((size_t)t * H + hb) * D);
            const QVec qdesc = {(unsigned)qa, (unsigned)(qa >> 32) | ((D * 2) << 16) | 0x40000000u, 64u, 0x00020000u};
            using B8         = __bf16 __attribute__((ext_vector_type(8)));
            union {
                B8 b;
                QVec u;
            } loaded;
            loaded.b = __builtin_amdgcn_buffer_load_dwordx4(qdesc, w * 16 + r, (j * 32 + g * 8) * 2, CoherentK, false);
            v        = loaded.u;
        } else
#    endif
            if constexpr (D == 576 || FLASH_FAST || BOUNDED_Q) {
            const unsigned long long qa = (unsigned long long)(q + ((size_t)t * H + hb) * D);
            const QVec qdesc            = {(unsigned)qa,
                                           (unsigned)(qa >> 32) | ((D * 2) << 16) | 0x40000000u,
                                           (unsigned)(PARTIAL_HEADS ? H - hb : 64),
                                           0x00020000u};
            using B8                    = __bf16 __attribute__((ext_vector_type(8)));
            union {
                B8 b;
                QVec u;
            } loaded;
            loaded.b = __builtin_amdgcn_buffer_load_dwordx4(qdesc, w * 16 + r, (j * 32 + g * 8) * 2, CoherentK, false);
            v        = loaded.u;
        } else {
            v = (!PARTIAL_HEADS || h < H) ? *(const QVec*)(q + ((size_t)t * H + h) * D + j * 32 + g * 8)
                                          : QVec{0, 0, 0, 0};
            asm volatile("" : "+v"(v)::"memory");
        }
        *(unsigned long long*)&qf[j * 2].x[0]     = ((unsigned long long*)&v)[0];
        *(unsigned long long*)&qf[j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
    }
    CF acc[32];
#    pragma unroll
    for (int j = 0; j < 32; j++) du_fill_fragment(acc[j], 0.f);
    float m = -INFINITY, l = 0, mi = -INFINITY, il = 0;
#    if defined(__gfx936__)
    constexpr bool track_special_scores = true;
#    elif defined(__gfx938__)
    constexpr bool track_special_scores = LegacyPartial || (D == 576 && PARTIAL_HEADS && NT == 128);
#    else
    constexpr bool track_special_scores = false;
#    endif
    // One bit per head. The low 16 bits cover all scores, the high 16 the indexer prefix.
    unsigned selected_nan_heads = 0;
    bool legacy_nan             = false;
#    if defined(__gfx938__)
    constexpr bool index_ahead = D == 512 && MASK16 && !PARTIAL_HEADS && NT == 256 && FLASH_FAST;
#    else
    constexpr bool index_ahead = false;
#    endif
    int next_key = -1;
    if constexpr (index_ahead) { next_key = lane < valid ? idx[(size_t)t * K + lane] : -1; }
    for (int base = 0; base < valid; base += 64) {
        // Every wave examines the same 64 keys, so skipping an empty tile is
        // CTA-uniform.
        const int tile_pos = base + lane;
        const int tile_key = index_ahead ? next_key : (tile_pos < valid ? idx[(size_t)t * K + tile_pos] : -1);
        if constexpr (index_ahead) {
            // Load the following tile while retaining the final partial tile bounds.
            const int following = tile_pos + 64;
            next_key            = following < valid ? idx[(size_t)t * K + following] : -1;
        }
        const bool tile_key_valid           = tile_key >= 0 && tile_key < S;
        const unsigned long long valid_mask = USE_MASK ? __ballot(tile_key_valid) : 0;
#    if defined(__gfx938__) && __clang_major__ >= 22
        // Normalize the row offset once in its owning lane for the QK and PV gathers.
        const unsigned tile_key_row_offset =
            ShuffleKeyRowOffset && tile_key_valid ? (unsigned)tile_key * (D * 2u) : 0x80000000u;
#    endif
        if constexpr (USE_MASK) {
            if (!valid_mask) continue;
        } else if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S)))
            continue;
        int gather_lane = lane;
        if constexpr (ShortGatherOffsets) {
            // Keep the lane-derived gather row in this tile on AICC.
            asm volatile("" : "+v"(gather_lane));
        }
        const int flat = gather_lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32,
                  col = unsw % 32;
        // Every lane already holds one of this query's 64 tile indices.
        // Reuse it for K, score masking and V; invalid and tail slots remain -1.
        int key  = __shfl(tile_key, row);
        int key2 = __shfl(tile_key, row + 32);
        // Precompute the row offsets for both the buffered-Q and regular schedules.
        constexpr bool HOIST_ADDR = D == 512 && MASK16 && !PARTIAL_HEADS && NT == 256;
        // Use an OOB offset that stays outside the native 2 GiB descriptor
        // after adding any of the 16 column displacements.
        unsigned k_base = 0;
        if constexpr (HOIST_ADDR || ShortGatherOffsets) {
#    if defined(__gfx938__) && __clang_major__ >= 22
            if constexpr (ShuffleKeyRowOffset) {
                k_base = __shfl(tile_key_row_offset, row) + (unsigned)col * 2u;
            } else
#    endif
            {
                k_base = (unsigned)key < (unsigned)S ? (unsigned)key * (D * 2u) + (unsigned)col * 2u : 0x80000000u;
            }
            asm volatile("" : "+v"(k_base));
        }
        auto ld_immediate = [&](unsigned base, int imm, bf* dst) {
            if constexpr (CoherentK) {
                asm volatile(
                    "s_mov_b32 m0, %1\n\ts_nop 0\n\t" "buffer_load_dwordx4 %0, %2, 0 offen offset:%3 glc lds" ::"v"(
                        base),
                    "s"((unsigned)(size_t)dst - (unsigned)imm),
                    "s"(kd),
                    "n"(imm)
                    : "m0", "memory");
            } else {
                asm volatile(
                    "s_mov_b32 m0, %1\n\ts_nop 0\n\t" "buffer_load_dwordx4 %0, %2, 0 offen offset:%3 lds" ::"v"(base),
                    "s"((unsigned)(size_t)dst - (unsigned)imm),
                    "s"(kd),
                    "n"(imm)
                    : "m0", "memory");
            }
        };
        const auto key_offset = [=](int index, unsigned bytes) {
            return static_cast<unsigned>(index) < static_cast<unsigned>(S)
                       ? static_cast<unsigned>(index) * (D * 2) + bytes
                       : 0x80000000u;
        };
        const auto stage_tp = [&](unsigned base, int offset, int j, int part, bool value_plane = false) {
            auto* dest = sm + (j % RING_SLOTS) * 2048 + part * 512;
            if constexpr (SmallHeadTail) {
                if (value_plane) dest = sm + part * 2048 + (j % 4) * 512;
            }
            if (j % RING_SLOTS) {
                asm volatile(
                    "s_mov_b32 m0, %1\n\ts_nop 0\n\t" "buffer_load_dwordx4 %0, %2, 0 offen offset:%3 lds" ::"v"(base),
                    "s"((unsigned)(size_t)dest - (unsigned)offset),
                    "s"(kd),
                    "n"(offset)
                    : "m0", "memory");
            } else {
                ld(kd, (int)(base + (unsigned)offset), dest);
            }
        };
        const unsigned key_lo = TP_ADDR ? key_offset(key, unsigned(col) * 2u) : 0u;
        const unsigned key_hi = TP_ADDR ? key_offset(key2, unsigned(col) * 2u) : 0u;
        auto fetchk           = [&](int j) {
            if constexpr (TP_ADDR) {
                stage_tp(key_lo, j * 64, j, w);
                stage_tp(key_hi, j * 64, j, w + 2);
            } else {
                auto* dst = sm + key_slot(j) * 2048 + w * 512;
                if constexpr (HOIST_ADDR || ShortGatherOffsets) {
                    // The 12-bit immediate is added to both global and LDS addresses.
                    // Keep the front slot on vector offsets to avoid underflow in m0.
                    if (j % RING_SLOTS)
                        ld_immediate(k_base, j * 64, dst);
                    else if constexpr (CoherentK)
                        ld_immediate(k_base + (unsigned)j * 64u, 0, dst);
                    else
                        ld(kd, (int)(k_base + (unsigned)j * 64u), dst);
                } else {
                    const int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
                    ld(kd, off, dst);
                }
                if constexpr (NT == 128) {
                    const int off2 = (key2 >= 0 && key2 < S) ? key2 * (D * 2) + (j * 32 + col) * 2 : -1;
                    ld(kd, off2, sm + (j % RING_SLOTS) * 2048 + (w + 2) * 512);
                }
            }
        };
        CF sc[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) du_fill_fragment(sc[k], 0.f);
        auto qk = [&](auto count) {
            constexpr int groups = decltype(count)::value;
#    pragma unroll
            for (int j = 0; j < GATHER_AHEAD; j++) fetchk(j);
#    pragma unroll
            for (int j = 0; j < D / 32; j++) {
                // Three gathers are initially in flight. Complete the oldest before
                // each consume; the CTA barrier also releases the previous ring slot.
                // The fourth slot accepts the next gather without overwriting a slot
                // another wave can still be reading. Drain the remaining transfers
                // at the end of the tile.
                const int rem = D / 32 - 1 - j;
                if constexpr (RING_SLOTS == 3 && NT == 128) {
                    waitn(2 * min(1, rem));
                } else if constexpr (NT == 128) {
                    if (rem >= 2) {
                        asm volatile("s_waitcnt vmcnt(4)" ::: "memory");
                        bar();
                    } else
                        waitn(2 * rem);
                } else
                    waitn(min(2, rem));
                if (j + GATHER_AHEAD < D / 32)
                    fetchk(j + GATHER_AHEAD);  // Slot j+3 is free after the preceding barrier.
                // The LDS swizzle only uses bits 6..8 of the element index, and every
                // k step adds 512 elements (a multiple of 64), so the swizzle result is
                // identical for all k. Hoist one per-lane base address and let the k
                // loop use immediate offsets instead of recomputing the whole address
                // for every read (VALU was this kernel's top pipe).
                const int kb_raw =
#    if defined(__gfx938__) && __clang_major__ >= 22
                    TransposedKeyRows ? ((lane & 3) * 4 + ((lane >> 2) & 3)) * 32 + (lane >> 4) * 8 :
#    endif
                                      (lane & 15) * 32 + (lane >> 4) * 8;
                const int kbase = kb_raw ^ ((kb_raw >> 6) << 3);
                if (execute_head_wave) {
                    using U4 = unsigned int __attribute__((ext_vector_type(4)));
#    if defined(__gfx938__) && __clang_major__ >= 22
                    constexpr bool batch_lds =
                        groups == 4 && (FwdSchedule == 9 || NarrowPvBatch || FwdSchedule == 12 || batch_flash_lds);
#    else
                    constexpr bool batch_lds = false;
#    endif
                    U4 staged_keys[groups];
                    if constexpr (batch_lds) {
                        // waitn() has drained older LDS requests. Issue all four independent
                        // fragment reads before waiting so each can overlap earlier MMACs.
                        const auto address = (unsigned)(size_t)(sm + kbase);
#    pragma unroll
                        for (int k = 0; k < groups; ++k) {
                            asm volatile("ds_read_b128 %0, %1 offset:%2"
                                         : "=v"(staged_keys[k])
                                         : "v"(address), "n"((key_slot(j) * 2048 + 512 * k) * 2)
                                         : "memory");
                        }
                    }
#    pragma unroll
                    for (int k = 0; k < groups; ++k) {
                        U4 v;
                        if constexpr (batch_lds) {
                            v = staged_keys[k];
                            // Mark the loaded VGPR tuple as read/write so the compiler
                            // keeps both consumers after the wait that makes it ready.
                            asm volatile("s_waitcnt lgkmcnt(%1)" : "+v"(v) : "n"(groups - 1 - k) : "memory");
                        } else {
                            v = *(const U4*)(sm + key_slot(j) * 2048 + kbase + 512 * k);
                        }
                        BC b0, b1;
                        *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                        *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                        du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                        du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
                    }
                }
            }
        };
#    if defined(__gfx938__) && __clang_major__ >= 22
        // Keep a single QK body for these schedules. Duplicating the gather
        // and MMAC loop for a short tail increases AICC register pressure.
        constexpr bool separate_tail_qk = FwdSchedule >= 3 && FwdSchedule != 9 && FwdSchedule != 12 && !NarrowPvBatch;
#    else
        constexpr bool separate_tail_qk = FwdSchedule >= 3;
#    endif
        if constexpr (separate_tail_qk) {
            // Masked slots cannot affect the score reduction. Retain their LDS
            // writes and PV arithmetic so the tail preserves the original values.
            if (valid_mask >> 16 == 0)
                qk(std::integral_constant<int, 1>{});
            else
                qk(std::integral_constant<int, 4>{});
        } else {
            qk(std::integral_constant<int, 4>{});
        }

        bar();
        AF pa[4];
        float corr = 1.f;
#    if FTRAIN_DSA_SUPPORTED_DEVICE
#        if defined(__gfx938__)
        constexpr bool EARLY_V_RESCALE = !PARTIAL_HEADS && NT == 256 && D == 512 && MASK16;
#        else
        constexpr bool EARLY_V_RESCALE = !FLASH_FAST && !PARTIAL_HEADS && NT == 256 && D == 512 && MASK16;
#        endif
#    endif
        if (execute_head_wave) {
            float nm            = m;
            bool tile_score_nan = false;
#    if defined(__gfx938__) && __clang_major__ >= 22
            constexpr bool PackScoreScale = FwdScheduleId == 20;
            if constexpr (PackScoreScale) {
                const mla_f2 scales = {scale, scale};
#        pragma unroll
                for (int k = 0; k < 4; ++k) {
#        pragma unroll
                    for (int z = 0; z < 4; z += 2) {
                        const auto scaled = mla_pk_mul((mla_f2){sc[k].x[z], sc[k].x[z + 1]}, scales);
                        sc[k].x[z]        = scaled[0];
                        sc[k].x[z + 1]    = scaled[1];
                    }
                }
            }
#    else
            constexpr bool PackScoreScale = false;
#    endif
            // All waves see the same validity ballot. Full tiles retain the masked
            // path's multiply/max order while omitting each slot's mask extraction.
            if (FULL_TILE_SCORES && valid_mask == ~0ull) {
#    pragma unroll
                for (int k = 0; k < 4; k++) {
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        if constexpr (!PackScoreScale) sc[k].x[z] *= scale;
                        if constexpr (track_special_scores) tile_score_nan |= isnan(sc[k].x[z]);
                        nm = fmaxf(nm, sc[k].x[z]);
                    }
                }
            } else {
#    pragma unroll
                for (int k = 0; k < 4; k++) {
                    const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        bool slot_valid;
#    if defined(__gfx938__) && __clang_major__ >= 22
                        if constexpr (TransposedKeyRows)
                            slot_valid = (valid16 >> (4 * g + z)) & 1u;
                        else
#    endif
                            if constexpr (USE_MASK)
                            slot_valid = (valid16 >> (g + 4 * z)) & 1u;
                        else {
                            const int ix = __shfl(tile_key, k * 16 + g + 4 * z);
                            slot_valid   = ix >= 0 && ix < S;
                        }
                        if constexpr (PackScoreScale) {
                            if (!slot_valid) sc[k].x[z] = -INFINITY;
                        } else {
                            sc[k].x[z] = slot_valid ? sc[k].x[z] * scale : -INFINITY;
                        }
                        if constexpr (track_special_scores) tile_score_nan |= isnan(sc[k].x[z]);
                        nm = fmaxf(nm, sc[k].x[z]);
                    }
                }
            }
            if constexpr (track_special_scores) {
                // lane=r+16*g: folding all four g votes never mixes heads.
                // Keep every matrix/key lane active, including phantom heads.
                const unsigned long long nan_votes  = __ballot(tile_score_nan);
                unsigned nan_heads                  = (unsigned)nan_votes | (unsigned)(nan_votes >> 32);
                nan_heads                           = (nan_heads | (nan_heads >> 16)) & 0xffffu;
                selected_nan_heads                 |= nan_heads;
                // The native indexer prefix is aligned to this64-key tile.
                if (TrackIndexerLse && base < IK) selected_nan_heads |= nan_heads << 16;
            }
            if constexpr (LegacyPartial) {
                // The original path starts its online reduction with the first
                // nonempty 16-key tile. A tile with only -Inf logits produces NaN
                // before a later tile can contribute a finite maximum.
                if (__any(m == -INFINITY)) {
                    const int first_group = (__ffsll(valid_mask) - 1) / 16;
                    float first_max       = -INFINITY;
#    pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k == first_group) {
#    pragma unroll
                            for (int z = 0; z < 4; ++z) first_max = fmaxf(first_max, sc[k].x[z]);
                        }
                    }
                    first_max   = fmaxf(first_max, swap16(first_max));
                    first_max   = fmaxf(first_max, __shfl_xor(first_max, 32));
                    legacy_nan |= m == -INFINITY && first_max == -INFINITY;
                }
            }
            // The masked tile test and head-wave selection are wave-uniform here.
#    if defined(__gfx938__) && __clang_major__ >= 22
            int cross_half_address = 0;
            if constexpr (PhysicalProbabilityExchange) {
                unsigned physical_lane;
                asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\t" "v_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(physical_lane));
                cross_half_address = (physical_lane ^ 32) * sizeof(int);
            }
#    endif
            auto swap32 = [&](auto value) {
#    if defined(__gfx938__) && __clang_major__ >= 22
                if constexpr (PhysicalProbabilityExchange) {
                    const int bits = __builtin_bit_cast(int, value);
                    return __builtin_bit_cast(decltype(value), __builtin_amdgcn_ds_bpermute(cross_half_address, bits));
                }
#    endif
                return __shfl_xor(value, 32);
            };
            nm        = fmaxf(nm, swap16(nm));
            nm        = fmaxf(nm, swap32(nm));
            corr      = l > 0 ? hip_dsa_numeric::softmax_exp(m - nm) : 0;
            float sum = 0;
            // Transpose the 4x4 probability fragment within each head's four lanes.
            // This removes the shared-memory round trip and its two CTA barriers.
            // If the maximum is -Inf, all scores are -Inf or NaN.
            // Subtract zero there: the exponential's -Inf clamp returns zero,
            // and a NaN still flows to the original floating-point path.
            const float exp_shift       = TailExp && nm == -INFINITY ? 0.f : nm;
            const mla_f2 negative_shift = {-exp_shift, -exp_shift};
#    if defined(__gfx938__) && __clang_major__ >= 22
            unsigned probability_selector;
            if constexpr (PermuteProbabilities) {
                // XOR16 peers own adjacent keys. Select the low BF16 halves for an
                // even group and the high halves for an odd group, in key order.
                // Build the selector in the softmax body so it does not need a
                // register or scratch slot across the QK pipeline.
                asm volatile("v_bfe_i32 %0, %1, 4, 1\n\t"
                     "v_and_b32_e32 %0, 0x06060606, %0\n\t"
                     "v_xor_b32_e32 %0, 0x05040100, %0"
                     : "=v"(probability_selector) : "v"(lane));
            }
#    endif
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned packed_prob[2];
                if constexpr (D == 512 || (D == 576)) {
                    // nm includes every score and the prior running maximum. Thus each
                    // difference is nonpositive or NaN, including infinite-score inputs.
                    // Pair independent FP32 exp arithmetic; keep the original sum order.
#    pragma unroll
                    for (int z = 0; z < 4; z += 2) {
                        mla_f2 ex;
#    if defined(__gfx938__) && __clang_major__ >= 22
                        if constexpr (PackedBoundedExp) {
                            const mla_f2 delta = mla_pk_add((mla_f2){sc[k].x[z], sc[k].x[z + 1]}, negative_shift);
                            if constexpr (D == 512 && ((KCacheSwizzle && FwdScheduleId == 18) || FwdScheduleId == 19 ||
                                                       FwdScheduleId == 20)) {
                                // The online maximum bounds delta to nonpositive values or NaN.
                                const float log2_e  = __uint_as_float(0x3fb8aa3bu);
                                const mla_f2 scaled = mla_pk_fma(delta, (mla_f2){log2_e, log2_e}, (mla_f2){32.f, 32.f});
                                if constexpr (KCacheSwizzle && FwdScheduleId == 19) {
                                    const mla_f2 native_exp = {__builtin_amdgcn_exp2f(scaled[0]),
                                                               __builtin_amdgcn_exp2f(scaled[1])};
                                    ex                      = mla_pk_mul(native_exp, (mla_f2){0x1p-32f, 0x1p-32f});
                                } else {
                                    ex = {
                                        __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(scaled[0]), -32),
                                        __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(scaled[1]), -32),
                                    };
                                }
                            } else {
                                ex = mla_bounded_exp_pair<true, true>(delta);
                            }
                        } else
#    endif
                        {
                            ex = TailExp ? mla_exp_pair<true>(
                                               mla_pk_add((mla_f2){sc[k].x[z], sc[k].x[z + 1]}, negative_shift))
                                         : DSA_BOUNDED_EXP_PAIR(
                                               (mla_f2){sc[k].x[z] - exp_shift, sc[k].x[z + 1] - exp_shift});
                        }
                        const float e0  = !TailExp && sc[k].x[z] == -INFINITY ? 0.f : ex[0];
                        const float e1  = !TailExp && sc[k].x[z + 1] == -INFINITY ? 0.f : ex[1];
                        sum            += e0;
                        sum            += e1;
#    if defined(__gfx938__)
                        if constexpr (D == 512 && MASK16 && !PARTIAL_HEADS && NT == 256 && FLASH_FAST) {
                            // On the selected gfx938 pipeline the packed conversion
                            // rounds each operand and quiets its NaN payload independently.
                            if constexpr (TailExp) {
                                packed_prob[z / 2] = hip_dsa_numeric::bf16_pair(e0, e1);
                            } else {
                                packed_prob[z / 2] = (isnan(e0) || isnan(e1)) ? unsigned(bf16_rne_bits(e0)) |
                                                                                    (unsigned(bf16_rne_bits(e1)) << 16)
                                                                              : hip_dsa_numeric::bf16_pair(e0, e1);
                            }
                        } else
#    endif
                            packed_prob[z / 2] = unsigned(bf16_rne_bits(e0)) | (unsigned(bf16_rne_bits(e1)) << 16);
                    }
                } else {
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        const float e  = sc[k].x[z] == -INFINITY ? 0 : hip_dsa_numeric::softmax_exp(sc[k].x[z] - nm);
                        sum           += e;
                        if ((z & 1) == 0)
                            packed_prob[z / 2] = bf16_rne_bits(e);
                        else
                            packed_prob[z / 2] |= unsigned(bf16_rne_bits(e)) << 16;
                    }
                }
#    if defined(__gfx938__) && __clang_major__ >= 22
                if constexpr (TransposedKeyRows) {
                    ((unsigned*)&pa[k].x[0])[0] = packed_prob[0];
                    ((unsigned*)&pa[k].x[0])[1] = packed_prob[1];
                    continue;
                }
#    endif
                unsigned a  = packed_prob[0];
                unsigned b  = packed_prob[1];
                unsigned ap = swap16(a), bp = swap16(b);
                unsigned lo, hi;
#    if defined(__gfx938__) && __clang_major__ >= 22
                if constexpr (PermuteProbabilities) {
                    lo = __builtin_amdgcn_perm(ap, a, probability_selector);
                    hi = __builtin_amdgcn_perm(bp, b, probability_selector);
                } else
#    endif
                {
                    lo = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                    hi = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                }
                unsigned other = swap32((g & 2) ? lo : hi);
                if (g & 2)
                    lo = other;
                else
                    hi = other;
                ((unsigned*)&pa[k].x[0])[0] = lo;
                ((unsigned*)&pa[k].x[0])[1] = hi;
            }
            sum += swap16(sum);
            sum += swap32(sum);
            l    = l * corr + sum;
            m    = nm;
            // The host dispatch requires an indexer prefix aligned to 64 keys.
            if (TrackIndexerLse && base < IK) {
                mi = m;
                il = l;
            }
#    if FTRAIN_DSA_SUPPORTED_DEVICE
            if constexpr (!(D == 576 && PARTIAL_HEADS && NT == 128) && !EARLY_V_RESCALE) {
#        pragma unroll
                // Packed FP32 multiplies preserve independent per-element rounding.
                // Pair adjacent elements within each accumulator fragment; no reduction
                // order changes, extra BF16 conversion, or cross-head/query operations.
                for (int j = 0; j < 32; j++) {
#        pragma unroll
                    for (int z = 0; z < 4; z += 2) {
                        float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                        float2 c = {corr, corr}, result;
                        asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                        acc[j].x[z]     = result.x;
                        acc[j].x[z + 1] = result.y;
                    }
                }
            }
#    else
#        pragma unroll
            // Packed FP32 multiplies preserve independent per-element rounding.
            // Pair adjacent elements within each accumulator fragment; no reduction
            // order changes, extra BF16 conversion, or cross-head/query operations.
            for (int j = 0; j < 32; j++) {
#        pragma unroll
                for (int z = 0; z < 4; z += 2) {
                    float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                    float2 c = {corr, corr}, result;
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                    acc[j].x[z]     = result.x;
                    acc[j].x[z + 1] = result.y;
                }
            }
#    endif
        }
        int vk[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    if defined(__gfx938__) && __clang_major__ >= 22
            if constexpr (ShuffleKeyRowOffset) {
                const unsigned row_offset = __shfl(tile_key_row_offset, k * 16 + lane / 4);
                vk[k]                     = (int)(row_offset + (w * 32u + lane % 4 * 8u) * 2u);
            } else
#    endif
            {
                vk[k] = __shfl(tile_key, k * 16 + lane / 4);
                if constexpr (HOIST_ADDR) {
                    const unsigned ix = (unsigned)vk[k];
                    vk[k] = (int)(ix < (unsigned)S ? ix * 1024u + (w * 32u + lane % 4 * 8u) * 2u : 0x80000000u);
                }
            }
        }
#    pragma unroll
        for (int k = 0; k < 4; k++) asm volatile("" : "+v"(vk[k])::"memory");
        unsigned v_base[4];
        if constexpr (TP_ADDR) {
#    pragma unroll
            for (int j = 0; j < 4; ++j) v_base[j] = key_offset(vk[j], (w * 32u + lane % 4u * 8u) * 2u);
        }
        auto fetchv = [&](int j) {
            if constexpr (TP_ADDR) {
                const int c        = j / 4;
                const unsigned off = v_base[j % 4];
                stage_tp(off, c * 256, j, w, true);
                stage_tp(off + 128u, c * 256, j, w + 2, true);
            } else {
                int k = j % 4, c = j / 4, ix = vk[k];
                // The final 32 columns of group two still reside in the extra K slot.
                if constexpr (FifthStripe) {
                    if (c == ExtraStripe / 4 && w == ExtraStripe % 4) return;
                }
                auto* dst = reuse_key_strips ? sm + w * 2048 + (j % 4) * 512 : sm + (j % RING_SLOTS) * 2048 + w * 512;
                if constexpr (HOIST_ADDR) {
                    if (j % RING_SLOTS)
                        ld_immediate((unsigned)ix, c * 256, dst);
                    else if constexpr (CoherentK)
                        ld_immediate((unsigned)ix + (unsigned)c * 256u, 0, dst);
                    else
                        ld(kd, (int)((unsigned)ix + (unsigned)c * 256u), dst);
                } else {
                    const int off = (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
                    ld(kd, off, dst);
                }
                if constexpr (NT == 128) {
                    const int off2 =
                        (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + (w + 2) * 32 + lane % 4 * 8) * 2 : -1;
                    ld(kd, off2, sm + (j % RING_SLOTS) * 2048 + (w + 2) * 512);
                }
            }
        };
        const bool rescale_values = FwdSchedule != 0 && !__all(corr == 1.f);
#    if FTRAIN_DSA_SUPPORTED_DEVICE
        if constexpr (EARLY_V_RESCALE) {
            if constexpr (!reuse_key_strips) fetchv(0);
#        if defined(__gfx938__)
            if (FwdSchedule == 0 && (!(EARLY_V_RESCALE && FLASH_FAST) || !__all(corr == 1.f))) {
#        endif
#        pragma unroll
                // Packed FP32 multiplies preserve independent per-element rounding.
                // Pair adjacent elements within each accumulator fragment; no reduction
                // order changes, extra BF16 conversion, or cross-head/query operations.
                for (int j = 0; j < 32; j++) {
#        pragma unroll
                    for (int z = 0; z < 4; z += 2) {
                        float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                        float2 c = {corr, corr}, result;
                        asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                        acc[j].x[z]     = result.x;
                        acc[j].x[z + 1] = result.y;
                    }
                }

#        if defined(__gfx938__)
            }
#        endif
            if constexpr (!reuse_key_strips) {
#        pragma unroll
                for (int remaining = 1; remaining < GATHER_AHEAD; remaining++) fetchv(remaining);
            }
        } else
#    endif
        {
            if constexpr (!reuse_key_strips) {
#    pragma unroll
                for (int j = 0; j < GATHER_AHEAD; j++) fetchv(j);
            }
        }
#    pragma unroll
        for (int step = 0; step < 16; ++step) {
            // Output column slices have independent accumulators. Do the last
            // 128 columns first, using the K strips still in the four ring slots.
            const bool saved = reuse_key_strips && step < 4;
            const int j      = reuse_key_strips ? (step + 12) % 16 : step;
            if constexpr (PairedV) {
                if (step == 2) {
                    // The first two saved key planes have finished across all waves.
                    bar();
                    fetchv(0);
                    fetchv(1);
                }
                if (!saved && !(j & 1)) {
                    // Publish both resident stripes, then refill the alternate pair.
                    waitn(0);
                    if (j + 3 < 12) {
                        fetchv(j + 2);
                        fetchv(j + 3);
                    }
                }
            } else {
                if constexpr (reuse_key_strips) {
                    // Each saved step retires one 16-key plane across all four K
                    // strips. Use those freed planes for the first three PV gathers.
                    if (step > 0 && step < 4) {
                        bar();
                        fetchv(step - 1);
                    }
                }
                if (!saved) {
                    constexpr int stream_end = reuse_key_strips ? 12 : 16;
                    const int rem            = stream_end - 1 - j;
                    if constexpr (RING_SLOTS == 3 && NT == 128) {
                        waitn(2 * min(1, rem));
                    } else if constexpr (NT == 128) {
                        if (rem >= 2) {
                            asm volatile("s_waitcnt vmcnt(4)" ::: "memory");
                            bar();
                        } else
                            waitn(2 * rem);
                    } else
                        waitn(min(2, rem));
                    if (j + GATHER_AHEAD < stream_end) fetchv(j + GATHER_AHEAD);
                }
            }
            if constexpr (FwdSchedule == 1 || FwdSchedule >= 4) {
                // Rescale just before the first contribution to a 128-column group.
                if (rescale_values && j % 4 == 0) {
#    pragma unroll
                    for (int fragment = 0; fragment < 8; ++fragment) {
                        auto& accumulator = acc[(j / 4) * 8 + fragment];
#    pragma unroll
                        for (int z = 0; z < 4; z += 2) {
                            float2 x = {accumulator.x[z], accumulator.x[z + 1]};
                            float2 c = {corr, corr}, result;
                            asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                            accumulator.x[z]     = result.x;
                            accumulator.x[z + 1] = result.y;
                        }
                    }
                }
            }
            if (execute_head_wave) {
                // Keep V address lifetimes within this pipeline stage.
                int vl = saved ? lane ^ ((lane >> 3) & 7) : lane;
                asm volatile("" : "+v"(vl));
                const auto extra_value_plane = [&](int dc) {
                    return FifthStripe && j / 4 == ExtraStripe / 4 && dc == ExtraStripe % 4;
                };
                const auto value_lds_offset = [&](int dc) {
                    return extra_value_plane(dc) ? ExtraSlot * 2048 + (j % 4) * 512
                           : reuse_key_strips    ? dc * 2048 + (j % 4) * 512
                                                 : (j % RING_SLOTS) * 2048 + dc * 512;
                };
                const auto value_lds_base = [&](int dc) {
                    // The saved strips use the K writer's lane swizzle.
                    const int value_lane = extra_value_plane(dc) ? lane ^ ((lane >> 3) & 7) : vl;
                    return (__attribute__((address_space(3))) __fp16*)(sm + value_lane * 8);
                };
#    if defined(__gfx938__) && __clang_major__ >= 22
                constexpr bool batch_value_reads =
                    FwdSchedule == 9 || NarrowPvBatch || FwdSchedule == 12 || batch_flash_lds;
#    else
                constexpr bool batch_value_reads = false;
#    endif
                using VWords = unsigned __attribute__((ext_vector_type(4)));
                // The four-way sequence improves Flash latency. Keep only two
                // fragments live in CSA to avoid extra VGPR spills.
                constexpr int value_batch_size = FwdSchedule == 9 || batch_flash_lds ? 4 : 2;
                VWords staged_values[value_batch_size];
                if constexpr (batch_value_reads && value_batch_size == 4) {
                    // Issue the four independent reads before consuming any fragment.
#    pragma unroll
                    for (int dc = 0; dc < 4; ++dc) {
                        asm volatile("ds_read_m32x16_b16_alt %0, %1 offset:%2"
                                     : "=v"(staged_values[dc])
                                     : "v"((unsigned)(size_t)value_lds_base(dc)), "n"(value_lds_offset(dc) * 2)
                                     : "memory");
                    }
                }
#    pragma unroll
                for (int dc = 0; dc < 4; ++dc) {
                    VWords v;
                    if constexpr (batch_value_reads) {
                        if constexpr (value_batch_size == 2) {
                            if (dc % 2 == 0) {
#    pragma unroll
                                for (int k = 0; k < 2; ++k) {
                                    const int plane = dc + k;
                                    asm volatile("ds_read_m32x16_b16_alt %0, %1 offset:%2"
                                                 : "=v"(staged_values[k])
                                                 : "v"((unsigned)(size_t)value_lds_base(plane)),
                                                   "n"(value_lds_offset(plane) * 2)
                                                 : "memory");
                                }
                            }
                        }
                        v = staged_values[dc % value_batch_size];
                        asm volatile("s_waitcnt lgkmcnt(%1)"
                                     : "+v"(v)
                                     : "n"(value_batch_size - 1 - dc % value_batch_size)
                                     : "memory");
                    } else {
                        auto vp              = value_lds_base(dc);
                        const int offset     = value_lds_offset(dc);
                        const auto fragments = (FwdSchedule == 9 || NarrowPvBatch || FwdSchedule == 12)
                                                   ? read_pv_offset(vp, offset)
                                                   : __builtin_amdgcn_ds_read_m32x16f16_alt(vp + offset, 0);
                        v                    = __builtin_bit_cast(VWords, fragments);
                    }
                    BR b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
#    if FTRAIN_DSA_SUPPORTED_DEVICE
                    if constexpr (D == 576 && PARTIAL_HEADS && NT == 128) {
                        if (j % 4 == 0) {
                            // Each value-column fragment is rescaled exactly once, immediately
                            // before its first key-block contribution. Same packed FP32 MUL,
                            // same per-accumulator MMAC order; only independent work moves.
#        pragma unroll
                            for (int part = 0; part < 2; part++) {
#        pragma unroll
                                for (int z = 0; z < 4; z += 2) {
                                    float2 x = {acc[(j / 4) * 8 + dc * 2 + part].x[z],
                                                acc[(j / 4) * 8 + dc * 2 + part].x[z + 1]};
                                    float2 c = {corr, corr}, result;
                                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                                    acc[(j / 4) * 8 + dc * 2 + part].x[z]     = result.x;
                                    acc[(j / 4) * 8 + dc * 2 + part].x[z + 1] = result.y;
                                }
                            }
                        }
                    }
#    endif
#    if defined(__gfx938__)
                    if constexpr (!PARTIAL_HEADS && NT == 256 &&
                                  ((!FLASH_FAST && D == 576 && !MASK16) || (D == 512 && MASK16))) {
                        pv_mmac_lit(acc[(j / 4) * 8 + dc * 2], pa[j % 4], b0, acc[(j / 4) * 8 + dc * 2]);
                        pv_mmac_lit(acc[(j / 4) * 8 + dc * 2 + 1], pa[j % 4], b1, acc[(j / 4) * 8 + dc * 2 + 1]);
                    } else {
#    endif
                        du_mma_sync(acc[(j / 4) * 8 + dc * 2], pa[j % 4], b0, acc[(j / 4) * 8 + dc * 2]);
                        du_mma_sync(acc[(j / 4) * 8 + dc * 2 + 1], pa[j % 4], b1, acc[(j / 4) * 8 + dc * 2 + 1]);
#    if defined(__gfx938__)
                    }
#    endif
                }
            }
        }
        bar();
    }
    const unsigned score_nan = ((selected_nan_heads >> r) & 1u) | (((selected_nan_heads >> (16 + r)) & 1u) << 1);
    if constexpr (PARTIAL_HEADS) {
        if (h >= H) return;
    }
    {
        float sk = sink ? sink[h] : -INFINITY, factor = 0;
        const bool legacy_nan_lse = LegacyPartial && (legacy_nan || m == INFINITY);
        constexpr bool nan_positive_sink =
#    if defined(__gfx938__)
            track_special_scores && !LegacyPartial;
#    else
            track_special_scores;
#    endif
        if (legacy_nan_lse || isnan(sk) || isnan(l) || (nan_positive_sink && sk == INFINITY))
            factor = track_special_scores && K == 0 ? 0.f : NAN;
        else if (sk != INFINITY && l > 0) {
            float mm = fmaxf(m, sk), c = hip_dsa_numeric::softmax_exp(m - mm);
            factor = c / (l * c + ((sk > -INFINITY) ? hip_dsa_numeric::softmax_exp(sk - mm) : 0.f) + 1e-30f);
        }
        // Exchange already-rounded BF16 pairs across the four lanes of each head.
        // This gives each lane eight adjacent outputs for one aligned 128-bit store.
#    pragma unroll
        for (int j = 0; j < 16; j++) {
            unsigned v[4], x[4], y[4];
#    if defined(__gfx938__) && __clang_major__ >= 22
            if constexpr (ShuffleKeyRowOffset) {
                // Multiply within each existing FP32 accumulator tuple. Order factor first, as in the scalar epilogue.
                // The BF16 conversion still pairs the same even and odd output columns.
                const mla_f2 factors = {factor, factor};
#        pragma unroll
                for (int z = 0; z < 4; z += 2) {
                    const auto even = mla_pk_mul(factors, (mla_f2){acc[2 * j].x[z], acc[2 * j].x[z + 1]});
                    const auto odd  = mla_pk_mul(factors, (mla_f2){acc[2 * j + 1].x[z], acc[2 * j + 1].x[z + 1]});
                    v[z]            = hip_dsa_numeric::bf16_pair(even[0], odd[0]);
                    v[z + 1]        = hip_dsa_numeric::bf16_pair(even[1], odd[1]);
                }
            } else
#    endif
            {
#    pragma unroll
                for (int z = 0; z < 4; ++z)
                    v[z] = hip_dsa_numeric::bf16_pair(acc[2 * j].x[z] * factor, acc[2 * j + 1].x[z] * factor);
            }
#    if defined(__gfx938__)
            if constexpr (!PARTIAL_HEADS && NT == 256 &&
                          ((!FLASH_FAST && D == 576 && !MASK16) || (D == 512 && MASK16))) {
                // LIT already gives each lane the four adjacent even/odd pairs.
#        pragma unroll
                for (int z = 0; z < 4; z++) y[z] = v[z];
            } else {
#    endif
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(v[z ^ 1], 16);
                    x[z]                = ((g ^ z) & 1) ? peer : v[z];
                }
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(x[z ^ 2], 32);
                    y[z]                = ((g ^ z) & 2) ? peer : x[z];
                }
#    if defined(__gfx938__)
            }
#    endif
            using Store = unsigned __attribute__((ext_vector_type(4)));
            __builtin_nontemporal_store((Store){y[0], y[1], y[2], y[3]},
                                        (Store*)(out + ((size_t)t * H + h) * 512 + j * 32 + g * 8));
        }
        if (g == 0) {
            if constexpr (track_special_scores) {
                if (mx) mx[(size_t)t * H + h] = (score_nan & 1u) ? NAN : m;
                lse[(size_t)t * H + h] =
                    (legacy_nan_lse || (score_nan & 1u))
                        ? NAN
                        : (m == INFINITY ? INFINITY : (isnan(l) ? NAN : (l > 0 ? m + logf(l) : -INFINITY)));
                if (TrackIndexerLse && li) {
                    float a = il > 0 ? mi + logf(il) : -INFINITY;
                    if (score_nan & 2u)
                        a = NAN;
                    else if (mi == INFINITY)
                        a = INFINITY;
                    const float b = fmaxf(a, sk);
                    li[(size_t)t * H + h] =
                        (isnan(sk) || isnan(a))
                            ? NAN
                            : (b == -INFINITY ? -INFINITY
                                              : (isinf(b) ? ((a == INFINITY && sk == INFINITY) ? NAN : b)
                                                          : b + logf(hip_dsa_numeric::softmax_exp(a - b) +
                                                                     hip_dsa_numeric::softmax_exp(sk - b))));
                }
            } else {
                if (mx) mx[(size_t)t * H + h] = m;
                lse[(size_t)t * H + h] = isnan(l) ? NAN : (l > 0 ? m + logf(l) : -INFINITY);
                if (TrackIndexerLse && li) {
                    float a = il > 0 ? mi + logf(il) : -INFINITY, b = fmaxf(a, sk);
                    li[(size_t)t * H + h] =
                        isnan(sk) ? NAN
                                  : (b == -INFINITY ? -INFINITY
                                                    : (isinf(b) ? b
                                                                : b + logf(hip_dsa_numeric::softmax_exp(a - b) +
                                                                           hip_dsa_numeric::softmax_exp(sk - b))));
                }
            }
        }
    }
}
#    undef DSA_BOUNDED_EXP_PAIR

// Physical K=160 ends in 32 slots. Keep the existing 64-key kernel above
// untouched for other shapes. Peeling the final tile avoids loop-merge
// register spills, and skips only physical padding, preserving softmax groups.
__global__ __launch_bounds__(256, 1) static void h64_tail160(const bf* q, const bf* kv, const float* sink,
                                                             const int* idx, const int* lens, bf* out, float* mx,
                                                             float* lse, float* li, int T, int H, int S, int K, int IK,
                                                             float scale) {
    constexpr int D       = 512;
    constexpr bool MASK16 = false, TAIL32 = true;
    const int t = blockIdx.x, hb = blockIdx.y * 64, lane = threadIdx.x & 63,
              w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15, g = lane >> 4, h = hb + w * 16 + r;
    const int valid = lens ? max(0, min(K, lens[t])) : K;
    __shared__ bf sm[8192];  // 4 slots: three loads ahead, one barrier per consumer
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    AF qf[D / 16];
    // Adjacent NN32 Q fragments occupy one aligned 16-byte vector.
    // Load the pair together; preserve every BF16 bit and the MMAC order.
    using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
    for (int j = 0; j < D / 32; j++) {
        QVec v = *(const QVec*)(q + ((size_t)t * H + h) * D + j * 32 + g * 8);
        asm volatile("" : "+v"(v)::"memory");
        *(unsigned long long*)&qf[j * 2].x[0]     = ((unsigned long long*)&v)[0];
        *(unsigned long long*)&qf[j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
    }
    CF acc[32];
#    pragma unroll
    for (int j = 0; j < 32; j++) du_fill_fragment(acc[j], 0.f);
    float m = -INFINITY, l = 0, mi = -INFINITY, il = 0;
    for (int base = 0; base < valid && (!TAIL32 || base < 128); base += 64) {
        constexpr int BK = 64;
        // Every wave examines the same 64 keys, so skipping an empty tile is
        // CTA-uniform.
        const int tile_pos                  = base + lane;
        const int tile_key                  = lane < BK && tile_pos < valid ? idx[(size_t)t * K + tile_pos] : -1;
        const unsigned long long valid_mask = MASK16 ? __ballot(tile_key >= 0 && tile_key < S) : 0;
        if constexpr (MASK16) {
            if (!valid_mask) continue;
        } else if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S)))
            continue;
        const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32, col = unsw % 32;
        // Every lane already holds one of this query's 64 tile indices.
        // Reuse it for K, score masking and V; invalid and tail slots remain -1.
        int key     = __shfl(tile_key, row);
        auto fetchk = [&](int j) {
            int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
            if (w < BK / 16) ld(kd, off, sm + (j % 4) * (BK * 32) + w * 512);
        };
        CF sc[BK / 16];
#    pragma unroll
        for (int k = 0; k < BK / 16; k++) du_fill_fragment(sc[k], 0.f);
#    pragma unroll
        for (int j = 0; j < 3; j++) fetchk(j);
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            const int rem = D / 32 - 1 - j;
            waitn(min(2, rem));
            if (j + 3 < D / 32) fetchk(j + 3);  // The preceding barrier releases the previous ring slot.
            // The LDS swizzle only uses bits 6..8 of the element index, and every
            // k step adds 512 elements (a multiple of 64), so the swizzle result is
            // identical for all k. Hoist one per-lane base address and let the k
            // loop use immediate offsets instead of recomputing the whole address
            // for every read (VALU was this kernel's top pipe).
            const int kb_raw = (lane & 15) * 32 + (lane >> 4) * 8;
            const int kbase  = kb_raw ^ ((kb_raw >> 6) << 3);
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) {
                using U4 = unsigned int __attribute__((ext_vector_type(4)));
                U4 v     = *(const U4*)(sm + (j % 4) * (BK * 32) + kbase + 512 * k);
                BC b0, b1;
                *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
            }
        }

        bar();
        float nm = m;
#    pragma unroll
        for (int k = 0; k < BK / 16; k++) {
            const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                bool slot_valid;
                if constexpr (MASK16)
                    slot_valid = (valid16 >> (g + 4 * z)) & 1u;
                else {
                    const int ix = __shfl(tile_key, k * 16 + g + 4 * z);
                    slot_valid   = ix >= 0 && ix < S;
                }
                sc[k].x[z] = slot_valid ? sc[k].x[z] * scale : -INFINITY;
                nm         = fmaxf(nm, sc[k].x[z]);
            }
        }
        nm         = fmaxf(nm, __shfl_xor(nm, 16));
        nm         = fmaxf(nm, __shfl_xor(nm, 32));
        float corr = l > 0 ? hip_dsa_numeric::softmax_exp(m - nm) : 0, sum = 0;
        // Transpose the 4x4 probability fragment within each head's four lanes.
        // This removes the shared-memory round trip and its two CTA barriers.
        AF pa[BK / 16];
#    pragma unroll
        for (int k = 0; k < BK / 16; k++) {
            unsigned short eb[4];
#    pragma unroll
            for (int z = 0; z < 4; z += 2) {
                const mla_f2 ex  = mla_exp_pair((mla_f2){sc[k].x[z] - nm, sc[k].x[z + 1] - nm});
                const float e0   = sc[k].x[z] == -INFINITY ? 0.f : ex[0];
                const float e1   = sc[k].x[z + 1] == -INFINITY ? 0.f : ex[1];
                sum             += e0;
                sum             += e1;
                eb[z]            = bf16_rne_bits(e0);
                eb[z + 1]        = bf16_rne_bits(e1);
            }
            unsigned a  = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
            unsigned b  = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
            unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
            unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
            unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
            unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
            if (g & 2)
                lo = other;
            else
                hi = other;
            ((unsigned*)&pa[k].x[0])[0] = lo;
            ((unsigned*)&pa[k].x[0])[1] = hi;
        }
        sum += __shfl_xor(sum, 16);
        sum += __shfl_xor(sum, 32);
        l    = l * corr + sum;
        m    = nm;
        // The host dispatch requires an indexer prefix aligned to 64 keys.
        if (base < IK) {
            mi = m;
            il = l;
        }
#    pragma unroll
        // Packed FP32 multiplies preserve independent per-element rounding.
        // Pair adjacent elements within each accumulator fragment; no reduction
        // order changes, extra BF16 conversion, or cross-head/query operations.
        for (int j = 0; j < 32; j++) {
#    pragma unroll
            for (int z = 0; z < 4; z += 2) {
                float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                float2 c = {corr, corr}, result;
                asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                acc[j].x[z]     = result.x;
                acc[j].x[z + 1] = result.y;
            }
        }
        int vk[BK / 16];
#    pragma unroll
        for (int k = 0; k < BK / 16; k++) { vk[k] = __shfl(tile_key, k * 16 + lane / 4); }
#    pragma unroll
        for (int k = 0; k < BK / 16; k++) asm volatile("" : "+v"(vk[k])::"memory");
        auto fetchv = [&](int j) {
            int k = j % (BK / 16), c = j / (BK / 16), ix = vk[k];
            int off = (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
            ld(kd, off, sm + (j % 4) * 2048 + w * 512);
        };
#    pragma unroll
        for (int j = 0; j < 3; j++) fetchv(j);
#    pragma unroll
        for (int j = 0; j < BK / 4; j++) {
            const int rem = BK / 4 - 1 - j;
            waitn(min(2, rem));
            if (j + 3 < BK / 4) fetchv(j + 3);
            // Keep V address lifetimes within this pipeline stage.
            int vl = lane;
            asm volatile("" : "+v"(vl));
#    pragma unroll
            for (int dc = 0; dc < 4; dc++) {
                auto vp = (__attribute__((address_space(3))) __fp16*)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                auto v  = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
                BR b0, b1;
                *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                du_mma_sync(
                    acc[(j / (BK / 16)) * 8 + dc * 2], pa[j % (BK / 16)], b0, acc[(j / (BK / 16)) * 8 + dc * 2]);
                du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2 + 1],
                            pa[j % (BK / 16)],
                            b1,
                            acc[(j / (BK / 16)) * 8 + dc * 2 + 1]);
            }
        }
        bar();
    }
    if constexpr (TAIL32) {
        if (valid > 128) {
            const int base = 128;
            do {
                constexpr int BK = 32;
                // Every wave examines the same 64 keys, so skipping an empty tile is
                // CTA-uniform.
                const int tile_pos = base + lane;
                const int tile_key = lane < BK && tile_pos < valid ? idx[(size_t)t * K + tile_pos] : -1;
                const unsigned long long valid_mask = MASK16 ? __ballot(tile_key >= 0 && tile_key < S) : 0;
                if constexpr (MASK16) {
                    if (!valid_mask) break;
                } else if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S)))
                    break;
                const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32,
                          col = unsw % 32;
                // Every lane already holds one of this query's 64 tile indices.
                // Reuse it for K, score masking and V; invalid and tail slots remain -1.
                int key     = __shfl(tile_key, row);
                auto fetchk = [&](int j) {
                    int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
                    if (w < BK / 16) ld(kd, off, sm + (j % 4) * (BK * 32) + w * 512);
                };
                CF sc[BK / 16];
#    pragma unroll
                for (int k = 0; k < BK / 16; k++) du_fill_fragment(sc[k], 0.f);
#    pragma unroll
                for (int j = 0; j < 3; j++) fetchk(j);
#    pragma unroll
                for (int j = 0; j < D / 32; j++) {
                    const int rem = D / 32 - 1 - j;
                    waitn(min(2, rem));
                    if (j + 3 < D / 32) fetchk(j + 3);  // The preceding barrier releases the previous ring slot.
                    // The LDS swizzle only uses bits 6..8 of the element index, and every
                    // k step adds 512 elements (a multiple of 64), so the swizzle result is
                    // identical for all k. Hoist one per-lane base address and let the k
                    // loop use immediate offsets instead of recomputing the whole address
                    // for every read (VALU was this kernel's top pipe).
                    const int kb_raw = (lane & 15) * 32 + (lane >> 4) * 8;
                    const int kbase  = kb_raw ^ ((kb_raw >> 6) << 3);
#    pragma unroll
                    for (int k = 0; k < BK / 16; k++) {
                        using U4 = unsigned int __attribute__((ext_vector_type(4)));
                        U4 v     = *(const U4*)(sm + (j % 4) * (BK * 32) + kbase + 512 * k);
                        BC b0, b1;
                        *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                        *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                        du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                        du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
                    }
                }

                bar();
                float nm = m;
#    pragma unroll
                for (int k = 0; k < BK / 16; k++) {
                    const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        bool slot_valid;
                        if constexpr (MASK16)
                            slot_valid = (valid16 >> (g + 4 * z)) & 1u;
                        else {
                            const int ix = __shfl(tile_key, k * 16 + g + 4 * z);
                            slot_valid   = ix >= 0 && ix < S;
                        }
                        sc[k].x[z] = slot_valid ? sc[k].x[z] * scale : -INFINITY;
                        nm         = fmaxf(nm, sc[k].x[z]);
                    }
                }
                nm         = fmaxf(nm, __shfl_xor(nm, 16));
                nm         = fmaxf(nm, __shfl_xor(nm, 32));
                float corr = l > 0 ? hip_dsa_numeric::softmax_exp(m - nm) : 0, sum = 0;
                // Transpose the 4x4 probability fragment within each head's four lanes.
                // This removes the shared-memory round trip and its two CTA barriers.
                AF pa[BK / 16];
#    pragma unroll
                for (int k = 0; k < BK / 16; k++) {
                    unsigned short eb[4];
#    pragma unroll
                    for (int z = 0; z < 4; z += 2) {
                        const mla_f2 ex  = mla_exp_pair((mla_f2){sc[k].x[z] - nm, sc[k].x[z + 1] - nm});
                        const float e0   = sc[k].x[z] == -INFINITY ? 0.f : ex[0];
                        const float e1   = sc[k].x[z + 1] == -INFINITY ? 0.f : ex[1];
                        sum             += e0;
                        sum             += e1;
                        eb[z]            = bf16_rne_bits(e0);
                        eb[z + 1]        = bf16_rne_bits(e1);
                    }
                    unsigned a  = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
                    unsigned b  = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
                    unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                    unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                    unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                    unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                    if (g & 2)
                        lo = other;
                    else
                        hi = other;
                    ((unsigned*)&pa[k].x[0])[0] = lo;
                    ((unsigned*)&pa[k].x[0])[1] = hi;
                }
                sum += __shfl_xor(sum, 16);
                sum += __shfl_xor(sum, 32);
                l    = l * corr + sum;
                m    = nm;
                // The host dispatch requires an indexer prefix aligned to 64 keys.
                if (base < IK) {
                    mi = m;
                    il = l;
                }
#    pragma unroll
                // Packed FP32 multiplies preserve independent per-element rounding.
                // Pair adjacent elements within each accumulator fragment; no reduction
                // order changes, extra BF16 conversion, or cross-head/query operations.
                for (int j = 0; j < 32; j++) {
#    pragma unroll
                    for (int z = 0; z < 4; z += 2) {
                        float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                        float2 c = {corr, corr}, result;
                        asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                        acc[j].x[z]     = result.x;
                        acc[j].x[z + 1] = result.y;
                    }
                }
                int vk[BK / 16];
#    pragma unroll
                for (int k = 0; k < BK / 16; k++) { vk[k] = __shfl(tile_key, k * 16 + lane / 4); }
#    pragma unroll
                for (int k = 0; k < BK / 16; k++) asm volatile("" : "+v"(vk[k])::"memory");
                auto fetchv = [&](int j) {
                    int k = j % (BK / 16), c = j / (BK / 16), ix = vk[k];
                    int off = (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
                    ld(kd, off, sm + (j % 4) * 2048 + w * 512);
                };
#    pragma unroll
                for (int j = 0; j < 3; j++) fetchv(j);
#    pragma unroll
                for (int j = 0; j < BK / 4; j++) {
                    const int rem = BK / 4 - 1 - j;
                    waitn(min(2, rem));
                    if (j + 3 < BK / 4) fetchv(j + 3);
                    // Keep V address lifetimes within this pipeline stage.
                    int vl = lane;
                    asm volatile("" : "+v"(vl));
#    pragma unroll
                    for (int dc = 0; dc < 4; dc++) {
                        auto vp = (__attribute__((address_space(3))) __fp16*)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                        auto v  = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
                        BR b0, b1;
                        *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                        *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                        du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2],
                                    pa[j % (BK / 16)],
                                    b0,
                                    acc[(j / (BK / 16)) * 8 + dc * 2]);
                        du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2 + 1],
                                    pa[j % (BK / 16)],
                                    b1,
                                    acc[(j / (BK / 16)) * 8 + dc * 2 + 1]);
                    }
                }
                bar();
            } while (false);
        }
    }
    {
        float sk = sink ? sink[h] : -INFINITY, factor = 0;
        if (isnan(sk) || isnan(l))
            factor = NAN;
        else if (!(isinf(sk) && sk > 0) && l > 0) {
            float mm = fmaxf(m, sk), c = hip_dsa_numeric::softmax_exp(m - mm);
            factor = c / (l * c + ((sk > -INFINITY) ? hip_dsa_numeric::softmax_exp(sk - mm) : 0.f) + 1e-30f);
        }
        // Exchange already-rounded BF16 pairs across the four lanes of each head.
        // This gives each lane eight adjacent outputs for one aligned 128-bit store.
#    pragma unroll
        for (int j = 0; j < 16; j++) {
            unsigned v[4], x[4], y[4];
#    pragma unroll
            for (int z = 0; z < 4; z++)
                v[z] = hip_dsa_numeric::bf16_pair(acc[j * 2].x[z] * factor, acc[j * 2 + 1].x[z] * factor);
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                const unsigned peer = __shfl_xor(v[z ^ 1], 16);
                x[z]                = ((g ^ z) & 1) ? peer : v[z];
            }
#    pragma unroll
            for (int z = 0; z < 4; z++) {
                const unsigned peer = __shfl_xor(x[z ^ 2], 32);
                y[z]                = ((g ^ z) & 2) ? peer : x[z];
            }
            using Store = unsigned __attribute__((ext_vector_type(4)));
            __builtin_nontemporal_store((Store){y[0], y[1], y[2], y[3]},
                                        (Store*)(out + ((size_t)t * H + h) * 512 + j * 32 + g * 8));
        }
        if (g == 0) {
            if (mx) mx[(size_t)t * H + h] = m;
            lse[(size_t)t * H + h] = isnan(l) ? NAN : (l > 0 ? m + logf(l) : -INFINITY);
            if (li) {
                float a = il > 0 ? mi + logf(il) : -INFINITY, b = fmaxf(a, sk);
                li[(size_t)t * H + h] =
                    isnan(sk) ? NAN
                              : (b == -INFINITY ? -INFINITY
                                                : (isinf(b) ? b
                                                            : b + logf(hip_dsa_numeric::softmax_exp(a - b) +
                                                                       hip_dsa_numeric::softmax_exp(sk - b))));
            }
        }
    }
}

// Each wave checks the same immutable row suffix, so the result is CTA-uniform.
// Padding may contain arbitrary integers: both negative and >=S mean invalid.
__device__ __forceinline__ static bool tail256_is_short(const int* idx, const int* lens, int K, int S) {
    const int t = blockIdx.x, lane = threadIdx.x & 63;
    const int n = lens ? max(0, min(K, lens[t])) : K;
    bool bad    = false;
#    pragma unroll
    for (int pos = 160 + lane; pos < 256; pos += 64) {
        if (pos < n) {
            const int key  = idx[(size_t)t * K + pos];
            bad           |= (key >= 0 && key < S);
        }
    }
    return __ballot(bad) == 0;
}
__global__ __launch_bounds__(256, 1) static void h64_tail256(const bf* q, const bf* kv, const float* sink,
                                                             const int* idx, const int* lens, bf* out, float* mx,
                                                             float* lse, float* li, int T, int H, int S, int K, int IK,
                                                             float scale) {
    __shared__ bf sm[8192];  // 4 slots: three loads ahead, one barrier per consumer
    if (tail256_is_short(idx, lens, K, S)) {
        constexpr int D       = 512;
        constexpr bool MASK16 = false;
        constexpr bool TAIL32 = true;

        const int t = blockIdx.x, hb = blockIdx.y * 64, lane = threadIdx.x & 63,
                  w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15, g = lane >> 4,
                  h     = hb + w * 16 + r;
        const int valid = lens ? max(0, min(K, lens[t])) : K;

        const unsigned long long ka = (unsigned long long)kv;
        const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
        AF qf[D / 16];
        // Adjacent NN32 Q fragments occupy one aligned 16-byte vector.
        // Load the pair together; preserve every BF16 bit and the MMAC order.
        using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            QVec v = *(const QVec*)(q + ((size_t)t * H + h) * D + j * 32 + g * 8);
            asm volatile("" : "+v"(v)::"memory");
            *(unsigned long long*)&qf[j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
        CF acc[32];
#    pragma unroll
        for (int j = 0; j < 32; j++) du_fill_fragment(acc[j], 0.f);
        float m = -INFINITY, l = 0, mi = -INFINITY, il = 0;
        for (int base = 0; base < valid && (!TAIL32 || base < 128); base += 64) {
            constexpr int BK = 64;
            // Every wave examines the same 64 keys, so skipping an empty tile is
            // CTA-uniform.
            const int tile_pos                  = base + lane;
            const int tile_key                  = lane < BK && tile_pos < valid ? idx[(size_t)t * K + tile_pos] : -1;
            const unsigned long long valid_mask = MASK16 ? __ballot(tile_key >= 0 && tile_key < S) : 0;
            if constexpr (MASK16) {
                if (!valid_mask) continue;
            } else if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S)))
                continue;
            const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32, col = unsw % 32;
            // Every lane already holds one of this query's 64 tile indices.
            // Reuse it for K, score masking and V; invalid and tail slots remain -1.
            int key     = __shfl(tile_key, row);
            auto fetchk = [&](int j) {
                int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
                if (w < BK / 16) ld(kd, off, sm + (j % 4) * (BK * 32) + w * 512);
            };
            CF sc[BK / 16];
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) du_fill_fragment(sc[k], 0.f);
#    pragma unroll
            for (int j = 0; j < 3; j++) fetchk(j);
#    pragma unroll
            for (int j = 0; j < D / 32; j++) {
                const int rem = D / 32 - 1 - j;
                waitn(min(2, rem));
                if (j + 3 < D / 32) fetchk(j + 3);  // The preceding barrier releases the previous ring slot.
                // The LDS swizzle only uses bits 6..8 of the element index, and every
                // k step adds 512 elements (a multiple of 64), so the swizzle result is
                // identical for all k. Hoist one per-lane base address and let the k
                // loop use immediate offsets instead of recomputing the whole address
                // for every read (VALU was this kernel's top pipe).
                const int kb_raw = (lane & 15) * 32 + (lane >> 4) * 8;
                const int kbase  = kb_raw ^ ((kb_raw >> 6) << 3);
#    pragma unroll
                for (int k = 0; k < BK / 16; k++) {
                    using U4 = unsigned int __attribute__((ext_vector_type(4)));
                    U4 v     = *(const U4*)(sm + (j % 4) * (BK * 32) + kbase + 512 * k);
                    BC b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                    du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
                }
            }

            bar();
            float nm = m;
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) {
                const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    bool slot_valid;
                    if constexpr (MASK16)
                        slot_valid = (valid16 >> (g + 4 * z)) & 1u;
                    else {
                        const int ix = __shfl(tile_key, k * 16 + g + 4 * z);
                        slot_valid   = ix >= 0 && ix < S;
                    }
                    sc[k].x[z] = slot_valid ? sc[k].x[z] * scale : -INFINITY;
                    nm         = fmaxf(nm, sc[k].x[z]);
                }
            }
            nm         = fmaxf(nm, __shfl_xor(nm, 16));
            nm         = fmaxf(nm, __shfl_xor(nm, 32));
            float corr = l > 0 ? hip_dsa_numeric::softmax_exp(m - nm) : 0, sum = 0;
            // Transpose the 4x4 probability fragment within each head's four lanes.
            // This removes the shared-memory round trip and its two CTA barriers.
            AF pa[BK / 16];
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) {
                unsigned short eb[4];
#    pragma unroll
                for (int z = 0; z < 4; z += 2) {
                    const mla_f2 ex  = mla_exp_pair((mla_f2){sc[k].x[z] - nm, sc[k].x[z + 1] - nm});
                    const float e0   = sc[k].x[z] == -INFINITY ? 0.f : ex[0];
                    const float e1   = sc[k].x[z + 1] == -INFINITY ? 0.f : ex[1];
                    sum             += e0;
                    sum             += e1;
                    eb[z]            = bf16_rne_bits(e0);
                    eb[z + 1]        = bf16_rne_bits(e1);
                }
                unsigned a  = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
                unsigned b  = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
                unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                if (g & 2)
                    lo = other;
                else
                    hi = other;
                ((unsigned*)&pa[k].x[0])[0] = lo;
                ((unsigned*)&pa[k].x[0])[1] = hi;
            }
            sum += __shfl_xor(sum, 16);
            sum += __shfl_xor(sum, 32);
            l    = l * corr + sum;
            m    = nm;
            // The host dispatch requires an indexer prefix aligned to 64 keys.
            if (base < IK) {
                mi = m;
                il = l;
            }
#    pragma unroll
            // Packed FP32 multiplies preserve independent per-element rounding.
            // Pair adjacent elements within each accumulator fragment; no reduction
            // order changes, extra BF16 conversion, or cross-head/query operations.
            for (int j = 0; j < 32; j++) {
#    pragma unroll
                for (int z = 0; z < 4; z += 2) {
                    float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                    float2 c = {corr, corr}, result;
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                    acc[j].x[z]     = result.x;
                    acc[j].x[z + 1] = result.y;
                }
            }
            int vk[BK / 16];
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) { vk[k] = __shfl(tile_key, k * 16 + lane / 4); }
#    pragma unroll
            for (int k = 0; k < BK / 16; k++) asm volatile("" : "+v"(vk[k])::"memory");
            auto fetchv = [&](int j) {
                int k = j % (BK / 16), c = j / (BK / 16), ix = vk[k];
                int off = (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
                ld(kd, off, sm + (j % 4) * 2048 + w * 512);
            };
#    pragma unroll
            for (int j = 0; j < 3; j++) fetchv(j);
#    pragma unroll
            for (int j = 0; j < BK / 4; j++) {
                const int rem = BK / 4 - 1 - j;
                waitn(min(2, rem));
                if (j + 3 < BK / 4) fetchv(j + 3);
                // Keep V address lifetimes within this pipeline stage.
                int vl = lane;
                asm volatile("" : "+v"(vl));
#    pragma unroll
                for (int dc = 0; dc < 4; dc++) {
                    auto vp = (__attribute__((address_space(3))) __fp16*)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                    auto v  = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
                    BR b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    du_mma_sync(
                        acc[(j / (BK / 16)) * 8 + dc * 2], pa[j % (BK / 16)], b0, acc[(j / (BK / 16)) * 8 + dc * 2]);
                    du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2 + 1],
                                pa[j % (BK / 16)],
                                b1,
                                acc[(j / (BK / 16)) * 8 + dc * 2 + 1]);
                }
            }
            bar();
        }
        if constexpr (TAIL32) {
            if (valid > 128) {
                const int base = 128;
                do {
                    constexpr int BK = 32;
                    // Every wave examines the same 64 keys, so skipping an empty tile is
                    // CTA-uniform.
                    const int tile_pos = base + lane;
                    const int tile_key = lane < BK && tile_pos < valid ? idx[(size_t)t * K + tile_pos] : -1;
                    const unsigned long long valid_mask = MASK16 ? __ballot(tile_key >= 0 && tile_key < S) : 0;
                    if constexpr (MASK16) {
                        if (!valid_mask) break;
                    } else if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S)))
                        break;
                    const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32,
                              col = unsw % 32;
                    // Every lane already holds one of this query's 64 tile indices.
                    // Reuse it for K, score masking and V; invalid and tail slots remain -1.
                    int key     = __shfl(tile_key, row);
                    auto fetchk = [&](int j) {
                        int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
                        if (w < BK / 16) ld(kd, off, sm + (j % 4) * (BK * 32) + w * 512);
                    };
                    CF sc[BK / 16];
#    pragma unroll
                    for (int k = 0; k < BK / 16; k++) du_fill_fragment(sc[k], 0.f);
#    pragma unroll
                    for (int j = 0; j < 3; j++) fetchk(j);
#    pragma unroll
                    for (int j = 0; j < D / 32; j++) {
                        const int rem = D / 32 - 1 - j;
                        waitn(min(2, rem));
                        if (j + 3 < D / 32) fetchk(j + 3);  // The preceding barrier releases the previous ring slot.
                        // The LDS swizzle only uses bits 6..8 of the element index, and every
                        // k step adds 512 elements (a multiple of 64), so the swizzle result is
                        // identical for all k. Hoist one per-lane base address and let the k
                        // loop use immediate offsets instead of recomputing the whole address
                        // for every read (VALU was this kernel's top pipe).
                        const int kb_raw = (lane & 15) * 32 + (lane >> 4) * 8;
                        const int kbase  = kb_raw ^ ((kb_raw >> 6) << 3);
#    pragma unroll
                        for (int k = 0; k < BK / 16; k++) {
                            using U4 = unsigned int __attribute__((ext_vector_type(4)));
                            U4 v     = *(const U4*)(sm + (j % 4) * (BK * 32) + kbase + 512 * k);
                            BC b0, b1;
                            *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                            *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                            du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                            du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
                        }
                    }

                    bar();
                    float nm = m;
#    pragma unroll
                    for (int k = 0; k < BK / 16; k++) {
                        const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
#    pragma unroll
                        for (int z = 0; z < 4; z++) {
                            bool slot_valid;
                            if constexpr (MASK16)
                                slot_valid = (valid16 >> (g + 4 * z)) & 1u;
                            else {
                                const int ix = __shfl(tile_key, k * 16 + g + 4 * z);
                                slot_valid   = ix >= 0 && ix < S;
                            }
                            sc[k].x[z] = slot_valid ? sc[k].x[z] * scale : -INFINITY;
                            nm         = fmaxf(nm, sc[k].x[z]);
                        }
                    }
                    nm         = fmaxf(nm, __shfl_xor(nm, 16));
                    nm         = fmaxf(nm, __shfl_xor(nm, 32));
                    float corr = l > 0 ? hip_dsa_numeric::softmax_exp(m - nm) : 0, sum = 0;
                    // Transpose the 4x4 probability fragment within each head's four lanes.
                    // This removes the shared-memory round trip and its two CTA barriers.
                    AF pa[BK / 16];
#    pragma unroll
                    for (int k = 0; k < BK / 16; k++) {
                        unsigned short eb[4];
#    pragma unroll
                        for (int z = 0; z < 4; z += 2) {
                            const mla_f2 ex  = mla_exp_pair((mla_f2){sc[k].x[z] - nm, sc[k].x[z + 1] - nm});
                            const float e0   = sc[k].x[z] == -INFINITY ? 0.f : ex[0];
                            const float e1   = sc[k].x[z + 1] == -INFINITY ? 0.f : ex[1];
                            sum             += e0;
                            sum             += e1;
                            eb[z]            = bf16_rne_bits(e0);
                            eb[z + 1]        = bf16_rne_bits(e1);
                        }
                        unsigned a  = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
                        unsigned b  = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
                        unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                        unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                        unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                        unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                        if (g & 2)
                            lo = other;
                        else
                            hi = other;
                        ((unsigned*)&pa[k].x[0])[0] = lo;
                        ((unsigned*)&pa[k].x[0])[1] = hi;
                    }
                    sum += __shfl_xor(sum, 16);
                    sum += __shfl_xor(sum, 32);
                    l    = l * corr + sum;
                    m    = nm;
                    // The host dispatch requires an indexer prefix aligned to 64 keys.
                    if (base < IK) {
                        mi = m;
                        il = l;
                    }
#    pragma unroll
                    // Packed FP32 multiplies preserve independent per-element rounding.
                    // Pair adjacent elements within each accumulator fragment; no reduction
                    // order changes, extra BF16 conversion, or cross-head/query operations.
                    for (int j = 0; j < 32; j++) {
#    pragma unroll
                        for (int z = 0; z < 4; z += 2) {
                            float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                            float2 c = {corr, corr}, result;
                            asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                            acc[j].x[z]     = result.x;
                            acc[j].x[z + 1] = result.y;
                        }
                    }
                    int vk[BK / 16];
#    pragma unroll
                    for (int k = 0; k < BK / 16; k++) { vk[k] = __shfl(tile_key, k * 16 + lane / 4); }
#    pragma unroll
                    for (int k = 0; k < BK / 16; k++) asm volatile("" : "+v"(vk[k])::"memory");
                    auto fetchv = [&](int j) {
                        int k = j % (BK / 16), c = j / (BK / 16), ix = vk[k];
                        int off = (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
                        ld(kd, off, sm + (j % 4) * 2048 + w * 512);
                    };
#    pragma unroll
                    for (int j = 0; j < 3; j++) fetchv(j);
#    pragma unroll
                    for (int j = 0; j < BK / 4; j++) {
                        const int rem = BK / 4 - 1 - j;
                        waitn(min(2, rem));
                        if (j + 3 < BK / 4) fetchv(j + 3);
                        // Keep V address lifetimes within this pipeline stage.
                        int vl = lane;
                        asm volatile("" : "+v"(vl));
#    pragma unroll
                        for (int dc = 0; dc < 4; dc++) {
                            auto vp =
                                (__attribute__((address_space(3))) __fp16*)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                            auto v = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
                            BR b0, b1;
                            *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                            *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                            du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2],
                                        pa[j % (BK / 16)],
                                        b0,
                                        acc[(j / (BK / 16)) * 8 + dc * 2]);
                            du_mma_sync(acc[(j / (BK / 16)) * 8 + dc * 2 + 1],
                                        pa[j % (BK / 16)],
                                        b1,
                                        acc[(j / (BK / 16)) * 8 + dc * 2 + 1]);
                        }
                    }
                    bar();
                } while (false);
            }
        }
        {
            float sk = sink ? sink[h] : -INFINITY, factor = 0;
            if (isnan(sk) || isnan(l))
                factor = NAN;
            else if (!(isinf(sk) && sk > 0) && l > 0) {
                float mm = fmaxf(m, sk), c = hip_dsa_numeric::softmax_exp(m - mm);
                factor = c / (l * c + ((sk > -INFINITY) ? hip_dsa_numeric::softmax_exp(sk - mm) : 0.f) + 1e-30f);
            }
            // Exchange already-rounded BF16 pairs across the four lanes of each head.
            // This gives each lane eight adjacent outputs for one aligned 128-bit store.
#    pragma unroll
            for (int j = 0; j < 16; j++) {
                unsigned v[4], x[4], y[4];
#    pragma unroll
                for (int z = 0; z < 4; z++)
                    v[z] = hip_dsa_numeric::bf16_pair(acc[j * 2].x[z] * factor, acc[j * 2 + 1].x[z] * factor);
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(v[z ^ 1], 16);
                    x[z]                = ((g ^ z) & 1) ? peer : v[z];
                }
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(x[z ^ 2], 32);
                    y[z]                = ((g ^ z) & 2) ? peer : x[z];
                }
                using Store = unsigned __attribute__((ext_vector_type(4)));
                __builtin_nontemporal_store((Store){y[0], y[1], y[2], y[3]},
                                            (Store*)(out + ((size_t)t * H + h) * 512 + j * 32 + g * 8));
            }
            if (g == 0) {
                if (mx) mx[(size_t)t * H + h] = m;
                lse[(size_t)t * H + h] = isnan(l) ? NAN : (l > 0 ? m + logf(l) : -INFINITY);
                if (li) {
                    float a = il > 0 ? mi + logf(il) : -INFINITY, b = fmaxf(a, sk);
                    li[(size_t)t * H + h] =
                        isnan(sk) ? NAN
                                  : (b == -INFINITY ? -INFINITY
                                                    : (isinf(b) ? b
                                                                : b + logf(hip_dsa_numeric::softmax_exp(a - b) +
                                                                           hip_dsa_numeric::softmax_exp(sk - b))));
                }
            }
        }

        return;
    }
    {
        constexpr int D       = 512;
        constexpr bool MASK16 = false;

        const int t = blockIdx.x, hb = blockIdx.y * 64, lane = threadIdx.x & 63,
                  w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15, g = lane >> 4,
                  h     = hb + w * 16 + r;
        const int valid = lens ? max(0, min(K, lens[t])) : K;

        const unsigned long long ka = (unsigned long long)kv;
        const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
        AF qf[D / 16];
        // Adjacent NN32 Q fragments occupy one aligned 16-byte vector.
        // Load the pair together; preserve every BF16 bit and the MMAC order.
        using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            QVec v = *(const QVec*)(q + ((size_t)t * H + h) * D + j * 32 + g * 8);
            asm volatile("" : "+v"(v)::"memory");
            *(unsigned long long*)&qf[j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
        CF acc[32];
#    pragma unroll
        for (int j = 0; j < 32; j++) du_fill_fragment(acc[j], 0.f);
        float m = -INFINITY, l = 0, mi = -INFINITY, il = 0;
        for (int base = 0; base < valid; base += 64) {
            // Every wave examines the same 64 keys, so skipping an empty tile is
            // CTA-uniform.
            const int tile_pos                  = base + lane;
            const int tile_key                  = tile_pos < valid ? idx[(size_t)t * K + tile_pos] : -1;
            const unsigned long long valid_mask = MASK16 ? __ballot(tile_key >= 0 && tile_key < S) : 0;
            if constexpr (MASK16) {
                if (!valid_mask) continue;
            } else if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S)))
                continue;
            const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32, col = unsw % 32;
            // Every lane already holds one of this query's 64 tile indices.
            // Reuse it for K, score masking and V; invalid and tail slots remain -1.
            int key     = __shfl(tile_key, row);
            auto fetchk = [&](int j) {
                int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
                ld(kd, off, sm + (j % 4) * 2048 + w * 512);
            };
            CF sc[4];
#    pragma unroll
            for (int k = 0; k < 4; k++) du_fill_fragment(sc[k], 0.f);
#    pragma unroll
            for (int j = 0; j < 3; j++) fetchk(j);
#    pragma unroll
            for (int j = 0; j < D / 32; j++) {
                const int rem = D / 32 - 1 - j;
                waitn(min(2, rem));
                if (j + 3 < D / 32) fetchk(j + 3);  // The preceding barrier releases the previous ring slot.
                // The LDS swizzle only uses bits 6..8 of the element index, and every
                // k step adds 512 elements (a multiple of 64), so the swizzle result is
                // identical for all k. Hoist one per-lane base address and let the k
                // loop use immediate offsets instead of recomputing the whole address
                // for every read (VALU was this kernel's top pipe).
                const int kb_raw = (lane & 15) * 32 + (lane >> 4) * 8;
                const int kbase  = kb_raw ^ ((kb_raw >> 6) << 3);
#    pragma unroll
                for (int k = 0; k < 4; k++) {
                    using U4 = unsigned int __attribute__((ext_vector_type(4)));
                    U4 v     = *(const U4*)(sm + (j % 4) * 2048 + kbase + 512 * k);
                    BC b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                    du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
                }
            }

            bar();
            float nm = m;
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    bool slot_valid;
                    if constexpr (MASK16)
                        slot_valid = (valid16 >> (g + 4 * z)) & 1u;
                    else {
                        const int ix = __shfl(tile_key, k * 16 + g + 4 * z);
                        slot_valid   = ix >= 0 && ix < S;
                    }
                    sc[k].x[z] = slot_valid ? sc[k].x[z] * scale : -INFINITY;
                    nm         = fmaxf(nm, sc[k].x[z]);
                }
            }
            nm         = fmaxf(nm, __shfl_xor(nm, 16));
            nm         = fmaxf(nm, __shfl_xor(nm, 32));
            float corr = l > 0 ? hip_dsa_numeric::softmax_exp(m - nm) : 0, sum = 0;
            // Transpose the 4x4 probability fragment within each head's four lanes.
            // This removes the shared-memory round trip and its two CTA barriers.
            AF pa[4];
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned short eb[4];
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    float e  = sc[k].x[z] == -INFINITY ? 0 : hip_dsa_numeric::softmax_exp(sc[k].x[z] - nm);
                    sum     += e;
                    eb[z]    = bf16_rne_bits(e);
                }
                unsigned a  = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
                unsigned b  = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
                unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                if (g & 2)
                    lo = other;
                else
                    hi = other;
                ((unsigned*)&pa[k].x[0])[0] = lo;
                ((unsigned*)&pa[k].x[0])[1] = hi;
            }
            sum += __shfl_xor(sum, 16);
            sum += __shfl_xor(sum, 32);
            l    = l * corr + sum;
            m    = nm;
            // The host dispatch requires an indexer prefix aligned to 64 keys.
            if (base < IK) {
                mi = m;
                il = l;
            }
#    pragma unroll
            // Packed FP32 multiplies preserve independent per-element rounding.
            // Pair adjacent elements within each accumulator fragment; no reduction
            // order changes, extra BF16 conversion, or cross-head/query operations.
            for (int j = 0; j < 32; j++) {
#    pragma unroll
                for (int z = 0; z < 4; z += 2) {
                    float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                    float2 c = {corr, corr}, result;
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                    acc[j].x[z]     = result.x;
                    acc[j].x[z + 1] = result.y;
                }
            }
            int vk[4];
#    pragma unroll
            for (int k = 0; k < 4; k++) { vk[k] = __shfl(tile_key, k * 16 + lane / 4); }
#    pragma unroll
            for (int k = 0; k < 4; k++) asm volatile("" : "+v"(vk[k])::"memory");
            auto fetchv = [&](int j) {
                int k = j % 4, c = j / 4, ix = vk[k];
                int off = (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
                ld(kd, off, sm + (j % 4) * 2048 + w * 512);
            };
#    pragma unroll
            for (int j = 0; j < 3; j++) fetchv(j);
#    pragma unroll
            for (int j = 0; j < 16; j++) {
                const int rem = 15 - j;
                waitn(min(2, rem));
                if (j + 3 < 16) fetchv(j + 3);
                // Keep V address lifetimes within this pipeline stage.
                int vl = lane;
                asm volatile("" : "+v"(vl));
#    pragma unroll
                for (int dc = 0; dc < 4; dc++) {
                    auto vp = (__attribute__((address_space(3))) __fp16*)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                    auto v  = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
                    BR b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    du_mma_sync(acc[(j / 4) * 8 + dc * 2], pa[j % 4], b0, acc[(j / 4) * 8 + dc * 2]);
                    du_mma_sync(acc[(j / 4) * 8 + dc * 2 + 1], pa[j % 4], b1, acc[(j / 4) * 8 + dc * 2 + 1]);
                }
            }
            bar();
        }
        {
            float sk = sink ? sink[h] : -INFINITY, factor = 0;
            if (isnan(sk) || isnan(l))
                factor = NAN;
            else if (!(isinf(sk) && sk > 0) && l > 0) {
                float mm = fmaxf(m, sk), c = hip_dsa_numeric::softmax_exp(m - mm);
                factor = c / (l * c + ((sk > -INFINITY) ? hip_dsa_numeric::softmax_exp(sk - mm) : 0.f) + 1e-30f);
            }
            // Exchange already-rounded BF16 pairs across the four lanes of each head.
            // This gives each lane eight adjacent outputs for one aligned 128-bit store.
#    pragma unroll
            for (int j = 0; j < 16; j++) {
                unsigned v[4], x[4], y[4];
#    pragma unroll
                for (int z = 0; z < 4; z++)
                    v[z] = hip_dsa_numeric::bf16_pair(acc[j * 2].x[z] * factor, acc[j * 2 + 1].x[z] * factor);
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(v[z ^ 1], 16);
                    x[z]                = ((g ^ z) & 1) ? peer : v[z];
                }
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(x[z ^ 2], 32);
                    y[z]                = ((g ^ z) & 2) ? peer : x[z];
                }
                using Store = unsigned __attribute__((ext_vector_type(4)));
                __builtin_nontemporal_store((Store){y[0], y[1], y[2], y[3]},
                                            (Store*)(out + ((size_t)t * H + h) * 512 + j * 32 + g * 8));
            }
            if (g == 0) {
                if (mx) mx[(size_t)t * H + h] = m;
                lse[(size_t)t * H + h] = isnan(l) ? NAN : (l > 0 ? m + logf(l) : -INFINITY);
                if (li) {
                    float a = il > 0 ? mi + logf(il) : -INFINITY, b = fmaxf(a, sk);
                    li[(size_t)t * H + h] =
                        isnan(sk) ? NAN
                                  : (b == -INFINITY ? -INFINITY
                                                    : (isinf(b) ? b
                                                                : b + logf(hip_dsa_numeric::softmax_exp(a - b) +
                                                                           hip_dsa_numeric::softmax_exp(sk - b))));
                }
            }
        }
    }
}
__global__ __launch_bounds__(256, 1) static void h64_tail256_long_rows(const bf* q, const bf* kv, const float* sink,
                                                                       const int* idx, const int* lens, bf* out,
                                                                       float* mx, float* lse, float* li, int T, int H,
                                                                       int S, int K, int IK, float scale) {
    __shared__ bf sm[8192];  // 4 slots: three loads ahead, one barrier per consumer
    if (tail256_is_short(idx, lens, K, S)) return;
    {
        constexpr int D       = 512;
        constexpr bool MASK16 = false;

        const int t = blockIdx.x, hb = blockIdx.y * 64, lane = threadIdx.x & 63,
                  w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15, g = lane >> 4,
                  h     = hb + w * 16 + r;
        const int valid = lens ? max(0, min(K, lens[t])) : K;

        const unsigned long long ka = (unsigned long long)kv;
        const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
        AF qf[D / 16];
        // Adjacent NN32 Q fragments occupy one aligned 16-byte vector.
        // Load the pair together; preserve every BF16 bit and the MMAC order.
        using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            QVec v = *(const QVec*)(q + ((size_t)t * H + h) * D + j * 32 + g * 8);
            asm volatile("" : "+v"(v)::"memory");
            *(unsigned long long*)&qf[j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
        CF acc[32];
#    pragma unroll
        for (int j = 0; j < 32; j++) du_fill_fragment(acc[j], 0.f);
        float m = -INFINITY, l = 0, mi = -INFINITY, il = 0;
        for (int base = 0; base < valid; base += 64) {
            // Every wave examines the same 64 keys, so skipping an empty tile is
            // CTA-uniform.
            const int tile_pos                  = base + lane;
            const int tile_key                  = tile_pos < valid ? idx[(size_t)t * K + tile_pos] : -1;
            const unsigned long long valid_mask = MASK16 ? __ballot(tile_key >= 0 && tile_key < S) : 0;
            if constexpr (MASK16) {
                if (!valid_mask) continue;
            } else if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S)))
                continue;
            const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32, col = unsw % 32;
            // Every lane already holds one of this query's 64 tile indices.
            // Reuse it for K, score masking and V; invalid and tail slots remain -1.
            int key     = __shfl(tile_key, row);
            auto fetchk = [&](int j) {
                int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
                ld(kd, off, sm + (j % 4) * 2048 + w * 512);
            };
            CF sc[4];
#    pragma unroll
            for (int k = 0; k < 4; k++) du_fill_fragment(sc[k], 0.f);
#    pragma unroll
            for (int j = 0; j < 3; j++) fetchk(j);
#    pragma unroll
            for (int j = 0; j < D / 32; j++) {
                const int rem = D / 32 - 1 - j;
                waitn(min(2, rem));
                if (j + 3 < D / 32) fetchk(j + 3);  // The preceding barrier releases the previous ring slot.
                // The LDS swizzle only uses bits 6..8 of the element index, and every
                // k step adds 512 elements (a multiple of 64), so the swizzle result is
                // identical for all k. Hoist one per-lane base address and let the k
                // loop use immediate offsets instead of recomputing the whole address
                // for every read (VALU was this kernel's top pipe).
                const int kb_raw = (lane & 15) * 32 + (lane >> 4) * 8;
                const int kbase  = kb_raw ^ ((kb_raw >> 6) << 3);
#    pragma unroll
                for (int k = 0; k < 4; k++) {
                    using U4 = unsigned int __attribute__((ext_vector_type(4)));
                    U4 v     = *(const U4*)(sm + (j % 4) * 2048 + kbase + 512 * k);
                    BC b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                    du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
                }
            }

            bar();
            float nm = m;
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    bool slot_valid;
                    if constexpr (MASK16)
                        slot_valid = (valid16 >> (g + 4 * z)) & 1u;
                    else {
                        const int ix = __shfl(tile_key, k * 16 + g + 4 * z);
                        slot_valid   = ix >= 0 && ix < S;
                    }
                    sc[k].x[z] = slot_valid ? sc[k].x[z] * scale : -INFINITY;
                    nm         = fmaxf(nm, sc[k].x[z]);
                }
            }
            nm         = fmaxf(nm, __shfl_xor(nm, 16));
            nm         = fmaxf(nm, __shfl_xor(nm, 32));
            float corr = l > 0 ? hip_dsa_numeric::softmax_exp(m - nm) : 0, sum = 0;
            // Transpose the 4x4 probability fragment within each head's four lanes.
            // This removes the shared-memory round trip and its two CTA barriers.
            AF pa[4];
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned short eb[4];
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    float e  = sc[k].x[z] == -INFINITY ? 0 : hip_dsa_numeric::softmax_exp(sc[k].x[z] - nm);
                    sum     += e;
                    eb[z]    = bf16_rne_bits(e);
                }
                unsigned a  = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
                unsigned b  = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
                unsigned ap = __shfl_xor(a, 16), bp = __shfl_xor(b, 16);
                unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
                unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
                unsigned other = __shfl_xor((g & 2) ? lo : hi, 32);
                if (g & 2)
                    lo = other;
                else
                    hi = other;
                ((unsigned*)&pa[k].x[0])[0] = lo;
                ((unsigned*)&pa[k].x[0])[1] = hi;
            }
            sum += __shfl_xor(sum, 16);
            sum += __shfl_xor(sum, 32);
            l    = l * corr + sum;
            m    = nm;
            // The host dispatch requires an indexer prefix aligned to 64 keys.
            if (base < IK) {
                mi = m;
                il = l;
            }
#    pragma unroll
            // Packed FP32 multiplies preserve independent per-element rounding.
            // Pair adjacent elements within each accumulator fragment; no reduction
            // order changes, extra BF16 conversion, or cross-head/query operations.
            for (int j = 0; j < 32; j++) {
#    pragma unroll
                for (int z = 0; z < 4; z += 2) {
                    float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                    float2 c = {corr, corr}, result;
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                    acc[j].x[z]     = result.x;
                    acc[j].x[z + 1] = result.y;
                }
            }
            int vk[4];
#    pragma unroll
            for (int k = 0; k < 4; k++) { vk[k] = __shfl(tile_key, k * 16 + lane / 4); }
#    pragma unroll
            for (int k = 0; k < 4; k++) asm volatile("" : "+v"(vk[k])::"memory");
            auto fetchv = [&](int j) {
                int k = j % 4, c = j / 4, ix = vk[k];
                int off = (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
                ld(kd, off, sm + (j % 4) * 2048 + w * 512);
            };
#    pragma unroll
            for (int j = 0; j < 3; j++) fetchv(j);
#    pragma unroll
            for (int j = 0; j < 16; j++) {
                const int rem = 15 - j;
                waitn(min(2, rem));
                if (j + 3 < 16) fetchv(j + 3);
                // Keep V address lifetimes within this pipeline stage.
                int vl = lane;
                asm volatile("" : "+v"(vl));
#    pragma unroll
                for (int dc = 0; dc < 4; dc++) {
                    auto vp = (__attribute__((address_space(3))) __fp16*)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                    auto v  = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
                    BR b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    du_mma_sync(acc[(j / 4) * 8 + dc * 2], pa[j % 4], b0, acc[(j / 4) * 8 + dc * 2]);
                    du_mma_sync(acc[(j / 4) * 8 + dc * 2 + 1], pa[j % 4], b1, acc[(j / 4) * 8 + dc * 2 + 1]);
                }
            }
            bar();
        }
        {
            float sk = sink ? sink[h] : -INFINITY, factor = 0;
            if (isnan(sk) || isnan(l))
                factor = NAN;
            else if (!(isinf(sk) && sk > 0) && l > 0) {
                float mm = fmaxf(m, sk), c = hip_dsa_numeric::softmax_exp(m - mm);
                factor = c / (l * c + ((sk > -INFINITY) ? hip_dsa_numeric::softmax_exp(sk - mm) : 0.f) + 1e-30f);
            }
            // Exchange already-rounded BF16 pairs across the four lanes of each head.
            // This gives each lane eight adjacent outputs for one aligned 128-bit store.
#    pragma unroll
            for (int j = 0; j < 16; j++) {
                unsigned v[4], x[4], y[4];
#    pragma unroll
                for (int z = 0; z < 4; z++)
                    v[z] = hip_dsa_numeric::bf16_pair(acc[j * 2].x[z] * factor, acc[j * 2 + 1].x[z] * factor);
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(v[z ^ 1], 16);
                    x[z]                = ((g ^ z) & 1) ? peer : v[z];
                }
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(x[z ^ 2], 32);
                    y[z]                = ((g ^ z) & 2) ? peer : x[z];
                }
                using Store = unsigned __attribute__((ext_vector_type(4)));
                __builtin_nontemporal_store((Store){y[0], y[1], y[2], y[3]},
                                            (Store*)(out + ((size_t)t * H + h) * 512 + j * 32 + g * 8));
            }
            if (g == 0) {
                if (mx) mx[(size_t)t * H + h] = m;
                lse[(size_t)t * H + h] = isnan(l) ? NAN : (l > 0 ? m + logf(l) : -INFINITY);
                if (li) {
                    float a = il > 0 ? mi + logf(il) : -INFINITY, b = fmaxf(a, sk);
                    li[(size_t)t * H + h] =
                        isnan(sk) ? NAN
                                  : (b == -INFINITY ? -INFINITY
                                                    : (isinf(b) ? b
                                                                : b + logf(hip_dsa_numeric::softmax_exp(a - b) +
                                                                           hip_dsa_numeric::softmax_exp(sk - b))));
                }
            }
        }
    }
}
__global__ void forward_check_finite_flags(const uint16_t* kv, int* flags, int n, float scale) {
    unsigned bad = !isfinite(scale);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        bad |= (kv[i] & 0x7f80u) == 0x7f80u;
    const int wave_bad = __any(bad);
    if ((threadIdx.x & 63) == 0) flags[blockIdx.x * 4 + (threadIdx.x >> 6)] = wave_bad;
}
// Plain physical-H64 D576 specialization. Numerical reuse requires a
// per-query exact positive-zero/sink proof and finite KV/scale flags.
#    if defined(__gfx938__) && __clang_major__ >= 22
#        define DSA_BOUNDED_EXP_PAIR mla_bounded_exp_pair<PairedPV>
#    else
#        define DSA_BOUNDED_EXP_PAIR mla_exp_pair
#    endif
template<bool QK_ZERO, bool PV_COPY, bool PairedPV = false>
__global__ __launch_bounds__(256, 1) void h64_duplicate576(const bf* q, const bf* kv, const float* sink, const int* idx,
                                                           const int* lens, bf* out, float* lse, int T, int S, int K,
                                                           float scale, int* flags) {
    constexpr int D = 576, H = 64;

#    if defined(__gfx938__) && __clang_major__ >= 22
    // Start the trailing queries first on the fixed long-context PairedPV shape.
    const int t = PairedPV ? T - 1 - (int)blockIdx.x : (int)blockIdx.x;
#    else
    const int t = blockIdx.x;
#    endif
    const int hb = 0, lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15,
              g = lane >> 4, h = hb + w * 16 + r;
    const int valid = lens ? max(0, min(K, lens[t])) : K;
#    if defined(__gfx938__) && __clang_major__ >= 22
    // Keep the PairedPV corrections outside the two value staging slots.
    constexpr int correction_elements = PairedPV ? 64 * sizeof(float) / sizeof(bf) : 0;
#    else
    constexpr int correction_elements = 0;
#    endif
    __shared__ __align__(16) bf sm[8192 + 2048 + correction_elements];
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    auto swap16                 = [&](auto value) {
        int bits = __builtin_bit_cast(int, value);
        bits     = __builtin_amdgcn_ds_swizzle(bits, 0x401F);
        return __builtin_bit_cast(decltype(value), bits);
    };
#    if defined(__gfx938__) && __clang_major__ >= 22
    auto lane_position = []() {
        unsigned result;
        asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\t" "v_mbcnt_hi_u32_b32 %0, -1, %0" : "=&v"(result));
        return result;
    };
#    endif
    AF qf[(D - 32) / 16];
    // Adjacent NN32 Q fragments occupy one aligned 16-byte vector.
    // Load the pair together; preserve every BF16 bit and the MMAC order.
    using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
    for (int j = 0; j < D / 32; j++) {
        QVec v;
        const unsigned long long qa = (unsigned long long)(q + ((size_t)t * H + hb) * D);
        const QVec qdesc = {(unsigned)qa, (unsigned)(qa >> 32) | ((D * 2) << 16) | 0x40000000u, 64u, 0x00020000u};
        using B8         = __bf16 __attribute__((ext_vector_type(8)));
        union {
            B8 b;
            QVec u;
        } loaded;
        loaded.b = __builtin_amdgcn_buffer_load_dwordx4(qdesc, w * 16 + r, (j * 32 + g * 8) * 2, false, false);
        v        = loaded.u;
        if (j == D / 32 - 1)
            ((QVec*)(sm + 8192))[threadIdx.x] = v;
        else {
            *(unsigned long long*)&qf[j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
    }
    bool duplicate = false;
    if constexpr (QK_ZERO || PV_COPY) {
        if (threadIdx.x == 0) *(int*)sm = 0;
        bar();
        if (w >= 2) {
            unsigned bad = __float_as_uint(sink[w * 16 + r]) != 0xff800000u;
#    pragma unroll
            for (int j = 0; j < (D - 32) / 16; j++) {
                const unsigned* p  = (const unsigned*)&qf[j].x[0];
                bad               |= p[0] | p[1];
            }
            const QVec raw_tail  = ((const QVec*)(sm + 8192))[threadIdx.x];
            bad                 |= raw_tail[0] | raw_tail[1] | raw_tail[2] | raw_tail[3];
            const int wave_bad   = __any(bad);
            if (wave_bad && lane == 0) atomicOr((int*)sm, 1);
        }
        bar();
        duplicate = __builtin_amdgcn_readfirstlane(*(volatile int*)sm) == 0;
        if (duplicate) {
            unsigned bad = 0;
#    pragma unroll
            for (int i = lane; i < 512; i += 64)
                bad |= __hip_atomic_load(flags + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            duplicate = !__any(bad);
        }
        bar();  // Release shared proof flag before original K staging can reuse LDS.
    }
    CF acc[32];
#    pragma unroll
    for (int j = 0; j < 32; j++) du_fill_fragment(acc[j], 0.f);
    float m = -INFINITY, l = 0;
    unsigned long long row_nan_lanes = 0;
    int prefetched_key               = lane < valid ? idx[(size_t)t * K + lane] : -1;
    for (int base = 0; base < valid; base += 64) {
        // Every wave examines the same 64 keys, so skipping an empty tile is
        // CTA-uniform.
        const int tile_pos = base + lane;
        int tile_key       = prefetched_key;
        asm volatile("" : "+v"(tile_key)::"memory");
        const int next_pos = base + 64 + lane;
        prefetched_key     = next_pos < valid ? idx[(size_t)t * K + next_pos] : -1;
        // Keep future index load before the three original K-ring preloads.
        asm volatile("" ::: "memory");
        if (!__builtin_amdgcn_readfirstlane(__any(tile_key >= 0 && tile_key < S))) continue;
        int gather_lane = lane;
#    if defined(__gfx938__) && __clang_major__ >= 22
        if constexpr (PairedPV) gather_lane = lane_position();
#    endif
        const int flat = gather_lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32,
                  col = unsw % 32;
        // Every lane already holds one of this query's 64 tile indices.
        // Reuse it for K, score masking and V; invalid and tail slots remain -1.
        int key = __shfl(tile_key, row);
#    if defined(__gfx938__) && __clang_major__ >= 22
        const unsigned key_base = (unsigned)key < (unsigned)S ? (unsigned)key * (D * 2u) + col * 2u : 0x80000000u;
#    endif
        auto fetchk = [&](int j) {
            bf* dst = sm + (j % 4) * 2048 + w * 512;
#    if defined(__gfx938__) && __clang_major__ >= 22
            if constexpr (PairedPV) {
                // Each ring turn has a common vector base. The destination is
                // compensated for the same immediate added by the gfx938 MLS.
                const unsigned offset      = key_base + (j / 4) * 256u;
                const unsigned immediate   = (j % 4) * 64u;
                const unsigned destination = (unsigned)(size_t)dst - immediate;
                asm volatile(
                    "s_mov_b32 m0, %1\n\ts_nop 0\n\t" "buffer_load_dwordx4 %0, %2, 0 offen offset:%3 lds" ::"v"(offset),
                    "s"(destination),
                    "s"(kd),
                    "n"(immediate)
                    : "m0", "memory");
            } else
#    endif
            {
                const int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
                ld(kd, off, dst);
            }
        };
        CF sc[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) du_fill_fragment(sc[k], 0.f);
#    pragma unroll
        for (int j = 0; j < 3; j++) fetchk(j);
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            // Three gathers are initially in flight. Complete the oldest before
            // each consume; the CTA barrier also releases the previous ring slot.
            // The fourth slot accepts the next gather without overwriting a slot
            // another wave can still be reading. Drain the remaining transfers
            // at the end of the tile.
            const int rem = D / 32 - 1 - j;
            waitn(min(2, rem));
            if (j + 3 < D / 32) fetchk(j + 3);  // Slot j+3 is free after the preceding barrier.
            // The LDS swizzle only uses bits 6..8 of the element index, and every
            // k step adds 512 elements (a multiple of 64), so the swizzle result is
            // identical for all k. Hoist one per-lane base address and let the k
            // loop use immediate offsets instead of recomputing the whole address
            // for every read (VALU was this kernel's top pipe).
            const int kb_raw = (lane & 15) * 32 + (lane >> 4) * 8;
            const int kbase  = kb_raw ^ ((kb_raw >> 6) << 3);
            if (!QK_ZERO || !duplicate || w < 2) {
                AF qtail0, qtail1;
                if (j == D / 32 - 1) {
                    int query_lane = threadIdx.x;
#    if defined(__gfx938__) && __clang_major__ >= 22
                    if constexpr (PairedPV) query_lane = w * 64 + lane_position();
#    endif
                    const QVec tail                    = ((const QVec*)(sm + 8192))[query_lane];
                    *(unsigned long long*)&qtail0.x[0] = ((const unsigned long long*)&tail)[0];
                    *(unsigned long long*)&qtail1.x[0] = ((const unsigned long long*)&tail)[1];
                }
#    if defined(__gfx938__) && __clang_major__ >= 22
                QVec staged_keys[4];
                const unsigned key_address = (unsigned)(size_t)(sm + kbase);
#        pragma unroll
                for (int k = 0; k < 4; ++k) {
                    asm volatile("ds_read_b128 %0, %1 offset:%2"
                                 : "=v"(staged_keys[k])
                                 : "v"(key_address), "n"(((j % 4) * 2048 + 512 * k) * 2)
                                 : "memory");
                }
#    endif
#    pragma unroll
                for (int k = 0; k < 4; ++k) {
#    if defined(__gfx938__) && __clang_major__ >= 22
                    QVec v = staged_keys[k];
                    asm volatile("s_waitcnt lgkmcnt(%1)" : "+v"(v) : "n"(3 - k) : "memory");
#    else
                    QVec v = *(const QVec*)(sm + (j % 4) * 2048 + kbase + 512 * k);
#    endif
                    BC b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                    *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                    if (j == D / 32 - 1) {
                        du_mma_sync(sc[k], qtail0, b0, sc[k]);
                        du_mma_sync(sc[k], qtail1, b1, sc[k]);
                    } else {
                        du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                        du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
                    }
                }
            }
        }

        bar();
        float nm = m;
#    if defined(__gfx938__) && __clang_major__ >= 22
        // Keep the ballot local to score masking so that its scalar registers
        // are available for scheduling the QK ring.
        asm volatile("" : "+v"(tile_key)::"memory");
        const unsigned long long valid_slots = __ballot((unsigned)tile_key < (unsigned)S);
#    endif
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    if defined(__gfx938__) && __clang_major__ >= 22
            // Each lane's four score slots are four bits apart in this 16-key group.
            const unsigned group_slots = (unsigned)(valid_slots >> (16 * k)) >> g;
#    endif
#    pragma unroll
            for (int z = 0; z < 4; z++) {
#    if defined(__gfx938__) && __clang_major__ >= 22
                const bool slot_valid = (group_slots >> (4 * z)) & 1u;
#    else
                const int ix          = __shfl(tile_key, k * 16 + g + 4 * z);
                const bool slot_valid = ix >= 0 && ix < S;
#    endif
                sc[k].x[z] = slot_valid ? sc[k].x[z] * scale : -INFINITY;
#    if defined(__gfx938__) && __clang_major__ >= 22
                if constexpr (PairedPV) {
                    if (z & 1) {
                        // An unordered comparison detects NaN in either masked score.
                        row_nan_lanes |= __ballot(__builtin_isunordered(sc[k].x[z - 1], sc[k].x[z]));
                    }
                } else
#    endif
                {
                    row_nan_lanes |= __ballot(isnan(sc[k].x[z]));
                }
                nm = fmaxf(nm, sc[k].x[z]);
            }
        }
#    if defined(__gfx938__) && __clang_major__ >= 22
        // All 64 lanes participate in each of these fixed cross-half swaps.
        int cross_half_address = 0;
        if constexpr (PairedPV) cross_half_address = (lane_position() ^ 32) * sizeof(int);
#    endif
        auto swap32 = [&](auto value) {
#    if defined(__gfx938__) && __clang_major__ >= 22
            if constexpr (PairedPV) {
                const int bits = __builtin_bit_cast(int, value);
                return __builtin_bit_cast(decltype(value), __builtin_amdgcn_ds_bpermute(cross_half_address, bits));
            }
#    endif
            return __shfl_xor(value, 32);
        };
        nm         = fmaxf(nm, swap16(nm));
        nm         = fmaxf(nm, swap32(nm));
        float corr = l > 0 ? hip_dsa_numeric::softmax_exp(m - nm) : 0, sum = 0;
        // Transpose the 4x4 probability fragment within each head's four lanes.
        // This removes the shared-memory round trip and its two CTA barriers.
        AF pa[4];
#    if defined(__gfx938__) && __clang_major__ >= 22
        unsigned probability_selector;
        float probability_shift;
        if constexpr (PairedPV) {
            // A -Inf maximum means scores are -Inf or NaN. Subtract zero
            // so -Inf scores still yield the exact zero probability.
            probability_shift = nm == -INFINITY ? 0.f : nm;
            // Select adjacent BF16 keys from the two XOR16 peers in key order.
            asm volatile("v_bfe_i32 %0, %1, 4, 1\n\t"
                   "v_and_b32_e32 %0, 0x06060606, %0\n\t"
                   "v_xor_b32_e32 %0, 0x05040100, %0"
                   : "=v"(probability_selector) : "v"(lane));
        }
#    endif
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned short eb[4];
#    if defined(__gfx938__) && __clang_major__ >= 22
            unsigned packed_prob[2];
#    endif
// nm includes every score and the prior running maximum. Thus each
// difference is nonpositive or NaN, including infinite-score inputs.
// Pair independent FP32 exp arithmetic; keep the original sum order.
#    pragma unroll
            for (int z = 0; z < 4; z += 2) {
#    if defined(__gfx938__)
                // ExistingcompletezeroQ/finiteKV-scaleproof: validupper score-nm
                // is signedzero and exactexp=1. Original-invalidscore maskstaysbelow.
                mla_f2 ex;
#        if __clang_major__ >= 22
                if constexpr (PairedPV) {
                    // Raise the native exp2 input by 32. The intermediate stays
                    // normal whenever the final FP32 result can be nonzero.
                    const float log2_e      = __uint_as_float(0x3fb8aa3bu);
                    const mla_f2 delta      = {sc[k].x[z] - probability_shift, sc[k].x[z + 1] - probability_shift};
                    const mla_f2 scaled     = mla_pk_fma(delta, (mla_f2){log2_e, log2_e}, (mla_f2){32.f, 32.f});
                    const mla_f2 native_exp = {__builtin_amdgcn_exp2f(scaled[0]), __builtin_amdgcn_exp2f(scaled[1])};
                    ex                      = mla_pk_mul(native_exp, (mla_f2){0x1p-32f, 0x1p-32f});
                    // In a zero-Q wave, the exact ±0 delta produces 1 via exp2(32).
                } else
#        endif
                {
                    ex = (QK_ZERO && duplicate && w >= 2)
                             ? (mla_f2){1.f, 1.f}
                             : DSA_BOUNDED_EXP_PAIR((mla_f2){sc[k].x[z] - nm, sc[k].x[z + 1] - nm});
                }
#    else
                const mla_f2 ex = DSA_BOUNDED_EXP_PAIR((mla_f2){sc[k].x[z] - nm, sc[k].x[z + 1] - nm});
#    endif
                float e0 = ex[0], e1 = ex[1];
#    if defined(__gfx938__) && __clang_major__ >= 22
                if constexpr (!PairedPV)
#    endif
                {
                    e0 = sc[k].x[z] == -INFINITY ? 0.f : e0;
                    e1 = sc[k].x[z + 1] == -INFINITY ? 0.f : e1;
                }
                sum += e0;
                sum += e1;
#    if defined(__gfx938__) && __clang_major__ >= 22
                if constexpr (PairedPV) {
                    packed_prob[z / 2] = hip_dsa_numeric::bf16_pair(e0, e1);
                } else
#    endif
                {
                    eb[z]     = bf16_rne_bits(e0);
                    eb[z + 1] = bf16_rne_bits(e1);
                }
            }
#    if defined(__gfx938__) && __clang_major__ >= 22
            if constexpr (PairedPV) {
                const unsigned a = packed_prob[0], b = packed_prob[1];
                const unsigned lo = __builtin_amdgcn_perm(swap16(a), a, probability_selector);
                const unsigned hi = __builtin_amdgcn_perm(swap16(b), b, probability_selector);
                // Publish the packed probabilities in the existing PV lane order.
                const int probability_element = k * 1024 + w * 256 + (g & 1) * 64 + r * 4 + (g >> 1) * 2;
                const unsigned address        = (unsigned)(size_t)(sm + probability_element);
                asm volatile("ds_write2_b32 %0, %1, %2 offset0:0 offset1:64" ::"v"(address), "v"(lo), "v"(hi)
                             : "memory");
                continue;
            }
#    endif
            unsigned a  = unsigned(eb[0]) | (unsigned(eb[1]) << 16);
            unsigned b  = unsigned(eb[2]) | (unsigned(eb[3]) << 16);
            unsigned ap = swap16(a), bp = swap16(b);
            unsigned lo    = (g & 1) ? (ap >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (ap << 16);
            unsigned hi    = (g & 1) ? (bp >> 16) | (b & 0xffff0000u) : (b & 0xffffu) | (bp << 16);
            unsigned other = swap32((g & 2) ? lo : hi);
            if (g & 2)
                lo = other;
            else
                hi = other;
            ((unsigned*)&pa[k].x[0])[0] = lo;
            ((unsigned*)&pa[k].x[0])[1] = hi;
        }
        sum += swap16(sum);
        sum += swap32(sum);
        l    = l * corr + sum;
        m    = nm;
#    if defined(__gfx938__) && __clang_major__ >= 22
        if constexpr (PairedPV) {
            // Each 128-column PV wave reads all four head groups for one key group.
            const auto* probabilities = reinterpret_cast<const unsigned long long*>(sm);
            auto* corrections         = reinterpret_cast<float*>(sm + 8192 + 2048);
            if (g == 0) {
                // This branch only contains lanes 0 through 15.
                unsigned correction_lane;
                asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(correction_lane));
                corrections[w * 16 + correction_lane] = corr;
            }
            bar();

            unsigned value_offset[4];
            const unsigned lane_column_bytes = (w * 128 + lane % 4 * 8) * 2u;
#        pragma unroll
            for (int key_group = 0; key_group < 4; ++key_group) {
                const unsigned value_key = __shfl(tile_key, key_group * 16 + lane / 4);
                // The descriptor has a 2 GiB bound. The invalid base stays out of
                // bounds after adding any of the four nonnegative column immediates.
                const unsigned byte_offset = value_key * (D * 2u) + lane_column_bytes;
                value_offset[key_group]    = value_key < (unsigned)S ? byte_offset : 0x80000000u;
            }
            auto fetch_value = [&](int step) {
                const unsigned destination = (unsigned)(size_t)(sm + 4096 + (step % 2) * 2048 + w * 512);
                const unsigned offset      = value_offset[step / 4];
                // gfx938 adds the instruction offset to the destination as well.
                const unsigned column_bytes = (step % 4) * 64u;
                asm volatile(
                    "s_mov_b32 m0, %1\n\ts_nop 0\n\t" "buffer_load_dwordx4 %0, %2, 0 offen offset:%3 lds" ::"v"(offset),
                    "s"(destination - column_bytes),
                    "s"(kd),
                    "n"(column_bytes)
                    : "m0", "memory");
            };
            fetch_value(0);
            fetch_value(1);
            float head_corr[4];
#        pragma unroll
            for (int head_group = 0; head_group < 4; ++head_group)
                head_corr[head_group] = corrections[head_group * 16 + r];
#        pragma unroll
            for (int head_group = 0; head_group < 4; ++head_group) {
#        pragma unroll
                for (int fragment = 0; fragment < 8; ++fragment) {
                    auto& output = acc[head_group * 8 + fragment];
#        pragma unroll
                    for (int element = 0; element < 4; element += 2) {
                        const float2 pair       = {output.x[element], output.x[element + 1]};
                        const float2 correction = {head_corr[head_group], head_corr[head_group]};
                        float2 product;
                        asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(product) : "v"(pair), "v"(correction));
                        output.x[element]     = product.x;
                        output.x[element + 1] = product.y;
                    }
                }
            }
#        pragma unroll
            for (int key_group = 0; key_group < 4; ++key_group) {
                AF head_probability[4];
#        pragma unroll
                for (int head_group = 0; head_group < 4; ++head_group) {
                    const auto bits = probabilities[key_group * 256 + head_group * 64 + lane];
                    __builtin_memcpy(head_probability[head_group].x, &bits, sizeof(bits));
                }
                const auto value_address = [&](int step) {
                    return (unsigned)(size_t)(sm + 4096 + (step % 2) * 2048 + w * 512 + lane * 8);
                };
                QVec words;
                asm volatile(
                    "s_waitcnt vmcnt(1)\n\t" "ds_read_m32x16_b16_alt %0, %1"
                    : "=v"(words)
                    : "v"(value_address(0))
                    : "memory");
#        pragma unroll
                for (int column = 0; column < 4; ++column) {
                    const int step = key_group * 4 + column;
                    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(words)::"memory");
                    if (step + 2 < 16) fetch_value(step + 2);

                    using Half = unsigned int __attribute__((ext_vector_type(2)));
                    BR first;
                    Half second_words;
                    __builtin_memcpy(first.x, &words, sizeof(second_words));
                    __builtin_memcpy(&second_words,
                                     reinterpret_cast<const char*>(&words) + sizeof(second_words),
                                     sizeof(second_words));
#        pragma unroll
                    for (int head_group = 0; head_group < 4; ++head_group) {
                        auto& left = acc[head_group * 8 + column * 2];
                        du_mma_sync(left, head_probability[head_group], first, left);
                    }
                    if (column + 1 < 4) {
                        // Read the next matrix fragment after the left MMACs. The right
                        // MMACs can issue while its LDS read is outstanding.
                        QVec next;
                        asm volatile(
                            "s_waitcnt vmcnt(%3)\n\t" "ds_read_m32x16_b16_alt %0, %2"
                            : "=&v"(next), "+v"(second_words)
                            : "v"(value_address(step + 1)),
                              "n"(step + 2 < 16 ? 1 : 0),
                              "v"(acc[column * 2].x[0]),
                              "v"(acc[8 + column * 2].x[0]),
                              "v"(acc[16 + column * 2].x[0]),
                              "v"(acc[24 + column * 2].x[0])
                            : "memory");
                        words = next;
                    }
                    BR second;
                    __builtin_memcpy(second.x, &second_words, sizeof(second_words));
#        pragma unroll
                    for (int head_group = 0; head_group < 4; ++head_group) {
                        auto& right = acc[head_group * 8 + column * 2 + 1];
                        du_mma_sync(right, head_probability[head_group], second, right);
                    }
                    asm volatile("" ::"v"(acc[column * 2 + 1].x[0]),
                                 "v"(acc[8 + column * 2 + 1].x[0]),
                                 "v"(acc[16 + column * 2 + 1].x[0]),
                                 "v"(acc[24 + column * 2 + 1].x[0])
                                 : "memory");
                }
            }
        } else
#    endif
        {
#    if !defined(__gfx938__)
#        pragma unroll
            // Packed FP32 multiplies preserve independent per-element rounding.
            // Pair adjacent elements within each accumulator fragment; no reduction
            // order changes, extra BF16 conversion, or cross-head/query operations.
            for (int j = 0; j < 32; j++) {
#        pragma unroll
                for (int z = 0; z < 4; z += 2) {
                    float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                    float2 c = {corr, corr}, result;
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                    acc[j].x[z]     = result.x;
                    acc[j].x[z + 1] = result.y;
                }
            }
#    endif
            int vk[4];
#    pragma unroll
            for (int k = 0; k < 4; k++) { vk[k] = __shfl(tile_key, k * 16 + lane / 4); }
#    pragma unroll
            for (int k = 0; k < 4; k++) asm volatile("" : "+v"(vk[k])::"memory");
            auto fetchv = [&](int j) {
                int k = j % 4, c = j / 4, ix = vk[k];
                int off = (ix >= 0 && ix < S) ? ix * (D * 2) + (c * 128 + w * 32 + lane % 4 * 8) * 2 : -1;
                ld(kd, off, sm + (j % 4) * 2048 + w * 512);
            };
#    if defined(__gfx938__)
            // Retain the original V address path and overlap V0 with FP32 rescale.
            fetchv(0);
#        pragma unroll
            // Packed FP32 multiplies preserve independent per-element rounding.
            // Pair adjacent elements within each accumulator fragment; no reduction
            // order changes, extra BF16 conversion, or cross-head/query operations.
            for (int j = 0; j < 32; j++) {
#        pragma unroll
                for (int z = 0; z < 4; z += 2) {
                    float2 x = {acc[j].x[z], acc[j].x[z + 1]};
                    float2 c = {corr, corr}, result;
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(c));
                    acc[j].x[z]     = result.x;
                    acc[j].x[z + 1] = result.y;
                }
            }
#        pragma unroll
            for (int j = 1; j < 3; j++) fetchv(j);
#    else
#        pragma unroll
            for (int j = 0; j < 3; j++) fetchv(j);
#    endif
#    pragma unroll
            for (int j = 0; j < 16; j++) {
                const int rem = 15 - j;
                waitn(min(2, rem));
                if (j + 3 < 16) fetchv(j + 3);
                if (!PV_COPY || !duplicate || w != 3) {
                    // Keep V address lifetimes within this pipeline stage.
                    int vl = lane;
                    asm volatile("" : "+v"(vl));
#    if defined(__gfx938__) && __clang_major__ >= 22
                    constexpr int value_batch_size = 2;
                    QVec staged_values[value_batch_size];
                    const unsigned value_address = (unsigned)(size_t)(sm + vl * 8);
#    endif
#    pragma unroll
                    for (int dc = 0; dc < 4; ++dc) {
#    if defined(__gfx938__) && __clang_major__ >= 22
                        if (dc % value_batch_size == 0) {
#        pragma unroll
                            for (int k = 0; k < value_batch_size; ++k) {
                                asm volatile("ds_read_m32x16_b16_alt %0, %1 offset:%2"
                                             : "=v"(staged_values[k])
                                             : "v"(value_address), "n"(((j % 4) * 2048 + (dc + k) * 512) * 2)
                                             : "memory");
                            }
                        }
                        QVec v = staged_values[dc % value_batch_size];
                        asm volatile("s_waitcnt lgkmcnt(%1)"
                                     : "+v"(v)
                                     : "n"(value_batch_size - 1 - dc % value_batch_size)
                                     : "memory");
#    else
                        auto vp = (__attribute__((address_space(3))) __fp16*)(sm + (j % 4) * 2048 + dc * 512 + vl * 8);
                        auto v  = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
#    endif
                        BR b0, b1;
                        *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                        *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
                        du_mma_sync(acc[(j / 4) * 8 + dc * 2], pa[j % 4], b0, acc[(j / 4) * 8 + dc * 2]);
                        du_mma_sync(acc[(j / 4) * 8 + dc * 2 + 1], pa[j % 4], b1, acc[(j / 4) * 8 + dc * 2 + 1]);
                    }
                }
            }
        }
        bar();
    }
#    if defined(__gfx938__) && __clang_major__ >= 22
    if constexpr (PairedPV) {
        // Compute softmax normalization in the original head owners and share it
        // with the four disjoint output-column owners.
        const float sk = sink ? sink[h] : -INFINITY;
        float factor   = 0.f;
        if (isnan(sk) || isnan(l)) {
            factor = NAN;
        } else if (!(isinf(sk) && sk > 0) && l > 0) {
            const float mm = fmaxf(m, sk);
            const float c  = hip_dsa_numeric::softmax_exp(m - mm);
            factor         = c / (l * c + ((sk > -INFINITY) ? hip_dsa_numeric::softmax_exp(sk - mm) : 0.f) + 1e-30f);
        }
        // The correction slot stays outside the four drained 4 KiB wave slices.
        auto* factors = reinterpret_cast<float*>(sm + 8192 + 2048);
        if (g == 0) factors[w * 16 + r] = factor;
        bar();
        using Store                 = unsigned __attribute__((ext_vector_type(4)));
        using Pair                  = unsigned __attribute__((ext_vector_type(2)));
        const unsigned wave_address = (unsigned)(size_t)sm + w * 4096;
#        pragma unroll
        for (int head_group = 0; head_group < 4; ++head_group) {
            const int head            = head_group * 16 + r;
            const float output_factor = factors[head];
#        pragma unroll
            for (int column = 0; column < 4; ++column) {
                const int fragment = head_group * 8 + 2 * column;
                Store values;
#        pragma unroll
                for (int z = 0; z < 4; ++z)
                    values[z] = hip_dsa_numeric::bf16_pair(acc[fragment].x[z] * output_factor,
                                                           acc[fragment + 1].x[z] * output_factor);
                const unsigned address = wave_address + column * 1024 + lane * 16;
                asm volatile("ds_write_b128 %0, %1" ::"v"(address), "v"(values) : "memory");
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#        pragma unroll
            for (int column = 0; column < 4; ++column) {
                Pair low, high;
                const unsigned address = wave_address + column * 1024 + r * 16 + g * 4;
                asm volatile("ds_read2_b32 %0, %2 offset0:0 offset1:64\n\t"
                     "ds_read2_b32 %1, %2 offset0:128 offset1:192\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     : "=&v"(low), "=v"(high) : "v"(address) : "memory");
                const Store packed = {low[0], low[1], high[0], high[1]};
                __builtin_nontemporal_store(
                    packed, (Store*)(out + ((size_t)t * H + head) * 512 + w * 128 + column * 32 + g * 8));
            }
        }
    } else
#    endif
    {
        const bool receiver = PV_COPY && duplicate && w == 3;
        if (!receiver) {
            float sk = sink ? sink[h] : -INFINITY, factor = 0;
#    if defined(__gfx936__)
            if (isnan(sk) || isnan(l) || sk == INFINITY)
                factor = K > 0 ? NAN : 0.f;
            else if (l > 0) {
#    else
            if (isnan(sk) || isnan(l))
                factor = NAN;
            else if (!(isinf(sk) && sk > 0) && l > 0) {
#    endif
                float mm = fmaxf(m, sk), c = hip_dsa_numeric::softmax_exp(m - mm);
                factor = c / (l * c + ((sk > -INFINITY) ? hip_dsa_numeric::softmax_exp(sk - mm) : 0.f) + 1e-30f);
            }
            // Exchange already-rounded BF16 pairs across the four lanes of each head.
            // This gives each lane eight adjacent outputs for one aligned 128-bit store.
#    pragma unroll
            for (int j = 0; j < 16; j++) {
                unsigned v[4], x[4], y[4];
#    pragma unroll
                for (int z = 0; z < 4; z++)
                    v[z] = hip_dsa_numeric::bf16_pair(acc[j * 2].x[z] * factor, acc[j * 2 + 1].x[z] * factor);
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(v[z ^ 1], 16);
                    x[z]                = ((g ^ z) & 1) ? peer : v[z];
                }
#    pragma unroll
                for (int z = 0; z < 4; z++) {
                    const unsigned peer = __shfl_xor(x[z ^ 2], 32);
                    y[z]                = ((g ^ z) & 2) ? peer : x[z];
                }
                using Store        = unsigned __attribute__((ext_vector_type(4)));
                const Store packed = {y[0], y[1], y[2], y[3]};
                if constexpr (PV_COPY) {
                    if (duplicate && w == 2) {
                        // 16 columns x64 lanes x16B =16KiB, within the existing arena.
                        *((Store*)sm + j * 64 + lane) = packed;
                        asm volatile("" ::: "memory");
                    }
                }
                __builtin_nontemporal_store(packed, (Store*)(out + ((size_t)t * H + h) * 512 + j * 32 + g * 8));
            }
        }
        if constexpr (PV_COPY) {
            if (duplicate) {
                // Original final PV bar retired every old reader before wave2 writes.
                // Publish its already-rounded output to the matching wave3 lane.
                bar();
                if (w == 3) {
                    using Store = unsigned __attribute__((ext_vector_type(4)));
#    pragma unroll
                    for (int j = 0; j < 16; j++) {
                        Store packed = *((const Store*)sm + j * 64 + lane);
                        asm volatile("" : "+v"(packed)::"memory");
                        __builtin_nontemporal_store(packed, (Store*)(out + ((size_t)t * H + h) * 512 + j * 32 + g * 8));
                    }
                }
            }
        }
    }
    unsigned long long head_nan  = row_nan_lanes | (row_nan_lanes >> 16);
    head_nan                    |= head_nan >> 32;
    if (g == 0)
        lse[(size_t)t * H + h] =
            ((head_nan >> r) & 1) ? NAN
                                  : (m == INFINITY ? INFINITY : (isnan(l) ? NAN : (l > 0 ? m + logf(l) : -INFINITY)));
}
#    undef DSA_BOUNDED_EXP_PAIR

#else
__global__ void forward_check_finite_flags(const uint16_t*, int*, int, float) {}
template<bool QK_ZERO, bool PV_COPY, bool PairedPV = false>
__global__ void h64_duplicate576(const bf*, const bf*, const float*, const int*, const int*, bf*, float*, int, int, int,
                                 float, int*) {}
template<int TOPK, int STRIDE = TOPK, bool HoistAddress = false, bool LdsOutputTranspose = false>
__global__ static void h64_short_two_pass(const bf*, const bf*, const float*, const int*, const int*, bf*, float*,
                                          float*, int, int, float) {}

template<int D, bool MASK16 = false, bool PARTIAL_HEADS = false, int NT = 256, bool FLASH_FAST = false,
         bool KEEP_BOUNDED_EXP = false, bool FULL_TILE_SCORES = false, bool REUSE_TAIL = false, bool CoherentK = false,
         bool PairedV = false, int FwdSchedule = 0, bool SmallHeadTail = false, bool KCacheSwizzle = true,
         bool LegacyPartial = false>
__global__ void h64(const bf*, const bf*, const float*, const int*, const int*, bf*, float*, float*, float*, int, int,
                    int, int, int, float) {}
__global__ static void h64_tail160(const bf*, const bf*, const float*, const int*, const int*, bf*, float*, float*,
                                   float*, int, int, int, int, int, float) {}
__global__ static void h64_tail256(const bf*, const bf*, const float*, const int*, const int*, bf*, float*, float*,
                                   float*, int, int, int, int, int, float) {}
__global__ static void h64_tail256_long_rows(const bf*, const bf*, const float*, const int*, const int*, bf*, float*,
                                             float*, float*, int, int, int, int, int, float) {}
#endif
}  // namespace hip_dsa_mla64

// Forward launchers. Shared device templates are instantiated only when used.

template<class Implementation, int ND, int TOPK>
static bool launch_sparse_attn_mla64(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                                     const int* topk_idxs, const int* topk_length, void* out, float* max_logits,
                                     float* lse, float* lse_indexer, int indexer_topk, int T, int H, int D, int T_kv,
                                     int topk, float softmax_scale);
template<class Implementation, int ND, int TOPK>
static bool launch_sparse_attn_fwd_fused(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                                         const int* topk_idxs, void* out, float* lse, const int* topk_length, int T,
                                         int H, int D, int D_v, int T_kv, int topk, float softmax_scale) {
    if constexpr (!Implementation::kFused) {
        return launch_sparse_attn_mla64<Implementation, ND, TOPK>(stream,
                                                                  q,
                                                                  kv,
                                                                  attn_sink,
                                                                  topk_idxs,
                                                                  topk_length,
                                                                  out,
                                                                  nullptr,
                                                                  lse,
                                                                  nullptr,
                                                                  topk,
                                                                  T,
                                                                  H,
                                                                  D,
                                                                  T_kv,
                                                                  topk,
                                                                  softmax_scale);
    } else {
        const int max_lds     = dsa_shared_memory_limit();
        const int KLD         = D + 8;
        const int SAF_NT      = 1;
        const bool tile_index = (D == 512 || D == 576) && (topk == 1024 || topk == 2048 || (D == 512 && topk == 1152));
        const int idx_slots   = tile_index ? 32 : topk;
        size_t shm            = (size_t)(16 * SAF_NT) * KLD * 2 + (size_t)idx_slots * 4 + 4 * SAF_NT * 16 * 16 * 2;

        dim3 grid(T, (H + SAF_HBLK - 1) / SAF_HBLK);
// TOPK > 0 instantiations are much faster (compile-time topk/D); fall
// back to the runtime-topk kernel for other topk values.
#define SAF_LAUNCH(ND, NT)                                     \
    hipLaunchKernelGGL((sparse_attn_fwd_fused_kernel<ND, NT>), \
                       grid,                                   \
                       SAF_THREADS,                            \
                       shm,                                    \
                       stream,                                 \
                       (const bf16*)q,                         \
                       (const bf16*)kv,                        \
                       attn_sink,                              \
                       topk_idxs,                              \
                       topk_length,                            \
                       (bf16*)out,                             \
                       lse,                                    \
                       T,                                      \
                       H,                                      \
                       D,                                      \
                       D_v,                                    \
                       T_kv,                                   \
                       topk,                                   \
                       softmax_scale)
#define SAF_LAUNCH_T(ND, NT, TOPK)                                   \
    hipLaunchKernelGGL((sparse_attn_fwd_fused_kernel<ND, NT, TOPK>), \
                       grid,                                         \
                       SAF_THREADS,                                  \
                       shm,                                          \
                       stream,                                       \
                       (const bf16*)q,                               \
                       (const bf16*)kv,                              \
                       attn_sink,                                    \
                       topk_idxs,                                    \
                       topk_length,                                  \
                       (bf16*)out,                                   \
                       lse,                                          \
                       T,                                            \
                       H,                                            \
                       D,                                            \
                       D_v,                                          \
                       T_kv,                                         \
                       topk,                                         \
                       softmax_scale)
        SAF_LAUNCH_T(ND, SAF_NT, TOPK);
#undef SAF_LAUNCH
#undef SAF_LAUNCH_T
        {
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                             "bf16_sparse_attn_fwd HIP call failed: %s",
                             hipGetErrorString(status));
            }
        }
        return true;
    }
}

/**
 * Sparse attention forward with indexer statistics
 *
 * Single-launch fused sparse-attention forward with the DSv4 indexer
 * variant (functionally equivalent to FlashMLA's ``flash_mla_sparse_fwd``
 * with ``indexer_topk > 0``, but implemented purely with the hip_dsa MMAC
 * kernels so the CSA path no longer needs the FlashMLA indexer ABI):
 *
 *   S = Q@K^T (fp32), P = softmax([S, sink]), out = P@V
 *   max_logits : max over the valid KV scores (no sink)
 *   lse        : KV-only logsumexp over ALL topk entries
 *   lse_indexer: logsumexp over the FIRST ``indexer_topk`` entries of
 *                topk_idxs (the indexer/compress portion), merged with the
 *                attention sink: log(exp(lse_idx) + exp(sink)).
 *
 * The kernel is a copy of ``sparse_attn_fwd_fused_kernel``
 * (above in this file) with the indexer-region online stats and the two
 * extra outputs added; the grid / LDS / MMAC structure is identical.
 */

typedef uint16_t bf16;

__device__ __forceinline__ static uint16_t safi_float_to_bf16(float f) { return hip_dsa_numeric::bf16_rne(f); }

#if FTRAIN_DSA_SUPPORTED_DEVICE

using namespace du::dumma;
typedef __hip_bfloat16 hbf16;

// TOPK > 0: topk is a compile-time constant (the inner loops, LDS strides
// and MMAC chains are then fully unrolled / strength-reduced; runtime shape
// params cost ~5x here).  TOPK == 0: runtime topk fallback.  D is always
// ND*16.  indexer_topk is a runtime parameter: the extra per-tile indexer
// stats only cost a few flops, so keeping it runtime avoids doubling the
// template-instantiation count.
template<int ND, int NT, int TOPK = 0, int INDEXER_TOPK = 0, bool TILE_INDEX = false>
__global__ static void __launch_bounds__(SAF_THREADS, 1)
    sparse_attn_fwd_indexer_fused_kernel(const bf16* __restrict__ q,           // (T, H, D)
                                         const bf16* __restrict__ kv,          // (T_kv, D)
                                         const float* __restrict__ attn_sink,  // (H,)
                                         const int* __restrict__ idxs,         // (T, topk)
                                         const int* __restrict__ topk_length,  // (T,) or NULL
                                         bf16* __restrict__ out,               // (T, H, D_v)
                                         float* __restrict__ max_logits,       // (T, H) KV-only max logit (no sink)
                                         float* __restrict__ lse,              // (T, H)
                                         float* __restrict__ lse_indexer,  // (T, H) indexer-region LSE (sink-merged)
                                         int indexer_topk, int T, int H, int D_rt, int D_v_rt, int T_kv, int topk_rt,
                                         float softmax_scale) {
    // All public launchers guarantee 512 value channels, including D=576 QK.
    // A static bound keeps the PV accumulator in registers.
    constexpr int D_v = 512;
    (void)D_v_rt;
    constexpr int D              = ND * 16;                      // compile-time head dim
    const int topk               = (TOPK > 0) ? TOPK : topk_rt;  // folds to a constant for TOPK > 0
    const int indexer_topk_bound = (INDEXER_TOPK > 0) ? INDEXER_TOPK : indexer_topk;
    (void)D_rt;
    const int t    = blockIdx.x;
    const int hb   = blockIdx.y * SAF_HBLK;
    const int lane = threadIdx.x & 63;
    // D576 benefits from scalar wave ownership; D512 retains its measured mapping.
    const int warp     = (ND == 36 && NT == 1) ? __builtin_amdgcn_readfirstlane(threadIdx.x >> 6)
                                               : threadIdx.x >> 6;  // 0..7 (SAF_HBLK/16)
    const int r0       = warp * 16;
    const int h        = hb + r0 + (lane & 15);
    const bool lane_ok = (h < H);
    const int QLD = D + 8, KLD = D + 8;
    constexpr int nd = ND;
    const int g      = lane >> 4;

    extern __shared__ char smem_raw[];
    hbf16* k_lds = (hbf16*)smem_raw;  // (16*NT) keys x KLD (NT 16-key tiles)
    int* idx_lds = (int*)(k_lds + 16 * NT * KLD);
    // Production D=512 shapes use two tiny ping-pong index tiles instead of
    // keeping the complete 640/1152-entry row in LDS.  The compact hot set
    // permits a direct global->LDS transfer for the next tile and avoids an
    // intermediate VGPR payload plus LDS write instruction.
    const int idx_slots = TILE_INDEX ? 2 * 16 * NT : topk;
    hbf16* p_lds        = (hbf16*)(idx_lds + idx_slots);  // 4 warps x 256 bf16

    int n_valid_t = topk;
    if (topk_length != NULL) {
        int tl = topk_length[t];
        if (tl < n_valid_t) n_valid_t = tl > 0 ? tl : 0;
    }

    if constexpr (TILE_INDEX) {
        for (int i = threadIdx.x; i < 16 * NT; i += SAF_THREADS)
            idx_lds[i] = (i < topk) ? idxs[(size_t)t * topk + i] : -1;
    } else {
        for (int i = threadIdx.x; i < topk; i += SAF_THREADS) idx_lds[i] = idxs[(size_t)t * topk + i];
    }
    // idx_lds is read by the first K-gather below; without a barrier the
    // gather can race ahead and see uninitialized LDS (idx 0 for every slot).
    __syncthreads();

    DUFragment<accumulator, 16, 16, 16, float> outacc[ND];
#    pragma unroll
    for (int dc = 0; dc < ND; dc++) du_fill_fragment(outacc[dc], 0.0f);

    float sink_val = -INFINITY;
    float m        = -INFINITY;
    float l        = 0.0f;
    // KV-only max logit (max_logits) + online stats over the indexer
    // region (the first ``indexer_topk`` entries of idxs, lse_indexer).
    float m_kv  = -INFINITY;
    float m_idx = -INFINITY;
    float l_idx = 0.0f;
    if (lane_ok) { sink_val = attn_sink[h]; }

    const int hq = hb + r0;  // first global Q row of this warp
    // Cache this warp's Q rows (16 heads x D) in registers once per block
    // instead of re-loading the same fragment from global every 16-key
    // round (Q was ~89% of VMEM_RD instructions in the dsv4_pro profile).
    hbf16 qreg[ND][4];
    if (hq < H) {
        const int qrow_h   = hq + (lane & 15);
        const int qrow     = qrow_h < H ? qrow_h : (H - 1);
        const hbf16* qbase = (const hbf16*)(q + ((size_t)t * H + qrow) * D);
#    pragma unroll
        for (int kk = 0; kk < ND; kk++) {
            *(uint64_t*)&qreg[kk][0] = *(const uint64_t*)(qbase + kk * 16 + ((lane >> 4) << 2));
            if (qrow_h >= H) qreg[kk][0] = qreg[kk][1] = qreg[kk][2] = qreg[kk][3] = hbf16(0);
        }
    } else {
#    pragma unroll
        for (int kk = 0; kk < ND; kk++) qreg[kk][0] = qreg[kk][1] = qreg[kk][2] = qreg[kk][3] = hbf16(0);
    }
    // Use the same gfx938 direct global->LDS gather as sparse_attn_fwd.
    // Each active lane transfers one aligned 16-byte KV chunk directly into
    // LDS, avoiding the intermediate VGPR payload and the following ds_write.
    // D=576 needs 72 chunks per row and therefore keeps the cooperative
    // vector-load fallback because one wave only has 64 lanes.
    typedef int v4i __attribute__((ext_vector_type(4)));
    const uint64_t kv_addr = (uint64_t)kv;
    v4i kv_desc;
    kv_desc[0]              = (int)(uint32_t)(kv_addr & 0xffffffffu);
    kv_desc[1]              = (int)((uint32_t)(kv_addr >> 32) | 0x40000000u);
    kv_desc[2]              = (int)0x80000000u;
    kv_desc[3]              = (int)0x00020000u;
    const uint64_t idx_addr = (uint64_t)idxs;
    v4i idx_desc;
    idx_desc[0]      = (int)(uint32_t)(idx_addr & 0xffffffffu);
    idx_desc[1]      = (int)((uint32_t)(idx_addr >> 32) | 0x40000000u);
    idx_desc[2]      = (int)0x80000000u;
    idx_desc[3]      = (int)0x00020000u;
    const int ntiles = (topk + 15) >> 4;

    auto gather_tile = [&](int kt0, const int ck[NT], int ck_tot, int tile_idx_base, hbf16* region) {
        if constexpr (NT == 1 && (ND == 32 || ND == 36)) {
            // Batch all four LDS index reads before any global-to-LDS copy,
            // preventing each next index read from draining the prior gather.
            int keys[4];
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                const int n = warp + j * 4;
                keys[j]     = n < ck_tot ? idx_lds[TILE_INDEX ? (tile_idx_base + n) : kt0 * 16 + n] : -1;
            }
            asm volatile("" ::"v"(keys[0]), "v"(keys[1]), "v"(keys[2]), "v"(keys[3]) : "memory");
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                const int n = warp + j * 4;
                if (n < ck_tot) {
                    const int idx    = keys[j];
                    const bool valid = idx >= 0 && idx < T_kv && kt0 * 16 + n < n_valid_t;
#    pragma unroll
                    for (int dc = 0; dc < D; dc += 512) {
                        if (dc + lane * 8 < D) {
                            if (valid) {
                                __builtin_amdgcn_raw_buffer_load_lds(
                                    kv_desc,
                                    (__attribute__((address_space(3))) int*)(region + n * KLD + dc),
                                    16,
                                    idx * (D * 2) + dc * 2 + lane * 16,
                                    0,
                                    0,
                                    0);
                            } else {
                                uint64_t* dst = (uint64_t*)(region + n * KLD + dc + lane * 8);
                                dst[0] = dst[1] = 0;
                            }
                        }
                    }
                }
            }
        } else {
            constexpr int CHUNKS = D / 8;
            if constexpr (CHUNKS <= 64) {
                // m0/LDS destination is wave-uniform, so one wave stages one KV
                // row at a time while its lanes cover the row's 16-byte chunks.
                for (int n = warp; n < ck_tot; n += 4) {
                    int ti = 0, rem = n;
#    pragma unroll
                    for (int i = 0; i < NT; i++) {
                        if (rem < ck[i]) break;
                        rem -= ck[i];
                        ti++;
                    }
                    const int gidx     = (kt0 + ti) * 16 + rem;
                    const int idx_slot = TILE_INDEX ? tile_idx_base + ti * 16 + rem : gidx;
                    int idx            = idx_lds[idx_slot];
                    const bool valid   = gidx < n_valid_t && idx >= 0 && idx < T_kv;
                    if (lane < CHUNKS) {
                        if (valid) {
                            __builtin_amdgcn_raw_buffer_load_lds(
                                kv_desc,
                                (__attribute__((address_space(3))) int*)(region + (size_t)n * KLD),
                                16,
                                idx * (D * 2) + lane * 16,
                                0,
                                0,
                                0);
                        } else {
                            uint64_t* dst = (uint64_t*)(region + (size_t)n * KLD + lane * 8);
                            dst[0] = dst[1] = 0;
                        }
                    }
                }
            } else {
                for (int n = warp; n < ck_tot; n += 4) {
                    int ti = 0, rem = n;
#    pragma unroll
                    for (int i = 0; i < NT; i++) {
                        if (rem < ck[i]) break;
                        rem -= ck[i];
                        ti++;
                    }
                    const int gidx     = (kt0 + ti) * 16 + rem;
                    const int idx_slot = TILE_INDEX ? tile_idx_base + ti * 16 + rem : gidx;
                    int idx            = idx_lds[idx_slot];
                    const bool valid   = gidx < n_valid_t && idx >= 0 && idx < T_kv;
#    pragma unroll
                    for (int dc = 0; dc < D; dc += 512) {
                        if (dc + lane * 8 < D) {
                            if (valid) {
                                __builtin_amdgcn_raw_buffer_load_lds(
                                    kv_desc,
                                    (__attribute__((address_space(3))) int*)(region + n * KLD + dc),
                                    16,
                                    idx * (D * 2) + dc * 2 + lane * 16,
                                    0,
                                    0,
                                    0);
                            } else {
                                uint64_t* dst = (uint64_t*)(region + n * KLD + dc + lane * 8);
                                dst[0] = dst[1] = 0;
                            }
                        }
                    }
                }
            }
        }
        if (ck_tot < 16 * NT) {
            for (int u = threadIdx.x; u < (16 * NT) * KLD; u += SAF_THREADS) {
                if (u / KLD >= ck_tot) region[u] = hbf16(0);
            }
        }
    };

    for (int kt = 0; kt < ntiles; kt += NT) {
        int ck[NT];
        int ck_tot = 0;
#    pragma unroll
        for (int i = 0; i < NT; i++) {
            int c   = topk - (kt + i) * 16;
            ck[i]   = (c > 16) ? 16 : (c < 0 ? 0 : c);
            ck_tot += ck[i];
        }

        const int tile_idx_base = TILE_INDEX ? ((kt / NT) & 1) * (16 * NT) : 0;
        // Keep the online-softmax loop and index pipeline unchanged. An entirely masked tile needs neither a K gather
        // nor QK/PV MMAC. A loop-level continue inhibits accumulator scalarization on DTK and spills hundreds of
        // registers on the D=512 path. Compact index tiles keep the large-K path below the LDS and register-pressure
        // threshold. Reuse a ballot for D512 softmax; D576 retains its original predicates to avoid register spills.
        constexpr bool REUSE_MASK = ND == 32 && NT == 1 && TILE_INDEX;
        unsigned key_mask         = 0;
        bool matrix_active        = true;
        if constexpr (REUSE_MASK || (ND == 36 && NT == 1 && TILE_INDEX)) {
            const int col = kt * 16 + (lane & 15);
            const int key = col < n_valid_t ? idx_lds[tile_idx_base + (lane & 15)] : -1;
            if constexpr (REUSE_MASK) {
                key_mask      = (unsigned)__ballot(key >= 0 && key < T_kv) & 0xffffu;
                matrix_active = key_mask != 0;
            } else {
                matrix_active = __builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv));
            }
        }
        if (matrix_active) gather_tile(kt, ck, ck_tot, tile_idx_base, k_lds);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        const hbf16* kbase = k_lds;

        // Queue the next compact index tile directly into the alternate LDS
        // slot.  gfx938 conservatively resolves this LDS transfer before the
        // following LDS reads, but it is still cheaper than a VGPR round trip.
        if constexpr (TILE_INDEX) {
            const int next_col = (kt + NT) * 16;
            if (warp == 0 && next_col < topk && lane < 16 * NT) {
                const int next_base = tile_idx_base ^ (16 * NT);
                __builtin_amdgcn_raw_buffer_load_lds(idx_desc,
                                                     (__attribute__((address_space(3))) int*)(idx_lds + next_base),
                                                     4,
                                                     (int)(((size_t)t * topk + next_col) * 4) + lane * 4,
                                                     0,
                                                     0,
                                                     0);
            }
        }

        // S tiles (16 heads x 16 keys) via MMAC over D; NT chains interleave.
        DUFragment<accumulator, 16, 16, 16, float> acc[NT];
#    pragma unroll
        for (int i = 0; i < NT; i++) du_fill_fragment(acc[i], 0.0f);
        if (hq < H && matrix_active) {
            for (int kk = 0; kk < ND; kk++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
                *(uint64_t*)&a.x[0] = *(const uint64_t*)&qreg[kk][0];
#    pragma unroll
                for (int i = 0; i < NT; i++) {
                    if (ck[i] > 0) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr;
                        int koff = 0;
#    pragma unroll
                        for (int j = 0; j < i; j++) koff += ck[j];
                        du_load_matrix_sync(bfr, kbase + (size_t)koff * KLD + kk * 16, KLD);
                        du_mma_sync(acc[i], a, bfr, acc[i]);
                    }
                }
            }
        }

// Per-tile online-softmax epilogues: P tiles staged in LDS; when a
// later tile in this round raises the max, the earlier staged P tiles
// are rescaled in LDS so the P@V pass uses exp(S - m_new).
#    pragma unroll
        for (int i = 0; i < NT; i++) {
            if (ck[i] > 0) {
                const int c0 = (kt + i) * 16 + g;
                const int c1 = c0 + 4, c2 = c0 + 8, c3 = c0 + 12;
                const int epi_idx_base = TILE_INDEX ? tile_idx_base + i * 16 : (kt + i) * 16;
                const bool ok0         = REUSE_MASK ? ((key_mask >> (g + 0)) & 1u)
                                                    : ((c0 < n_valid_t) && (idx_lds[epi_idx_base + g] >= 0) &&
                                               (idx_lds[epi_idx_base + g] < T_kv));
                const bool ok1         = REUSE_MASK ? ((key_mask >> (g + 4)) & 1u)
                                                    : ((c1 < n_valid_t) && (idx_lds[epi_idx_base + g + 4] >= 0) &&
                                               (idx_lds[epi_idx_base + g + 4] < T_kv));
                const bool ok2         = REUSE_MASK ? ((key_mask >> (g + 8)) & 1u)
                                                    : ((c2 < n_valid_t) && (idx_lds[epi_idx_base + g + 8] >= 0) &&
                                               (idx_lds[epi_idx_base + g + 8] < T_kv));
                const bool ok3         = REUSE_MASK ? ((key_mask >> (g + 12)) & 1u)
                                                    : ((c3 < n_valid_t) && (idx_lds[epi_idx_base + g + 12] >= 0) &&
                                               (idx_lds[epi_idx_base + g + 12] < T_kv));
                // Phantom heads (h >= H): -inf scores so they never win the
                // max and their e = 0 (no pollution of the group reduction).
                const float s0 = lane_ok ? acc[i].x[0] * softmax_scale : -INFINITY;
                const float s1 = lane_ok ? acc[i].x[1] * softmax_scale : -INFINITY;
                const float s2 = lane_ok ? acc[i].x[2] * softmax_scale : -INFINITY;
                const float s3 = lane_ok ? acc[i].x[3] * softmax_scale : -INFINITY;
                float tmax     = -INFINITY;
                if (ok0) tmax = fmaxf(tmax, s0);
                if (ok1) tmax = fmaxf(tmax, s1);
                if (ok2) tmax = fmaxf(tmax, s2);
                if (ok3) tmax = fmaxf(tmax, s3);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 16));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 32));
                // KV-only max logit: max over the valid scores of this
                // tile, independent of the attention sink.
                m_kv = fmaxf(m_kv, tmax);
                // Indexer-region online softmax stats: only the entries
                // with key column < indexer_topk participate.
                // Before the indexer boundary the indexer prefix and the
                // KV prefix are identical. Reuse (m,l) after its update;
                // only a tile straddling the boundary needs separate stats.
                const bool full_indexer_tile = (kt + i + 1) * 16 <= indexer_topk_bound;
                if (!full_indexer_tile && (kt + i) * 16 < indexer_topk_bound) {
                    const bool ok_idx0 = ok0 && (c0 < indexer_topk_bound);
                    const bool ok_idx1 = ok1 && (c1 < indexer_topk_bound);
                    const bool ok_idx2 = ok2 && (c2 < indexer_topk_bound);
                    const bool ok_idx3 = ok3 && (c3 < indexer_topk_bound);
                    float tmax_idx     = -INFINITY;
                    if (ok_idx0) tmax_idx = fmaxf(tmax_idx, s0);
                    if (ok_idx1) tmax_idx = fmaxf(tmax_idx, s1);
                    if (ok_idx2) tmax_idx = fmaxf(tmax_idx, s2);
                    if (ok_idx3) tmax_idx = fmaxf(tmax_idx, s3);
                    tmax_idx = fmaxf(tmax_idx, __shfl_xor(tmax_idx, 16));
                    tmax_idx = fmaxf(tmax_idx, __shfl_xor(tmax_idx, 32));
                    if (tmax_idx > m_idx) {
                        l_idx *= expf(m_idx - tmax_idx);
                        m_idx  = tmax_idx;
                    }
                    const float e_idx0  = ok_idx0 ? expf(s0 - m_idx) : 0.0f;
                    const float e_idx1  = ok_idx1 ? expf(s1 - m_idx) : 0.0f;
                    const float e_idx2  = ok_idx2 ? expf(s2 - m_idx) : 0.0f;
                    const float e_idx3  = ok_idx3 ? expf(s3 - m_idx) : 0.0f;
                    float srow_idx      = e_idx0 + e_idx1 + e_idx2 + e_idx3;
                    srow_idx           += __shfl_xor(srow_idx, 16);
                    srow_idx           += __shfl_xor(srow_idx, 32);
                    l_idx              += srow_idx;
                }
                if (tmax > m) {
                    const float corr  = expf(m - tmax);
                    l                *= corr;
                    for (int dc = 0; dc < ND; dc++) {
                        if (dc * 16 >= D_v) continue;
                        outacc[dc].x[0] *= corr;
                        outacc[dc].x[1] *= corr;
                        outacc[dc].x[2] *= corr;
                        outacc[dc].x[3] *= corr;
                    }
                    m = tmax;
                    // Rescale this round's already-staged P tiles (j < i).
                    hbf16* pw0 = p_lds + (size_t)warp * (NT * 256);
#    pragma unroll
                    for (int j = 0; j < i; j++) {
                        const int pr           = (lane & 15) * 16 + g;
                        pw0[j * 256 + pr]      = __float2bfloat16(__bfloat162float(pw0[j * 256 + pr]) * corr);
                        pw0[j * 256 + pr + 4]  = __float2bfloat16(__bfloat162float(pw0[j * 256 + pr + 4]) * corr);
                        pw0[j * 256 + pr + 8]  = __float2bfloat16(__bfloat162float(pw0[j * 256 + pr + 8]) * corr);
                        pw0[j * 256 + pr + 12] = __float2bfloat16(__bfloat162float(pw0[j * 256 + pr + 12]) * corr);
                    }
                }
                const float e0  = (ok0 && lane_ok) ? expf(s0 - m) : 0.0f;
                const float e1  = (ok1 && lane_ok) ? expf(s1 - m) : 0.0f;
                const float e2  = (ok2 && lane_ok) ? expf(s2 - m) : 0.0f;
                const float e3  = (ok3 && lane_ok) ? expf(s3 - m) : 0.0f;
                float srow      = e0 + e1 + e2 + e3;
                srow           += __shfl_xor(srow, 16);
                srow           += __shfl_xor(srow, 32);
                l              += srow;
                if (full_indexer_tile) {
                    m_idx = m;
                    l_idx = l;
                }
                hbf16* pw                     = p_lds + (size_t)warp * (NT * 256) + i * 256;
                pw[(lane & 15) * 16 + g]      = __float2bfloat16(e0);
                pw[(lane & 15) * 16 + g + 4]  = __float2bfloat16(e1);
                pw[(lane & 15) * 16 + g + 8]  = __float2bfloat16(e2);
                pw[(lane & 15) * 16 + g + 12] = __float2bfloat16(e3);
            }
        }
        // No barrier here: each warp stages P in its own p_lds region and
        // only that warp reads it back, so the writes are warp-local.

        // QK uses all D channels; PV uses only V = K[..., :D_v].
        if (hq < H && matrix_active) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[NT];
#    pragma unroll
            for (int i = 0; i < NT; i++) {
                if (ck[i] > 0) du_load_matrix_sync(pa[i], p_lds + (size_t)warp * (NT * 256) + i * 256, 16);
            }
            // The normal DS matrix read preserves the public column order.
            // Four pending reads feed eight MMACs from the existing padded K
            // tile; global gather and online softmax stay unchanged.
            if (NT == 1 && (ND == 32 || ND == 36) && D_v == 512) {
                typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
                for (int dc = 0; dc < D_v / 16; dc += 8) {
                    mat4 packed[4];
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        const unsigned addr =
                            (unsigned)(size_t)(kbase + (dc + 2 * z) * 16 + (lane / 4) * KLD + (lane % 4) * 8);
                        asm volatile("ds_read_m32x16_b16 %0, %1" : "=v"(packed[z]) : "v"(addr) : "memory");
                    }
                    // Flash's 640-key specialization benefits from consuming
                    // each completed LDS read while the remaining reads run.
                    // Every read is retired before its two MMAC consumers;
                    // the last wait also drains LDS before buffer reuse.
                    if constexpr (TOPK != 640 || INDEXER_TOPK != 512) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                    for (int z = 0; z < 4; z++) {
                        if constexpr (TOPK == 640 && INDEXER_TOPK == 512) {
                            if (z == 0) asm volatile("s_waitcnt lgkmcnt(3)" ::: "memory");
                            if (z == 1) asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");
                            if (z == 2) asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
                            if (z == 3) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                        ((uint32_t*)&b0.x[0])[0] = packed[z][0];
                        ((uint32_t*)&b0.x[0])[1] = packed[z][1];
                        ((uint32_t*)&b1.x[0])[0] = packed[z][2];
                        ((uint32_t*)&b1.x[0])[1] = packed[z][3];
                        du_mma_sync(outacc[dc + 2 * z], pa[0], b0, outacc[dc + 2 * z]);
                        du_mma_sync(outacc[dc + 2 * z + 1], pa[0], b1, outacc[dc + 2 * z + 1]);
                    }
                }
            } else {
                for (int dc = 0; dc < ND; dc++) {
                    if (dc * 16 >= D_v) continue;
#    pragma unroll
                    for (int i = 0; i < NT; i++) {
                        if (ck[i] > 0) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bfr;
                            int koff = 0;
#    pragma unroll
                            for (int j = 0; j < i; j++) koff += ck[j];
                            du_load_matrix_sync(bfr, kbase + (size_t)koff * KLD + dc * 16, KLD);
                            du_mma_sync(outacc[dc], pa[i], bfr, outacc[dc]);
                        }
                    }
                }
            }
        }
        if constexpr (TILE_INDEX) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();  // protect k_lds and publish next round's indices
    }

    // ---- Finalize KV-only LSE, then merge the sink only into output. ----
    if (lane_ok) {
        float out_scale = 0.0f;
        if (sink_val != sink_val || l != l) {
            out_scale = NAN;
        } else if (isinf(sink_val) && sink_val > 0.0f) {
            out_scale = 0.0f;
        } else if (l > 0.0f) {
            const float merged_m  = fmaxf(m, sink_val);
            const float kv_corr   = expf(m - merged_m);
            const float sink_mass = (sink_val > -INFINITY) ? expf(sink_val - merged_m) : 0.0f;
            out_scale             = kv_corr / (l * kv_corr + sink_mass + 1e-30f);
        }
        bf16* orow = out + ((size_t)t * H + h) * D_v;
        for (int dc = 0; dc < ND; dc++) {
            if (dc * 16 >= D_v) continue;
            const int col  = dc * 16 + g;
            const float p0 = outacc[dc].x[0] * out_scale;
            const float p1 = outacc[dc].x[1] * out_scale;
            const float p2 = outacc[dc].x[2] * out_scale;
            const float p3 = outacc[dc].x[3] * out_scale;
            if (col < D_v) orow[col] = safi_float_to_bf16(p0);
            if (col + 4 < D_v) orow[col + 4] = safi_float_to_bf16(p1);
            if (col + 8 < D_v) orow[col + 8] = safi_float_to_bf16(p2);
            if (col + 12 < D_v) orow[col + 12] = safi_float_to_bf16(p3);
        }
        if ((lane >> 4) == 0) {
            if (l > 0.0f) {
                lse[(size_t)t * H + h] = m + logf(l);
            } else if (l != l) {
                lse[(size_t)t * H + h] = NAN;  // degenerate NaN input: keep NaN
            } else {
                lse[(size_t)t * H + h] = -INFINITY;
            }
            // max_logits: max over the valid KV scores (no sink);
            // -INFINITY when every KV entry of the row is invalid.
            max_logits[(size_t)t * H + h] = m_kv;
            // lse_indexer: logsumexp over the first ``indexer_topk``
            // entries, merged with the attention sink
            // (log(exp(lse_idx) + exp(sink)) — matches the
            // ``_dsa_fwd_hip_dsa_indexer`` replacement and the native
            // sink-softmax KL target).
            float lse_idx = -INFINITY;
            if (l_idx > 0.0f) {
                lse_idx = m_idx + logf(l_idx);
            } else if (l_idx != l_idx) {
                lse_idx = NAN;  // degenerate NaN input: keep NaN
            }
            if (sink_val > -INFINITY) {
                if (lse_idx != lse_idx) {
                    lse_idx = NAN;
                } else if (lse_idx > -INFINITY) {
                    lse_idx = fmaxf(lse_idx, sink_val) + log1pf(expf(-fabsf(lse_idx - sink_val)));
                } else {
                    lse_idx = sink_val;
                }
            }
            lse_indexer[(size_t)t * H + h] = lse_idx;
        }
    }
}

#else  // gfx906 / gfx926 / others: no MMAC intrinsics - never launched.

template<int ND, int NT, int TOPK = 0, int INDEXER_TOPK = 0, bool TILE_INDEX = false>
__global__ static void __launch_bounds__(SAF_THREADS, 1)
    sparse_attn_fwd_indexer_fused_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                         const float* __restrict__ attn_sink, const int* __restrict__ idxs,
                                         const int* __restrict__ topk_length, bf16* __restrict__ out,
                                         float* __restrict__ max_logits, float* __restrict__ lse,
                                         float* __restrict__ lse_indexer, int indexer_topk, int T, int H, int D_rt,
                                         int D_v, int T_kv, int topk_rt, float softmax_scale) {}

#endif  // supported gfx archs

template<class Implementation, int ND, int TOPK>
static bool launch_sparse_attn_mla64(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                                     const int* topk_idxs, const int* topk_length, void* out, float* max_logits,
                                     float* lse, float* lse_indexer, int indexer_topk, int T, int H, int D, int T_kv,
                                     int topk, float softmax_scale) {
#define MLA64_RUN(DIM, MASK)                            \
    hipLaunchKernelGGL((hip_dsa_mla64::h64<DIM, MASK>), \
                       dim3(T, H / 64),                 \
                       256,                             \
                       0,                               \
                       stream,                          \
                       (const hip_dsa_mla64::bf*)q,     \
                       (const hip_dsa_mla64::bf*)kv,    \
                       attn_sink,                       \
                       topk_idxs,                       \
                       topk_length,                     \
                       (hip_dsa_mla64::bf*)out,         \
                       max_logits,                      \
                       lse,                             \
                       lse_indexer,                     \
                       T,                               \
                       H,                               \
                       T_kv,                            \
                       topk,                            \
                       indexer_topk,                    \
                       softmax_scale)
#define MLA64_TAIL_RUN()                             \
    hipLaunchKernelGGL(hip_dsa_mla64::h64_tail160,   \
                       dim3(T, H / 64),              \
                       256,                          \
                       0,                            \
                       stream,                       \
                       (const hip_dsa_mla64::bf*)q,  \
                       (const hip_dsa_mla64::bf*)kv, \
                       attn_sink,                    \
                       topk_idxs,                    \
                       topk_length,                  \
                       (hip_dsa_mla64::bf*)out,      \
                       max_logits,                   \
                       lse,                          \
                       lse_indexer,                  \
                       T,                            \
                       H,                            \
                       T_kv,                         \
                       topk,                         \
                       indexer_topk,                 \
                       softmax_scale)
#define MLA64_TAIL256_RUN()                          \
    hipLaunchKernelGGL(hip_dsa_mla64::h64_tail256,   \
                       dim3(T, H / 64),              \
                       256,                          \
                       0,                            \
                       stream,                       \
                       (const hip_dsa_mla64::bf*)q,  \
                       (const hip_dsa_mla64::bf*)kv, \
                       attn_sink,                    \
                       topk_idxs,                    \
                       topk_length,                  \
                       (hip_dsa_mla64::bf*)out,      \
                       max_logits,                   \
                       lse,                          \
                       lse_indexer,                  \
                       T,                            \
                       H,                            \
                       T_kv,                         \
                       topk,                         \
                       indexer_topk,                 \
                       softmax_scale)
    // Exact mask reuse removes score-only index shuffles. Restrict to
    // measured long D512 cases; D576 retains its spill-free schedule.
    if constexpr ((Implementation::kShortTwoPass)) {
#define SHORT_TWO_PASS(K)                                      \
    hipLaunchKernelGGL((hip_dsa_mla64::h64_short_two_pass<K>), \
                       dim3(T, H / 64),                        \
                       256,                                    \
                       0,                                      \
                       stream,                                 \
                       (const hip_dsa_mla64::bf*)q,            \
                       (const hip_dsa_mla64::bf*)kv,           \
                       attn_sink,                              \
                       topk_idxs,                              \
                       topk_length,                            \
                       (hip_dsa_mla64::bf*)out,                \
                       max_logits,                             \
                       lse,                                    \
                       H,                                      \
                       T_kv,                                   \
                       softmax_scale)
        if constexpr (TOPK == 128) {
#if __clang_major__ >= 22
            if (T == 4096 && T_kv == 4096 && H == 64 && (ftrain::currentDevice().arch == "gfx938")) {
                hipLaunchKernelGGL((hip_dsa_mla64::h64_short_two_pass<128, 128, true, true>),
                                   dim3(T, 1),
                                   256,
                                   0,
                                   stream,
                                   (const hip_dsa_mla64::bf*)q,
                                   (const hip_dsa_mla64::bf*)kv,
                                   attn_sink,
                                   topk_idxs,
                                   topk_length,
                                   (hip_dsa_mla64::bf*)out,
                                   max_logits,
                                   lse,
                                   H,
                                   T_kv,
                                   softmax_scale);
            } else
#endif
            {
                SHORT_TWO_PASS(128);
            }
        } else {
            SHORT_TWO_PASS(160);
        }
#undef SHORT_TWO_PASS
    } else if constexpr ((Implementation::kCsaPadded)) {
        // The external CSA adapter may pad 160 entries to 256.
        // Two disjoint row guards preserve arbitrary valid tails.
        hipLaunchKernelGGL((hip_dsa_mla64::h64_short_two_pass<160, 256>),
                           dim3(T, H / 64),
                           256,
                           0,
                           stream,
                           (const hip_dsa_mla64::bf*)q,
                           (const hip_dsa_mla64::bf*)kv,
                           attn_sink,
                           topk_idxs,
                           topk_length,
                           (hip_dsa_mla64::bf*)out,
                           max_logits,
                           lse,
                           H,
                           T_kv,
                           softmax_scale);
        {
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                             "BF16 CSA-padded attention launch failed: %s",
                             hipGetErrorString(status));
            }
        }
        hipLaunchKernelGGL(hip_dsa_mla64::h64_tail256_long_rows,
                           dim3(T, H / 64),
                           256,
                           0,
                           stream,
                           (const hip_dsa_mla64::bf*)q,
                           (const hip_dsa_mla64::bf*)kv,
                           attn_sink,
                           topk_idxs,
                           topk_length,
                           (hip_dsa_mla64::bf*)out,
                           max_logits,
                           lse,
                           lse_indexer,
                           T,
                           H,
                           T_kv,
                           topk,
                           indexer_topk,
                           softmax_scale);
    } else if constexpr ((Implementation::kMlaPartial2)) {
        const bool dual_arch  = (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
        const bool short_keys = topk == 128 || topk == 160 || topk == 640;
        if constexpr (ND == 32) {
            if (dual_arch && short_keys) {
                hipLaunchKernelGGL(
                    (hip_dsa_mla64::
                         h64<512, false, true, 128, false, false, false, false, false, false, 0, false, true, true>),
                    dim3(T, 1),
                    128,
                    0,
                    stream,
                    (const hip_dsa_mla64::bf*)q,
                    (const hip_dsa_mla64::bf*)kv,
                    attn_sink,
                    topk_idxs,
                    topk_length,
                    (hip_dsa_mla64::bf*)out,
                    max_logits,
                    lse,
                    lse_indexer,
                    T,
                    H,
                    T_kv,
                    topk,
                    indexer_topk,
                    softmax_scale);
            } else if (dual_arch && H <= 16 && T == 8192 && T_kv == 8192) {
                hipLaunchKernelGGL(
                    (hip_dsa_mla64::h64<512, false, true, 128, false, false, false, false, false, false, 0, true>),
                    dim3(T, 1),
                    128,
                    0,
                    stream,
                    (const hip_dsa_mla64::bf*)q,
                    (const hip_dsa_mla64::bf*)kv,
                    attn_sink,
                    topk_idxs,
                    topk_length,
                    (hip_dsa_mla64::bf*)out,
                    max_logits,
                    lse,
                    lse_indexer,
                    T,
                    H,
                    T_kv,
                    topk,
                    indexer_topk,
                    softmax_scale);
            } else {
                hipLaunchKernelGGL((hip_dsa_mla64::h64<512, false, true, 128>),
                                   dim3(T, 1),
                                   128,
                                   0,
                                   stream,
                                   (const hip_dsa_mla64::bf*)q,
                                   (const hip_dsa_mla64::bf*)kv,
                                   attn_sink,
                                   topk_idxs,
                                   topk_length,
                                   (hip_dsa_mla64::bf*)out,
                                   max_logits,
                                   lse,
                                   lse_indexer,
                                   T,
                                   H,
                                   T_kv,
                                   topk,
                                   indexer_topk,
                                   softmax_scale);
            }
        } else if (H == 16 && T == 8192 && T_kv == 8192 && topk == 2048 && (ftrain::currentDevice().arch == "gfx938")) {
            hipLaunchKernelGGL(
                (hip_dsa_mla64::h64<576, false, true, 128, false, false, false, false, false, false, 0, false, false>),
                dim3(T, 1),
                128,
                0,
                stream,
                (const hip_dsa_mla64::bf*)q,
                (const hip_dsa_mla64::bf*)kv,
                attn_sink,
                topk_idxs,
                topk_length,
                (hip_dsa_mla64::bf*)out,
                max_logits,
                lse,
                lse_indexer,
                T,
                H,
                T_kv,
                topk,
                indexer_topk,
                softmax_scale);
        } else {
            hipLaunchKernelGGL((hip_dsa_mla64::h64<576, false, true, 128>),
                               dim3(T, 1),
                               128,
                               0,
                               stream,
                               (const hip_dsa_mla64::bf*)q,
                               (const hip_dsa_mla64::bf*)kv,
                               attn_sink,
                               topk_idxs,
                               topk_length,
                               (hip_dsa_mla64::bf*)out,
                               max_logits,
                               lse,
                               lse_indexer,
                               T,
                               H,
                               T_kv,
                               topk,
                               indexer_topk,
                               softmax_scale);
        }
    } else if constexpr ((Implementation::kMlaPartial4)) {
        // Cooperative K/V loads still use four waves; mask only the
        // final head tile instead of allocating external padding.
        hipLaunchKernelGGL((hip_dsa_mla64::h64<576, false, true>),
                           dim3(T, 1),
                           256,
                           0,
                           stream,
                           (const hip_dsa_mla64::bf*)q,
                           (const hip_dsa_mla64::bf*)kv,
                           attn_sink,
                           topk_idxs,
                           topk_length,
                           (hip_dsa_mla64::bf*)out,
                           max_logits,
                           lse,
                           lse_indexer,
                           T,
                           H,
                           T_kv,
                           topk,
                           indexer_topk,
                           softmax_scale);
    } else if constexpr (ND == 32) {
        if constexpr ((Implementation::kMlaTail160)) {
            MLA64_TAIL_RUN();
        } else if constexpr ((Implementation::kMlaTail256)) {
            MLA64_TAIL256_RUN();
        } else if constexpr ((Implementation::kMlaMasked)) {
            const bool gfx938      = (ftrain::currentDevice().arch == "gfx938");
            const bool kpool_width = topk == 2048 || topk == 2051;
            const bool long_kpool  = (T == 8192 && T_kv == 8192 && (kpool_width || topk == 2560)) ||
                                    (T == 8193 && (T_kv == 8192 || T_kv == 8193) && kpool_width);
            const bool glm_flash_2051 = topk == 2051 && T == 4096 && T_kv == 4096;
            if (H == 64 && gfx938 && glm_flash_2051 && !lse_indexer) {
                // Reuse retained K stripes for PV while limiting live V fragments.
#if __clang_major__ >= 22
                constexpr int Schedule = 20;
#else
                constexpr int Schedule = 13;
#endif
                hipLaunchKernelGGL(
                    (hip_dsa_mla64::
                         h64<512, true, false, 256, true, false, true, true, false, true, Schedule, false, false>),
                    dim3(T, 1),
                    256,
                    0,
                    stream,
                    (const hip_dsa_mla64::bf*)q,
                    (const hip_dsa_mla64::bf*)kv,
                    attn_sink,
                    topk_idxs,
                    topk_length,
                    (hip_dsa_mla64::bf*)out,
                    max_logits,
                    lse,
                    lse_indexer,
                    T,
                    H,
                    T_kv,
                    topk,
                    indexer_topk,
                    softmax_scale);
            } else if (H == 64 && gfx938 && long_kpool && !lse_indexer) {
                const auto launch_retained = [&](auto schedule) {
                    constexpr int Schedule = decltype(schedule)::value;
                    hipLaunchKernelGGL(
                        (hip_dsa_mla64::
                             h64<512, true, false, 256, true, false, true, true, false, true, Schedule, false, false>),
                        dim3(T, 1),
                        256,
                        0,
                        stream,
                        (const hip_dsa_mla64::bf*)q,
                        (const hip_dsa_mla64::bf*)kv,
                        attn_sink,
                        topk_idxs,
                        topk_length,
                        (hip_dsa_mla64::bf*)out,
                        max_logits,
                        lse,
                        lse_indexer,
                        T,
                        H,
                        T_kv,
                        topk,
                        indexer_topk,
                        softmax_scale);
                };
#if __clang_major__ >= 22
                if (T == 8192 && T_kv == 8192 && topk == 2051)
                    launch_retained(std::integral_constant<int, 19>{});
                else
#endif
                    launch_retained(std::integral_constant<int, 9>{});
            } else if (H == 64 && gfx938 && topk == 1152 && !lse_indexer && T == 4096 && T_kv == 5120) {
                hipLaunchKernelGGL(
                    (hip_dsa_mla64::h64<512, true, false, 256, true, true, true, true, false, true, 12, false, false>),
                    dim3(T, 1),
                    256,
                    0,
                    stream,
                    (const hip_dsa_mla64::bf*)q,
                    (const hip_dsa_mla64::bf*)kv,
                    attn_sink,
                    topk_idxs,
                    topk_length,
                    (hip_dsa_mla64::bf*)out,
                    max_logits,
                    lse,
                    lse_indexer,
                    T,
                    H,
                    T_kv,
                    topk,
                    indexer_topk,
                    softmax_scale);
            } else if (H == 64 && gfx938 && topk == 1152 && !lse_indexer) {
                hipLaunchKernelGGL((hip_dsa_mla64::h64<512, true, false, 256, true, true>),
                                   dim3(T, 1),
                                   256,
                                   0,
                                   stream,
                                   (const hip_dsa_mla64::bf*)q,
                                   (const hip_dsa_mla64::bf*)kv,
                                   attn_sink,
                                   topk_idxs,
                                   topk_length,
                                   (hip_dsa_mla64::bf*)out,
                                   max_logits,
                                   lse,
                                   lse_indexer,
                                   T,
                                   H,
                                   T_kv,
                                   topk,
                                   indexer_topk,
                                   softmax_scale);
            } else if (H == 64 && kpool_width) {
                hipLaunchKernelGGL((hip_dsa_mla64::h64<512, true, false, 256, true>),
                                   dim3(T, 1),
                                   256,
                                   0,
                                   stream,
                                   (const hip_dsa_mla64::bf*)q,
                                   (const hip_dsa_mla64::bf*)kv,
                                   attn_sink,
                                   topk_idxs,
                                   topk_length,
                                   (hip_dsa_mla64::bf*)out,
                                   max_logits,
                                   lse,
                                   lse_indexer,
                                   T,
                                   H,
                                   T_kv,
                                   topk,
                                   indexer_topk,
                                   softmax_scale);
            } else {
                MLA64_RUN(512, true);
            }
        } else {
            const bool csa2   = H == 64 && topk == 640 && (!lse_indexer || indexer_topk == 512);
            const bool gfx938 = csa2 && (ftrain::currentDevice().arch == "gfx938");
            const bool retained_csa =
                csa2 && gfx938 &&
                ((T == 4096 && T_kv == 5120) || (T == 16384 && T_kv == 82048) || (T == 16385 && T_kv == 82116));
            if (retained_csa) {
                const auto launch_retained = [&](auto bounded) {
                    constexpr bool Bounded = decltype(bounded)::value;
                    constexpr int Schedule = Bounded ? 19 : 12;
                    hipLaunchKernelGGL((hip_dsa_mla64::h64<512,
                                                           true,
                                                           false,
                                                           256,
                                                           true,
                                                           Bounded,
                                                           true,
                                                           true,
                                                           false,
                                                           true,
                                                           Schedule,
                                                           false,
                                                           Bounded>),
                                       dim3(T, 1),
                                       256,
                                       0,
                                       stream,
                                       (const hip_dsa_mla64::bf*)q,
                                       (const hip_dsa_mla64::bf*)kv,
                                       attn_sink,
                                       topk_idxs,
                                       topk_length,
                                       (hip_dsa_mla64::bf*)out,
                                       max_logits,
                                       lse,
                                       lse_indexer,
                                       T,
                                       H,
                                       T_kv,
                                       topk,
                                       indexer_topk,
                                       softmax_scale);
                };
#if __clang_major__ >= 22
                if (T == 4096 && T_kv == 5120 && !lse_indexer) {
                    launch_retained(std::true_type{});
                } else
#endif
                {
                    launch_retained(std::false_type{});
                }
            } else if (csa2 && (gfx938 || (ftrain::currentDevice().arch == "gfx936"))) {
                const auto launch_csa2 = [&](auto coherence) {
                    constexpr bool Coherent = decltype(coherence)::value;
                    hipLaunchKernelGGL((hip_dsa_mla64::h64<512, true, false, 256, true, false, false, false, Coherent>),
                                       dim3(T, 1),
                                       256,
                                       0,
                                       stream,
                                       (const hip_dsa_mla64::bf*)q,
                                       (const hip_dsa_mla64::bf*)kv,
                                       attn_sink,
                                       topk_idxs,
                                       topk_length,
                                       (hip_dsa_mla64::bf*)out,
                                       max_logits,
                                       lse,
                                       lse_indexer,
                                       T,
                                       H,
                                       T_kv,
                                       topk,
                                       indexer_topk,
                                       softmax_scale);
                };
                if (gfx938 && !lse_indexer && T == 4096 && (T_kv == 6144 || T_kv == 8192)) {
                    // D512 shares the K and V tensor. Retain the final K stripes for the PV stage.
                    const auto launch_retained = [&](auto schedule) {
                        constexpr int Schedule = decltype(schedule)::value;
                        hipLaunchKernelGGL(
                            (hip_dsa_mla64::h64<512, true, false, 256, true, true, true, true, false, true, Schedule>),
                            dim3(T, 1),
                            256,
                            0,
                            stream,
                            (const hip_dsa_mla64::bf*)q,
                            (const hip_dsa_mla64::bf*)kv,
                            attn_sink,
                            topk_idxs,
                            topk_length,
                            (hip_dsa_mla64::bf*)out,
                            max_logits,
                            lse,
                            lse_indexer,
                            T,
                            H,
                            T_kv,
                            topk,
                            indexer_topk,
                            softmax_scale);
                    };
#if __clang_major__ >= 22
                    launch_retained(std::integral_constant<int, 19>{});
#else
                    launch_retained(std::integral_constant<int, 9>{});
#endif
                } else if (gfx938 && !lse_indexer && T == 4096 && T_kv == 36992) {
                    launch_csa2(std::true_type{});
                } else {
                    launch_csa2(std::false_type{});
                }
            } else {
                MLA64_RUN(512, false);
            }
        }
    } else {
        MLA64_RUN(576, false);
    }
#undef MLA64_RUN
#undef MLA64_TAIL_RUN
#undef MLA64_TAIL256_RUN
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "MLA64 launch failed: %s", hipGetErrorString(status));
    }
    return true;
}

namespace ftrain {
namespace dsa {

bool launchBf16SparseAttnFwdDuplicate576(hipStream_t stream, const void* q, const void* kv, const float* sink,
                                         const int* indices, const int* lengths, void* out, float* lse, int tokens,
                                         int kv_tokens, int width, float scale, int* flags) {
    hipLaunchKernelGGL(hip_dsa_mla64::forward_check_finite_flags,
                       dim3(128),
                       dim3(256),
                       0,
                       stream,
                       static_cast<const uint16_t*>(kv),
                       flags,
                       kv_tokens * 576,
                       scale);
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "BF16 duplicate576 classifier launch failed: %s",
                         hipGetErrorString(status));
        }
    }
#if __clang_major__ >= 22
    if (tokens == 4096 && kv_tokens == 4096 && width == 2048 && lengths && (ftrain::currentDevice().arch == "gfx938")) {
        hipLaunchKernelGGL((hip_dsa_mla64::h64_duplicate576<true, true, true>),
                           dim3(tokens, 1),
                           dim3(256),
                           0,
                           stream,
                           static_cast<const hip_dsa_mla64::bf*>(q),
                           static_cast<const hip_dsa_mla64::bf*>(kv),
                           sink,
                           indices,
                           lengths,
                           static_cast<hip_dsa_mla64::bf*>(out),
                           lse,
                           tokens,
                           kv_tokens,
                           width,
                           scale,
                           flags);
    } else
#endif
    {
        hipLaunchKernelGGL((hip_dsa_mla64::h64_duplicate576<true, true>),
                           dim3(tokens, 1),
                           dim3(256),
                           0,
                           stream,
                           static_cast<const hip_dsa_mla64::bf*>(q),
                           static_cast<const hip_dsa_mla64::bf*>(kv),
                           sink,
                           indices,
                           lengths,
                           static_cast<hip_dsa_mla64::bf*>(out),
                           lse,
                           tokens,
                           kv_tokens,
                           width,
                           scale,
                           flags);
    }
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "BF16 duplicate576 attention launch failed: %s",
                         hipGetErrorString(status));
        }
    }
    return true;
}
}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {

template<class Implementation, int ND, int TOPK>
bool launchBf16SparseAttnFwd(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                             const int* topk_indices, void* out, float* lse, const int* topk_length, int tokens,
                             int heads, int head_dim, int value_dim, int kv_tokens, int selection_width,
                             float softmax_scale) {
    return launch_sparse_attn_fwd_fused<Implementation, ND, TOPK>(stream,
                                                                  q,
                                                                  kv,
                                                                  attn_sink,
                                                                  topk_indices,
                                                                  out,
                                                                  lse,
                                                                  topk_length,
                                                                  tokens,
                                                                  heads,
                                                                  head_dim,
                                                                  value_dim,
                                                                  kv_tokens,
                                                                  selection_width,
                                                                  softmax_scale);
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, TOPK)                                  \
    template bool launchBf16SparseAttnFwd<Implementation, ND, TOPK>(hipStream_t stream,      \
                                                                    const void* q,           \
                                                                    const void* kv,          \
                                                                    const float* attn_sink,  \
                                                                    const int* topk_indices, \
                                                                    void* out,               \
                                                                    float* lse,              \
                                                                    const int* topk_length,  \
                                                                    int tokens,              \
                                                                    int heads,               \
                                                                    int head_dim,            \
                                                                    int value_dim,           \
                                                                    int kv_tokens,           \
                                                                    int selection_width,     \
                                                                    float softmax_scale);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_0(Implementation, ND) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 0);       \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 1024);    \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 1152);    \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 128);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 2048);    \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 256);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 512);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 64);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_2(Implementation, ND) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 128);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, 160);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnFwd, 32);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnFwd, 36);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdCsaPadded, 32, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdCsaPadded, 36, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMla64, 32, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMla64, 36, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaMasked, 32, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaMasked, 36, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaPartial2, 32, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaPartial2, 36, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaPartial4, 32, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaPartial4, 36, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaTail160, 32, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaTail160, 36, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaTail256, 32, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnFwdMlaTail256, 36, 0);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16SparseAttnFwdShortTwoPass, 32);
FTRAIN_INSTANTIATE_LAUNCH_SET_2(Bf16SparseAttnFwdShortTwoPass, 36);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_2
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_0
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace dsa
}  // namespace ftrain
