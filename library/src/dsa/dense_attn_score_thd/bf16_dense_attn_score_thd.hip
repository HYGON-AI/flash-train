// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>
#include <string.h>
#include <type_traits>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/dense_indexer_score/fp32_dense_indexer_score.hpp"
#include "flash_train/dsa/dense_attn_score_thd/bf16_dense_attn_score_thd.hpp"

#if FTRAIN_DSA_SUPPORTED_DEVICE
#    include <du_mma.h>
#endif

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

// Q-hoisted, ring-buffered dense teacher score. Derived from validated target576.
namespace hip_dsa_mla64 {
using bf = __hip_bfloat16;
#if FTRAIN_DSA_SUPPORTED_DEVICE
using namespace du::dumma;
using AF   = DUFragment<matrix_a, 16, 16, 16, bf, row_major>;
using BC   = DUFragment<matrix_b, 16, 16, 16, bf, col_major>;
using BR   = DUFragment<matrix_b, 16, 16, 16, bf, row_major>;
using CF   = DUFragment<accumulator, 16, 16, 16, float>;
using Desc = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ void waitn(int n) {
    if (n == 3) asm volatile("s_waitcnt vmcnt(3)" ::: "memory");
    if (n == 2) asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
    if (n == 1) asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
    if (n == 0) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
}
__device__ __forceinline__ void ld(Desc desc, int off, bf* dst) {
    asm volatile(
        "s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 " "offen lds" ::"v"(off),
        "s"((unsigned)(size_t)dst),
        "s"(desc)
        : "m0", "memory");
}
#endif
}  // namespace hip_dsa_mla64
namespace hip_dsa_dense_fast {
using namespace hip_dsa_mla64;
#if FTRAIN_DSA_SUPPORTED_DEVICE
using saf_f2 = float __attribute__((ext_vector_type(2)));
__device__ __forceinline__ saf_f2 saf_pk_mul(saf_f2 a, saf_f2 b) {
    saf_f2 c;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ saf_f2 saf_pk_add(saf_f2 a, saf_f2 b) {
    saf_f2 c;
    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ saf_f2 saf_pk_fma(saf_f2 a, saf_f2 b, saf_f2 c) {
    saf_f2 d;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}
__device__ __forceinline__ saf_f2 saf_exp_pair(saf_f2 x) {
#    pragma clang fp contract(off)
    const float hi = __uint_as_float(0x3fb8aa3bu), lo = __uint_as_float(0x32a5705fu);
    const saf_f2 y = saf_pk_mul(x, (saf_f2){hi, hi});
    const saf_f2 n = {__builtin_rintf(y[0]), __builtin_rintf(y[1])};
    // First compensation retains scalar negate operands; packed negation would
    // cost two extra instructions. Pair the independent second FMA and finaladd.
    saf_f2 r       = {__builtin_fmaf(x[0], hi, -y[0]), __builtin_fmaf(x[1], hi, -y[1])};
    r              = saf_pk_fma(x, (saf_f2){lo, lo}, r);
    const saf_f2 f = saf_pk_add((saf_f2){y[0] - n[0], y[1] - n[1]}, r);
    saf_f2 z;
#    pragma unroll
    for (int i = 0; i < 2; i++) {
        int exponent;
        asm("v_cvt_i32_f32 %0, %1" : "=v"(exponent) : "v"(n[i]));
        float v = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(f[i]), exponent);
        if (x[i] < __uint_as_float(0xc2ce8ed0u)) v = 0.f;
        if (x[i] > __uint_as_float(0x42b17218u)) v = INFINITY;
        z[i] = v;
    }
    return z;
}
__device__ __forceinline__ saf_f2 score_exp_pair(saf_f2 x) {
#    if defined(__gfx938__)
    const unsigned a = __float_as_uint(x[0]) & 0x7fffffffu;
    const unsigned b = __float_as_uint(x[1]) & 0x7fffffffu;
    // At |x| <= 16 the FP32 conversion to base 2 adds under 1e-6
    // relative error. Keep the multiplications visible to the
    // compiler so it can schedule their dependencies with exp2.
    if (__all(max(a, b) <= 0x41800000u)) {
        const float hi = __uint_as_float(0x3fb8aa3bu);
        const saf_f2 y = {x[0] * hi, x[1] * hi};
        return {__builtin_amdgcn_exp2f(y[0]), __builtin_amdgcn_exp2f(y[1])};
    }
#    endif
    return saf_exp_pair(x);
}

// AITER Hygon hip_reduce.h uses row_ror:8 (0x128); warp_sort.h
// uses quad_perm 0xb1/0x4e and masked row_shl/shr:4 for exact XOR swaps.
// Compiler intrinsics retain dependency/hazard tracking. Reduction order
// stays XOR 8,4,2,1, and every floating-point addition is unchanged.
#    if FTRAIN_DSA_SUPPORTED_DEVICE
// The upper lane of each subtree combines the lower subtree on the left.
// Lane 15 receives the same ordered head sum as lane 0 in the XOR tree.
static __device__ __forceinline__ saf_f2 sum_head_row(saf_f2 values) {
    float first = values[0], second = values[1];
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "+&v"(first), "+&v"(second));
    return {first, second};
}
#    endif

template<int MODE>
__device__ __forceinline__ float target_xor(float x, int off) {
    int bits = __builtin_bit_cast(int, x), y;
    if constexpr (MODE > 0) {
        if (off == 1) {
            y = __builtin_amdgcn_mov_dpp(bits, 0xb1, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
        if (off == 2) {
            y = __builtin_amdgcn_mov_dpp(bits, 0x4e, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
    }
    if constexpr (MODE == 2) {
        if (off == 8) {
            y = __builtin_amdgcn_mov_dpp(bits, 0x128, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
        if (off == 4) {
            y = __builtin_amdgcn_update_dpp(bits, bits, 0x104, 0xf, 0x5, true);
            y = __builtin_amdgcn_update_dpp(y, bits, 0x114, 0xf, 0xa, true);
            return __builtin_bit_cast(float, y);
        }
    }
    return __shfl_xor(x, off);
}

template<int H, int D, int NT = 256, bool THD = false, bool BPERMUTE_REDUCE = false, int Stripe = 0>
static __global__ __launch_bounds__(NT, 1) void dense_score(const bf* q, const bf* kv, const float* ls, float* out,
                                                            float* denom, int T, int S, int ratio, float scale,
                                                            const int* cuq = nullptr, const int* cuk = nullptr,
                                                            const int* offsets = nullptr, int nseq = 0,
                                                            int total_k = 0) {
    // H64 permits five resident CTAs with a 12 KiB ring; H128 is VGPR-limited.
    constexpr int STAGES  = (D == 512 && NT == 128) ? 2 : ((H == 64 || NT == 128) ? 3 : 4);
    constexpr bool TARGET = (H == 64 && D == 512 && NT == 256);
    constexpr int SHIFT   = TARGET ? 1 : 0;
    constexpr bool NEXT   = TARGET && true;
#    if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr bool affine_k = TARGET && BPERMUTE_REDUCE && Stripe == 0;
#    else
    constexpr bool affine_k = false;
#    endif
    const bool longest_first =
        affine_k && T == 4096 && S == 1024 && ratio == 4 && gridDim.x == unsigned(T) && (!THD || nseq == 1);
    const int t    = longest_first ? int(gridDim.x - 1 - blockIdx.x) : int(blockIdx.x);
    const int lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15,
              g = lane >> 4, h = w * 16 + r;
    constexpr int PH = H;
    const int K      = S;
    static_assert(Stripe == 0 || (THD && TARGET && BPERMUTE_REDUCE && Stripe % 64 == 0));
    int valid;
    if constexpr (Stripe != 0) {
        const auto meta  = thd_row_meta(cuq, cuk, nseq, t, total_k);
        kv              += size_t(meta.kv_offset) * D;
        valid            = min(S, thd_col_limit(meta, ratio, offsets));
    } else {
        int local_q = t % T, actual_sk = S;
        if constexpr (THD) {
            int lo = 0, hi = nseq;
            while (lo + 1 < hi) {
                int mid = (lo + hi) / 2;
                if (cuq[mid] <= t)
                    lo = mid;
                else
                    hi = mid;
            }
            local_q    = t - cuq[lo] + (offsets ? offsets[lo] : 0);
            actual_sk  = cuk[lo + 1] - cuk[lo];
            kv        += (size_t)cuk[lo] * D;
        } else
            kv += (size_t)(t / T) * S * D;
        valid = max(0, min((local_q + 1) / ratio, actual_sk));
    }
    const int first = Stripe != 0 ? int(blockIdx.y) * Stripe : 0;
    const int limit = Stripe != 0 ? min(S, first + Stripe) : S;
    const int end   = Stripe != 0 ? min(valid, limit) : valid;
    if constexpr (Stripe != 0) {
        if (first >= end) {
            for (int col = first + threadIdx.x; col < limit; col += NT) { out[size_t(t) * S + col] = -INFINITY; }
            return;
        }
    }
    __shared__ __align__(16) bf sm[STAGES * 2048];
    // The existing post-MMAC barrier retires all K readers before head sums.
    // The end-of-tile barrier retires sums readers before K staging resumes.
    float* sums                 = reinterpret_cast<float*>(sm);
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    AF qf[((H + 63) / 64)][D / 16];
#    pragma unroll
    for (int hp = 0; hp < ((H + 63) / 64); hp++) {
        // Same aligned NN32 fragment pairing as attention forward.
        using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            QVec v = (H % 64 == 0 || h + hp * 64 < H)
                         ? *(const QVec*)(q + ((size_t)t * PH + h + hp * 64) * D + j * 32 + g * 8)
                         : QVec{0, 0, 0, 0};
            asm volatile("" : "+v"(v)::"memory");
            *(unsigned long long*)&qf[hp][j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[hp][j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
    }
    float lse[((H + 63) / 64)];
#    pragma unroll
    for (int hp = 0; hp < ((H + 63) / 64); hp++)
        lse[hp] = (H % 64 == 0 || h + hp * 64 < H) ? ls[(size_t)t * PH + h + hp * 64] : INFINITY;
    float total = 0;
    for (int base = first; base < end; base += 64) {
        int pos = base + lane, ix = pos < valid ? pos : -1;
        // Exact validity of this query tile; retain the separate K-gather index.
        // valid<=S and base<valid for every well-formed query. Output/denom
        // already discard every pos>=valid; preserve all gather/head bounds.
        const unsigned long long valid_mask = ~0ull;
        if (!valid_mask) {
            if (w == 0 && pos < end) out[(size_t)t * K + pos] = 0;
            continue;
        }
        const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32, col = unsw % 32;
        // The tile's original lane-distributed indices also serve K gathering
        // and score masks, with no assumptions about other query rows.
        int key       = __shfl(ix, row);
        int key2      = __shfl(ix, row + 32);
        int tile_byte = 0;
        if constexpr (affine_k) {
            key       = base + row;
            tile_byte = key < valid && key < S ? key * (D * 2) + col * 2 : -D * 2;
        }
        auto fetchk = [&](int j) {
            int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
            if constexpr (affine_k) off = tile_byte + j * 64;
            ld(kd, off, sm + ((j + SHIFT) % STAGES) * 2048 + w * 512);
            if constexpr (NT == 128) {
                int off2 = (key2 >= 0 && key2 < S) ? key2 * (D * 2) + (j * 32 + col) * 2 : -1;
                ld(kd, off2, sm + ((j + SHIFT) % STAGES) * 2048 + (w + 2) * 512);
            }
        };
        // Lane-only swizzled offsets for the four 16-dim fragment groups.  They do
        // not depend on the K stage or the key, so compute them once and keep them
        // opaque: without that the backend rematerialises the whole swizzle chain
        // (~10 VALU ops) for every one of the 64 LDS reads per tile, and VALU is
        // this kernel's binding pipe (measured 91-94 % utilisation).
        const int lane_r = lane & 15, lane_g = lane >> 4;
        int frag_a[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            int a      = (k * 16 + lane_r) * 32 + lane_g * 8;
            a         ^= (a >> 6 & 7) << 3;
            frag_a[k]  = a;
        }
        asm volatile("" ::"v"(frag_a[0]), "v"(frag_a[1]), "v"(frag_a[2]), "v"(frag_a[3]) : "memory");
        CF sc[((H + 63) / 64)][4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    pragma unroll
            for (int hp = 0; hp < ((H + 63) / 64); hp++) du_fill_fragment(sc[hp][k], 0.f);
        }
        if (!NEXT || base == first) {
#    pragma unroll
            for (int j = 0; j < STAGES - 1; j++) fetchk(j);
        }
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            waitn((256 / NT) * min(STAGES - 2, D / 32 - j - 1));
            if (j + STAGES - 1 < D / 32)
                fetchk(j + STAGES - 1);  // Slot j+STAGES-1 is free after the preceding barrier.
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                using U4 = unsigned int __attribute__((ext_vector_type(4)));
                U4 v     = *(const U4*)(sm + ((j + SHIFT) % STAGES) * 2048 + frag_a[k]);
                BC b0, b1;
                *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
#    pragma unroll
                for (int hp = 0; hp < ((H + 63) / 64); hp++) {
                    du_mma_sync(sc[hp][k], qf[hp][j * 2], b0, sc[hp][k]);
                    du_mma_sync(sc[hp][k], qf[hp][j * 2 + 1], b1, sc[hp][k]);
                }
            }
        }

        bar();
        // All old-K readers have retired. Next K slots1/2 are disjoint
        // from head sums in slot0; original final bar retires sums readers.
        if constexpr (NEXT) {
            if (base + 64 < end) {
                if constexpr (affine_k) {
                    const int nk        = key + 64;
                    const int next_byte = nk < valid && nk < S ? nk * (D * 2) + col * 2 : -D * 2;
#    pragma unroll
                    for (int j = 0; j < 2; j++) {
                        ld(kd, next_byte + j * 64, sm + ((j + SHIFT) % STAGES) * 2048 + w * 512);
                    }
                } else {
#    pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int nk  = key + 64;
                        const int off = (nk >= 0 && nk < valid && nk < S) ? nk * (D * 2) + (j * 32 + col) * 2 : -1;
                        ld(kd, off, sm + ((j + SHIFT) % STAGES) * 2048 + w * 512);
                    }
                }
            }
        }
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    pragma unroll
            for (int z = 0; z < 4; z += 2) {
                const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
                const bool ok0 = (valid16 >> (g + 4 * z)) & 1u, ok1 = (valid16 >> (g + 4 * (z + 1))) & 1u;
                saf_f2 v = {0.f, 0.f};
#    pragma unroll
                for (int hp = 0; hp < ((H + 63) / 64); hp++) {
                    const saf_f2 scores  = {fmaf(sc[hp][k].x[z], scale, -lse[hp]),
                                            fmaf(sc[hp][k].x[z + 1], scale, -lse[hp])};
                    const saf_f2 ex      = score_exp_pair(scores);
                    v[0]                += (ok0 && (H % 64 == 0 || h + hp * 64 < H)) ? ex[0] : 0.f;
                    v[1]                += (ok1 && (H % 64 == 0 || h + hp * 64 < H)) ? ex[1] : 0.f;
                }
#    if FTRAIN_DSA_SUPPORTED_DEVICE
                constexpr bool dpp_head_sum = TARGET;
                if constexpr (dpp_head_sum) {
                    v = sum_head_row(v);
                } else
#    else
                constexpr bool dpp_head_sum = false;
#    endif
                {
#    pragma unroll
                    for (int off = 8; off; off >>= 1) {
                        v = saf_pk_add(v, (saf_f2){target_xor<2>(v[0], off), target_xor<2>(v[1], off)});
                    }
                }
                if (r == (dpp_head_sum ? 15 : 0)) {
                    sums[w * 64 + k * 16 + g + 4 * z]       = v[0];
                    sums[w * 64 + k * 16 + g + 4 * (z + 1)] = v[1];
                }
            }
        }
        bar();
        if (w == 0 && pos < end) {
            float v;
            if constexpr (NT == 256)
                v = sums[lane] + sums[64 + lane] + sums[128 + lane] + sums[192 + lane];
            else
                v = sums[lane] + sums[64 + lane];
            out[(size_t)t * K + pos] = (pos < valid) ? v : -INFINITY;
            if constexpr (Stripe == 0) total += v;
        }
        bar();
    }
    if constexpr (Stripe == 0) {
        if (w == 0) {
#    pragma unroll
            for (int off = 32; off; off >>= 1) {
                if constexpr (BPERMUTE_REDUCE && H == 64 && D == 512)
                    total += hip_dsa_dense_fast::target_xor<2>(total, off);
                else
                    total += __shfl_xor(total, off);
            }
            if (lane == 0) sums[0] = total;
        }
        if (w == 0 && lane == 0) denom[t] = total;
    }
    for (int k = max(first, valid) + threadIdx.x; k < limit; k += NT) out[(size_t)t * K + k] = -INFINITY;
}

// Keep the original 64 lane-wise FP32 recurrences and XOR tree. Summing
// independent stripe totals would change the denominator's rounding.
__global__ __launch_bounds__(64) static void dense_score_thd_denom(const float* scores, float* denom, const int* cuq,
                                                                   const int* cuk, const int* offsets, int max_keys,
                                                                   int total_k, int nseq, int ratio) {
    const int row          = blockIdx.x;
    const auto meta        = thd_row_meta(cuq, cuk, nseq, row, total_k);
    const int valid        = min(max_keys, thd_col_limit(meta, ratio, offsets));
    const float* score_row = scores + size_t(row) * max_keys;
    float total            = 0.f;
    for (int col = threadIdx.x; col < valid; col += 64) total += score_row[col];
#    pragma unroll
    for (int off = 32; off; off >>= 1) total += target_xor<2>(total, off);
    if (threadIdx.x == 0) denom[row] = total;
}

#else
template<int H, int D, int NT = 256, bool THD = false, bool BPERMUTE_REDUCE = false, int Stripe = 0>
static __global__ void dense_score(const bf*, const bf*, const float*, float*, float*, int, int, int, float,
                                   const int* = nullptr, const int* = nullptr, const int* = nullptr, int = 0, int = 0) {
}
__global__ static void dense_score_thd_denom(const float*, float*, const int*, const int*, const int*, int, int, int,
                                             int) {}
#endif
}  // namespace hip_dsa_dense_fast

#define DENSE_CHUNK 32
#define DENSE_THREADS 256
#define DENSE_DCHUNK 128
#define DENSE_MAX_TILES 36  // D <= 576 (DSv4 absorbed MLA)

static size_t dense_mmac_shm(int Hq, int D, int Sk, bool bwd) {
    int Hq_pad  = (Hq + 15) & ~15;
    int dd      = bwd ? D : (D < DENSE_DCHUNK ? D : DENSE_DCHUNK);
    size_t sz   = (size_t)DENSE_CHUNK * (dd + 8) * 2;  // k_lds
    sz         += (size_t)Sk * 4;                      // score
    if (bwd) {
        // K, score-gradient, reduction and BF16 dS tiles; Q stays in registers.
        sz += DENSE_THREADS * 4;                       // red
        sz += (size_t)Hq_pad * (DENSE_CHUNK + 2) * 2;  // a_lds (ALDS = 34)
    } else {
        sz += (size_t)Hq_pad * (dd + 8) * 2;  // q_lds (forward kernels)
        sz += DENSE_THREADS * 4;              // red (denom)
    }
    return sz;
}

// Adapted from fused_dsa/hip_dsa/kernels/dense_mmac.hip.

typedef uint16_t bf16;

#define DM_MODE2_NACC 2

__device__ static inline float bf16_to_float_dm(uint16_t v) {
    union {
        float f;
        uint32_t u;
    } conv;
    conv.u = (uint32_t)v << 16;
    return conv.f;
}

#if FTRAIN_DSA_SUPPORTED_DEVICE

using namespace du::dumma;
typedef __hip_bfloat16 hbf16;

__device__ __forceinline__ static void dm_zero_bf16(hbf16* dst, int n) {
    char* p = reinterpret_cast<char*>(dst);
    // Advance to the next 16-byte boundary before issuing uint4 stores.
    int lead = (int)((16u - ((uintptr_t)p & 15u)) & 15u) >> 1;
    if (lead > n) lead = n;
    for (int i = threadIdx.x; i < lead; i += DENSE_THREADS) dst[i] = hbf16(0);
    const int nvec   = (n - lead) >> 3;
    uint4* v         = reinterpret_cast<uint4*>(p + (size_t)lead * 2);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (int i = threadIdx.x; i < nvec; i += DENSE_THREADS) v[i] = zero;
    for (int i = lead + (nvec << 3) + threadIdx.x; i < n; i += DENSE_THREADS) dst[i] = hbf16(0);
}

template<int MODE>
__device__ __forceinline__ static float dm_epi(float dot, float head_a, float scale) {
    if (MODE == 2) return expf(dot * scale - head_a);
    float d = dot * scale;
    // Match torch.relu's NaN propagation (relu(NaN) == NaN) so degenerate
    // NaN inputs behave identically to the eager reference instead of
    // collapsing NaN to 0.
    return (d > 0.0f ? d : (d != d ? d : 0.0f)) * head_a;
}

template<int MODE>
__device__ __forceinline__ static float dm_epi_acc(const DUFragment<accumulator, 16, 16, 16, float>* acc, int j,
                                                   int nacc, float head_a, float scale) {
    if (MODE == 2 && nacc > 1) {
        double s = 0.0;
#    pragma unroll
        for (int g = 0; g < DM_MODE2_NACC; g++)
            if (g < nacc) s += (double)acc[g].x[j];
        return expf((float)(s * (double)scale - (double)head_a));
    }
    return dm_epi<MODE>(acc[0].x[j], head_a, scale);
}

template<int MODE>
__device__ __forceinline__ static float dense_xor(float x, int off) {
    int bits = __builtin_bit_cast(int, x), y;
    if constexpr (MODE > 0) {
        if (off == 1) {
            y = __builtin_amdgcn_mov_dpp(bits, 0xb1, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
        if (off == 2) {
            y = __builtin_amdgcn_mov_dpp(bits, 0x4e, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
    }
    if constexpr (MODE == 2) {
        if (off == 8) {
            y = __builtin_amdgcn_mov_dpp(bits, 0x128, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
        if (off == 4) {
            y = __builtin_amdgcn_update_dpp(bits, bits, 0x104, 0xf, 0x5, true);
            y = __builtin_amdgcn_update_dpp(y, bits, 0x114, 0xf, 0xa, true);
            return __builtin_bit_cast(float, y);
        }
    }
    return __shfl_xor(x, off);
}

template<int MODE, bool USE_DPP = false>
__device__ __forceinline__ static void dm_score_chunk_epilogue(const DUFragment<accumulator, 16, 16, 16, float>* acc,
                                                               int ntiles, int ck, int chunk, int lane, int nacc,
                                                               float head_a, float scale, float* score,
                                                               float* part = nullptr, int warp = 0) {
#    pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        if (nt < ntiles) {
            const DUFragment<accumulator, 16, 16, 16, float>* ac = acc + nt * nacc;
            float v0                                             = dm_epi_acc<MODE>(ac, 0, nacc, head_a, scale);
            float v1                                             = dm_epi_acc<MODE>(ac, 1, nacc, head_a, scale);
            float v2                                             = dm_epi_acc<MODE>(ac, 2, nacc, head_a, scale);
            float v3                                             = dm_epi_acc<MODE>(ac, 3, nacc, head_a, scale);
#    pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                if constexpr (USE_DPP)
                    v0 += dense_xor<2>(v0, off);
                else
                    v0 += __shfl_xor(v0, off);
                if constexpr (USE_DPP)
                    v1 += dense_xor<2>(v1, off);
                else
                    v1 += __shfl_xor(v1, off);
                if constexpr (USE_DPP)
                    v2 += dense_xor<2>(v2, off);
                else
                    v2 += __shfl_xor(v2, off);
                if constexpr (USE_DPP)
                    v3 += dense_xor<2>(v3, off);
                else
                    v3 += __shfl_xor(v3, off);
            }
            if ((lane & 15) == 0) {
                int g   = lane >> 4;
                int col = nt * 16 + g;
                if (part) {
                    // Per-warp private merge: no LDS atomics, no cross-warp
                    // serialization; the caller sums the four slices.
                    float* pd = part + (size_t)warp * 32;
                    if (col < ck) pd[col] = v0;
                    if (col + 4 < ck) pd[col + 4] = v1;
                    if (col + 8 < ck) pd[col + 8] = v2;
                    if (col + 12 < ck) pd[col + 12] = v3;
                } else {
                    if (col < ck) atomicAdd(&score[chunk + col], v0);
                    if (col + 4 < ck) atomicAdd(&score[chunk + col + 4], v1);
                    if (col + 8 < ck) atomicAdd(&score[chunk + col + 8], v2);
                    if (col + 12 < ck) atomicAdd(&score[chunk + col + 12], v3);
                }
            }
        }
    }
}

__device__ __forceinline__ static void dm_stage_q_chunk(const bf16* __restrict__ q, int row, int Hq, int D, int d0,
                                                        int dchunk, int Hq_pad, int QLD, hbf16* q_lds) {
    const hbf16* qrow = (const hbf16*)(q + (size_t)row * Hq * D + d0);
    for (int h = threadIdx.x; h < Hq; h += DENSE_THREADS) {
        for (int d = 0; d < dchunk; d += 8) {
            float2* dst       = (float2*)(q_lds + (size_t)h * QLD + d);
            const float2* src = (const float2*)(qrow + (size_t)h * D + d);
            dst[0]            = src[0];
            dst[1]            = src[1];
        }
    }
}

template<int MODE, int DIM = 0, bool Tiled = false>
static __global__ void __launch_bounds__(DENSE_THREADS)
    dense_score_mmac_thd_kernel(const bf16* __restrict__ q,                // (total_q, Hq, D)
                                const bf16* __restrict__ k,                // (total_k, D)  (Hkv == 1)
                                const bf16* __restrict__ w,                // (total_q, Hq) [MODE 0/1]
                                const float* __restrict__ lse,             // (total_q, Hq) [MODE 2]
                                const int* __restrict__ cu_q,              // (n_seqs + 1)
                                const int* __restrict__ cu_kv,             // (n_seqs + 1)
                                const int* __restrict__ q_causal_offsets,  // (n_seqs), optional
                                float* __restrict__ out,                   // (total_q, max_sk)
                                float* __restrict__ denom,                 // (total_q,)     [MODE 1/2]
                                int total_q, int total_k, int max_sk, int Hq, int D, int n_seqs, int ratio, float scale,
                                int tiles_per_row) {
    const int row        = Tiled ? blockIdx.x / tiles_per_row : blockIdx.x;
    const int first      = Tiled ? (blockIdx.x % tiles_per_row) * ftrain::dsa::kDenseScoreTileColumns : 0;
    const int tile_width = Tiled ? ftrain::dsa::kDenseScoreTileColumns : max_sk;
    const int columns    = Tiled ? min(tile_width, max_sk - first) : max_sk;
    const int lane       = threadIdx.x & 63;
    const int warp       = threadIdx.x >> 6;
    const int Hq_pad     = (Hq + 15) & ~15;
    // DIM > 0 keeps the hoisted A fragments statically indexed (registers);
    // Every dispatch is specialized; runtime-D spill instantiations are removed.
    static_assert(DIM > 0, "Runtime-D spill kernels are not supported");
    constexpr int Dd = DIM;
    const int QLD    = (Dd < DENSE_DCHUNK ? Dd : DENSE_DCHUNK) + 8;
    const int KLD    = QLD;

    ThdRowMeta m  = thd_row_meta(cu_q, cu_kv, n_seqs, row, total_k);
    int col_limit = thd_col_limit(m, ratio, q_causal_offsets);
    col_limit     = max(0, min(columns, col_limit - first));

    extern __shared__ char smem_raw[];
    hbf16* q_lds = (hbf16*)smem_raw;
    hbf16* k_lds = q_lds + (size_t)Hq_pad * QLD;
    float* score = (float*)(k_lds + (size_t)DENSE_CHUNK * KLD);
    float* red   = score + tile_width;

    for (int i = threadIdx.x; i < columns; i += DENSE_THREADS) score[i] = 0.0f;
    dm_zero_bf16(q_lds, Hq_pad * QLD);
    // Zero k_lds once at kernel start (partial tail chunk rows stay zero).
    dm_zero_bf16(k_lds, DENSE_CHUNK * KLD);
    __syncthreads();

    // Heads run in 64-head passes (4 warps x 16 heads); full-D A fragments
    // are hoisted per pass (D-chunked Q staging), same as the large-D BSHD
    // kernel.
    const int n_hpass = (Hq_pad + 63) / 64;
    for (int hp = 0; hp < n_hpass; hp++) {
        const int r0 = hp * 64 + warp * 16;

        const int h  = hp * 64 + warp * 16 + (lane & 15);
        float head_a = 0.0f;
        if (MODE == 2)
            head_a = (h < Hq) ? lse[(size_t)row * Hq + h] : INFINITY;
        else
            head_a = (h < Hq) ? bf16_to_float_dm(w[(size_t)row * Hq + h]) : 0.0f;

        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> af[DENSE_MAX_TILES];
#    pragma unroll
        for (int d0 = 0; d0 < Dd; d0 += DENSE_DCHUNK) {
            int dchunk = Dd - d0;
            if (dchunk > DENSE_DCHUNK) dchunk = DENSE_DCHUNK;
            int qld = dchunk + 8;
            dm_stage_q_chunk(q, row, Hq, D, d0, dchunk, Hq_pad, qld, q_lds);
            __syncthreads();
#    pragma unroll
            for (int kk = 0; kk < dchunk / 16; kk++) {
                if (r0 < Hq_pad) du_load_matrix_sync(af[(d0 + kk * 16) / 16], q_lds + (size_t)r0 * qld + kk * 16, qld);
            }
            __syncthreads();
        }

        for (int chunk = 0; chunk < col_limit; chunk += DENSE_CHUNK) {
            int ck = col_limit - chunk;
            if (ck > DENSE_CHUNK) ck = DENSE_CHUNK;
            int ntiles     = (ck + 15) >> 4;
            const int nacc = (MODE == 2 && Dd > DENSE_DCHUNK) ? DM_MODE2_NACC : 1;
            DUFragment<accumulator, 16, 16, 16, float> acc[2 * DM_MODE2_NACC];
#    pragma unroll
            for (int i = 0; i < 2 * DM_MODE2_NACC; i++)
                if (i < 2 * nacc) du_fill_fragment(acc[i], 0.0f);

#    pragma unroll
            for (int d0 = 0; d0 < Dd; d0 += DENSE_DCHUNK) {
                int dchunk = Dd - d0;
                if (dchunk > DENSE_DCHUNK) dchunk = DENSE_DCHUNK;
                int kld = dchunk + 8;
                // THD K rows: packed (kv_offset + chunk + n) with global row
                // stride D (no per-batch Sk stride).
                for (int u = threadIdx.x; u < ck * (dchunk / 8); u += DENSE_THREADS) {
                    int n           = u / (dchunk / 8);
                    int d8          = u % (dchunk / 8);
                    const bf16* src = k + (size_t)(m.kv_offset + first + chunk + n) * D + d0 + d8 * 8;
                    // Store with the SAME per-chunk stride the B fragments
                    // are loaded with below (kld); KLD is 136 for full
                    // 128-col chunks but 72 for a partial tail chunk
                    // (e.g. D=448 -> 384 + 64), so using KLD here would
                    // misalign the tail chunk and corrupt every score.
                    bf16* dst         = (bf16*)(k_lds + (size_t)n * kld + d8 * 8);
                    ((float2*)dst)[0] = ((const float2*)src)[0];
                    ((float2*)dst)[1] = ((const float2*)src)[1];
                }
                __syncthreads();
#    pragma unroll
                for (int kk = 0; kk < dchunk / 16; kk++) {
                    int t = (d0 + kk * 16) / 16;
#    pragma unroll
                    for (int nt = 0; nt < 2; nt++) {
                        if (nt < ntiles) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr;
                            du_load_matrix_sync(bfr, k_lds + (size_t)(nt * 16) * kld + kk * 16, kld);
                            if (r0 < Hq_pad)
                                du_mma_sync(
                                    acc[nt * nacc + (t & (nacc - 1))], af[t], bfr, acc[nt * nacc + (t & (nacc - 1))]);
                        }
                    }
                }
                __syncthreads();
            }
            if constexpr (Tiled) {
                dm_score_chunk_epilogue<MODE>(acc, ntiles, ck, chunk, lane, nacc, head_a, scale, score, red, warp);
                __syncthreads();
                if (threadIdx.x < ck) {
                    const int i       = threadIdx.x;
                    score[chunk + i] += ((red[i] + red[32 + i]) + red[64 + i]) + red[96 + i];
                }
                __syncthreads();
            } else {
                dm_score_chunk_epilogue<MODE>(acc, ntiles, ck, chunk, lane, nacc, head_a, scale, score);
            }
        }
    }
    __syncthreads();

    // Write out with the THD causal mask.  cuDNN's score kernels prefill
    // masked/padded positions with -inf for every mode and every ratio;
    // Megatron's ``_kl_loss_from_dense_scores`` gates on ``isfinite`` of the
    // index scores, so masked entries must be non-finite even for ratio == 1.
    for (int i = threadIdx.x; i < columns; i += DENSE_THREADS) {
        float v = score[i];
        if (i >= col_limit) v = -INFINITY;
        out[(size_t)row * max_sk + first + i] = v;
    }
    if constexpr (MODE == 0 || Tiled) return;

    if (MODE == 1) {
        float m = -INFINITY;
        for (int i = threadIdx.x; i < col_limit; i += DENSE_THREADS) m = fmaxf(m, score[i]);
        red[threadIdx.x] = m;
        __syncthreads();
        for (int st = DENSE_THREADS / 2; st > 0; st >>= 1) {
            if (threadIdx.x < st) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + st]);
            __syncthreads();
        }
        float mx = red[0];
        __syncthreads();
        float s = 0.0f;
        for (int i = threadIdx.x; i < col_limit; i += DENSE_THREADS) s += expf(score[i] - mx);
        red[threadIdx.x] = s;
        __syncthreads();
        for (int st = DENSE_THREADS / 2; st > 0; st >>= 1) {
            if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
            __syncthreads();
        }
        if (threadIdx.x == 0) denom[row] = (col_limit == 0) ? -INFINITY : mx + logf(red[0]);
    } else {
        float s = 0.0f;
        for (int i = threadIdx.x; i < col_limit; i += DENSE_THREADS) s += score[i];
        red[threadIdx.x] = s;
        __syncthreads();
        for (int st = DENSE_THREADS / 2; st > 0; st >>= 1) {
            if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
            __syncthreads();
        }
        if (threadIdx.x == 0) denom[row] = red[0];
    }
}

#else  // gfx906 / gfx926 / others: no MMAC intrinsics — never launched at runtime.

template<int MODE, int DIM, bool Tiled>
static __global__ void __launch_bounds__(DENSE_THREADS)
    dense_score_mmac_thd_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ w,
                                const float* __restrict__ lse, const int* __restrict__ cu_q,
                                const int* __restrict__ cu_kv, const int* __restrict__ q_causal_offsets,
                                float* __restrict__ out, float* __restrict__ denom, int total_q, int total_k,
                                int max_sk, int Hq, int D, int n_seqs, int ratio, float scale, int tiles_per_row) {}

#endif  // supported gfx archs

namespace ftrain {
namespace dsa {
namespace {

template<int WIDTH>
static void launch_dense_score_thd_dispatch(hipStream_t stream, const void* q, const void* k, const void* w_or_lse,
                                            float* out, float* denom, const int* cu_q, const int* cu_kv,
                                            const int* q_causal_offsets, int total_q, int total_k, int max_sk, int Hq,
                                            int D, int n_seqs, int ratio, float scale) {
    const size_t shm = dense_mmac_shm(Hq, D, max_sk, false);
    // Wide packed rows reuse the packed BF16 producer with bounded column LDS.
    if (useWideDenseTypedScore(shm)) {
        if (total_q == 0) return;
        const int tiles      = 1 + (max_sk - 1) / kDenseScoreTileColumns;
        const auto tiled_lds = dense_mmac_shm(Hq, D, kDenseScoreTileColumns, false);
        hipLaunchKernelGGL((dense_score_mmac_thd_kernel<2, WIDTH, true>),
                           dim3(total_q * tiles),
                           DENSE_THREADS,
                           tiled_lds,
                           stream,
                           (const bf16*)q,
                           (const bf16*)k,
                           nullptr,
                           (const float*)w_or_lse,
                           cu_q,
                           cu_kv,
                           q_causal_offsets,
                           out,
                           denom,
                           total_q,
                           total_k,
                           max_sk,
                           Hq,
                           D,
                           n_seqs,
                           ratio,
                           scale,
                           tiles);
        const auto status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "tiled THD score submission: %s", hipGetErrorString(status));
        }
        launchDenseTypedScoreThdNormalizer(stream,
                                           DenseTypedScoreMode::AttentionWithMass,
                                           out,
                                           denom,
                                           cu_q,
                                           cu_kv,
                                           q_causal_offsets,
                                           total_q,
                                           total_k,
                                           max_sk,
                                           n_seqs,
                                           ratio);
        return;
    }
    hipLaunchKernelGGL((dense_score_mmac_thd_kernel<2, WIDTH, false>),
                       total_q,
                       DENSE_THREADS,
                       shm,
                       stream,
                       (const bf16*)q,
                       (const bf16*)k,
                       nullptr,
                       (const float*)w_or_lse,
                       cu_q,
                       cu_kv,
                       q_causal_offsets,
                       out,
                       denom,
                       total_q,
                       total_k,
                       max_sk,
                       Hq,
                       D,
                       n_seqs,
                       ratio,
                       scale,
                       1);
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured THD score submission: %s", hipGetErrorString(status));
    }
}

template<int WIDTH>
static void launch_dense_attn_score_thd_mmac(hipStream_t stream, const void* q, const void* k, const float* lse,
                                             float* out, float* denom, const int* cu_q, const int* cu_kv,
                                             const int* q_causal_offsets, int total_q, int total_k, int max_sk, int Hq,
                                             int D, int n_seqs, int ratio, float sm_scale) {
    launch_dense_score_thd_dispatch<WIDTH>(stream,
                                           q,
                                           k,
                                           lse,
                                           out,
                                           denom,
                                           cu_q,
                                           cu_kv,
                                           q_causal_offsets,
                                           total_q,
                                           total_k,
                                           max_sk,
                                           Hq,
                                           D,
                                           n_seqs,
                                           ratio,
                                           sm_scale);
}

template<int WIDTH>
static bool launch_dense_attn_score_thd(hipStream_t stream, const void* q, const void* k, const float* lse, float* out,
                                        float* denom, const int* cu_seqlens_q, const int* cu_seqlens_kv,
                                        const int* q_causal_offsets, int total_q, int total_k, int max_sk, int Hq, int,
                                        int D, int n_seqs, int ratio, float softmax_scale) {
    // Fused single-kernel path (MMAC tensor core) only; no non-fused
    // fallback and no per-segment launch loop.
    launch_dense_attn_score_thd_mmac<WIDTH>(stream,
                                            q,
                                            k,
                                            lse,
                                            out,
                                            denom,
                                            cu_seqlens_q,
                                            cu_seqlens_kv,
                                            q_causal_offsets,
                                            total_q,
                                            total_k,
                                            max_sk,
                                            Hq,
                                            D,
                                            n_seqs,
                                            ratio,
                                            softmax_scale);
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "bf16_dense_attn_score_thd HIP call failed: %s",
                         hipGetErrorString(status));
        }
    }
    return true;
}
}  // namespace

}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {

template<class Implementation, int WIDTH, int HEADS>
bool launchBf16DenseAttnScoreThd(hipStream_t stream, const void* q, const void* k, const float* lse, float* out,
                                 float* denom, const int* cu_seqlens_q, const int* cu_seqlens_kv,
                                 const int* q_causal_offsets, int total_q, int total_k, int max_seqlen_kv,
                                 int query_heads, int kv_heads, int head_dim, int num_sequences, int ratio,
                                 float softmax_scale) {
    if constexpr ((Implementation::kRingTeacher)) {
        static_assert(HEADS == 16 || HEADS == 32 || HEADS == 64 || HEADS == 128, "unsupported ring-teacher HEADS");
        using hip_dsa_mla64::bf;

        constexpr int threads   = HEADS <= 32 ? 128 : 256;
        constexpr bool bpermute = WIDTH == 512 && HEADS == 64 && Implementation::kBpermuteReduce;
        if constexpr (bpermute) {
            if (total_q <= 128 && max_seqlen_kv >= 8192 && max_seqlen_kv <= (INT_MAX - 1024) / 1024 &&
                supportsArchitecture(ftrain::currentDevice().arch)) {
                const auto launch_stripe = [&](auto cols) {
                    constexpr int stripe = decltype(cols)::value;
                    const dim3 grid(total_q, (max_seqlen_kv + stripe - 1) / stripe);
                    hipLaunchKernelGGL((hip_dsa_dense_fast::dense_score<64, 512, 256, true, true, stripe>),
                                       grid,
                                       256,
                                       0,
                                       stream,
                                       (const bf*)q,
                                       (const bf*)k,
                                       lse,
                                       out,
                                       denom,
                                       total_q,
                                       max_seqlen_kv,
                                       ratio,
                                       softmax_scale,
                                       cu_seqlens_q,
                                       cu_seqlens_kv,
                                       q_causal_offsets,
                                       num_sequences,
                                       total_k);
                    const auto status = hipGetLastError();
                    if (status != hipSuccess) {
                        FTRAIN_THROW(
                            FTRAIN_STATUS_INTERNAL_ERROR, "striped THD teacher launch: %s", hipGetErrorString(status));
                    }
                };
                if (total_q <= 64)
                    launch_stripe(std::integral_constant<int, 1024>{});
                else
                    launch_stripe(std::integral_constant<int, 2048>{});
                hipLaunchKernelGGL(hip_dsa_dense_fast::dense_score_thd_denom,
                                   dim3(total_q),
                                   64,
                                   0,
                                   stream,
                                   out,
                                   denom,
                                   cu_seqlens_q,
                                   cu_seqlens_kv,
                                   q_causal_offsets,
                                   max_seqlen_kv,
                                   total_k,
                                   num_sequences,
                                   ratio);
                const auto status = hipGetLastError();
                if (status != hipSuccess) {
                    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                                 "striped THD teacher denominator launch: %s",
                                 hipGetErrorString(status));
                }
                return true;
            }
        }
        hipLaunchKernelGGL((hip_dsa_dense_fast::dense_score<HEADS, WIDTH, threads, true, bpermute>),
                           dim3(total_q),
                           threads,
                           0,
                           stream,
                           (const bf*)q,
                           (const bf*)k,
                           lse,
                           out,
                           denom,
                           total_q,
                           max_seqlen_kv,
                           ratio,
                           softmax_scale,
                           cu_seqlens_q,
                           cu_seqlens_kv,
                           q_causal_offsets,
                           num_sequences);

        const auto status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "dense fast launch failed: %s", hipGetErrorString(status));
        }
        return true;
    }

    return launch_dense_attn_score_thd<WIDTH>(stream,
                                              q,
                                              k,
                                              lse,
                                              out,
                                              denom,
                                              cu_seqlens_q,
                                              cu_seqlens_kv,
                                              q_causal_offsets,
                                              total_q,
                                              total_k,
                                              max_seqlen_kv,
                                              query_heads,
                                              kv_heads,
                                              head_dim,
                                              num_sequences,
                                              ratio,
                                              softmax_scale);
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, WIDTH, HEADS)                                          \
    template bool launchBf16DenseAttnScoreThd<Implementation, WIDTH, HEADS>(hipStream_t stream,          \
                                                                            const void* q,               \
                                                                            const void* k,               \
                                                                            const float* lse,            \
                                                                            float* out,                  \
                                                                            float* denom,                \
                                                                            const int* cu_seqlens_q,     \
                                                                            const int* cu_seqlens_kv,    \
                                                                            const int* q_causal_offsets, \
                                                                            int total_q,                 \
                                                                            int total_k,                 \
                                                                            int max_seqlen_kv,           \
                                                                            int query_heads,             \
                                                                            int kv_heads,                \
                                                                            int head_dim,                \
                                                                            int num_sequences,           \
                                                                            int ratio,                   \
                                                                            float softmax_scale);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_0(Implementation, HEADS) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 112, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 128, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 16, HEADS);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 256, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 32, HEADS);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 448, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 48, HEADS);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 512, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 576, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 64, HEADS);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 80, HEADS);      \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 96, HEADS);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThd, 0);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThdRingTeacher, 128);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThdRingTeacher, 16);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThdRingTeacher, 32);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThdRingTeacher, 64);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThdRingTeacherBpermute, 128);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThdRingTeacherBpermute, 16);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThdRingTeacherBpermute, 32);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16DenseAttnScoreThdRingTeacherBpermute, 64);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_0
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace dsa
}  // namespace ftrain
